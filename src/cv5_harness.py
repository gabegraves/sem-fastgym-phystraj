"""Unified, resumable 5-fold CV harness for SEM-FASTGym Challenge 3.25.

Designed to match the protocol of ``sem_fastgym.simulator.SEMSimulator`` and
``sem_fastgym.benchmark.evaluate_controller`` across:
  * Official 5-fold split (``configs/folds_cv5.json``, 8 held-out volumes/fold)
  * Budgets: ``max_steps in (10, 15, 25, 50)``
  * Boundary regimes: ``open_world_margin=2`` and ``open_world_margin=None``
  * Identical fixed starts per fold (exhaustive by default: 25,346 starts across 40 vols)
  * Resumable per-fold JSON receipts under ``results/<method>/<margin_tag>/fold<k>.json``
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(os.environ.get("SEM_FASTGYM_REPO", Path(__file__).resolve().parents[1] / "SEM-FASTGym"))
RUN_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = REPO / "data" / "sem_fastgym_v1"
FOLDS_PATH = REPO / "configs" / "folds_cv5.json"
CACHE_DIR = RUN_ROOT / "cache" / "volume_tables"
RESULTS_DIR = RUN_ROOT / "results"

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from sem_fastgym.simulator import (  # noqa: E402
    LEFT_AREA,
    SUCCESS,
    TRUNCATED,
    WRONG_STOP,
    EpisodeDone,
    EpisodeResult,
    SEMSimulator,
)

DEFAULT_BUDGETS = (10, 15, 25, 50)
DEFAULT_MARGINS = (2, None)


def load_folds() -> list[dict[str, Any]]:
    plan = json.loads(FOLDS_PATH.read_text(encoding="utf-8"))
    return sorted(plan["folds"], key=lambda x: int(x["fold"]))


def margin_tag(open_world_margin: int | None) -> str:
    return "closed_world" if open_world_margin is None else f"open_m{int(open_world_margin)}"


class VolumeTable:
    """In-memory precomputed feature/measure table for one volume (real + margin=2 OOB)."""

    def __init__(self, path: Path) -> None:
        with np.load(path, allow_pickle=False) as z:
            self.data: dict[str, np.ndarray] = {k: z[k] for k in z.files}
        self.volume_id = path.stem
        self.shape = tuple(int(v) for v in self.data["grid_shape"])
        self.half = tuple((s - 1) // 2 for s in self.shape)
        self.margin = int(self.data["margin"])

    def offsets(self) -> list[tuple[int, int, int]]:
        hz, hx, hy = self.half
        return [
            (oz, ox, oy)
            for oz in range(-hz, hz + 1)
            for ox in range(-hx, hx + 1)
            for oy in range(-hy, hy + 1)
        ]

    def inside(self, off: tuple[int, int, int]) -> bool:
        return all(abs(off[a]) <= self.half[a] for a in range(3))

    def clamp(self, off: tuple[int, int, int]) -> tuple[int, int, int]:
        return tuple(int(np.clip(off[a], -self.half[a], self.half[a])) for a in range(3))

    def idx(self, off: tuple[int, int, int]) -> tuple[int, int, int]:
        return (
            off[0] + self.half[0] + self.margin,
            off[1] + self.half[1] + self.margin,
            off[2] + self.half[2] + self.margin,
        )

    def get(self, key: str, off: tuple[int, int, int]) -> Any:
        return self.data[key][self.idx(off)]


_TABLE_MEM: dict[str, VolumeTable] = {}


def load_volume_table(volume_id: str, cache_dir: Path = CACHE_DIR) -> VolumeTable:
    key = f"{cache_dir}:{volume_id}"
    tbl = _TABLE_MEM.get(key)
    if tbl is None:
        tbl = VolumeTable(cache_dir / f"{volume_id}.npz")
        _TABLE_MEM[key] = tbl
    return tbl


class FastSEMSimulator:
    """Bit-exact protocol match to ``SEMSimulator``, backed by precomputed feature tables.

    Exposes the exact same episode semantics (start = step 1, ``max_steps``,
    ``open_world_margin=2`` or ``None``, ``left_area`` / ``truncated`` /
    ``wrong_stop`` / ``success``) while returning cached exact descriptors in microseconds.
    """

    def __init__(
        self,
        volume_ids: list[str],
        *,
        max_steps: int = 50,
        open_world_margin: int | None = 2,
        cache_dir: Path = CACHE_DIR,
    ) -> None:
        self.volume_ids = list(volume_ids)
        self.max_steps = int(max_steps)
        self.open_world_margin = open_world_margin
        self.cache_dir = Path(cache_dir)
        self._tables = {vid: load_volume_table(vid, self.cache_dir) for vid in self.volume_ids}
        self._vid: str | None = None
        self._tbl: VolumeTable | None = None
        self._start_offset: tuple[int, int, int] = (0, 0, 0)
        self._pos_offset: tuple[int, int, int] = (0, 0, 0)
        self._steps: int = 0
        self._done: bool = False
        self._outcome: str | None = None
        self._result: EpisodeResult | None = None
        self._invalid_action: bool = False

    def start_offsets(self, volume_id: str) -> list[tuple[int, int, int]]:
        return self._tables[volume_id].offsets()

    @property
    def volume_id(self) -> str | None:
        return self._vid

    @property
    def rel_pos(self) -> tuple[int, int, int]:
        return (
            self._pos_offset[0] - self._start_offset[0],
            self._pos_offset[1] - self._start_offset[1],
            self._pos_offset[2] - self._start_offset[2],
        )

    @property
    def steps(self) -> int:
        return self._steps

    @property
    def steps_remaining(self) -> int:
        return max(0, self.max_steps - self._steps)

    @property
    def done(self) -> bool:
        return self._done

    @property
    def outcome(self) -> str | None:
        return self._outcome

    @property
    def result(self) -> EpisodeResult | None:
        return self._result

    @property
    def invalid_action(self) -> bool:
        return self._invalid_action

    def feat(self, key: str) -> Any:
        assert self._tbl is not None
        return self._tbl.get(key, self._pos_offset)

    def _distance(self, offset: tuple[int, int, int]) -> int:
        return int(abs(offset[0]) + abs(offset[1]) + abs(offset[2]))

    def _inside_open_area(self, offset: tuple[int, int, int]) -> bool:
        assert self._tbl is not None
        if self.open_world_margin is None:
            return True
        m = self.open_world_margin
        return all(abs(offset[a]) <= self._tbl.half[a] + m for a in range(3))

    def _finalize(self, outcome: str) -> EpisodeResult:
        assert self._vid is not None
        res = EpisodeResult(
            volume_id=self._vid,
            outcome=outcome,
            success=(outcome == SUCCESS),
            steps=self._steps,
            initial_distance=self._distance(self._start_offset),
            final_distance=self._distance(self._pos_offset),
            start_offset=self._start_offset,
            final_offset=self._pos_offset,
            max_steps=self.max_steps,
        )
        self._done = True
        self._outcome = outcome
        self._result = res
        return res

    def reset(self, *, volume_id: str, start: tuple[int, int, int]) -> None:
        self._vid = volume_id
        self._tbl = self._tables[volume_id]
        self._start_offset = (int(start[0]), int(start[1]), int(start[2]))
        self._pos_offset = self._start_offset
        self._steps = 1
        self._done = False
        self._outcome = None
        self._result = None
        self._invalid_action = False

    def step(self, dz: int = 0, dx: int = 0, dy: int = 0) -> tuple[bool, dict[str, Any]]:
        assert self._tbl is not None
        if self._done:
            assert self._result is not None
            raise EpisodeDone(self._result)
        if self._steps >= self.max_steps:
            self._finalize(TRUNCATED)
            return True, {"outcome": TRUNCATED, "steps": self._steps, "rel_pos": self.rel_pos}

        target = (
            self._pos_offset[0] + int(dz),
            self._pos_offset[1] + int(dx),
            self._pos_offset[2] + int(dy),
        )
        self._invalid_action = False
        if self.open_world_margin is None:
            clamped = self._tbl.clamp(target)
            self._invalid_action = clamped != target
            self._pos_offset = clamped
            self._steps += 1
            return False, {"outcome": None, "steps": self._steps, "rel_pos": self.rel_pos, "invalid_action": self._invalid_action}

        if not self._inside_open_area(target):
            self._pos_offset = target
            self._steps += 1
            self._finalize(LEFT_AREA)
            return True, {"outcome": LEFT_AREA, "steps": self._steps, "rel_pos": self.rel_pos}

        self._pos_offset = target
        self._steps += 1
        return False, {"outcome": None, "steps": self._steps, "rel_pos": self.rel_pos}

    def move_to(self, rz: int, rx: int, ry: int) -> tuple[bool, dict[str, Any]]:
        cur = self.rel_pos
        return self.step(int(rz) - cur[0], int(rx) - cur[1], int(ry) - cur[2])

    def acquire(self, rz: int, rx: int, ry: int) -> None:
        done, _ = self.move_to(rz, rx, ry)
        if done:
            assert self._result is not None
            raise EpisodeDone(self._result)

    def stop(self) -> EpisodeResult:
        if self._done and self._result is not None:
            return self._result
        outcome = SUCCESS if self._pos_offset == (0, 0, 0) else WRONG_STOP
        return self._finalize(outcome)


def aggregate_episodes(results: list[EpisodeResult], include_episodes: bool = False) -> dict[str, Any]:
    n = len(results)
    assert n > 0
    by_vol: dict[str, list[EpisodeResult]] = {}
    for r in results:
        by_vol.setdefault(r.volume_id, []).append(r)

    per_volume: dict[str, dict[str, Any]] = {}
    for vid, vres in sorted(by_vol.items()):
        vn = len(vres)
        vfail = [r.final_distance for r in vres if not r.success]
        per_volume[vid] = {
            "n_episodes": vn,
            "exact_success": sum(1 for r in vres if r.success) / vn,
            "within_1": sum(1 for r in vres if r.outcome in (SUCCESS, WRONG_STOP) and r.final_distance <= 1) / vn,
            "wrong_stop": sum(1 for r in vres if r.outcome == WRONG_STOP) / vn,
            "truncated": sum(1 for r in vres if r.outcome == TRUNCATED) / vn,
            "left_area": sum(1 for r in vres if r.outcome == LEFT_AREA) / vn,
            "mean_steps": float(np.mean([r.steps for r in vres])),
            "failure_distance": float(np.mean(vfail)) if vfail else 0.0,
        }

    failures = [r.final_distance for r in results if not r.success]
    out: dict[str, Any] = {
        "n_volumes": len(per_volume),
        "n_episodes": n,
        "exact_success": sum(1 for r in results if r.success) / n,
        "macro_success": float(np.mean([v["exact_success"] for v in per_volume.values()])),
        "within_1": sum(1 for r in results if r.outcome in (SUCCESS, WRONG_STOP) and r.final_distance <= 1) / n,
        "macro_within_1": float(np.mean([v["within_1"] for v in per_volume.values()])),
        "wrong_stop": sum(1 for r in results if r.outcome == WRONG_STOP) / n,
        "macro_wrong_stop": float(np.mean([v["wrong_stop"] for v in per_volume.values()])),
        "truncated": sum(1 for r in results if r.outcome == TRUNCATED) / n,
        "left_area": sum(1 for r in results if r.outcome == LEFT_AREA) / n,
        "mean_steps": float(np.mean([r.steps for r in results])),
        "macro_mean_steps": float(np.mean([v["mean_steps"] for v in per_volume.values()])),
        "failure_distance": float(np.mean(failures)) if failures else 0.0,
        "per_volume": per_volume,
    }
    if include_episodes:
        out["episodes"] = [r.to_dict() for r in results]
    return out


def sample_fixed_starts(
    offsets: list[tuple[int, int, int]],
    max_starts_per_volume: int | None,
    seed: int = 0,
) -> list[tuple[int, int, int]]:
    if max_starts_per_volume is None or max_starts_per_volume >= len(offsets):
        return offsets
    rng = np.random.default_rng(seed)
    idx = sorted(int(i) for i in rng.choice(len(offsets), size=max_starts_per_volume, replace=False))
    return [offsets[i] for i in idx]


def evaluate_fold_cached(
    controller_factory: Callable[[int, list[str], int | None, int], Callable[[FastSEMSimulator], None]],
    method_name: str,
    fold: int,
    *,
    action_space: str,
    budgets: tuple[int, ...] = DEFAULT_BUDGETS,
    margins: tuple[int | None, ...] = DEFAULT_MARGINS,
    max_starts_per_volume: int | None = None,
    in_distribution_reference: bool = False,
    overwrite: bool = False,
    extra_meta: dict[str, Any] | None = None,
    save_episodes_for_budget: int | None = None,
) -> dict[str, Any]:
    """Evaluate a controller on one fold across all budgets & margins, saving resumable JSON receipts."""
    folds = load_folds()
    entry = next(f for f in folds if int(f["fold"]) == int(fold))
    train_ids = list(entry["train"])
    val_ids = list(entry["val"])

    all_out: dict[str, Any] = {}
    for margin in margins:
        mtag = margin_tag(margin)
        out_path = RESULTS_DIR / method_name / mtag / f"fold{fold}.json"
        if out_path.is_file() and not overwrite:
            all_out[mtag] = json.loads(out_path.read_text(encoding="utf-8"))
            continue

        t0 = time.time()
        by_budget: dict[str, Any] = {}
        for max_steps in budgets:
            sim = FastSEMSimulator(val_ids, max_steps=max_steps, open_world_margin=margin)
            ctrl = controller_factory(fold, train_ids, margin, max_steps)
            results: list[EpisodeResult] = []
            for vid in val_ids:
                starts = sample_fixed_starts(sim.start_offsets(vid), max_starts_per_volume, seed=0)
                for st in starts:
                    sim.reset(volume_id=vid, start=st)
                    try:
                        ctrl(sim)
                    except EpisodeDone:
                        pass
                    res = sim.stop() if not sim.done else sim.result
                    assert res is not None
                    results.append(res)
            by_budget[str(max_steps)] = aggregate_episodes(
                results, include_episodes=(save_episodes_for_budget == max_steps)
            )

        receipt = {
            "method": method_name,
            "fold": int(fold),
            "val_volumes": val_ids,
            "train_volumes": train_ids,
            "action_space": action_space,
            "open_world_margin": margin,
            "margin_tag": mtag,
            "max_starts_per_volume": max_starts_per_volume,
            "in_distribution_reference": in_distribution_reference,
            "wall_time_s": round(time.time() - t0, 2),
            "extra_meta": extra_meta or {},
            "budgets": by_budget,
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        all_out[mtag] = receipt
    return all_out


def summarize_cv5(method_name: str, margins: tuple[int | None, ...] = DEFAULT_MARGINS) -> dict[str, Any]:
    """Aggregate saved per-fold receipts into a 5-fold CV summary."""
    summary: dict[str, Any] = {"method": method_name, "regimes": {}}
    for margin in margins:
        mtag = margin_tag(margin)
        fold_receipts = []
        for k in range(5):
            p = RESULTS_DIR / method_name / mtag / f"fold{k}.json"
            if p.is_file():
                fold_receipts.append(json.loads(p.read_text(encoding="utf-8")))
        if not fold_receipts:
            continue
        reg: dict[str, Any] = {
            "n_folds": len(fold_receipts),
            "action_space": fold_receipts[0]["action_space"],
            "in_distribution_reference": fold_receipts[0]["in_distribution_reference"],
            "budgets": {},
        }
        for b_str in fold_receipts[0]["budgets"]:
            metrics = ("exact_success", "macro_success", "within_1", "wrong_stop", "truncated", "left_area", "mean_steps", "failure_distance")
            agg = {}
            for m in metrics:
                vals = [fr["budgets"][b_str][m] for fr in fold_receipts]
                agg[m] = float(np.mean(vals))
                agg[f"{m}_std"] = float(np.std(vals))
            # True 40-volume macro average across all held-out volumes
            all_vols = {}
            for fr in fold_receipts:
                all_vols.update(fr["budgets"][b_str]["per_volume"])
            agg["macro40_success"] = float(np.mean([v["exact_success"] for v in all_vols.values()]))
            agg["macro40_wrong_stop"] = float(np.mean([v["wrong_stop"] for v in all_vols.values()]))
            agg["macro40_mean_steps"] = float(np.mean([v["mean_steps"] for v in all_vols.values()]))
            reg["budgets"][b_str] = agg
        summary["regimes"][mtag] = reg
    return summary
