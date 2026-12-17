"""Run all classical baselines + pretrained all-40 ONNX PPO reference through the unified 5-fold CV harness.

Every hyperparameter selection happens STRICTLY on each fold's 32 training volumes.
Evaluates exhaustively on all 8 held-out volumes per fold across:
  * max_steps = 10, 15, 25, 50
  * open_world_margin = 2 and None
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np

RUN_ROOT = Path(__file__).resolve().parents[1]
REPO = Path(os.environ.get("SEM_FASTGYM_REPO", RUN_ROOT / "SEM-FASTGym"))
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(RUN_ROOT / "src"))

from afas_rl_v2 import ObservationBuilder, RLPolicy  # noqa: E402
from controllers_analytical import make_bayes_quad_physics  # noqa: E402
from cv5_harness import (  # noqa: E402
    DEFAULT_BUDGETS,
    DEFAULT_MARGINS,
    FastSEMSimulator,
    evaluate_fold_cached,
    load_folds,
    margin_tag,
    sample_fixed_starts,
    summarize_cv5,
)
from sem_fastgym.simulator import EpisodeDone  # noqa: E402

CLASSICAL_MEASURES = ("variance", "normvar", "tenengrad", "laplacian", "brenner", "polar_total")
ALL_MEASURES_WITH_LMIN = CLASSICAL_MEASURES + ("steer_lmin_s2",)


def _get_measure(sim: FastSEMSimulator, name: str) -> float:
    if name == "polar_total":
        return float(sim.feat("repo")[1])
    if name == "steer_lmin_s2":
        return float(sim.feat("repo")[0])
    return float(sim.feat(name))


# =============================================================================
# Classical baseline controllers (exact FastSEMSimulator protocol)
# =============================================================================

def ctrl_stop_at_start(sim: FastSEMSimulator) -> None:
    sim.stop()


def make_hill_climb(measure: str, steps: tuple[int, ...]):
    def ctrl(sim: FastSEMSimulator) -> None:
        pos = sim.rel_pos
        cur = _get_measure(sim, measure)
        seen: dict[tuple[int, int, int], float] = {pos: cur}

        def query(target: tuple[int, int, int]) -> float:
            if target in seen and target == sim.rel_pos:
                return seen[target]
            sim.acquire(*target)
            v = _get_measure(sim, measure)
            seen[sim.rel_pos] = v
            return v

        for st in steps:
            while True:
                best_pos, best_v = pos, cur
                for axis in (0, 1, 2):
                    for sign in (-1, 1):
                        nb = list(pos)
                        nb[axis] += sign * st
                        t = tuple(nb)
                        v = query(t)
                        if v > best_v:
                            best_pos, best_v = sim.rel_pos, v
                if best_pos == pos:
                    break
                pos, cur = best_pos, best_v
                if sim.rel_pos != pos:
                    sim.acquire(*pos)
        if sim.rel_pos != pos:
            sim.acquire(*pos)
        sim.stop()

    return ctrl


def _parabola_vertex(xs, ys):
    a, b, _ = np.polyfit(np.asarray(xs, float), np.asarray(ys, float), 2)
    if a >= -1e-12:
        return None
    return -b / (2.0 * a)


def make_quadratic_line_search(measure: str, offsets: tuple[int, ...]):
    def ctrl(sim: FastSEMSimulator) -> None:
        pos = list(sim.rel_pos)
        val_here = _get_measure(sim, measure)
        visited = {tuple(pos)}
        for _ in range(12):
            moved = False
            for axis in (0, 1, 2):
                here = pos[axis]
                xs = [here]
                ys = [val_here]
                for d in offsets:
                    cand = list(pos)
                    cand[axis] = here + d
                    sim.acquire(*cand)
                    xs.append(sim.rel_pos[axis])
                    ys.append(_get_measure(sim, measure))
                target = _parabola_vertex(xs, ys)
                if target is None or not min(xs) <= target <= max(xs):
                    target = xs[int(np.argmax(ys))]
                nxt = int(round(target))
                pos[axis] = nxt
                if sim.rel_pos != tuple(pos):
                    sim.acquire(*pos)
                    pos = list(sim.rel_pos)
                val_here = _get_measure(sim, measure)
                if pos[axis] != here:
                    moved = True
            if not moved or tuple(pos) in visited:
                break
            visited.add(tuple(pos))
        sim.stop()

    return ctrl


def make_coordinate_sweep(w: int, passes: int):
    def ctrl(sim: FastSEMSimulator) -> None:
        pos = list(sim.rel_pos)
        for _ in range(passes):
            for axis in (0, 1, 2):
                here = pos[axis]
                best_x = here
                best_v = _get_measure(sim, "variance_med3") if sim.rel_pos == tuple(pos) else -1e30
                for x in range(here - w, here + w + 1):
                    cand = list(pos)
                    cand[axis] = x
                    if tuple(cand) != sim.rel_pos:
                        sim.acquire(*cand)
                    v = _get_measure(sim, "variance_med3")
                    if v > best_v:
                        best_v = v
                        best_x = sim.rel_pos[axis]
                pos[axis] = best_x
                if sim.rel_pos != tuple(pos):
                    sim.acquire(*pos)
                    pos = list(sim.rel_pos)
        sim.stop()

    return ctrl


def make_nelder_mead(init_step: int, xatol: float):
    from scipy.optimize import minimize

    def ctrl(sim: FastSEMSimulator) -> None:
        x0 = np.asarray(sim.rel_pos, float)
        scale = abs(_get_measure(sim, "normvar")) or 1.0
        best_pos = sim.rel_pos
        best_v = _get_measure(sim, "normvar")

        def objective(x):
            nonlocal best_pos, best_v
            target = tuple(int(round(float(v))) for v in x)
            if target != sim.rel_pos:
                sim.acquire(*target)
            v = _get_measure(sim, "normvar")
            if v > best_v:
                best_v = v
                best_pos = sim.rel_pos
            return -v / scale

        simplex = [x0] + [x0 + init_step * np.eye(3)[i] for i in (0, 1, 2)]
        res = minimize(
            objective,
            x0,
            method="Nelder-Mead",
            options={"initial_simplex": np.asarray(simplex), "xatol": xatol, "fatol": 1e-3, "maxfev": 200},
        )
        final = tuple(int(round(float(v))) for v in res.x)
        if final != sim.rel_pos:
            sim.acquire(*final)
        sim.stop()

    return ctrl


# =============================================================================
# Pretrained all-40 ONNX PPO reference controller (in-distribution ceiling ONLY)
# =============================================================================

_PRETRAINED_POLICY: RLPolicy | None = None


def _get_pretrained_policy() -> RLPolicy:
    global _PRETRAINED_POLICY
    if _PRETRAINED_POLICY is None:
        _PRETRAINED_POLICY = RLPolicy(REPO / "pretrained" / "plain47_64_64_32")
    return _PRETRAINED_POLICY


def ctrl_pretrained_ppo_all40(sim: FastSEMSimulator) -> None:
    """Exact replica of ``afas_rl_v2.py`` driving ``FastSEMSimulator``."""
    policy = _get_pretrained_policy()
    builder = ObservationBuilder(policy.meta)
    last_action = None
    step_delta = None
    axis_idx = {"Z": 0, "X": 1, "Y": 2}
    while not sim.done:
        feats = sim.feat("repo")
        obs = builder.build(feats, last_action=last_action, step_delta=step_delta)
        act = policy.act(obs)
        if act == policy.stop_action:
            sim.stop()
            return
        axis, delta = policy.moves[act]
        dvec = [0, 0, 0]
        dvec[axis_idx[axis]] = delta
        prev = sim.rel_pos
        done, _ = sim.step(*dvec)
        if done:
            return
        cur = sim.rel_pos
        # Note: in closed-world clamping, step_delta reflects actual rel_pos change (matching afas_rl_v2!)
        step_delta = (cur[0] - prev[0], cur[1] - prev[1], cur[2] - prev[2])
        last_action = act


# =============================================================================
# Train-only hyperparameter selection for classical baselines
# =============================================================================

def _select_best_params(
    method_name: str,
    grid: list[dict[str, Any]],
    builder_fn,
    train_ids: list[str],
    margin: int | None,
    max_steps: int,
    n_starts: int = 32,
) -> dict[str, Any]:
    if len(grid) == 1:
        return grid[0]
    sim = FastSEMSimulator(train_ids, max_steps=max_steps, open_world_margin=margin)
    starts_by_vol = {vid: sample_fixed_starts(sim.start_offsets(vid), n_starts, seed=123) for vid in train_ids}
    best_score = (-1.0, 1e9)
    best_p = grid[0]
    for p in grid:
        ctrl = builder_fn(p)
        per_vol_succ = []
        tot_steps = []
        for vid in train_ids:
            succ = 0
            for st in starts_by_vol[vid]:
                sim.reset(volume_id=vid, start=st)
                try:
                    ctrl(sim)
                except EpisodeDone:
                    pass
                res = sim.stop() if not sim.done else sim.result
                succ += int(res.success)
                tot_steps.append(res.steps)
            per_vol_succ.append(succ / len(starts_by_vol[vid]))
        score = (float(np.mean(per_vol_succ)), -float(np.mean(tot_steps)))
        if score > best_score:
            best_score = score
            best_p = p
    return best_p


def get_baseline_specs() -> dict[str, dict[str, Any]]:
    return {
        "stop_at_start": {
            "action_space": "full13",
            "in_dist": False,
            "grid": [{}],
            "build": lambda p: ctrl_stop_at_start,
        },
        "hill_climb_classical": {
            "action_space": "multi_axis_jump",
            "in_dist": False,
            "grid": [{"measure": m, "steps": st} for m, st in product(CLASSICAL_MEASURES, ((1,), (2, 1)))],
            "build": lambda p: make_hill_climb(p["measure"], p["steps"]),
        },
        "hill_climb_lmin": {
            "action_space": "multi_axis_jump",
            "in_dist": False,
            "grid": [{"measure": "steer_lmin_s2", "steps": st} for st in ((1,), (2, 1))],
            "build": lambda p: make_hill_climb(p["measure"], p["steps"]),
        },
        "quadratic_line_search": {
            "action_space": "multi_axis_jump",
            "in_dist": False,
            "grid": [
                {"measure": m, "offsets": off}
                for m, off in product(
                    CLASSICAL_MEASURES + ("steer_lmin_s2",),
                    ((-1, 1), (-2, 2), (-2, -1, 1, 2), (-3, -1, 1, 3)),
                )
            ],
            "build": lambda p: make_quadratic_line_search(p["measure"], p["offsets"]),
        },
        "coordinate_sweep": {
            "action_space": "multi_axis_jump",
            "in_dist": False,
            "grid": [{"w": w, "passes": ps} for w, ps in product((1, 2, 3, 4), (1, 2))],
            "build": lambda p: make_coordinate_sweep(p["w"], p["passes"]),
        },
        "nelder_mead": {
            "action_space": "multi_axis_jump",
            "in_dist": False,
            "grid": [{"init_step": s, "xatol": x} for s, x in product((1, 2, 3), (0.5, 1.0))],
            "build": lambda p: make_nelder_mead(p["init_step"], p["xatol"]),
        },
        "bayes_quad_physics": {
            "action_space": "multi_axis_jump",
            "in_dist": False,
            "grid": [
                {"sharpness_mode": sm, "verify_neighbors": vn, "max_jump": mj}
                for sm, vn, mj in product(("lmin_s2", "multiscale_lmin"), (True, False), (2, 3))
            ],
            "build": lambda p: make_bayes_quad_physics(
                sharpness_mode=p["sharpness_mode"],
                verify_neighbors=p["verify_neighbors"],
                max_jump=p["max_jump"],
            ),
        },
        "pretrained_ppo_all40_ref": {
            "action_space": "full13",
            "in_dist": True,
            "grid": [{}],
            "build": lambda p: ctrl_pretrained_ppo_all40,
        },
    }


def run_job(method_name: str, fold: int, overwrite: bool = False) -> tuple[str, int, dict]:
    spec = get_baseline_specs()[method_name]
    chosen_log: dict[str, Any] = {}

    def factory(f: int, train_ids: list[str], margin: int | None, max_steps: int):
        p = _select_best_params(
            method_name, spec["grid"], spec["build"], train_ids, margin, max_steps, n_starts=24
        )
        chosen_log[f"{margin_tag(margin)}_b{max_steps}"] = {
            k: (list(v) if isinstance(v, tuple) else v) for k, v in p.items()
        }
        return spec["build"](p)

    res = evaluate_fold_cached(
        factory,
        method_name,
        fold,
        action_space=spec["action_space"],
        budgets=DEFAULT_BUDGETS,
        margins=DEFAULT_MARGINS,
        max_starts_per_volume=None,  # EXHAUSTIVE!
        in_distribution_reference=spec["in_dist"],
        overwrite=overwrite,
        extra_meta={"chosen_params_by_regime": chosen_log},
    )
    return method_name, fold, res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--methods", nargs="*", default=list(get_baseline_specs().keys()))
    p.add_argument("--folds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    t0 = time.time()
    jobs = [(m, f) for m in args.methods for f in args.folds]
    print(f"Running {len(jobs)} exhaustive (method, fold) jobs across {args.workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_job, m, f, args.overwrite) for m, f in jobs]
        for fut in as_completed(futs):
            m, f, out = fut.result()
            m2 = out["open_m2"]["budgets"]
            cw = out["closed_world"]["budgets"]
            print(
                f"  {m:<26s} fold={f} | open_m2 macro@10/15/25/50="
                f"{m2['10']['macro_success']:.3f}/{m2['15']['macro_success']:.3f}/"
                f"{m2['25']['macro_success']:.3f}/{m2['50']['macro_success']:.3f} | "
                f"closed macro@15/25="
                f"{cw['15']['macro_success']:.3f}/{cw['25']['macro_success']:.3f}",
                flush=True,
            )

    print(f"\nAll baseline jobs done in {time.time() - t0:.1f}s\n")
    for m in args.methods:
        s = summarize_cv5(m)
        for mtag, reg in s["regimes"].items():
            b = reg["budgets"]
            ref = " [IN-DIST REF]" if reg["in_distribution_reference"] else ""
            print(
                f"{m:<26s} ({mtag:<12s}, {reg['action_space']:<15s}){ref}: "
                f"macro10={b['10']['macro40_success']:.3f} macro15={b['15']['macro40_success']:.3f} "
                f"macro25={b['25']['macro40_success']:.3f} macro50={b['50']['macro40_success']:.3f} | "
                f"ws@15={b['15']['wrong_stop']:.3f} steps@25={b['25']['mean_steps']:.1f}"
            )


if __name__ == "__main__":
    main()
