"""Train strictly out-of-fold repo baselines: DAgger (plain47) and PPO (plain47) on 5-fold CV.

Evaluates both on identical fixed starts across max_steps = 10, 15, 25, 50 for both
open_world_margin=2 and open_world_margin=None, saving resumable JSON receipts under results/.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces

RUN_ROOT = Path(__file__).resolve().parents[1]
REPO = Path(os.environ.get("SEM_FASTGYM_REPO", RUN_ROOT / "SEM-FASTGym"))
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(RUN_ROOT / "src"))

from cv5_harness import (  # noqa: E402
    DEFAULT_BUDGETS,
    DEFAULT_MARGINS,
    FastSEMSimulator,
    evaluate_fold_cached,
    load_folds,
    load_volume_table,
    summarize_cv5,
)

# Exact full13 action mapping matching sem_fastgym.actions.FULL_13
FULL13_MOVES: dict[int, tuple[int, int, int]] = {
    1: (-2, 0, 0),
    2: (-1, 0, 0),
    3: (1, 0, 0),
    4: (2, 0, 0),
    5: (0, -2, 0),
    6: (0, -1, 0),
    7: (0, 1, 0),
    8: (0, 2, 0),
    9: (0, 0, -2),
    10: (0, 0, -1),
    11: (0, 0, 1),
    12: (0, 0, 2),
}
AXIS_ACTIONS = {0: (1, 2, 3, 4), 1: (5, 6, 7, 8), 2: (9, 10, 11, 12)}
DIRS6 = ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1))


def oracle_full13_action(pos_offset: tuple[int, int, int]) -> int:
    """Shortest-path oracle in full13 given true offset from (0,0,0)."""
    # We need to move by -pos_offset to reach (0,0,0)
    delta = [-pos_offset[0], -pos_offset[1], -pos_offset[2]]
    if not any(delta):
        return 0
    axis = int(np.argmax(np.abs(delta)))
    d = delta[axis]
    neg_c, neg_f, pos_f, pos_c = AXIS_ACTIONS[axis]
    if d > 0:
        return pos_c if d >= 2 else pos_f
    return neg_c if d <= -2 else neg_f


def compute_train_normalizer(train_ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Fit per-channel log-feature z-score normalizer strictly on real interior train frames."""
    vals = []
    for vid in train_ids:
        tbl = load_volume_table(vid)
        m = tbl.margin
        s = tbl.shape
        real_repo = tbl.data["repo"][m:m + s[0], m:m + s[1], m:m + s[2]].reshape(-1, 2)
        vals.append(np.log(np.maximum(real_repo, 1e-12)))
    all_v = np.concatenate(vals, axis=0)
    return all_v.mean(axis=0).astype(np.float64), all_v.std(axis=0).astype(np.float64) + 1e-8


class Plain47Builder:
    """Exact 47-D observation builder matching PlainTrajectoryWrapper & afas_rl_v2."""

    def __init__(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.mean = mean
        self.std = std
        self.reset()

    def reset(self) -> None:
        self.seen: dict[tuple[int, int, int], np.ndarray] = {}
        self.past: list[tuple[tuple[int, int, int], np.ndarray]] = []

    def build(self, rel_pos: tuple[int, int, int], raw_repo: np.ndarray) -> np.ndarray:
        log_f = np.log(np.maximum(np.asarray(raw_repo, dtype=np.float64), 1e-12))
        out = np.zeros(47, dtype=np.float32)
        out[0:2] = (log_f - self.mean) / self.std
        if self.past:
            out[2:4] = log_f - self.past[0][1]
        for k, d in enumerate(DIRS6):
            nb = self.seen.get((rel_pos[0] + d[0], rel_pos[1] + d[1], rel_pos[2] + d[2]))
            if nb is not None:
                off = 4 + k * 3
                out[off] = 1.0
                out[off + 1:off + 3] = nb - log_f
        recent = self.past[-5:]
        for i, (spot, vals) in enumerate(reversed(recent)):
            off = 22 + i * 5
            out[off:off + 2] = vals - log_f
            out[off + 2:off + 5] = [spot[0] - rel_pos[0], spot[1] - rel_pos[1], spot[2] - rel_pos[2]]
        self.seen[rel_pos] = log_f
        self.past.append((rel_pos, log_f))
        return out


class FastPlain47GymEnv(gym.Env):
    """Fast in-memory Gymnasium env matching SEMGridEnv + PlainTrajectoryWrapper for OOF PPO training."""

    def __init__(
        self,
        train_ids: list[str],
        mean: np.ndarray,
        std: np.ndarray,
        *,
        max_steps: int = 50,
        open_world_margin: int | None = 2,
        augment: bool = True,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.train_ids = list(train_ids)
        self.tables = {vid: load_volume_table(vid) for vid in self.train_ids}
        self.offsets_by_vol = {vid: tbl.offsets() for vid, tbl in self.tables.items()}
        self.mean = mean
        self.std = std
        self.max_steps = int(max_steps)
        self.open_world_margin = open_world_margin
        self.augment = augment
        self._rng = np.random.default_rng(seed)
        self.builder = Plain47Builder(mean, std)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(47,), dtype=np.float32)
        self.action_space = spaces.Discrete(13)
        self._vid = self.train_ids[0]
        self._tbl = self.tables[self._vid]
        self._start = (0, 0, 0)
        self._pos = (0, 0, 0)
        self._steps = 0
        self._center_bonus = False
        self._scale = 1.0
        self._c_scale = np.ones(2, dtype=np.float64)
        self._c_shift = np.zeros(2, dtype=np.float64)

    def _dist(self, p: tuple[int, int, int]) -> int:
        return abs(p[0]) + abs(p[1]) + abs(p[2])

    def _obs_at(self, pos: tuple[int, int, int]) -> np.ndarray:
        raw = self._tbl.get("repo", pos).astype(np.float64)
        if self.augment:
            log_r = np.log(np.maximum(raw, 1e-12))
            log_r = self._c_scale * log_r + self._c_shift + self._rng.normal(0.0, 0.03, size=2)
            raw = np.exp(log_r)
        rel = (pos[0] - self._start[0], pos[1] - self._start[1], pos[2] - self._start[2])
        return self.builder.build(rel, raw)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._vid = self.train_ids[int(self._rng.integers(len(self.train_ids)))]
        self._tbl = self.tables[self._vid]
        offs = self.offsets_by_vol[self._vid]
        self._start = offs[int(self._rng.integers(len(offs)))]
        self._pos = self._start
        self._steps = 0
        self._center_bonus = False
        max_d = sum(self._tbl.half)
        self._scale = 15.0 / max(max_d, 1)
        if self.augment:
            self._c_scale = np.exp(self._rng.normal(0.0, 0.15, size=2))
            self._c_shift = self._rng.normal(0.0, 0.30, size=2)
        else:
            self._c_scale = np.ones(2)
            self._c_shift = np.zeros(2)
        self.builder.reset()
        return self._obs_at(self._pos), {}

    def step(self, action: int):
        a = int(action)
        d0 = self._dist(self._pos)
        if a == 0:
            self._steps += 1
            if d0 == 0:
                reward = 10.0 - 0.05
            else:
                reward = -8.0 - 0.5 * d0 - 0.05
            return self._obs_at(self._pos), float(reward), True, False, {}

        dz, dx, dy = FULL13_MOVES[a]
        target = (self._pos[0] + dz, self._pos[1] + dx, self._pos[2] + dy)
        invalid = False
        if self.open_world_margin is None:
            clamped = self._tbl.clamp(target)
            invalid = clamped != target
            self._pos = clamped
        else:
            m = self.open_world_margin
            if not all(abs(target[i]) <= self._tbl.half[i] + m for i in range(3)):
                self._steps += 1
                return np.zeros(47, dtype=np.float32), -8.0 - 0.05, True, False, {}
            self._pos = target

        d1 = self._dist(self._pos)
        reward = self._scale * (d0 - d1) - 0.05 - (1.0 if invalid else 0.0)
        if d1 == 0 and not self._center_bonus:
            self._center_bonus = True
            reward += 2.0
        self._steps += 1
        truncated = self._steps >= self.max_steps
        if truncated:
            reward -= 8.0
        return self._obs_at(self._pos), float(reward), False, truncated, {}


# =============================================================================
# 1. OOF DAgger (plain47, full13)
# =============================================================================

class DaggerMLP(torch.nn.Module):
    def __init__(self, n_in: int = 47, n_out: int = 13):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(n_in, 256),
            torch.nn.Tanh(),
            torch.nn.Linear(256, 256),
            torch.nn.Tanh(),
            torch.nn.Linear(256, n_out),
        )

    def forward(self, x):
        return self.net(x)


def train_dagger_fold(fold: int, train_ids: list[str], *, device: str = "cuda:0", rounds: int = 5, epochs: int = 20, seed: int = 0) -> Path:
    ckpt_dir = RUN_ROOT / "models" / "dagger_plain47_oof" / f"fold{fold}"
    ckpt_path = ckpt_dir / "model.pt"
    if ckpt_path.is_file():
        return ckpt_path
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed + fold)
    rng = np.random.default_rng(seed + fold)
    mean, std = compute_train_normalizer(train_ids)
    model = DaggerMLP(47, 13).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.CrossEntropyLoss()

    sim = FastSEMSimulator(train_ids, max_steps=50, open_world_margin=2)
    all_starts = [(vid, st) for vid in train_ids for st in sim.start_offsets(vid)]
    # Subsample 4000 train starts per round for fast clean DAgger
    X_list, y_list = [], []
    for r in range(rounds):
        idx = rng.choice(len(all_starts), size=min(4000, len(all_starts)), replace=False)
        model.eval()
        for i in idx:
            vid, st = all_starts[int(i)]
            sim.reset(volume_id=vid, start=st)
            builder = Plain47Builder(mean, std)
            # Mild train-only contrast/noise augmentation matching paper
            c_scale = np.exp(rng.normal(0.0, 0.12, size=2))
            c_shift = rng.normal(0.0, 0.25, size=2)
            for _ in range(35):
                raw = sim.feat("repo").astype(np.float64)
                log_r = c_scale * np.log(np.maximum(raw, 1e-12)) + c_shift + rng.normal(0.0, 0.025, size=2)
                obs = builder.build(sim.rel_pos, np.exp(log_r))
                a_star = oracle_full13_action(sim._pos_offset)
                X_list.append(obs)
                y_list.append(a_star)
                if r == 0:
                    act = a_star
                else:
                    with torch.no_grad():
                        act = int(model(torch.as_tensor(obs[None], device=device)).argmax(1).item())
                if act == 0:
                    break
                done, _ = sim.step(*FULL13_MOVES[act])
                if done:
                    break

        Xt = torch.as_tensor(np.asarray(X_list, dtype=np.float32), device=device)
        yt = torch.as_tensor(np.asarray(y_list, dtype=np.int64), device=device)
        model.train()
        for _ in range(epochs):
            perm = torch.randperm(len(Xt), device=device)
            for j in range(0, len(Xt), 1024):
                b = perm[j:j + 1024]
                opt.zero_grad()
                loss = loss_fn(model(Xt[b]), yt[b])
                loss.backward()
                opt.step()

    torch.save({"state_dict": model.cpu().state_dict(), "mean": mean, "std": std}, ckpt_path)
    return ckpt_path


def make_dagger_controller(ckpt_path: Path):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = DaggerMLP(47, 13)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    mean, std = ckpt["mean"], ckpt["std"]

    def ctrl(sim: FastSEMSimulator) -> None:
        builder = Plain47Builder(mean, std)
        with torch.no_grad():
            while not sim.done:
                obs = builder.build(sim.rel_pos, sim.feat("repo"))
                act = int(model(torch.from_numpy(obs[None])).argmax(1).item())
                if act == 0:
                    sim.stop()
                    return
                done, _ = sim.step(*FULL13_MOVES[act])
                if done:
                    return

    return ctrl


# =============================================================================
# 2. OOF PPO (plain47, full13 — paper architecture [64, 64, 32] tanh)
# =============================================================================

def train_ppo_fold(fold: int, train_ids: list[str], *, total_timesteps: int = 1_500_000, seed: int = 0) -> Path:
    from stable_baselines3 import PPO

    ckpt_dir = RUN_ROOT / "models" / "ppo_plain47_oof" / f"fold{fold}"
    ckpt_path = ckpt_dir / "model.zip"
    meta_path = ckpt_dir / "norm.npz"
    if ckpt_path.is_file() and meta_path.is_file():
        return ckpt_path
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(1)
    mean, std = compute_train_normalizer(train_ids)
    env = FastPlain47GymEnv(train_ids, mean, std, max_steps=50, open_world_margin=2, augment=True, seed=seed + fold)
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs={"net_arch": [64, 64, 32], "activation_fn": torch.nn.Tanh},
        seed=seed + fold,
        device="cpu",
        verbose=0,
    )
    model.learn(total_timesteps=total_timesteps)
    model.save(str(ckpt_path))
    np.savez(meta_path, mean=mean, std=std)
    return ckpt_path


def make_ppo_controller(ckpt_path: Path):
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    model = PPO.load(str(ckpt_path), device="cpu")
    norm = np.load(ckpt_path.parent / "norm.npz")
    mean, std = norm["mean"], norm["std"]

    def ctrl(sim: FastSEMSimulator) -> None:
        builder = Plain47Builder(mean, std)
        while not sim.done:
            obs = builder.build(sim.rel_pos, sim.feat("repo"))
            act, _ = model.predict(obs, deterministic=True)
            act = int(act)
            if act == 0:
                sim.stop()
                return
            done, _ = sim.step(*FULL13_MOVES[act])
            if done:
                return

    return ctrl


def run_ppo_worker(fold: int, total_timesteps: int) -> tuple[int, dict]:
    folds = load_folds()
    entry = next(f for f in folds if int(f["fold"]) == int(fold))
    ckpt = train_ppo_fold(fold, entry["train"], total_timesteps=total_timesteps)
    res = evaluate_fold_cached(
        lambda f, tr, m, b: make_ppo_controller(ckpt),
        "ppo_plain47_oof",
        fold,
        action_space="full13",
        budgets=DEFAULT_BUDGETS,
        margins=DEFAULT_MARGINS,
        overwrite=True,
        extra_meta={"total_timesteps": total_timesteps, "net_arch": [64, 64, 32]},
    )
    return fold, res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--folds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--skip-ppo", action="store_true")
    p.add_argument("--skip-dagger", action="store_true")
    p.add_argument("--ppo-steps", type=int, default=1_500_000)
    args = p.parse_args()

    folds = load_folds()
    target_folds = [f for f in folds if int(f["fold"]) in set(args.folds)]

    if not args.skip_dagger:
        t0 = time.time()
        dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        print(f"Training & evaluating dagger_plain47_oof on {dev}...", flush=True)
        for entry in target_folds:
            k = int(entry["fold"])
            ckpt = train_dagger_fold(k, entry["train"], device=dev)
            out = evaluate_fold_cached(
                lambda f, tr, m, b, c=ckpt: make_dagger_controller(c),
                "dagger_plain47_oof",
                k,
                action_space="full13",
                budgets=DEFAULT_BUDGETS,
                margins=DEFAULT_MARGINS,
                overwrite=True,
            )
            m2 = out["open_m2"]["budgets"]
            cw = out["closed_world"]["budgets"]
            print(
                f"  dagger_plain47_oof fold={k} | open_m2 macro@10/15/25/50="
                f"{m2['10']['macro_success']:.3f}/{m2['15']['macro_success']:.3f}/"
                f"{m2['25']['macro_success']:.3f}/{m2['50']['macro_success']:.3f} | "
                f"closed@15/25={cw['15']['macro_success']:.3f}/{cw['25']['macro_success']:.3f}",
                flush=True,
            )
        print(f"DAgger done in {time.time() - t0:.1f}s", flush=True)

    if not args.skip_ppo:
        import multiprocessing as mp
        t0 = time.time()
        print(f"Training & evaluating ppo_plain47_oof ({args.ppo_steps} steps/fold, {len(target_folds)} parallel CPU workers)...", flush=True)
        with ProcessPoolExecutor(max_workers=len(target_folds), mp_context=mp.get_context("spawn")) as ex:
            futs = [ex.submit(run_ppo_worker, int(e["fold"]), args.ppo_steps) for e in target_folds]
            for fut in as_completed(futs):
                k, out = fut.result()
                m2 = out["open_m2"]["budgets"]
                cw = out["closed_world"]["budgets"]
                print(
                    f"  ppo_plain47_oof    fold={k} | open_m2 macro@10/15/25/50="
                    f"{m2['10']['macro_success']:.3f}/{m2['15']['macro_success']:.3f}/"
                    f"{m2['25']['macro_success']:.3f}/{m2['50']['macro_success']:.3f} | "
                    f"closed@15/25={cw['15']['macro_success']:.3f}/{cw['25']['macro_success']:.3f}",
                    flush=True,
                )
        print(f"PPO OOF done in {time.time() - t0:.1f}s", flush=True)

    for name in ("dagger_plain47_oof", "ppo_plain47_oof"):
        s = summarize_cv5(name)
        for mtag, reg in s["regimes"].items():
            b = reg["budgets"]
            print(
                f"{name:<22s} ({mtag:<12s}): "
                f"macro10={b['10']['macro40_success']:.3f} macro15={b['15']['macro40_success']:.3f} "
                f"macro25={b['25']['macro40_success']:.3f} macro50={b['50']['macro40_success']:.3f} | "
                f"ws@15={b['15']['wrong_stop']:.3f} steps@25={b['25']['mean_steps']:.1f}"
            )


if __name__ == "__main__":
    main()
