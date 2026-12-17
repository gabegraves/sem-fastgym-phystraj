"""Train & evaluate PhysTrajTransformer v2 (multi-axis jump & full13).

Includes:
  * Strictly differenced 91-D tokens + 32-D neighborhood/quadratic global context
  * 50% pairwise convex volume blending strictly within each fold's 32 train volumes
  * Exact central-inversion symmetry + +/-20 deg Larmor anisotropy rotation jitter
  * Strictly real interior frames by default (optional --train-oob for OOB ablation)
  * Neighbor-aware stopping & anti-loop full13 pathfinding
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

RUN_ROOT = Path(__file__).resolve().parents[1]
REPO = Path(os.environ.get("SEM_FASTGYM_REPO", RUN_ROOT / "SEM-FASTGym"))
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(RUN_ROOT / "src"))

from cv5_harness import (  # noqa: E402
    DEFAULT_BUDGETS,
    DEFAULT_MARGINS,
    FastSEMSimulator,
    RESULTS_DIR,
    aggregate_episodes,
    load_folds,
    load_volume_table,
    margin_tag,
)
from phys_transformer_v2 import (  # noqa: E402
    ANISO_PAIRS,
    CTX_DIM_V2,
    DIRS6,
    LMIN_S2_IDX,
    LOG_ENERGY_IDX,
    MAX_SEQ,
    TOKEN_DIM_V2,
    PhysTrajTransformerV2,
    build_v2_inputs,
)
from sem_fastgym.simulator import EpisodeResult  # noqa: E402

FULL13_MOVES: dict[int, tuple[int, int, int]] = {
    1: (-2, 0, 0), 2: (-1, 0, 0), 3: (1, 0, 0), 4: (2, 0, 0),
    5: (0, -2, 0), 6: (0, -1, 0), 7: (0, 1, 0), 8: (0, 2, 0),
    9: (0, 0, -2), 10: (0, 0, -1), 11: (0, 0, 1), 12: (0, 0, 2),
}
AXIS_ACTIONS = {0: (1, 2, 3, 4), 1: (5, 6, 7, 8), 2: (9, 10, 11, 12)}


def oracle_full13(pos_offset: tuple[int, int, int]) -> int:
    delta = [-pos_offset[0], -pos_offset[1], -pos_offset[2]]
    if not any(delta):
        return 0
    axis = int(np.argmax(np.abs(delta)))
    d = delta[axis]
    nc, nf, pf, pc = AXIS_ACTIONS[axis]
    if d > 0:
        return pc if d >= 2 else pf
    return nc if d <= -2 else nf


def augment_phys40_v2(seq: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Physics-preserving scale stretch, +/-20 deg Larmor rotation jitter, and measurement noise."""
    out = seq.copy()
    # 1. Multiplicative log-energy contrast stretch + small measurement noise
    scale = float(np.exp(rng.normal(0.0, 0.22)))
    out[:, LOG_ENERGY_IDX] = (
        out[:, LOG_ENERGY_IDX] * scale
        + rng.normal(0.0, 0.025, size=(len(out), len(LOG_ENERGY_IDX))).astype(np.float32)
    )
    # 2. Consistent 2-D rotation of all (c, s) anisotropy pairs by +/- 20 deg (simulates microscope phi variation!)
    dtheta = float(rng.uniform(-np.radians(20.0), np.radians(20.0)))
    ct, st = np.cos(dtheta), np.sin(dtheta)
    a_scale = float(np.exp(rng.normal(0.0, 0.15)))
    for ci, si in ANISO_PAIRS:
        c = out[:, ci].copy()
        s = out[:, si].copy()
        out[:, ci] = np.clip((ct * c - st * s) * a_scale + rng.normal(0.0, 0.015, size=len(out)), -1.0, 1.0)
        out[:, si] = np.clip((st * c + ct * s) * a_scale + rng.normal(0.0, 0.015, size=len(out)), -1.0, 1.0)
    return out


class BlendedTrainPool:
    """Serves real train volumes (50%) and pairwise convex-blended virtual train volumes (50%)."""

    def __init__(self, train_ids: list[str], train_oob: bool = False) -> None:
        self.train_ids = list(train_ids)
        self.tables = {vid: load_volume_table(vid) for vid in self.train_ids}
        self.margin_lim = 2 if train_oob else 0

    def sample_volume(self, rng: np.random.Generator):
        if rng.random() < 0.5:
            vid = self.train_ids[int(rng.integers(len(self.train_ids)))]
            tbl = self.tables[vid]
            half = tbl.half
            m = self.margin_lim

            def getter(pos: tuple[int, int, int]) -> np.ndarray:
                return tbl.get("phys40", pos)

            return half, m, getter
        # Pairwise convex blend of two distinct training volumes on their shared intersection lattice!
        i, j = rng.choice(len(self.train_ids), size=2, replace=False)
        t1 = self.tables[self.train_ids[int(i)]]
        t2 = self.tables[self.train_ids[int(j)]]
        alpha = float(rng.uniform(0.15, 0.85))
        half = tuple(min(t1.half[a], t2.half[a]) for a in range(3))
        m = self.margin_lim

        def getter(pos: tuple[int, int, int]) -> np.ndarray:
            return (1.0 - alpha) * t1.get("phys40", pos) + alpha * t2.get("phys40", pos)

        return half, m, getter


def _traj_to_samples_v2(
    abs_positions: list[tuple[int, int, int]],
    phys_seq: np.ndarray,
    rng: np.random.Generator,
    *,
    augment: bool = True,
    max_samples: int = 8,
):
    T = len(abs_positions)
    if T == 0:
        return []
    seq = augment_phys40_v2(phys_seq, rng) if augment else phys_seq
    abs_arr = np.asarray(abs_positions, dtype=np.int32)
    rel_arr = abs_arr - abs_arr[0:1]

    cand_ts = sorted(set([1, min(2, T), min(3, T), min(4, T), T]))
    if T > 5 and len(cand_ts) < max_samples:
        extra = [t for t in range(1, T + 1) if t not in cand_ts]
        pick = rng.choice(extra, size=min(len(extra), max_samples - len(cand_ts)), replace=False)
        cand_ts = sorted(cand_ts + [int(v) for v in pick])

    out = []
    for t in cand_ts:
        rel_sub = rel_arr[:t].copy()
        abs_sub = abs_arr[:t].copy()
        if augment and rng.random() < 0.5:
            rel_sub = -rel_sub
            abs_sub = -abs_sub
        tok, msk, ctx, best_idx = build_v2_inputs(rel_sub, seq[:t], max_seq=MAX_SEQ)
        cur_abs = abs_sub[-1]
        best_abs = abs_sub[best_idx]
        delta_best = (-best_abs).astype(np.float32)
        stp = np.array([
            1.0 if (cur_abs[0] == 0 and cur_abs[1] == 0 and cur_abs[2] == 0) else 0.0,
            1.0 if (best_abs[0] == 0 and best_abs[1] == 0 and best_abs[2] == 0) else 0.0,
        ], dtype=np.float32)
        a13 = oracle_full13((int(cur_abs[0]), int(cur_abs[1]), int(cur_abs[2])))
        out.append((tok, msk, ctx, delta_best, stp, a13))
    return out


def generate_offline_v2(
    train_ids: list[str],
    *,
    n_trajs: int = 24000,
    train_oob: bool = False,
    seed: int = 0,
):
    rng = np.random.default_rng(seed)
    pool = BlendedTrainPool(train_ids, train_oob=train_oob)
    tok_l, msk_l, ctx_l, del_l, stp_l, act_l = [], [], [], [], [], []

    for i in range(n_trajs):
        half, mlim, getter = pool.sample_volume(rng)
        pos = tuple(int(rng.integers(-half[a], half[a] + 1)) for a in range(3))
        mode = i % 4
        abs_hist = [pos]
        phys_hist = [getter(pos)]
        visited = {pos}
        max_len = int(rng.integers(6, 16))
        clamp = lambda c: tuple(int(np.clip(c[a], -(half[a] + mlim), half[a] + mlim)) for a in range(3))

        for step in range(1, max_len):
            best_i = int(np.argmax([p[LMIN_S2_IDX] for p in phys_hist]))
            bp = abs_hist[best_i]
            if mode == 0:
                if step == 1:
                    nxt = clamp((pos[0] + (1 if rng.random() < 0.7 else -1), pos[1], pos[2]))
                elif bp == (0, 0, 0):
                    # Probe unvisited immediate neighbors around (0,0,0) so model sees confirming drops!
                    unvis = [clamp((bp[0] + d[0], bp[1] + d[1], bp[2] + d[2])) for d in DIRS6]
                    unvis = [u for u in unvis if u not in visited]
                    nxt = unvis[int(rng.integers(len(unvis)))] if unvis else (0, 0, 0)
                else:
                    nsd = float(rng.choice([0.0, 0.4, 0.9, 1.6]))
                    pred = [int(round(rng.normal(0.0, nsd))) for _ in range(3)]
                    nxt = clamp(tuple(bp[a] + int(np.clip(pred[a] - bp[a], -3, 3)) for a in range(3)))
            elif mode == 1:
                # 2-step axis bracket + jump (teaches exact quadratic peak estimation)
                if step == 1:
                    nxt = clamp((pos[0] + 1, pos[1], pos[2]))
                elif step == 2:
                    nxt = clamp((pos[0] - 1, pos[1], pos[2]))
                else:
                    nsd = float(rng.choice([0.0, 0.5, 1.0]))
                    pred = [int(round(rng.normal(0.0, nsd))) for _ in range(3)]
                    nxt = clamp(tuple(bp[a] + int(np.clip(pred[a] - bp[a], -3, 3)) for a in range(3)))
            elif mode == 2:
                # full13 noisy oracle
                if rng.random() < 0.25 or pos == (0, 0, 0):
                    a = int(rng.integers(1, 13))
                else:
                    a = oracle_full13(pos) or int(rng.integers(1, 13))
                mv = FULL13_MOVES[a]
                nxt = clamp((pos[0] + mv[0], pos[1] + mv[1], pos[2] + mv[2]))
            else:
                # Local 6-neighbor exploration around best_pos (teaches negative cases for stop!)
                unvis = [clamp((bp[0] + d[0], bp[1] + d[1], bp[2] + d[2])) for d in DIRS6]
                unvis = [u for u in unvis if u not in visited]
                if unvis and rng.random() < 0.85:
                    nxt = unvis[int(rng.integers(len(unvis)))]
                else:
                    nxt = clamp((bp[0] + int(rng.integers(-2, 3)), bp[1] + int(rng.integers(-2, 3)), bp[2] + int(rng.integers(-2, 3))))
            pos = nxt
            visited.add(pos)
            abs_hist.append(pos)
            phys_hist.append(getter(pos))

        for tk, mk, ct, dl, sp, a13 in _traj_to_samples_v2(
            abs_hist, np.asarray(phys_hist, np.float32), rng, augment=True, max_samples=7
        ):
            tok_l.append(tk); msk_l.append(mk); ctx_l.append(ct); del_l.append(dl); stp_l.append(sp); act_l.append(a13)

    return (
        np.asarray(tok_l, np.float32),
        np.asarray(msk_l, np.float32),
        np.asarray(ctx_l, np.float32),
        np.asarray(del_l, np.float32),
        np.asarray(stp_l, np.float32),
        np.asarray(act_l, np.int64),
    )


# =============================================================================
# Upgraded Active Control Policies (Jump + Anti-Loop full13)
# =============================================================================

def choose_jump_action_v2(
    positions: list[tuple[int, int, int]],
    phys_list: list[np.ndarray],
    delta_best: np.ndarray,
    std_best: np.ndarray,
    p_cur: float,
    p_best: float,
    steps_remaining: int,
    *,
    blocked: set[tuple[int, int, int]] | None = None,
    stop_thresh: float = 0.92,
    min_nb_early: int = 3,
    max_jump: int = 3,
) -> tuple[str, tuple[int, int, int] | None]:
    """Physics-verified active jump controller (v4: wall-clamp memory + diagonal-ridge escape)."""
    cur_pos = positions[-1]
    best_idx = int(np.argmax([p[LMIN_S2_IDX] for p in phys_list]))
    best_pos = positions[best_idx]
    best_val = float(phys_list[best_idx][LMIN_S2_IDX])
    val_map = {positions[i]: float(phys_list[i][LMIN_S2_IDX]) for i in range(len(positions))}
    blk = blocked or set()
    visited = set(positions) | blk

    if steps_remaining <= 0:
        return "stop", None

    # Count verified 6-neighbors around best_pos (visited OR wall-clamped)
    unvis_nbs = []
    for ax in (0, 1, 2):
        for sgn in (-1, 1):
            c = list(best_pos)
            c[ax] += sgn
            t = tuple(c)
            if t not in visited:
                unvis_nbs.append((ax, sgn, t))
    n_nb_done = 6 - len(unvis_nbs)

    # 1. All 6 immediate neighbors verified: check for diagonal ridge asymmetry before stopping
    if n_nb_done == 6:
        if steps_remaining >= 2:
            diag = [0, 0, 0]
            n_asym = 0
            for ax in (0, 1, 2):
                p_pos = list(best_pos); p_pos[ax] += 1; t_pos = tuple(p_pos)
                p_neg = list(best_pos); p_neg[ax] -= 1; t_neg = tuple(p_neg)
                if t_pos in val_map and t_neg in val_map:
                    dp = max(best_val - val_map[t_pos], 1e-6)
                    dn = max(best_val - val_map[t_neg], 1e-6)
                    if dp < 0.25 * dn:
                        diag[ax] = 1
                        n_asym += 1
                    elif dn < 0.25 * dp:
                        diag[ax] = -1
                        n_asym += 1
            if n_asym >= 2:
                cand = (best_pos[0] + diag[0], best_pos[1] + diag[1], best_pos[2] + diag[2])
                if cand not in visited:
                    return "move", cand
        if cur_pos == best_pos:
            return "stop", None
        return "move", best_pos

    # 2. Early confident stop only when at least min_nb_early neighbors verified and residual < 0.45
    if n_nb_done >= min_nb_early and p_best >= stop_thresh and float(np.max(np.abs(delta_best))) < 0.45:
        if cur_pos == best_pos:
            return "stop", None
        return "move", best_pos

    # 3. Last-step rescue: always finish at sharpest visited point
    if steps_remaining == 1:
        if cur_pos != best_pos:
            return "move", best_pos
        return "stop", None

    # 4. Step 1 (+Z probe, falling back to -Z if wall-clamped in closed world)
    if len(set(positions)) == 1:
        for dz in (1, -1):
            t = (cur_pos[0] + dz, cur_pos[1], cur_pos[2])
            if t not in blk:
                return "move", t

    # 5. Neural residual jump from best_pos (skip speculative jumps once >=4 neighbors checked)
    step_vec = [int(np.clip(int(round(float(delta_best[a]))), -max_jump, max_jump)) for a in range(3)]
    pred_target = (best_pos[0] + step_vec[0], best_pos[1] + step_vec[1], best_pos[2] + step_vec[2])
    if n_nb_done < 4 and pred_target not in visited:
        return "move", pred_target

    # 6. Active uncertainty probe on unvisited 6-neighbor of best_pos
    for ax in np.argsort(-std_best):
        ax = int(ax)
        pref_sign = 1 if delta_best[ax] >= 0 else -1
        for sgn in (pref_sign, -pref_sign):
            c = list(best_pos)
            c[ax] += sgn
            t = tuple(c)
            if t not in visited:
                return "move", t

    if cur_pos != best_pos:
        return "move", best_pos
    return "stop", None


def choose_full13_action_v2(
    positions: list[tuple[int, int, int]],
    phys_list: list[np.ndarray],
    delta_best: np.ndarray,
    std_best: np.ndarray,
    p_cur: float,
    p_best: float,
    steps_remaining: int,
    *,
    blocked: set[tuple[int, int, int]] | None = None,
    stop_thresh: float = 0.92,
) -> int:
    """Anti-loop single-axis full13 controller driven by PhysTrajTransformerV2."""
    if steps_remaining <= 0:
        return 0
    cur = positions[-1]
    best_idx = int(np.argmax([p[LMIN_S2_IDX] for p in phys_list]))
    best_pos = positions[best_idx]
    blk = blocked or set()
    visited = set(positions) | blk

    # Last-step rescue in full13: if best_pos is 1 full13 step away, take it!
    if steps_remaining == 1:
        diff_b = [best_pos[a] - cur[a] for a in range(3)]
        nz_axes = [a for a in range(3) if diff_b[a] != 0]
        if len(nz_axes) == 1 and abs(diff_b[nz_axes[0]]) <= 2:
            ax = nz_axes[0]
            d = diff_b[ax]
            nc, nf, pf, pc = AXIS_ACTIONS[ax]
            return (pc if d == 2 else pf) if d > 0 else (nc if d == -2 else nf)
        return 0

    kind, target = choose_jump_action_v2(
        positions, phys_list, delta_best, std_best, p_cur, p_best, steps_remaining,
        blocked=blk, stop_thresh=stop_thresh,
    )
    if kind == "stop" or target is None:
        return 0

    diff = [target[a] - cur[a] for a in range(3)]
    if not any(diff):
        return 0

    axes_sorted = sorted([a for a in range(3) if diff[a] != 0], key=lambda a: -abs(diff[a]))
    candidates = []
    for ax in axes_sorted:
        d = diff[ax]
        nc, nf, pf, pc = AXIS_ACTIONS[ax]
        step_a = (pc if d >= 2 else pf) if d > 0 else (nc if d <= -2 else nf)
        mv = FULL13_MOVES[step_a]
        nxt = (cur[0] + mv[0], cur[1] + mv[1], cur[2] + mv[2])
        if nxt not in blk:
            candidates.append((step_a, nxt))
        if abs(d) >= 2:
            fine_a = pf if d > 0 else nf
            mvf = FULL13_MOVES[fine_a]
            nxtf = (cur[0] + mvf[0], cur[1] + mvf[1], cur[2] + mvf[2])
            if nxtf not in blk:
                candidates.append((fine_a, nxtf))

    if not candidates:
        return 0
    if target == best_pos:
        return candidates[0][0]
    for act, nxt in candidates:
        if nxt not in visited:
            return act
    return candidates[0][0]


def collect_dagger_v2(
    model: PhysTrajTransformerV2,
    train_ids: list[str],
    device: str,
    *,
    n_trajs: int = 6000,
    train_oob: bool = False,
    seed: int = 0,
    batch_envs: int = 256,
):
    rng = np.random.default_rng(seed)
    pool = BlendedTrainPool(train_ids, train_oob=train_oob)
    model.eval()
    tok_l, msk_l, ctx_l, del_l, stp_l, act_l = [], [], [], [], [], []
    n_done = 0

    while n_done < n_trajs:
        bs = min(batch_envs, n_trajs - n_done)
        vols = [pool.sample_volume(rng) for _ in range(bs)]
        starts = [tuple(int(rng.integers(-h[a], h[a] + 1)) for a in range(3)) for h, _, _ in vols]
        abs_h = [[s] for s in starts]
        rel_h = [[(0, 0, 0)] for _ in starts]
        phys_h = [[g(s)] for (_, _, g), s in zip(vols, starts)]
        active = [True] * bs
        use_f13 = [(n_done + j) % 3 == 2 for j in range(bs)]

        for step in range(1, 15):
            ai = [j for j in range(bs) if active[j]]
            if not ai:
                break
            toks = np.empty((len(ai), MAX_SEQ, TOKEN_DIM_V2), np.float32)
            msks = np.empty((len(ai), MAX_SEQ), np.float32)
            ctxs = np.empty((len(ai), CTX_DIM_V2), np.float32)
            for bi, j in enumerate(ai):
                tk, mk, ct, _ = build_v2_inputs(np.asarray(rel_h[j], np.float32), np.asarray(phys_h[j], np.float32), max_seq=MAX_SEQ)
                toks[bi] = tk; msks[bi] = mk; ctxs[bi] = ct
            with torch.no_grad():
                dp, lsp, stp, _ = model(
                    torch.from_numpy(toks).to(device),
                    torch.from_numpy(msks).to(device),
                    torch.from_numpy(ctxs).to(device),
                )
                d_np = dp.cpu().numpy(); sd_np = np.exp(lsp.cpu().numpy()); pr_np = torch.sigmoid(stp).cpu().numpy()

            for bi, j in enumerate(ai):
                half, mlim, getter = vols[j]
                st = starts[j]
                rem = 15 - step
                if use_f13[j]:
                    a = choose_full13_action_v2(rel_h[j], phys_h[j], d_np[bi], sd_np[bi], float(pr_np[bi, 0]), float(pr_np[bi, 1]), rem, stop_thresh=0.80)
                    if a == 0:
                        active[j] = False; continue
                    mv = FULL13_MOVES[a]
                    cur_abs = abs_h[j][-1]
                    cand = (cur_abs[0] + mv[0], cur_abs[1] + mv[1], cur_abs[2] + mv[2])
                else:
                    kind, tgt = choose_jump_action_v2(rel_h[j], phys_h[j], d_np[bi], sd_np[bi], float(pr_np[bi, 0]), float(pr_np[bi, 1]), rem, stop_thresh=0.80)
                    if kind == "stop" or tgt is None:
                        active[j] = False; continue
                    cand = (st[0] + tgt[0], st[1] + tgt[1], st[2] + tgt[2])
                nxt = tuple(int(np.clip(cand[ax], -(half[ax] + mlim), half[ax] + mlim)) for ax in range(3))
                abs_h[j].append(nxt)
                rel_h[j].append((nxt[0] - st[0], nxt[1] - st[1], nxt[2] - st[2]))
                phys_h[j].append(getter(nxt))

        for j in range(bs):
            for tk, mk, ct, dl, sp, a13 in _traj_to_samples_v2(abs_h[j], np.asarray(phys_h[j], np.float32), rng, augment=True, max_samples=6):
                tok_l.append(tk); msk_l.append(mk); ctx_l.append(ct); del_l.append(dl); stp_l.append(sp); act_l.append(a13)
        n_done += bs

    return (
        np.asarray(tok_l, np.float32),
        np.asarray(msk_l, np.float32),
        np.asarray(ctx_l, np.float32),
        np.asarray(del_l, np.float32),
        np.asarray(stp_l, np.float32),
        np.asarray(act_l, np.int64),
    )


def train_fold_v2(
    fold: int,
    train_ids: list[str],
    *,
    device: str = "cuda:0",
    train_oob: bool = False,
    model_tag: str = "phys40_v2",
    d_model: int = 128,
    n_layers: int = 4,
    n_offline_trajs: int = 24000,
    dagger_rounds: int = 3,
    dagger_trajs: int = 6000,
    seed: int = 0,
    overwrite: bool = False,
) -> Path:
    ckpt_dir = RUN_ROOT / "models" / model_tag / f"fold{fold}"
    ckpt_path = ckpt_dir / "model.pt"
    if ckpt_path.is_file() and not overwrite:
        return ckpt_path
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    torch.manual_seed(seed + fold)
    model = PhysTrajTransformerV2(
        in_dim=TOKEN_DIM_V2, ctx_dim=CTX_DIM_V2, d_model=d_model, n_heads=4, n_layers=n_layers, d_ff=2 * d_model, dropout=0.08
    ).to(device)

    X_tok, X_msk, X_ctx, Y_del, Y_stp, Y_a13 = generate_offline_v2(
        train_ids, n_trajs=n_offline_trajs, train_oob=train_oob, seed=seed + 100 * fold
    )
    print(f"  [{model_tag} fold={fold}] offline: {len(X_tok)} samples ({time.time() - t0:.1f}s)", flush=True)

    def fit_epochs(epochs: int, lr: float, batch_size: int = 512):
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        t_tok = torch.from_numpy(X_tok).to(device)
        t_msk = torch.from_numpy(X_msk).to(device)
        t_ctx = torch.from_numpy(X_ctx).to(device)
        t_del = torch.from_numpy(Y_del).to(device)
        t_stp = torch.from_numpy(Y_stp).to(device)
        t_a13 = torch.from_numpy(Y_a13).to(device)
        N = len(t_tok)
        model.train()
        last = 0.0
        for _ in range(epochs):
            perm = torch.randperm(N, device=device)
            tot, nb = 0.0, 0
            for i in range(0, N, batch_size):
                b = perm[i:i + batch_size]
                dp, lsp, stp, a13p = model(t_tok[b], t_msk[b], t_ctx[b])
                err = F.smooth_l1_loss(dp, t_del[b], reduction="none", beta=0.5)
                loss = (
                    0.5 * (err * torch.exp(-2.0 * lsp) + lsp).mean()
                    + 1.0 * err.mean()
                    + 2.0 * F.binary_cross_entropy_with_logits(stp, t_stp[b])
                    + 0.5 * F.cross_entropy(a13p, t_a13[b])
                )
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                tot += float(loss.detach()); nb += 1
            sched.step()
            last = tot / max(nb, 1)
        return last

    l0 = fit_epochs(14, 1.2e-3)
    print(f"  [{model_tag} fold={fold}] round 0 loss={l0:.4f} ({time.time() - t0:.1f}s)", flush=True)

    for r in range(1, dagger_rounds + 1):
        nt, nm, nc, nd, ns, na = collect_dagger_v2(
            model, train_ids, device, n_trajs=dagger_trajs, train_oob=train_oob, seed=seed + 1000 * r + fold
        )
        X_tok = np.concatenate([X_tok, nt], axis=0)
        X_msk = np.concatenate([X_msk, nm], axis=0)
        X_ctx = np.concatenate([X_ctx, nc], axis=0)
        Y_del = np.concatenate([Y_del, nd], axis=0)
        Y_stp = np.concatenate([Y_stp, ns], axis=0)
        Y_a13 = np.concatenate([Y_a13, na], axis=0)
        lr_val = fit_epochs(8, 5e-4 if r < dagger_rounds else 2.5e-4)
        print(f"  [{model_tag} fold={fold}] DAgger round {r}: total={len(X_tok)} loss={lr_val:.4f} ({time.time() - t0:.1f}s)", flush=True)

    torch.save(
        {
            "state_dict": model.cpu().state_dict(),
            "in_dim": TOKEN_DIM_V2,
            "ctx_dim": CTX_DIM_V2,
            "d_model": d_model,
            "n_layers": n_layers,
            "train_oob": train_oob,
            "fold": fold,
            "train_ids": train_ids,
            "wall_time_s": round(time.time() - t0, 1),
        },
        ckpt_path,
    )
    return ckpt_path


def evaluate_v2_batched(
    ckpt_path: Path,
    method_name: str,
    fold: int,
    *,
    action_mode: str = "jump",
    stop_thresh: float = 0.78,
    max_jump: int = 3,
    device: str = "cuda:0",
    budgets: tuple[int, ...] = DEFAULT_BUDGETS,
    margins: tuple[int | None, ...] = DEFAULT_MARGINS,
    overwrite: bool = False,
    save_episodes_for_budget: int | None = 15,
) -> dict[str, Any]:
    folds = load_folds()
    entry = next(f for f in folds if int(f["fold"]) == int(fold))
    train_ids, val_ids = list(entry["train"]), list(entry["val"])
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = PhysTrajTransformerV2(
        in_dim=ckpt["in_dim"], ctx_dim=ckpt["ctx_dim"], d_model=ckpt["d_model"], n_heads=4, n_layers=ckpt["n_layers"], d_ff=2 * ckpt["d_model"], dropout=0.0
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    action_space = "multi_axis_jump" if action_mode == "jump" else "full13"

    all_out: dict[str, Any] = {}
    for margin in margins:
        mtag = margin_tag(margin)
        out_path = RESULTS_DIR / method_name / mtag / f"fold{fold}.json"
        if out_path.is_file() and not overwrite:
            all_out[mtag] = json.loads(out_path.read_text(encoding="utf-8"))
            continue
        t0 = time.time()
        by_budget = {}
        for max_steps in budgets:
            pairs = [(vid, st) for vid in val_ids for st in load_volume_table(vid).offsets()]
            results: list[EpisodeResult] = []
            for b0 in range(0, len(pairs), 512):
                chunk = pairs[b0:b0 + 512]
                sims, rel_h, phys_h, blks = [], [], [], []
                for vid, st in chunk:
                    s = FastSEMSimulator([vid], max_steps=max_steps, open_world_margin=margin)
                    s.reset(volume_id=vid, start=st)
                    sims.append(s); rel_h.append([s.rel_pos]); phys_h.append([s.feat("phys40")]); blks.append(set())
                while True:
                    ai = [j for j, s in enumerate(sims) if not s.done]
                    if not ai:
                        break
                    toks = np.empty((len(ai), MAX_SEQ, TOKEN_DIM_V2), np.float32)
                    msks = np.empty((len(ai), MAX_SEQ), np.float32)
                    ctxs = np.empty((len(ai), CTX_DIM_V2), np.float32)
                    for bi, j in enumerate(ai):
                        tk, mk, ct, _ = build_v2_inputs(np.asarray(rel_h[j], np.float32), np.asarray(phys_h[j], np.float32), max_seq=MAX_SEQ)
                        toks[bi] = tk; msks[bi] = mk; ctxs[bi] = ct
                    with torch.no_grad():
                        dp, lsp, stp, _ = model(
                            torch.from_numpy(toks).to(device),
                            torch.from_numpy(msks).to(device),
                            torch.from_numpy(ctxs).to(device),
                        )
                        d_np = dp.cpu().numpy(); sd_np = np.exp(lsp.cpu().numpy()); pr_np = torch.sigmoid(stp).cpu().numpy()
                    for bi, j in enumerate(ai):
                        s = sims[j]
                        if action_mode == "jump":
                            kind, tgt = choose_jump_action_v2(
                                rel_h[j], phys_h[j], d_np[bi], sd_np[bi], float(pr_np[bi, 0]), float(pr_np[bi, 1]),
                                s.steps_remaining, blocked=blks[j], stop_thresh=stop_thresh, max_jump=max_jump,
                            )
                            if kind == "stop" or tgt is None:
                                s.stop()
                            else:
                                prev = s.rel_pos
                                done, _ = s.move_to(*tgt)
                                if not done:
                                    if s.rel_pos == prev:
                                        blks[j].add(tgt)
                                    else:
                                        rel_h[j].append(s.rel_pos); phys_h[j].append(s.feat("phys40"))
                        else:
                            a = choose_full13_action_v2(
                                rel_h[j], phys_h[j], d_np[bi], sd_np[bi], float(pr_np[bi, 0]), float(pr_np[bi, 1]),
                                s.steps_remaining, blocked=blks[j], stop_thresh=stop_thresh,
                            )
                            if a == 0:
                                s.stop()
                            else:
                                prev = s.rel_pos
                                mv = FULL13_MOVES[a]
                                tgt = (prev[0] + mv[0], prev[1] + mv[1], prev[2] + mv[2])
                                done, _ = s.step(*mv)
                                if not done:
                                    if s.rel_pos == prev:
                                        blks[j].add(tgt)
                                    else:
                                        rel_h[j].append(s.rel_pos); phys_h[j].append(s.feat("phys40"))
                for s in sims:
                    results.append(s.stop() if not s.done else s.result)
            by_budget[str(max_steps)] = aggregate_episodes(results, include_episodes=(save_episodes_for_budget == max_steps))
        receipt = {
            "method": method_name, "fold": int(fold), "val_volumes": val_ids, "train_volumes": train_ids,
            "action_space": action_space, "open_world_margin": margin, "margin_tag": mtag,
            "max_starts_per_volume": None, "in_distribution_reference": False,
            "wall_time_s": round(time.time() - t0, 2),
            "extra_meta": {"ckpt": str(ckpt_path), "action_mode": action_mode, "stop_thresh": stop_thresh, "train_oob": bool(ckpt.get("train_oob", False))},
            "budgets": by_budget,
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        all_out[mtag] = receipt
    return all_out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--folds", nargs="*", type=int, default=[0])
    p.add_argument("--train-oob", action="store_true")
    p.add_argument("--model-tag", type=str, default="phys40_v2")
    p.add_argument("--stop-thresh", type=float, default=0.92)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--eval-only", action="store_true")
    args = p.parse_args()

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    print("Using GPU:", torch.cuda.get_device_name(0) if dev.startswith("cuda") else "cpu", flush=True)
    folds = load_folds()
    suffix = "_trainOOB" if args.train_oob else ""
    for k in args.folds:
        entry = next(f for f in folds if int(f["fold"]) == int(k))
        if not args.eval_only:
            ckpt = train_fold_v2(k, entry["train"], device=dev, train_oob=args.train_oob, model_tag=args.model_tag, overwrite=args.overwrite)
        else:
            ckpt = RUN_ROOT / "models" / args.model_tag / f"fold{k}" / "model.pt"
        for amode, mname in (
            ("jump", f"phys40_v2_jump{suffix}"),
            ("full13", f"phys40_v2_full13{suffix}"),
        ):
            out = evaluate_v2_batched(ckpt, mname, k, action_mode=amode, stop_thresh=args.stop_thresh, device=dev, overwrite=True, save_episodes_for_budget=25)
            m2, cw = out["open_m2"]["budgets"], out["closed_world"]["budgets"]
            print(
                f"  {mname:<28s} fold={k} | "
                f"open_m2 macro@10/15/25/50={m2['10']['macro_success']:.3f}/{m2['15']['macro_success']:.3f}/"
                f"{m2['25']['macro_success']:.3f}/{m2['50']['macro_success']:.3f} "
                f"(ws@15={m2['15']['wrong_stop']:.3f}, st@25={m2['25']['mean_steps']:.1f}) | "
                f"closed@10/15/25/50={cw['10']['macro_success']:.3f}/{cw['15']['macro_success']:.3f}/"
                f"{cw['25']['macro_success']:.3f}/{cw['50']['macro_success']:.3f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
