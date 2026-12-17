"""Train & evaluate the History-Aware Physics Trajectory Transformer (PhysTrajTransformer).

Strictly trains on each fold's 32 training volumes only (real interior frames by default;
optional ``--train-oob`` flag for the explicit OOB-shortcut ablation). Supports:
  * Multi-axis jump active policy (``phys40_transformer_jump``)
  * full13-constrained active/policy controllers (``phys40_transformer_full13``)
  * Resumable per-fold checkpoints and 5-fold CV JSON receipts across budgets 10/15/25/50
    and both open_world_margin=2 and open_world_margin=None.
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
    evaluate_fold_cached,
    load_folds,
    load_volume_table,
    summarize_cv5,
)
from phys_transformer import (  # noqa: E402
    ANISO_IDX,
    LMIN_S2_IDX,
    LOG_ENERGY_IDX,
    MAX_SEQ,
    TOKEN_DIM_PHYS,
    PhysTrajTransformer,
    build_trajectory_tokens,
)

FULL13_MOVES: dict[int, tuple[int, int, int]] = {
    1: (-2, 0, 0), 2: (-1, 0, 0), 3: (1, 0, 0), 4: (2, 0, 0),
    5: (0, -2, 0), 6: (0, -1, 0), 7: (0, 1, 0), 8: (0, 2, 0),
    9: (0, 0, -2), 10: (0, 0, -1), 11: (0, 0, 1), 12: (0, 0, 2),
}
FULL13_NEG_MAP = np.array([0, 4, 3, 2, 1, 8, 7, 6, 5, 12, 11, 10, 9], dtype=np.int64)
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


def _augment_phys40_seq(seq: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Physics-preserving contrast scaling & small detector jitter."""
    out = seq.copy()
    # Multiplicative log-energy contrast stretch (preserves relative monotonicity!)
    scale = float(np.exp(rng.normal(0.0, 0.10)))
    shift = rng.normal(0.0, 0.20, size=(1, len(LOG_ENERGY_IDX))).astype(np.float32)
    out[:, LOG_ENERGY_IDX] = (
        out[:, LOG_ENERGY_IDX] * scale
        + shift
        + rng.normal(0.0, 0.02, size=(len(out), len(LOG_ENERGY_IDX))).astype(np.float32)
    )
    out[:, ANISO_IDX] = np.clip(
        out[:, ANISO_IDX] + rng.normal(0.0, 0.015, size=(len(out), len(ANISO_IDX))).astype(np.float32),
        -1.0,
        1.0,
    )
    return out


def _trajectory_to_samples(
    abs_positions: list[tuple[int, int, int]],
    phys_seq: np.ndarray,
    rng: np.random.Generator,
    *,
    augment: bool = True,
    max_samples_per_traj: int = 8,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]]:
    """Sample prefixes from one episode trajectory and build supervised targets."""
    T = len(abs_positions)
    if T == 0:
        return []
    seq = _augment_phys40_seq(phys_seq, rng) if augment else phys_seq
    start = np.asarray(abs_positions[0], dtype=np.int32)
    abs_arr = np.asarray(abs_positions, dtype=np.int32)
    rel_arr = abs_arr - start[None, :]

    # Always include steps 1, 2, 3, final step, plus random intermediate steps
    cand_ts = sorted(set([1, min(2, T), min(3, T), T]))
    if T > 4 and len(cand_ts) < max_samples_per_traj:
        extra = [t for t in range(1, T + 1) if t not in cand_ts]
        pick = rng.choice(extra, size=min(len(extra), max_samples_per_traj - len(cand_ts)), replace=False)
        cand_ts = sorted(cand_ts + [int(v) for v in pick])

    samples = []
    for t in cand_ts:
        rel_sub = rel_arr[:t].copy()
        abs_sub = abs_arr[:t].copy()
        p_sub = seq[:t]
        flip = augment and (rng.random() < 0.5)
        if flip:
            rel_sub = -rel_sub
            abs_sub = -abs_sub

        tokens, mask, best_idx = build_trajectory_tokens(rel_sub, p_sub, max_seq=MAX_SEQ)
        cur_abs = abs_sub[-1]
        best_abs = abs_sub[best_idx]
        # True residual to optimum (0,0,0) from best visited point is -best_abs
        delta_best = (-best_abs).astype(np.float32)
        y_cur = 1.0 if (cur_abs[0] == 0 and cur_abs[1] == 0 and cur_abs[2] == 0) else 0.0
        y_best = 1.0 if (best_abs[0] == 0 and best_abs[1] == 0 and best_abs[2] == 0) else 0.0
        stop_tgt = np.array([y_cur, y_best], dtype=np.float32)
        act13 = oracle_full13((int(cur_abs[0]), int(cur_abs[1]), int(cur_abs[2])))
        samples.append((tokens, mask, delta_best, stop_tgt, act13))
    return samples


def generate_offline_dataset(
    train_ids: list[str],
    *,
    n_trajs: int = 18000,
    train_oob: bool = False,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate diverse physics-guided, full13, and exploratory trajectories strictly on train volumes."""
    rng = np.random.default_rng(seed)
    tables = {vid: load_volume_table(vid) for vid in train_ids}
    offsets_by_vol = {vid: tbl.offsets() for vid, tbl in tables.items()}
    margin_lim = 2 if train_oob else 0

    tok_l, msk_l, del_l, stp_l, act_l = [], [], [], [], []
    for i in range(n_trajs):
        vid = train_ids[int(rng.integers(len(train_ids)))]
        tbl = tables[vid]
        offs = offsets_by_vol[vid]
        pos = offs[int(rng.integers(len(offs)))]
        mode = i % 3  # 0: noisy jump + probe, 1: full13 noisy oracle, 2: local hill/random exploration

        abs_hist = [pos]
        phys_hist = [tbl.get("phys40", pos)]
        visited = {pos}
        max_len = int(rng.integers(6, 16))

        def clamp_or_ok(cand: tuple[int, int, int]) -> tuple[int, int, int]:
            return tuple(
                int(np.clip(cand[a], -(tbl.half[a] + margin_lim), tbl.half[a] + margin_lim))
                for a in range(3)
            )

        for step in range(1, max_len):
            if mode == 0:
                if step == 1:
                    # Initial Z probe (+1 or -1)
                    dz = 1 if rng.random() < 0.7 else -1
                    nxt = clamp_or_ok((pos[0] + dz, pos[1], pos[2]))
                elif pos == (0, 0, 0) and rng.random() < 0.65:
                    # Probe a neighbor around optimum so model sees confirming drops!
                    ax = int(rng.integers(3))
                    sgn = 1 if rng.random() < 0.5 else -1
                    c = list(pos)
                    c[ax] += sgn
                    nxt = clamp_or_ok(tuple(c))
                else:
                    # Noisy jump toward optimum (0,0,0) from sharpest visited point
                    best_i = int(np.argmax([p[LMIN_S2_IDX] for p in phys_hist]))
                    bp = abs_hist[best_i]
                    noise_sd = float(rng.choice([0.0, 0.5, 1.0, 1.8]))
                    pred = [int(round(rng.normal(0.0, noise_sd))) for _ in range(3)]
                    # Clip step from bp to <= 3
                    nxt = tuple(bp[a] + int(np.clip(pred[a] - bp[a], -3, 3)) for a in range(3))
                    nxt = clamp_or_ok(nxt)
                    if nxt == pos:
                        ax = int(rng.integers(3))
                        sgn = 1 if rng.random() < 0.5 else -1
                        c = list(bp)
                        c[ax] += sgn
                        nxt = clamp_or_ok(tuple(c))
            elif mode == 1:
                # full13 trajectory with epsilon exploration
                if rng.random() < 0.25 or pos == (0, 0, 0):
                    a = int(rng.integers(1, 13))
                else:
                    a = oracle_full13(pos)
                    if a == 0:
                        a = int(rng.integers(1, 13))
                d = FULL13_MOVES[a]
                nxt = clamp_or_ok((pos[0] + d[0], pos[1] + d[1], pos[2] + d[2]))
            else:
                # Local coordinate ascent / probe on log_lmin_s2
                best_i = int(np.argmax([p[LMIN_S2_IDX] for p in phys_hist]))
                bp = abs_hist[best_i]
                unvis = []
                for ax in range(3):
                    for sgn in (-1, 1):
                        c = list(bp)
                        c[ax] += sgn
                        t = clamp_or_ok(tuple(c))
                        if t not in visited:
                            unvis.append(t)
                if unvis and rng.random() < 0.85:
                    nxt = unvis[int(rng.integers(len(unvis)))]
                else:
                    nxt = clamp_or_ok(
                        (bp[0] + int(rng.integers(-2, 3)), bp[1] + int(rng.integers(-2, 3)), bp[2] + int(rng.integers(-2, 3)))
                    )

            pos = nxt
            visited.add(pos)
            abs_hist.append(pos)
            phys_hist.append(tbl.get("phys40", pos))

        for tok, msk, dlt, stp, a13 in _trajectory_to_samples(
            abs_hist, np.asarray(phys_hist, dtype=np.float32), rng, augment=True, max_samples_per_traj=7
        ):
            tok_l.append(tok)
            msk_l.append(msk)
            del_l.append(dlt)
            stp_l.append(stp)
            act_l.append(a13)

    return (
        np.asarray(tok_l, dtype=np.float32),
        np.asarray(msk_l, dtype=np.float32),
        np.asarray(del_l, dtype=np.float32),
        np.asarray(stp_l, dtype=np.float32),
        np.asarray(act_l, dtype=np.int64),
    )


# =============================================================================
# Active Physics-Neural Controllers (Multi-Axis Jump & full13)
# =============================================================================

def choose_jump_action(
    positions: list[tuple[int, int, int]],
    phys_list: list[np.ndarray],
    delta_best: np.ndarray,
    std_best: np.ndarray,
    p_cur: float,
    p_best: float,
    steps_remaining: int,
    *,
    stop_thresh: float = 0.72,
    max_jump: int = 3,
    verify_thresh: float = 0.78,
) -> tuple[str, tuple[int, int, int] | None]:
    """Select next target setpoint or STOP using calibrated model predictions & uncertainty."""
    T = len(positions)
    cur_pos = positions[-1]
    best_idx = int(np.argmax([p[LMIN_S2_IDX] for p in phys_list]))
    best_pos = positions[best_idx]
    visited = set(positions)

    if steps_remaining <= 0:
        return "stop", None

    # 1. Confident STOP at current position
    if T >= 2 and p_cur >= stop_thresh:
        return "stop", None

    # 2. Confident STOP at best visited position (jump back if not already there)
    if T >= 2 and p_best >= stop_thresh:
        if cur_pos == best_pos:
            return "stop", None
        return "move", best_pos

    # 3. Last-step budget rescue: never waste final acquisition on an unverified probe!
    if steps_remaining == 1:
        pred_target = tuple(
            best_pos[a] + int(np.clip(int(round(float(delta_best[a]))), -max_jump, max_jump))
            for a in range(3)
        )
        # If best_pos is clearly better or model agrees with best_pos, return to best_pos
        if cur_pos != best_pos and (p_best >= 0.30 or pred_target == best_pos):
            return "move", best_pos
        if pred_target != cur_pos and pred_target not in visited and p_best < 0.30:
            return "move", pred_target
        if cur_pos != best_pos:
            return "move", best_pos
        return "stop", None

    # 4. Step 1 (single-frame symmetry): always take a safe +1 focus probe to break sign ambiguity
    #    and simultaneously reveal (x, y) astigmatism via optical cross-term!
    if T == 1:
        return "move", (cur_pos[0] + 1, cur_pos[1], cur_pos[2])

    # 5. Proposed jump target from sharpest visited point
    step_vec = [
        int(np.clip(int(round(float(delta_best[a]))), -max_jump, max_jump))
        for a in range(3)
    ]
    pred_target = (best_pos[0] + step_vec[0], best_pos[1] + step_vec[1], best_pos[2] + step_vec[2])

    if pred_target not in visited:
        return "move", pred_target

    # 6. Predicted target is already visited (usually best_pos), yet confidence < stop_thresh.
    #    Active information-gain probe: check unvisited immediate neighbor of best_pos along
    #    the highest-uncertainty axis (preferring the sign of delta_best[a]).
    axis_order = np.argsort(-std_best)
    for ax in axis_order:
        ax = int(ax)
        pref_sign = 1 if delta_best[ax] >= 0 else -1
        for sgn in (pref_sign, -pref_sign):
            cand = list(best_pos)
            cand[ax] += sgn
            t = tuple(cand)
            if t not in visited:
                return "move", t

    # 7. All 6 immediate neighbors of best_pos have been visited!
    #    If residual suggests a further unvisited point at step 2 along max uncertainty, check it
    #    only if p_best is very low (< 0.25); otherwise return to best_pos and STOP.
    if p_best < 0.25:
        for ax in axis_order:
            ax = int(ax)
            pref_sign = 1 if delta_best[ax] >= 0 else -1
            for sgn in (pref_sign, -pref_sign):
                cand = list(best_pos)
                cand[ax] += 2 * sgn
                t = tuple(cand)
                if t not in visited:
                    return "move", t

    if cur_pos != best_pos:
        return "move", best_pos
    return "stop", None


def choose_full13_action(
    positions: list[tuple[int, int, int]],
    phys_list: list[np.ndarray],
    delta_best: np.ndarray,
    std_best: np.ndarray,
    p_cur: float,
    p_best: float,
    act13_logits: np.ndarray,
    steps_remaining: int,
    *,
    mode: str = "guided",
    stop_thresh: float = 0.72,
) -> int:
    """Choose a single-axis full13 action (0=STOP, 1..12=axis moves)."""
    if steps_remaining <= 0:
        return 0
    if mode == "logits":
        # Direct policy head with calibrated stop gating
        T = len(positions)
        if T >= 2 and p_cur >= stop_thresh:
            return 0
        logits = act13_logits.copy()
        if T == 1 or p_cur < 0.35:
            logits[0] = -1e9
        return int(np.argmax(logits))

    # "guided": use the exact physics target from choose_jump_action and step toward it in full13!
    kind, target = choose_jump_action(
        positions,
        phys_list,
        delta_best,
        std_best,
        p_cur,
        p_best,
        steps_remaining,
        stop_thresh=stop_thresh,
        max_jump=3,
    )
    if kind == "stop" or target is None:
        return 0
    cur = positions[-1]
    diff = [target[0] - cur[0], target[1] - cur[1], target[2] - cur[2]]
    if not any(diff):
        return 0
    # Move along the axis with the largest displacement (preferring unvisited next step)
    axes_sorted = sorted((0, 1, 2), key=lambda a: -abs(diff[a]))
    for ax in axes_sorted:
        d = diff[ax]
        if d == 0:
            continue
        nc, nf, pf, pc = AXIS_ACTIONS[ax]
        if d > 0:
            return pc if d >= 2 else pf
        return nc if d <= -2 else nf
    return 0


def collect_dagger_rollouts(
    model: PhysTrajTransformer,
    train_ids: list[str],
    device: str,
    *,
    n_trajs: int = 5000,
    train_oob: bool = False,
    seed: int = 0,
    batch_envs: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Collect batched on-policy DAgger rollouts on train volumes for both jump and full13."""
    rng = np.random.default_rng(seed)
    tables = {vid: load_volume_table(vid) for vid in train_ids}
    offsets_by_vol = {vid: tbl.offsets() for vid, tbl in tables.items()}
    margin_lim = 2 if train_oob else 0

    model.eval()
    tok_l, msk_l, del_l, stp_l, act_l = [], [], [], [], []

    n_done = 0
    while n_done < n_trajs:
        bs = min(batch_envs, n_trajs - n_done)
        vids = [train_ids[int(rng.integers(len(train_ids)))] for _ in range(bs)]
        abs_hists = []
        rel_hists = []
        phys_hists = []
        starts = []
        active = [True] * bs
        use_full13 = [(n_done + j) % 3 == 2 for j in range(bs)]

        for j, vid in enumerate(vids):
            tbl = tables[vid]
            offs = offsets_by_vol[vid]
            st = offs[int(rng.integers(len(offs)))]
            starts.append(st)
            abs_hists.append([st])
            rel_hists.append([(0, 0, 0)])
            phys_hists.append([tbl.get("phys40", st)])

        for step in range(1, 15):
            act_idx = [j for j in range(bs) if active[j]]
            if not act_idx:
                break
            toks = np.empty((len(act_idx), MAX_SEQ, TOKEN_DIM_PHYS), dtype=np.float32)
            msks = np.empty((len(act_idx), MAX_SEQ), dtype=np.float32)
            for bi, j in enumerate(act_idx):
                tk, mk, _ = build_trajectory_tokens(
                    np.asarray(rel_hists[j], dtype=np.float32),
                    np.asarray(phys_hists[j], dtype=np.float32),
                    max_seq=MAX_SEQ,
                )
                toks[bi] = tk
                msks[bi] = mk
            with torch.no_grad():
                d_b, ls_b, st_b, a13_b = model(
                    torch.from_numpy(toks).to(device), torch.from_numpy(msks).to(device)
                )
                d_np = d_b.cpu().numpy()
                sd_np = np.exp(ls_b.cpu().numpy())
                pr_np = torch.sigmoid(st_b).cpu().numpy()
                a13_np = a13_b.cpu().numpy()

            for bi, j in enumerate(act_idx):
                tbl = tables[vids[j]]
                st = starts[j]
                rem = 15 - step
                if use_full13[j]:
                    a = choose_full13_action(
                        rel_hists[j], phys_hists[j], d_np[bi], sd_np[bi],
                        float(pr_np[bi, 0]), float(pr_np[bi, 1]), a13_np[bi], rem,
                        mode="guided", stop_thresh=0.78,
                    )
                    if a == 0:
                        active[j] = False
                        continue
                    mv = FULL13_MOVES[a]
                    cur_abs = abs_hists[j][-1]
                    cand = (cur_abs[0] + mv[0], cur_abs[1] + mv[1], cur_abs[2] + mv[2])
                else:
                    kind, target = choose_jump_action(
                        rel_hists[j], phys_hists[j], d_np[bi], sd_np[bi],
                        float(pr_np[bi, 0]), float(pr_np[bi, 1]), rem,
                        stop_thresh=0.78,
                    )
                    if kind == "stop" or target is None:
                        active[j] = False
                        continue
                    cand = (st[0] + target[0], st[1] + target[1], st[2] + target[2])

                nxt = tuple(
                    int(np.clip(cand[ax], -(tbl.half[ax] + margin_lim), tbl.half[ax] + margin_lim))
                    for ax in range(3)
                )
                abs_hists[j].append(nxt)
                rel_hists[j].append((nxt[0] - st[0], nxt[1] - st[1], nxt[2] - st[2]))
                phys_hists[j].append(tbl.get("phys40", nxt))

        for j in range(bs):
            for tok, msk, dlt, stp, a13 in _trajectory_to_samples(
                abs_hists[j], np.asarray(phys_hists[j], dtype=np.float32), rng, augment=True, max_samples_per_traj=6
            ):
                tok_l.append(tok)
                msk_l.append(msk)
                del_l.append(dlt)
                stp_l.append(stp)
                act_l.append(a13)
        n_done += bs

    return (
        np.asarray(tok_l, dtype=np.float32),
        np.asarray(msk_l, dtype=np.float32),
        np.asarray(del_l, dtype=np.float32),
        np.asarray(stp_l, dtype=np.float32),
        np.asarray(act_l, dtype=np.int64),
    )


def train_fold(
    fold: int,
    train_ids: list[str],
    *,
    device: str = "cuda:0",
    train_oob: bool = False,
    model_tag: str = "phys40_transformer",
    d_model: int = 128,
    n_layers: int = 4,
    n_offline_trajs: int = 18000,
    dagger_rounds: int = 3,
    dagger_trajs: int = 5000,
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
    model = PhysTrajTransformer(
        in_dim=TOKEN_DIM_PHYS, d_model=d_model, n_heads=4, n_layers=n_layers, d_ff=2 * d_model, dropout=0.05
    ).to(device)

    X_tok, X_msk, Y_del, Y_stp, Y_a13 = generate_offline_dataset(
        train_ids, n_trajs=n_offline_trajs, train_oob=train_oob, seed=seed + 100 * fold
    )
    print(f"  [{model_tag} fold={fold}] offline dataset: {len(X_tok)} samples ({time.time() - t0:.1f}s)", flush=True)

    def fit_epochs(epochs: int, lr: float, batch_size: int = 512):
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        # Keep dataset on GPU (~250k * 24 * 84 * 4 ~= 2 GB VRAM)
        t_tok = torch.from_numpy(X_tok).to(device)
        t_msk = torch.from_numpy(X_msk).to(device)
        t_del = torch.from_numpy(Y_del).to(device)
        t_stp = torch.from_numpy(Y_stp).to(device)
        t_a13 = torch.from_numpy(Y_a13).to(device)
        N = len(t_tok)
        model.train()
        last_loss = 0.0
        for ep in range(epochs):
            perm = torch.randperm(N, device=device)
            ep_loss = 0.0
            n_b = 0
            for i in range(0, N, batch_size):
                b = perm[i:i + batch_size]
                d_pred, ls_pred, st_pred, a13_pred = model(t_tok[b], t_msk[b])
                err = F.smooth_l1_loss(d_pred, t_del[b], reduction="none", beta=0.5)
                # Heteroscedastic uncertainty loss + direct SmoothL1
                inv_var = torch.exp(-2.0 * ls_pred)
                loss_het = (err * inv_var + ls_pred).mean()
                loss_reg = err.mean()
                # Upweight positive optimum examples moderately for crisp calibration
                loss_stp = F.binary_cross_entropy_with_logits(st_pred, t_stp[b])
                loss_a13 = F.cross_entropy(a13_pred, t_a13[b])
                loss = 0.6 * loss_het + 1.0 * loss_reg + 2.0 * loss_stp + 0.6 * loss_a13
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                ep_loss += float(loss.detach())
                n_b += 1
            sched.step()
            last_loss = ep_loss / max(n_b, 1)
        return last_loss

    l0 = fit_epochs(epochs=14, lr=1.2e-3)
    print(f"  [{model_tag} fold={fold}] round 0 loss={l0:.4f} ({time.time() - t0:.1f}s)", flush=True)

    for r in range(1, dagger_rounds + 1):
        nt, nm, nd, ns, na = collect_dagger_rollouts(
            model, train_ids, device, n_trajs=dagger_trajs, train_oob=train_oob, seed=seed + 1000 * r + fold
        )
        X_tok = np.concatenate([X_tok, nt], axis=0)
        X_msk = np.concatenate([X_msk, nm], axis=0)
        Y_del = np.concatenate([Y_del, nd], axis=0)
        Y_stp = np.concatenate([Y_stp, ns], axis=0)
        Y_a13 = np.concatenate([Y_a13, na], axis=0)
        lr = fit_epochs(epochs=8, lr=5e-4 if r < dagger_rounds else 2.5e-4)
        print(
            f"  [{model_tag} fold={fold}] DAgger round {r}: total={len(X_tok)} loss={lr:.4f} ({time.time() - t0:.1f}s)",
            flush=True,
        )

    torch.save(
        {
            "state_dict": model.cpu().state_dict(),
            "in_dim": TOKEN_DIM_PHYS,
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


# =============================================================================
# Fast Batched GPU Evaluation (bit-exact with FastSEMSimulator & cv5_harness!)
# =============================================================================

def evaluate_model_batched(
    ckpt_path: Path,
    method_name: str,
    fold: int,
    *,
    action_mode: str = "jump",  # "jump" | "full13_guided" | "full13_logits"
    stop_thresh: float = 0.72,
    max_jump: int = 3,
    device: str = "cuda:0",
    budgets: tuple[int, ...] = DEFAULT_BUDGETS,
    margins: tuple[int | None, ...] = DEFAULT_MARGINS,
    overwrite: bool = False,
    save_episodes_for_budget: int | None = None,
) -> dict[str, Any]:
    """Run exhaustive batched GPU evaluation using FastSEMSimulator for bit-exact protocol parity."""
    from cv5_harness import RESULTS_DIR, aggregate_episodes, margin_tag
    from sem_fastgym.simulator import EpisodeResult

    folds = load_folds()
    entry = next(f for f in folds if int(f["fold"]) == int(fold))
    train_ids = list(entry["train"])
    val_ids = list(entry["val"])

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = PhysTrajTransformer(
        in_dim=ckpt["in_dim"], d_model=ckpt["d_model"], n_heads=4, n_layers=ckpt["n_layers"], d_ff=2 * ckpt["d_model"], dropout=0.0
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
        by_budget: dict[str, Any] = {}
        for max_steps in budgets:
            # Build all exhaustive (vid, start) pairs in exact canonical order
            pairs = []
            for vid in val_ids:
                tbl = load_volume_table(vid)
                for st in tbl.offsets():
                    pairs.append((vid, st))

            results: list[EpisodeResult] = []
            batch_sz = 512
            for b0 in range(0, len(pairs), batch_sz):
                chunk = pairs[b0:b0 + batch_sz]
                sims = []
                rel_hists = []
                phys_hists = []
                for vid, st in chunk:
                    s = FastSEMSimulator([vid], max_steps=max_steps, open_world_margin=margin)
                    s.reset(volume_id=vid, start=st)
                    sims.append(s)
                    rel_hists.append([s.rel_pos])
                    phys_hists.append([s.feat("phys40")])

                while True:
                    active_idx = [j for j, s in enumerate(sims) if not s.done]
                    if not active_idx:
                        break
                    toks = np.empty((len(active_idx), MAX_SEQ, TOKEN_DIM_PHYS), dtype=np.float32)
                    msks = np.empty((len(active_idx), MAX_SEQ), dtype=np.float32)
                    for bi, j in enumerate(active_idx):
                        tk, mk, _ = build_trajectory_tokens(
                            np.asarray(rel_hists[j], dtype=np.float32),
                            np.asarray(phys_hists[j], dtype=np.float32),
                            max_seq=MAX_SEQ,
                        )
                        toks[bi] = tk
                        msks[bi] = mk
                    with torch.no_grad():
                        d_b, ls_b, st_b, a13_b = model(
                            torch.from_numpy(toks).to(device), torch.from_numpy(msks).to(device)
                        )
                        d_np = d_b.cpu().numpy()
                        sd_np = np.exp(ls_b.cpu().numpy())
                        pr_np = torch.sigmoid(st_b).cpu().numpy()
                        a13_np = a13_b.cpu().numpy()

                    for bi, j in enumerate(active_idx):
                        s = sims[j]
                        if action_mode == "jump":
                            kind, target = choose_jump_action(
                                rel_hists[j], phys_hists[j], d_np[bi], sd_np[bi],
                                float(pr_np[bi, 0]), float(pr_np[bi, 1]), s.steps_remaining,
                                stop_thresh=stop_thresh, max_jump=max_jump,
                            )
                            if kind == "stop" or target is None:
                                s.stop()
                            else:
                                done, _ = s.move_to(*target)
                                if not done:
                                    rel_hists[j].append(s.rel_pos)
                                    phys_hists[j].append(s.feat("phys40"))
                        else:
                            mode_str = "guided" if action_mode == "full13_guided" else "logits"
                            a = choose_full13_action(
                                rel_hists[j], phys_hists[j], d_np[bi], sd_np[bi],
                                float(pr_np[bi, 0]), float(pr_np[bi, 1]), a13_np[bi], s.steps_remaining,
                                mode=mode_str, stop_thresh=stop_thresh,
                            )
                            if a == 0:
                                s.stop()
                            else:
                                done, _ = s.step(*FULL13_MOVES[a])
                                if not done:
                                    rel_hists[j].append(s.rel_pos)
                                    phys_hists[j].append(s.feat("phys40"))

                for s in sims:
                    res = s.stop() if not s.done else s.result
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
            "max_starts_per_volume": None,
            "in_distribution_reference": False,
            "wall_time_s": round(time.time() - t0, 2),
            "extra_meta": {
                "ckpt": str(ckpt_path),
                "action_mode": action_mode,
                "stop_thresh": stop_thresh,
                "max_jump": max_jump,
                "train_oob": bool(ckpt.get("train_oob", False)),
            },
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
    p.add_argument("--model-tag", type=str, default="phys40_transformer")
    p.add_argument("--stop-thresh", type=float, default=0.72)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--save-episodes-budget", type=int, default=15)
    args = p.parse_args()

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    if dev.startswith("cuda"):
        print("Using GPU:", torch.cuda.get_device_name(0), flush=True)
    folds = load_folds()
    for k in args.folds:
        entry = next(f for f in folds if int(f["fold"]) == int(k))
        if not args.eval_only:
            ckpt = train_fold(
                k, entry["train"], device=dev, train_oob=args.train_oob, model_tag=args.model_tag, overwrite=args.overwrite
            )
        else:
            ckpt = RUN_ROOT / "models" / args.model_tag / f"fold{k}" / "model.pt"

        suffix = "_trainOOB" if args.train_oob else ""
        for action_mode, mname in (
            ("jump", f"phys40_transformer_jump{suffix}"),
            ("full13_guided", f"phys40_transformer_full13{suffix}"),
        ):
            out = evaluate_model_batched(
                ckpt,
                mname,
                k,
                action_mode=action_mode,
                stop_thresh=args.stop_thresh,
                device=dev,
                overwrite=True,
                save_episodes_for_budget=args.save_episodes_budget,
            )
            m2 = out["open_m2"]["budgets"]
            cw = out["closed_world"]["budgets"]
            print(
                f"  {mname:<34s} fold={k} | "
                f"open_m2 macro@10/15/25/50={m2['10']['macro_success']:.3f}/{m2['15']['macro_success']:.3f}/"
                f"{m2['25']['macro_success']:.3f}/{m2['50']['macro_success']:.3f} "
                f"(ws@15={m2['15']['wrong_stop']:.3f}, st@25={m2['25']['mean_steps']:.1f}) | "
                f"closed@10/15/25/50={cw['10']['macro_success']:.3f}/{cw['15']['macro_success']:.3f}/"
                f"{cw['25']['macro_success']:.3f}/{cw['50']['macro_success']:.3f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
