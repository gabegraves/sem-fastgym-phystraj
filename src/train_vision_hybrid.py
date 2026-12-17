"""Lightweight Vision CNN + Phys40 Trajectory Transformer hybrid (strictly fold-isolated).

Extracts a 2-channel (96x96) representation per micrograph:
  * Channel 0: Instance-normalized downsampled spatial micrograph
  * Channel 1: Instance-normalized central 2D log-FFT magnitude spectrum (shift-invariant)

Stage 1 trains a compact 4-block CNN (~140k params) strictly on each fold's 32 real
training volumes (using pair/single-frame distance-to-optimum & optimum-classification
supervision with heavy noise/contrast/gamma/crop augmentation).
Stage 2 fuses the learned 32-D vision embeddings with the 84-D physics trajectory tokens
(total 148-D per step) inside ``PhysTrajTransformer`` via offline + online DAgger rollouts.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

RUN_ROOT = Path(__file__).resolve().parents[1]
REPO = Path(os.environ.get("SEM_FASTGYM_REPO", RUN_ROOT / "SEM-FASTGym"))
DATASET_ROOT = REPO / "data" / "sem_fastgym_v1"
VIS_CACHE_DIR = RUN_ROOT / "cache" / "vision_inputs_96"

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
from phys_transformer import (  # noqa: E402
    LMIN_S2_IDX,
    MAX_SEQ,
    TOKEN_DIM_PHYS,
    PhysTrajTransformer,
    build_trajectory_tokens,
)
from sem_fastgym.oob_synth import GridImages, GridSynth, load_bundled_fit  # noqa: E402
from sem_fastgym.simulator import EpisodeResult  # noqa: E402
from train_phys_transformer import (  # noqa: E402
    FULL13_MOVES,
    _augment_phys40_seq,
    choose_full13_action,
    choose_jump_action,
    oracle_full13,
)

VIS_SIZE = 96
VIS_EMB_DIM = 32
MARGIN = 2


def image_to_vis2ch(img_u8: np.ndarray) -> np.ndarray:
    """Convert raw 388x388 uint8 micrograph to 2x96x96 float16 [spatial_norm, log_fft_norm]."""
    f = img_u8.astype(np.float32)
    # Channel 0: area-downsampled spatial image (zero-mean unit-std)
    sp = cv2.resize(f, (VIS_SIZE, VIS_SIZE), interpolation=cv2.INTER_AREA)
    sp = (sp - sp.mean()) / (sp.std() + 1e-5)

    # Channel 1: shift-invariant central 2D log-FFT magnitude (96x96 central crop of 388x388)
    h, w = f.shape
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    mag = np.abs(np.fft.fftshift(np.fft.fft2((f - f.mean()) * win)))
    log_m = np.log1p(mag)
    cy, cx = h // 2, w // 2
    half = VIS_SIZE // 2
    fft_crop = log_m[cy - half:cy + half, cx - half:cx + half]
    fft_crop = (fft_crop - fft_crop.mean()) / (fft_crop.std() + 1e-5)
    return np.stack([sp, fft_crop], axis=0).astype(np.float16)


def _build_vis_vol(vid: str) -> tuple[str, float]:
    cv2.setNumThreads(1)
    out_path = VIS_CACHE_DIR / f"{vid}.npy"
    if out_path.is_file():
        return vid, 0.0
    t0 = time.time()
    gi = GridImages(DATASET_ROOT, vid, cache_size=2000)
    fit = load_bundled_fit(vid, expected_n_images=len(gi._files) - 1)
    synth = GridSynth(gi, fit)
    shape = tuple(int(s) for s in gi.size)
    half = tuple(int(h) for h in gi.half)
    ext = tuple(s + 2 * MARGIN for s in shape)
    arr = np.empty(ext + (2, VIS_SIZE, VIS_SIZE), dtype=np.float16)
    for iz in range(ext[0]):
        oz = iz - half[0] - MARGIN
        for ix in range(ext[1]):
            ox = ix - half[1] - MARGIN
            for iy in range(ext[2]):
                oy = iy - half[2] - MARGIN
                img, _ = synth.frame((oz, ox, oy), draw=0)
                arr[iz, ix, iy] = image_to_vis2ch(img)
    VIS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = VIS_CACHE_DIR / f".{vid}.tmp.npy"
    np.save(tmp, arr)
    tmp.replace(out_path)
    return vid, time.time() - t0


def ensure_vis_cache(vids: list[str], workers: int = 40) -> None:
    todo = [v for v in vids if not (VIS_CACHE_DIR / f"{v}.npy").is_file()]
    if not todo:
        return
    t0 = time.time()
    print(f"Building 2x96x96 vision input cache for {len(todo)} volumes...", flush=True)
    with ProcessPoolExecutor(max_workers=min(workers, len(todo))) as ex:
        for vid, dt in ex.map(_build_vis_vol, todo):
            if dt > 0:
                print(f"  vis_cache {vid}: {dt:.1f}s", flush=True)
    print(f"Vision cache complete in {time.time() - t0:.1f}s", flush=True)


class LightweightVisionEncoder(nn.Module):
    """Compact ~135k-param 2-channel CNN producing normalized 32-D frame embeddings."""

    def __init__(self, emb_dim: int = VIS_EMB_DIM) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(2, 24, kernel_size=3, stride=2, padding=1),   # 48x48
            nn.GroupNorm(4, 24),
            nn.GELU(),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),  # 24x24
            nn.GroupNorm(8, 48),
            nn.GELU(),
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1),  # 12x12
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1),  # 6x6
            nn.GroupNorm(8, 96),
            nn.GELU(),
        )
        self.proj = nn.Sequential(
            nn.Linear(96 * 2, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, emb_dim),
        )
        # Auxiliary pretraining heads: predict (|z|, |x|, |y|) and P(opt)
        self.aux_dist = nn.Linear(emb_dim, 3)
        self.aux_opt = nn.Linear(emb_dim, 1)
        # Pair head: given concat(emb_a, emb_b, emb_b - emb_a) -> predict delta (z, x, y) sign/diff
        self.aux_pair = nn.Sequential(
            nn.Linear(emb_dim * 3, 64),
            nn.GELU(),
            nn.Linear(64, 4),  # [dz_closer, d_dist, opt_a, opt_b]
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.net(x)
        avg_p = h.mean(dim=(2, 3))
        max_p = h.amax(dim=(2, 3))
        return self.proj(torch.cat([avg_p, max_p], dim=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encode(x)


def train_vision_encoder_fold(
    fold: int,
    train_ids: list[str],
    all_vids: list[str],
    *,
    device: str = "cuda:0",
    train_oob: bool = False,
    model_tag: str = "vision_phys_hybrid",
    epochs: int = 18,
    seed: int = 0,
    overwrite: bool = False,
) -> tuple[Path, dict[str, np.ndarray]]:
    """Train LightweightVisionEncoder strictly on fold's train volumes, then extract embeddings."""
    out_dir = RUN_ROOT / "models" / model_tag / f"fold{fold}"
    enc_path = out_dir / "vision_encoder.pt"
    emb_path = out_dir / "vis_embeddings.npz"
    out_dir.mkdir(parents=True, exist_ok=True)

    if enc_path.is_file() and emb_path.is_file() and not overwrite:
        with np.load(emb_path) as z:
            return enc_path, {k: z[k] for k in z.files}

    t0 = time.time()
    torch.manual_seed(seed + fold)
    rng = np.random.default_rng(seed + fold)

    # Load train frames into CPU RAM (real-only unless train_oob=True)
    imgs_list, abs_dist_list, is_opt_list, vol_idx_list = [], [], [], []
    per_vol_slices: list[tuple[int, int]] = []
    cur = 0
    for vi, vid in enumerate(train_ids):
        arr = np.load(VIS_CACHE_DIR / f"{vid}.npy")  # (Z+4, X+4, Y+4, 2, 96, 96)
        tbl = load_volume_table(vid)
        m = tbl.margin
        hz, hx, hy = tbl.half
        lim = m if train_oob else 0
        sub = arr[m - lim:m + tbl.shape[0] + lim, m - lim:m + tbl.shape[1] + lim, m - lim:m + tbl.shape[2] + lim]
        nz, nx, ny = sub.shape[:3]
        offs = np.stack(
            np.meshgrid(
                np.arange(-(hz + lim), hz + lim + 1),
                np.arange(-(hx + lim), hx + lim + 1),
                np.arange(-(hy + lim), hy + lim + 1),
                indexing="ij",
            ),
            axis=-1,
        ).reshape(-1, 3)
        flat = sub.reshape(-1, 2, VIS_SIZE, VIS_SIZE)
        imgs_list.append(flat)
        abs_dist_list.append(np.abs(offs).astype(np.float32))
        is_opt_list.append(((offs[:, 0] == 0) & (offs[:, 1] == 0) & (offs[:, 2] == 0)).astype(np.float32))
        vol_idx_list.append(np.full(len(flat), vi, dtype=np.int32))
        per_vol_slices.append((cur, cur + len(flat)))
        cur += len(flat)

    X_all = torch.from_numpy(np.concatenate(imgs_list, axis=0)).to(device)  # float16 on GPU
    Y_abs = torch.from_numpy(np.concatenate(abs_dist_list, axis=0)).to(device)
    Y_opt = torch.from_numpy(np.concatenate(is_opt_list, axis=0)).to(device)
    N = len(X_all)

    enc = LightweightVisionEncoder(VIS_EMB_DIM).to(device)
    opt = torch.optim.AdamW(enc.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    def aug_batch(xb: torch.Tensor) -> torch.Tensor:
        xb = xb.float()
        # Mild contrast jitter + additive Gaussian noise on both channels
        B = xb.shape[0]
        scale = 1.0 + 0.12 * torch.randn((B, 2, 1, 1), device=device)
        shift = 0.12 * torch.randn((B, 2, 1, 1), device=device)
        noise = 0.08 * torch.randn_like(xb)
        return xb * scale + shift + noise

    enc.train()
    batch_size = 256
    for ep in range(epochs):
        perm = torch.randperm(N, device=device)
        for i in range(0, N, batch_size):
            b = perm[i:i + batch_size]
            # Also sample a paired frame from the SAME volume for pairwise sharpness/ranking loss
            b2 = []
            b_cpu = b.cpu().numpy()
            for idx_val in b_cpu:
                # Find volume slice quickly
                for lo, hi in per_vol_slices:
                    if lo <= idx_val < hi:
                        b2.append(int(rng.integers(lo, hi)))
                        break
            b2_t = torch.tensor(b2, dtype=torch.long, device=device)

            ea = enc.encode(aug_batch(X_all[b]))
            eb = enc.encode(aug_batch(X_all[b2_t]))

            loss_abs = F.smooth_l1_loss(enc.aux_dist(ea), Y_abs[b])
            # Upweight rare optimum frames (pos_weight ~ 20)
            loss_opt = F.binary_cross_entropy_with_logits(
                enc.aux_opt(ea).squeeze(-1), Y_opt[b], pos_weight=torch.tensor(20.0, device=device)
            )
            # Pairwise relative distance regression & closer-to-opt ranking
            da = Y_abs[b].sum(dim=1)
            db = Y_abs[b2_t].sum(dim=1)
            pair_out = enc.aux_pair(torch.cat([ea, eb, eb - ea], dim=1))
            loss_rank = F.binary_cross_entropy_with_logits(pair_out[:, 0], (da < db).float())
            loss_ddist = F.smooth_l1_loss(pair_out[:, 1], (da - db) / 5.0)
            loss = loss_abs + 0.5 * loss_opt + 0.8 * loss_rank + 0.8 * loss_ddist
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(enc.parameters(), 2.0)
            opt.step()
        sched.step()

    print(f"  [{model_tag} fold={fold}] vision encoder trained ({N} frames, {time.time() - t0:.1f}s)", flush=True)
    torch.save({"state_dict": enc.cpu().state_dict(), "train_oob": train_oob, "fold": fold}, enc_path)

    # Extract embeddings for ALL 40 volumes (train + val) cleanly in eval mode
    enc = enc.to(device).eval()
    embs: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for vid in all_vids:
            arr = np.load(VIS_CACHE_DIR / f"{vid}.npy")
            ext = arr.shape[:3]
            flat = arr.reshape(-1, 2, VIS_SIZE, VIS_SIZE)
            out_e = np.empty((len(flat), VIS_EMB_DIM), dtype=np.float32)
            for i in range(0, len(flat), 512):
                xb = torch.from_numpy(flat[i:i + 512]).to(device).float()
                out_e[i:i + 512] = enc.encode(xb).cpu().numpy()
            embs[vid] = out_e.reshape(ext + (VIS_EMB_DIM,))
    np.savez_compressed(emb_path, **embs)
    return enc_path, embs


def _get_vis(embs: dict[str, np.ndarray], vid: str, pos: tuple[int, int, int]) -> np.ndarray:
    tbl = load_volume_table(vid)
    return embs[vid][tbl.idx(pos)]


def train_hybrid_transformer_fold(
    fold: int,
    train_ids: list[str],
    embs: dict[str, np.ndarray],
    *,
    device: str = "cuda:0",
    train_oob: bool = False,
    model_tag: str = "vision_phys_hybrid",
    n_offline_trajs: int = 16000,
    dagger_rounds: int = 3,
    dagger_trajs: int = 4000,
    seed: int = 0,
    overwrite: bool = False,
) -> Path:
    ckpt_dir = RUN_ROOT / "models" / model_tag / f"fold{fold}"
    ckpt_path = ckpt_dir / "transformer.pt"
    if ckpt_path.is_file() and not overwrite:
        return ckpt_path

    in_dim = TOKEN_DIM_PHYS + 2 * VIS_EMB_DIM  # 84 + 64 = 148
    t0 = time.time()
    torch.manual_seed(seed + fold)
    rng = np.random.default_rng(seed + 100 * fold)
    tables = {vid: load_volume_table(vid) for vid in train_ids}
    offsets_by_vol = {vid: tbl.offsets() for vid, tbl in tables.items()}
    margin_lim = 2 if train_oob else 0

    def traj_samples(abs_positions, phys_seq, vis_seq, max_k=7):
        T = len(abs_positions)
        pseq = _augment_phys40_seq(phys_seq, rng)
        vseq = vis_seq + rng.normal(0.0, 0.03, size=vis_seq.shape).astype(np.float32)
        start = np.asarray(abs_positions[0], dtype=np.int32)
        abs_arr = np.asarray(abs_positions, dtype=np.int32)
        rel_arr = abs_arr - start[None, :]
        cand_ts = sorted(set([1, min(2, T), min(3, T), T]))
        if T > 4 and len(cand_ts) < max_k:
            extra = [t for t in range(1, T + 1) if t not in cand_ts]
            pick = rng.choice(extra, size=min(len(extra), max_k - len(cand_ts)), replace=False)
            cand_ts = sorted(cand_ts + [int(v) for v in pick])
        out = []
        for t in cand_ts:
            rel_sub = rel_arr[:t].copy()
            abs_sub = abs_arr[:t].copy()
            if rng.random() < 0.5:
                rel_sub = -rel_sub
                abs_sub = -abs_sub
            tk, mk, best_idx = build_trajectory_tokens(rel_sub, pseq[:t], vision_seq=vseq[:t], max_seq=MAX_SEQ)
            cur_abs, best_abs = abs_sub[-1], abs_sub[best_idx]
            delta_best = (-best_abs).astype(np.float32)
            stp = np.array([
                1.0 if (cur_abs[0] == 0 and cur_abs[1] == 0 and cur_abs[2] == 0) else 0.0,
                1.0 if (best_abs[0] == 0 and best_abs[1] == 0 and best_abs[2] == 0) else 0.0,
            ], dtype=np.float32)
            a13 = oracle_full13((int(cur_abs[0]), int(cur_abs[1]), int(cur_abs[2])))
            out.append((tk, mk, delta_best, stp, a13))
        return out

    # Offline trajectories
    tok_l, msk_l, del_l, stp_l, act_l = [], [], [], [], []
    for i in range(n_offline_trajs):
        vid = train_ids[int(rng.integers(len(train_ids)))]
        tbl = tables[vid]
        pos = offsets_by_vol[vid][int(rng.integers(len(offsets_by_vol[vid])))]
        mode = i % 3
        abs_hist = [pos]
        phys_hist = [tbl.get("phys40", pos)]
        vis_hist = [_get_vis(embs, vid, pos)]
        visited = {pos}
        max_len = int(rng.integers(6, 15))
        clamp = lambda c: tuple(int(np.clip(c[a], -(tbl.half[a] + margin_lim), tbl.half[a] + margin_lim)) for a in range(3))
        for step in range(1, max_len):
            if mode == 0:
                if step == 1:
                    nxt = clamp((pos[0] + (1 if rng.random() < 0.7 else -1), pos[1], pos[2]))
                elif pos == (0, 0, 0) and rng.random() < 0.65:
                    ax = int(rng.integers(3))
                    c = list(pos); c[ax] += 1 if rng.random() < 0.5 else -1
                    nxt = clamp(tuple(c))
                else:
                    bp = abs_hist[int(np.argmax([p[LMIN_S2_IDX] for p in phys_hist]))]
                    nsd = float(rng.choice([0.0, 0.5, 1.0, 1.8]))
                    pred = [int(round(rng.normal(0.0, nsd))) for _ in range(3)]
                    nxt = clamp(tuple(bp[a] + int(np.clip(pred[a] - bp[a], -3, 3)) for a in range(3)))
            elif mode == 1:
                a = int(rng.integers(1, 13)) if (rng.random() < 0.25 or pos == (0, 0, 0)) else oracle_full13(pos)
                if a == 0:
                    a = int(rng.integers(1, 13))
                d = FULL13_MOVES[a]
                nxt = clamp((pos[0] + d[0], pos[1] + d[1], pos[2] + d[2]))
            else:
                bp = abs_hist[int(np.argmax([p[LMIN_S2_IDX] for p in phys_hist]))]
                unvis = [clamp((bp[0] + dz, bp[1] + dx, bp[2] + dy)) for dz, dx, dy in [(-1,0,0),(1,0,0),(0,-1,0),(0,1,0),(0,0,-1),(0,0,1)]]
                unvis = [u for u in unvis if u not in visited]
                nxt = unvis[int(rng.integers(len(unvis)))] if (unvis and rng.random() < 0.85) else clamp((bp[0]+int(rng.integers(-2,3)), bp[1]+int(rng.integers(-2,3)), bp[2]+int(rng.integers(-2,3))))
            pos = nxt
            visited.add(pos)
            abs_hist.append(pos)
            phys_hist.append(tbl.get("phys40", pos))
            vis_hist.append(_get_vis(embs, vid, pos))
        for tk, mk, dl, sp, a13 in traj_samples(abs_hist, np.asarray(phys_hist, np.float32), np.asarray(vis_hist, np.float32)):
            tok_l.append(tk); msk_l.append(mk); del_l.append(dl); stp_l.append(sp); act_l.append(a13)

    X_tok = np.asarray(tok_l, np.float32)
    X_msk = np.asarray(msk_l, np.float32)
    Y_del = np.asarray(del_l, np.float32)
    Y_stp = np.asarray(stp_l, np.float32)
    Y_a13 = np.asarray(act_l, np.int64)

    model = PhysTrajTransformer(in_dim=in_dim, d_model=128, n_heads=4, n_layers=4, d_ff=256, dropout=0.05).to(device)

    def fit_epochs(epochs: int, lr: float, batch_size: int = 512):
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        t_tok = torch.from_numpy(X_tok).to(device)
        t_msk = torch.from_numpy(X_msk).to(device)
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
                dp, lsp, stp, a13p = model(t_tok[b], t_msk[b])
                err = F.smooth_l1_loss(dp, t_del[b], reduction="none", beta=0.5)
                loss = 0.6 * (err * torch.exp(-2.0 * lsp) + lsp).mean() + err.mean() + 2.0 * F.binary_cross_entropy_with_logits(stp, t_stp[b]) + 0.6 * F.cross_entropy(a13p, t_a13[b])
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                tot += float(loss.detach()); nb += 1
            sched.step()
            last = tot / max(nb, 1)
        return last

    l0 = fit_epochs(14, 1.2e-3)
    print(f"  [{model_tag} fold={fold}] round 0 loss={l0:.4f} ({time.time() - t0:.1f}s)", flush=True)

    # DAgger rounds
    for r in range(1, dagger_rounds + 1):
        model.eval()
        nt, nm, nd, ns, na = [], [], [], [], []
        n_done = 0
        while n_done < dagger_trajs:
            bs = min(256, dagger_trajs - n_done)
            vids_b = [train_ids[int(rng.integers(len(train_ids)))] for _ in range(bs)]
            starts = [offsets_by_vol[v][int(rng.integers(len(offsets_by_vol[v])))] for v in vids_b]
            abs_h = [[s] for s in starts]
            rel_h = [[(0, 0, 0)] for _ in starts]
            phys_h = [[tables[v].get("phys40", s)] for v, s in zip(vids_b, starts)]
            vis_h = [[_get_vis(embs, v, s)] for v, s in zip(vids_b, starts)]
            active = [True] * bs
            for step in range(1, 15):
                ai = [j for j in range(bs) if active[j]]
                if not ai:
                    break
                toks = np.empty((len(ai), MAX_SEQ, in_dim), np.float32)
                msks = np.empty((len(ai), MAX_SEQ), np.float32)
                for bi, j in enumerate(ai):
                    tk, mk, _ = build_trajectory_tokens(np.asarray(rel_h[j], np.float32), np.asarray(phys_h[j], np.float32), vision_seq=np.asarray(vis_h[j], np.float32), max_seq=MAX_SEQ)
                    toks[bi] = tk; msks[bi] = mk
                with torch.no_grad():
                    dp, lsp, stp, _ = model(torch.from_numpy(toks).to(device), torch.from_numpy(msks).to(device))
                    d_np = dp.cpu().numpy(); sd_np = np.exp(lsp.cpu().numpy()); pr_np = torch.sigmoid(stp).cpu().numpy()
                for bi, j in enumerate(ai):
                    kind, tgt = choose_jump_action(rel_h[j], phys_h[j], d_np[bi], sd_np[bi], float(pr_np[bi, 0]), float(pr_np[bi, 1]), 15 - step, stop_thresh=0.78)
                    if kind == "stop" or tgt is None:
                        active[j] = False; continue
                    tbl = tables[vids_b[j]]; st = starts[j]
                    cand = (st[0] + tgt[0], st[1] + tgt[1], st[2] + tgt[2])
                    nxt = tuple(int(np.clip(cand[ax], -(tbl.half[ax] + margin_lim), tbl.half[ax] + margin_lim)) for ax in range(3))
                    abs_h[j].append(nxt)
                    rel_h[j].append((nxt[0] - st[0], nxt[1] - st[1], nxt[2] - st[2]))
                    phys_h[j].append(tbl.get("phys40", nxt))
                    vis_h[j].append(_get_vis(embs, vids_b[j], nxt))
            for j in range(bs):
                for tk, mk, dl, sp, a13 in traj_samples(abs_h[j], np.asarray(phys_h[j], np.float32), np.asarray(vis_h[j], np.float32), max_k=6):
                    nt.append(tk); nm.append(mk); nd.append(dl); ns.append(sp); na.append(a13)
            n_done += bs
        X_tok = np.concatenate([X_tok, np.asarray(nt, np.float32)], axis=0)
        X_msk = np.concatenate([X_msk, np.asarray(nm, np.float32)], axis=0)
        Y_del = np.concatenate([Y_del, np.asarray(nd, np.float32)], axis=0)
        Y_stp = np.concatenate([Y_stp, np.asarray(ns, np.float32)], axis=0)
        Y_a13 = np.concatenate([Y_a13, np.asarray(na, np.int64)], axis=0)
        lr_val = fit_epochs(8, 5e-4 if r < dagger_rounds else 2.5e-4)
        print(f"  [{model_tag} fold={fold}] DAgger round {r}: total={len(X_tok)} loss={lr_val:.4f} ({time.time() - t0:.1f}s)", flush=True)

    torch.save({"state_dict": model.cpu().state_dict(), "in_dim": in_dim, "d_model": 128, "n_layers": 4, "train_oob": train_oob, "fold": fold}, ckpt_path)
    return ckpt_path


def evaluate_hybrid_fold(
    ckpt_path: Path,
    embs: dict[str, np.ndarray],
    method_name: str,
    fold: int,
    *,
    action_mode: str = "jump",
    stop_thresh: float = 0.72,
    device: str = "cuda:0",
    budgets: tuple[int, ...] = DEFAULT_BUDGETS,
    margins: tuple[int | None, ...] = DEFAULT_MARGINS,
    overwrite: bool = False,
) -> dict[str, Any]:
    folds = load_folds()
    entry = next(f for f in folds if int(f["fold"]) == int(fold))
    train_ids, val_ids = list(entry["train"]), list(entry["val"])
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = PhysTrajTransformer(in_dim=ckpt["in_dim"], d_model=ckpt["d_model"], n_heads=4, n_layers=ckpt["n_layers"], d_ff=2 * ckpt["d_model"], dropout=0.0).to(device)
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
                sims, rel_h, phys_h, vis_h = [], [], [], []
                for vid, st in chunk:
                    s = FastSEMSimulator([vid], max_steps=max_steps, open_world_margin=margin)
                    s.reset(volume_id=vid, start=st)
                    sims.append(s); rel_h.append([s.rel_pos]); phys_h.append([s.feat("phys40")]); vis_h.append([_get_vis(embs, vid, s._pos_offset)])
                while True:
                    ai = [j for j, s in enumerate(sims) if not s.done]
                    if not ai:
                        break
                    toks = np.empty((len(ai), MAX_SEQ, ckpt["in_dim"]), np.float32)
                    msks = np.empty((len(ai), MAX_SEQ), np.float32)
                    for bi, j in enumerate(ai):
                        tk, mk, _ = build_trajectory_tokens(np.asarray(rel_h[j], np.float32), np.asarray(phys_h[j], np.float32), vision_seq=np.asarray(vis_h[j], np.float32), max_seq=MAX_SEQ)
                        toks[bi] = tk; msks[bi] = mk
                    with torch.no_grad():
                        dp, lsp, stp, a13p = model(torch.from_numpy(toks).to(device), torch.from_numpy(msks).to(device))
                        d_np = dp.cpu().numpy(); sd_np = np.exp(lsp.cpu().numpy()); pr_np = torch.sigmoid(stp).cpu().numpy(); a13_np = a13p.cpu().numpy()
                    for bi, j in enumerate(ai):
                        s = sims[j]
                        if action_mode == "jump":
                            kind, tgt = choose_jump_action(rel_h[j], phys_h[j], d_np[bi], sd_np[bi], float(pr_np[bi, 0]), float(pr_np[bi, 1]), s.steps_remaining, stop_thresh=stop_thresh)
                            if kind == "stop" or tgt is None:
                                s.stop()
                            else:
                                done, _ = s.move_to(*tgt)
                                if not done:
                                    rel_h[j].append(s.rel_pos); phys_h[j].append(s.feat("phys40")); vis_h[j].append(_get_vis(embs, s.volume_id, s._pos_offset))
                        else:
                            a = choose_full13_action(rel_h[j], phys_h[j], d_np[bi], sd_np[bi], float(pr_np[bi, 0]), float(pr_np[bi, 1]), a13_np[bi], s.steps_remaining, mode="guided", stop_thresh=stop_thresh)
                            if a == 0:
                                s.stop()
                            else:
                                done, _ = s.step(*FULL13_MOVES[a])
                                if not done:
                                    rel_h[j].append(s.rel_pos); phys_h[j].append(s.feat("phys40")); vis_h[j].append(_get_vis(embs, s.volume_id, s._pos_offset))
                for s in sims:
                    results.append(s.stop() if not s.done else s.result)
            by_budget[str(max_steps)] = aggregate_episodes(results, include_episodes=False)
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
    p.add_argument("--model-tag", type=str, default="vision_phys_hybrid")
    p.add_argument("--stop-thresh", type=float, default=0.72)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    all_vids = sorted(d.name for d in DATASET_ROOT.iterdir() if d.is_dir() and d.name.startswith("vol_"))
    ensure_vis_cache(all_vids, workers=40)

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    print("Using GPU:", torch.cuda.get_device_name(0) if dev.startswith("cuda") else "cpu", flush=True)
    folds = load_folds()
    suffix = "_trainOOB" if args.train_oob else ""
    for k in args.folds:
        entry = next(f for f in folds if int(f["fold"]) == int(k))
        _, embs = train_vision_encoder_fold(
            k, entry["train"], all_vids, device=dev, train_oob=args.train_oob, model_tag=args.model_tag, overwrite=args.overwrite
        )
        ckpt = train_hybrid_transformer_fold(
            k, entry["train"], embs, device=dev, train_oob=args.train_oob, model_tag=args.model_tag, overwrite=args.overwrite
        )
        for amode, mname in (
            ("jump", f"vision_phys_hybrid_jump{suffix}"),
            ("full13_guided", f"vision_phys_hybrid_full13{suffix}"),
        ):
            out = evaluate_hybrid_fold(ckpt, embs, mname, k, action_mode=amode, stop_thresh=args.stop_thresh, device=dev, overwrite=True)
            m2, cw = out["open_m2"]["budgets"], out["closed_world"]["budgets"]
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
