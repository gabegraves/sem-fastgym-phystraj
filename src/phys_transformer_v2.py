"""History-Aware Physics Trajectory Transformer (v2).

Key physics upgrades over v1:
  1. 100% strictly differenced per-step tokens (91-D): every log-energy AND every
     multi-scale anisotropy channel is differenced against both ``best`` and ``cur``,
     removing shared additive offsets. Texture, contrast, brightness,
     and noise can still influence the differences.
  2. Explicit 32-D global neighborhood + analytical 3-D Ridge-quadratic context vector
     fed into the readout head (6-neighbor drops around best_pos, visited counts, and
     self-calibrated quadratic peak estimate).
  3. 100% ONNX-exportable with static/padded sequence length ``MAX_SEQ = 24`` and
     explicit float attention masks.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MAX_SEQ = 24
TOKEN_DIM_V2 = 91
CTX_DIM_V2 = 32

LMIN_S2_IDX = 4
PTOT_IDX = 39
DIRS6 = ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1))

# Pairs of (cos, sin) anisotropy indices in phys40 for consistent 2-D Larmor rotation augmentation
ANISO_PAIRS: tuple[tuple[int, int], ...] = (
    (2, 3), (6, 7), (10, 11), (14, 15), (18, 19),
    (21, 22), (24, 25), (27, 28), (30, 31), (33, 34), (36, 37),
)
LOG_ENERGY_IDX = np.array(
    [0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 23, 26, 29, 32, 35, 38, 39], dtype=np.int64
)


def fast_quad_step(positions: np.ndarray, lmin_vals: np.ndarray, best_pos: np.ndarray) -> tuple[np.ndarray, float]:
    """Fast analytical 3-D separable Ridge-quadratic residual estimate from ``best_pos``."""
    # Deduplicate positions (keeping max sharpness if revisited)
    if len(positions) < 4:
        return np.zeros(3, dtype=np.float32), 0.0
    X = positions.astype(np.float64) - best_pos.astype(np.float64)[None, :]
    v = lmin_vals.astype(np.float64)
    A = np.column_stack([
        np.ones(len(X)),
        X[:, 0], X[:, 1], X[:, 2],
        -0.5 * X[:, 0] ** 2, -0.5 * X[:, 1] ** 2, -0.5 * X[:, 2] ** 2,
    ])
    w = np.exp(np.clip(v - v.max(), -3.0, 0.0))
    sw = np.sqrt(w)
    Aw = A * sw[:, None]
    yw = v * sw
    reg = np.diag([1e-5, 2e-3, 2e-3, 2e-3, 0.03, 0.03, 0.03])
    prior = np.array([v.max(), 0.0, 0.0, 0.0, 0.08, 0.08, 0.08])
    try:
        theta = np.linalg.solve(Aw.T @ Aw + reg, Aw.T @ yw + reg @ prior)
    except np.linalg.LinAlgError:
        return np.zeros(3, dtype=np.float32), 0.0
    g = theta[1:4]
    h = theta[4:7]
    step = np.zeros(3, dtype=np.float32)
    for ax in range(3):
        if h[ax] > 0.02:
            step[ax] = float(np.clip(g[ax] / h[ax], -4.0, 4.0))
        elif abs(g[ax]) > 0.015:
            step[ax] = float(np.sign(g[ax]) * 2.0)
    return step, 1.0


def build_v2_inputs(
    positions: np.ndarray,
    phys40_seq: np.ndarray,
    *,
    vision_seq: np.ndarray | None = None,
    max_seq: int = MAX_SEQ,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Build differenced trajectory tokens (S, 91+V), mask (S,), global ctx (32,), and best_idx."""
    T = len(positions)
    assert T >= 1
    lmin_all = phys40_seq[:, LMIN_S2_IDX]
    best_orig_idx = int(np.argmax(lmin_all))
    p_cur_full = tuple(int(v) for v in positions[-1])
    p_best_full = tuple(int(v) for v in positions[best_orig_idx])

    # Build lookup map over ALL visited positions (even if T > max_seq!)
    seen_lmin: dict[tuple[int, int, int], float] = {}
    seen_ptot: dict[tuple[int, int, int], float] = {}
    for k in range(T):
        pk = (int(positions[k, 0]), int(positions[k, 1]), int(positions[k, 2]))
        seen_lmin[pk] = float(phys40_seq[k, LMIN_S2_IDX])
        seen_ptot[pk] = float(phys40_seq[k, PTOT_IDX])

    # Global 32-D neighborhood + quadratic context
    ctx = np.zeros(CTX_DIM_V2, dtype=np.float32)
    best_lmin = float(phys40_seq[best_orig_idx, LMIN_S2_IDX])
    best_ptot = float(phys40_seq[best_orig_idx, PTOT_IDX])
    n_worse = 0
    for k, d in enumerate(DIRS6):
        nb = (p_best_full[0] + d[0], p_best_full[1] + d[1], p_best_full[2] + d[2])
        if nb in seen_lmin:
            dl = float(np.clip(seen_lmin[nb] - best_lmin, -6.0, 6.0))
            dp = float(np.clip(seen_ptot[nb] - best_ptot, -6.0, 6.0))
            ctx[k * 3] = 1.0
            ctx[k * 3 + 1] = dl
            ctx[k * 3 + 2] = dp
            if dl <= 0.0:
                n_worse += 1
        nb_c = (p_cur_full[0] + d[0], p_cur_full[1] + d[1], p_cur_full[2] + d[2])
        if nb_c in seen_lmin:
            ctx[18 + k] = 1.0
    ctx[24] = n_worse / 6.0
    q_step, q_valid = fast_quad_step(positions, lmin_all, positions[best_orig_idx])
    ctx[25:28] = q_step / 4.0
    ctx[28] = q_valid
    ctx[29:32] = np.clip((positions[-1] - positions[best_orig_idx]) / 5.0, -3.0, 3.0)

    # Subselect sequence if T > max_seq while always preserving start, best, best's 6-neighbors, and current
    if T > max_seq:
        keep_set = {0, best_orig_idx, T - 1}
        nb_targets = {(p_best_full[0] + d[0], p_best_full[1] + d[1], p_best_full[2] + d[2]) for d in DIRS6}
        for k in range(T - 1, -1, -1):
            pk = (int(positions[k, 0]), int(positions[k, 1]), int(positions[k, 2]))
            if pk in nb_targets and len(keep_set) < max_seq:
                keep_set.add(k)
        for k in range(T - 1, -1, -1):
            if len(keep_set) >= max_seq:
                break
            keep_set.add(k)
        keep = sorted(keep_set)
        pos = np.asarray(positions[keep], dtype=np.float32)
        p40 = np.asarray(phys40_seq[keep], dtype=np.float32)
        vis = np.asarray(vision_seq[keep], dtype=np.float32) if vision_seq is not None else None
        cur_local = len(keep) - 1
        best_local = keep.index(best_orig_idx)
    else:
        pos = np.asarray(positions, dtype=np.float32)
        p40 = np.asarray(phys40_seq, dtype=np.float32)
        vis = np.asarray(vision_seq, dtype=np.float32) if vision_seq is not None else None
        cur_local = T - 1
        best_local = best_orig_idx

    L = len(pos)
    p_cur = pos[cur_local]
    p_best = pos[best_local]

    rel_p_cur = np.clip((pos - p_cur[None, :]) / 5.0, -3.0, 3.0)
    rel_p_best = np.clip((pos - p_best[None, :]) / 5.0, -3.0, 3.0)
    # Subtract current and best descriptors to remove shared additive offsets.
    diff_cur = np.clip(p40 - p40[cur_local:cur_local + 1], -6.0, 6.0)
    diff_best = np.clip(p40 - p40[best_local:best_local + 1], -6.0, 6.0)

    roles = np.zeros((L, 5), dtype=np.float32)
    roles[cur_local, 0] = 1.0
    roles[best_local, 1] = 1.0
    roles[0, 2] = 1.0
    roles[:, 3] = np.linspace(0.0, 1.0, L, dtype=np.float32) if L > 1 else 1.0
    roles[:, 4] = math.log1p(T) / 4.0

    feats = np.concatenate([rel_p_cur, rel_p_best, diff_cur, diff_best, roles], axis=1).astype(np.float32)
    if vis is not None:
        # Also strictly differenced vision embeddings (zero specimen fingerprint!)
        v_cur = np.clip(vis - vis[cur_local:cur_local + 1], -6.0, 6.0)
        v_best = np.clip(vis - vis[best_local:best_local + 1], -6.0, 6.0)
        feats = np.concatenate([feats, v_cur, v_best], axis=1).astype(np.float32)

    d = feats.shape[1]
    tokens = np.zeros((max_seq, d), dtype=np.float32)
    mask = np.zeros((max_seq,), dtype=np.float32)
    tokens[:L] = feats
    mask[:L] = 1.0
    return tokens, mask, ctx, best_orig_idx


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.08) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, S, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, S, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        key_bias = (1.0 - mask[:, None, None, :]) * (-1e4)
        attn = F.softmax(attn + key_bias, dim=-1)
        attn = self.drop(attn)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, S, D)
        x = x + self.drop(self.proj(out))
        x = x + self.ff(self.norm2(x))
        return x


class PhysTrajTransformerV2(nn.Module):
    """History-Aware Physics Transformer (v2).

    Inputs
    ------
    tokens : ``(B, S, in_dim)`` float32
    mask   : ``(B, S)`` float32 in ``{0.0, 1.0}``
    ctx    : ``(B, 32)`` float32 global neighborhood + quadratic context

    Outputs
    -------
    delta_best  : ``(B, 3)`` signed residual ``opt - pos_best``
    log_std     : ``(B, 3)`` per-axis log uncertainty
    stop_logits : ``(B, 2)`` ``[logit(cur == opt), logit(best == opt)]``
    act13_logits: ``(B, 13)`` full13 action logits
    """

    def __init__(
        self,
        in_dim: int = TOKEN_DIM_V2,
        ctx_dim: int = CTX_DIM_V2,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 4,
        d_ff: int = 256,
        dropout: float = 0.08,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.ctx_dim = ctx_dim
        self.d_model = d_model
        self.n_layers = n_layers
        self.embed = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.ctx_embed = nn.Sequential(
            nn.Linear(ctx_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls_token, std=0.02)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.head_shared = nn.Sequential(
            nn.Linear(4 * d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.head_delta = nn.Linear(d_model, 3)
        self.head_logstd = nn.Linear(d_model, 3)
        self.head_stop = nn.Linear(d_model, 2)
        self.head_act13 = nn.Linear(d_model, 13)

    def forward(
        self, tokens: torch.Tensor, mask: torch.Tensor, ctx: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, S, _ = tokens.shape
        x = self.embed(tokens)
        cls = self.cls_token.expand(B, 1, -1)
        x_full = torch.cat([cls, x], dim=1)
        ones = torch.ones((B, 1), dtype=mask.dtype, device=mask.device)
        m_full = torch.cat([ones, mask], dim=1)
        for blk in self.blocks:
            x_full = blk(x_full, m_full)
        x_full = self.final_norm(x_full)

        h_cls = x_full[:, 0, :]
        h_seq = x_full[:, 1:, :]
        # Role indices: col 86 = is_cur, col 87 = is_best
        w_cur = (tokens[:, :, 86] * mask).unsqueeze(-1)
        w_best = (tokens[:, :, 87] * mask).unsqueeze(-1)
        h_cur = (h_seq * w_cur).sum(dim=1) / w_cur.sum(dim=1).clamp_min(1.0)
        h_best = (h_seq * w_best).sum(dim=1) / w_best.sum(dim=1).clamp_min(1.0)
        h_ctx = self.ctx_embed(ctx)

        h = self.head_shared(torch.cat([h_cls, h_cur, h_best, h_ctx], dim=-1))
        delta_best = self.head_delta(h)
        log_std = self.head_logstd(h).clamp(-3.0, 2.0)
        stop_logits = self.head_stop(h)
        act13_logits = self.head_act13(h)
        return delta_best, log_std, stop_logits, act13_logits
