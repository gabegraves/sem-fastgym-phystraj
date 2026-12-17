"""History-Aware Physics Trajectory Transformer for SEM-FASTGym.

Processes the complete episode history {(rel_pos_k, phys40_k)} with exact
contrast/brightness/translation invariance, predicting:
  1. Signed 3-D residual to optimum from the sharpest visited point (dZ, dX, dY)
  2. Per-axis epistemic uncertainty (sigma_z, sigma_x, sigma_y)
  3. Calibrated optimum probabilities P(current == opt) and P(best == opt)
  4. Optional direct full13 discrete action logits (for afas_rl_v2 ONNX drop-in)

Designed to export cleanly to ONNX (fixed/padded sequence length MAX_SEQ=24)
with sub-millisecond CPU inference latency.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MAX_SEQ = 24
TOKEN_DIM_PHYS = 84

# Indices into phys40
LOG_ENERGY_IDX = np.array(
    [0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 23, 26, 29, 32, 35, 38, 39], dtype=np.int64
)
LMIN_IDX = np.array([0, 4, 8, 12, 16], dtype=np.int64)
LMAX_IDX = np.array([1, 5, 9, 13, 17], dtype=np.int64)
ANISO_IDX = np.array(
    [2, 3, 6, 7, 10, 11, 14, 15, 18, 19, 21, 22, 24, 25, 27, 28, 30, 31, 33, 34, 36, 37],
    dtype=np.int64,
)
FFT_LOGP_IDX = np.array([20, 23, 26, 29, 32, 35], dtype=np.int64)
NOISE_IDX = 38
LMIN_S2_IDX = 4  # sigma=2.0 log(lmin) -> 39/40 exact global argmax!


def build_trajectory_tokens(
    positions: np.ndarray,
    phys40_seq: np.ndarray,
    *,
    vision_seq: np.ndarray | None = None,
    max_seq: int = MAX_SEQ,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Convert episode trajectory into contrast/shift-invariant tokens + valid mask.

    Parameters
    ----------
    positions:
        ``(T, 3)`` float/int array of episode-relative coordinates ``(rz, rx, ry)``.
    phys40_seq:
        ``(T, 40)`` float32 array of multi-scale physics descriptors.
    vision_seq:
        Optional ``(T, V)`` float32 array of lightweight CNN frame embeddings.
    max_seq:
        Fixed padded length for Transformer & ONNX export. If ``T > max_seq``,
        keeps the start frame, the sharpest frame, and the most recent ``max_seq - 2`` frames.

    Returns
    -------
    tokens:
        ``(max_seq, 84 + V)`` float32 tensor.
    valid_mask:
        ``(max_seq,)`` float32 mask (1.0 for valid tokens, 0.0 for padding).
    best_orig_idx:
        Index in original ``positions`` of the sharpest visited frame (by ``log_lmin_s2``).
    """
    T = len(positions)
    assert T >= 1
    best_orig_idx = int(np.argmax(phys40_seq[:, LMIN_S2_IDX]))

    # Subselect if trajectory exceeds max_seq while always preserving start, best, and current
    if T > max_seq:
        keep = [0, best_orig_idx]
        tail_start = max(0, T - (max_seq - 2))
        for idx in range(tail_start, T):
            if idx not in keep:
                keep.append(idx)
        keep = sorted(set(keep))
        while len(keep) > max_seq:
            # Drop oldest non-start, non-best, non-current entry
            for j, idx in enumerate(keep):
                if idx not in (0, best_orig_idx, T - 1):
                    keep.pop(j)
                    break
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

    log_e = p40[:, LOG_ENERGY_IDX]  # (L, 18)
    rel_e_cur = np.clip(log_e - log_e[cur_local:cur_local + 1], -6.0, 6.0)
    rel_e_best = np.clip(log_e - log_e[best_local:best_local + 1], -6.0, 6.0)

    aniso = p40[:, ANISO_IDX]  # (L, 22)
    elong = np.clip(p40[:, LMAX_IDX] - p40[:, LMIN_IDX], 0.0, 6.0)  # (L, 5)
    lmins = p40[:, LMIN_IDX]  # (L, 5)
    scale_slope = np.clip(lmins[:, :-1] - lmins[:, 1:], -6.0, 6.0)  # (L, 4)
    snr = np.clip(p40[:, FFT_LOGP_IDX] - p40[:, NOISE_IDX:NOISE_IDX + 1], -4.0, 10.0) / 5.0  # (L, 6)

    rel_p_cur = np.clip((pos - p_cur[None, :]) / 5.0, -3.0, 3.0)  # (L, 3)
    rel_p_best = np.clip((pos - p_best[None, :]) / 5.0, -3.0, 3.0)  # (L, 3)

    roles = np.zeros((L, 5), dtype=np.float32)
    roles[cur_local, 0] = 1.0
    roles[best_local, 1] = 1.0
    roles[0, 2] = 1.0
    roles[:, 3] = np.linspace(0.0, 1.0, L, dtype=np.float32) if L > 1 else 1.0
    roles[:, 4] = math.log1p(T) / 4.0

    feats = np.concatenate(
        [rel_p_cur, rel_p_best, rel_e_cur, rel_e_best, aniso, elong, scale_slope, snr, roles],
        axis=1,
    ).astype(np.float32)  # (L, 84)
    if vis is not None:
        # Also make vision embeddings difference-anchored to best + raw
        feats = np.concatenate([feats, vis, vis - vis[best_local:best_local + 1]], axis=1).astype(np.float32)

    d = feats.shape[1]
    tokens = np.zeros((max_seq, d), dtype=np.float32)
    mask = np.zeros((max_seq,), dtype=np.float32)
    tokens[:L] = feats
    mask[:L] = 1.0
    return tokens, mask, best_orig_idx


class TransformerBlock(nn.Module):
    """ONNX-friendly Pre-LN multi-head self-attention block with explicit float mask."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.05) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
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
        # x: (B, S, D), mask: (B, S) in {0, 1}
        B, S, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, S, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B, H, S, Dh)
        attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)  # (B, H, S, S)
        # Mask padded keys with -1e4 (100% ONNX-safe, no -inf NaNs)
        key_bias = (1.0 - mask[:, None, None, :]) * (-1e4)
        attn = F.softmax(attn + key_bias, dim=-1)
        attn = self.drop(attn)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, S, D)
        x = x + self.drop(self.proj(out))
        x = x + self.ff(self.norm2(x))
        return x


class PhysTrajTransformer(nn.Module):
    """History-aware Physics Trajectory Transformer.

    Inputs
    ------
    tokens : ``(B, S, in_dim)`` float32
    mask   : ``(B, S)`` float32 in ``{0.0, 1.0}``

    Outputs (dict or tuple for ONNX export)
    ---------------------------------------
    delta_best  : ``(B, 3)`` predicted ``(opt - pos_best)`` in lattice steps
    log_std     : ``(B, 3)`` per-axis log uncertainty
    stop_logits : ``(B, 2)`` ``[logit(cur == opt), logit(best == opt)]``
    act13_logits: ``(B, 13)`` full13 discrete action logits
    """

    def __init__(
        self,
        in_dim: int = TOKEN_DIM_PHYS,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 4,
        d_ff: int = 256,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.d_model = d_model
        self.embed = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls_token, std=0.02)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)
        # Readout combines CLS, current token (role 0), best token (role 1)
        self.head_shared = nn.Sequential(
            nn.Linear(3 * d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.head_delta = nn.Linear(d_model, 3)
        self.head_logstd = nn.Linear(d_model, 3)
        self.head_stop = nn.Linear(d_model, 2)
        self.head_act13 = nn.Linear(d_model, 13)

    def forward(
        self, tokens: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, S, _ = tokens.shape
        x = self.embed(tokens)  # (B, S, D)
        cls = self.cls_token.expand(B, 1, -1)
        x_full = torch.cat([cls, x], dim=1)  # (B, S+1, D)
        ones = torch.ones((B, 1), dtype=mask.dtype, device=mask.device)
        m_full = torch.cat([ones, mask], dim=1)  # (B, S+1)

        for blk in self.blocks:
            x_full = blk(x_full, m_full)
        x_full = self.final_norm(x_full)

        h_cls = x_full[:, 0, :]  # (B, D)
        h_seq = x_full[:, 1:, :]  # (B, S, D)

        # Extract current (token col 79) and best (token col 80) embeddings cleanly via weighted sum
        w_cur = (tokens[:, :, 79] * mask).unsqueeze(-1)  # (B, S, 1)
        w_best = (tokens[:, :, 80] * mask).unsqueeze(-1)  # (B, S, 1)
        h_cur = (h_seq * w_cur).sum(dim=1) / w_cur.sum(dim=1).clamp_min(1.0)
        h_best = (h_seq * w_best).sum(dim=1) / w_best.sum(dim=1).clamp_min(1.0)

        h = self.head_shared(torch.cat([h_cls, h_cur, h_best], dim=-1))
        delta_best = self.head_delta(h)
        log_std = self.head_logstd(h).clamp(-3.0, 2.0)
        stop_logits = self.head_stop(h)
        act13_logits = self.head_act13(h)
        return delta_best, log_std, stop_logits, act13_logits
