"""Drop-in ONNX runtime controller for SEM-FASTGym (PhysTrajTransformerV2).

100% PyTorch-free inference (uses only ``numpy``, ``opencv-python``, and ``onnxruntime``),
implementing the exact ``SEMInterface`` protocol, ``CONFIG``, ``run_rl_pipeline`` API,
and ``--self-check`` CLI of ``scripts/afas_rl_v2.py``.

Supports both:
  * ``mode="jump"``   (multi-axis simultaneous coil jump before acquiring 1 micrograph)
  * ``mode="full13"`` (single-axis +/-1, +/-2 moves matching ``afas_rl_v2.py``)

Run offline self-check without microscope hardware::

    python deploy/afas_phys_v2.py --self-check
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from typing import Callable, Protocol

import cv2
import numpy as np
import onnxruntime as ort

_HERE = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_BUNDLE = os.path.join(_HERE, "phys40_v2_onnx")

MAX_SEQ = 24
TOKEN_DIM_V2 = 91
CTX_DIM_V2 = 32
FLAT_OBS_DIM = MAX_SEQ * TOKEN_DIM_V2 + MAX_SEQ + CTX_DIM_V2  # 2240

ST_SIGMAS = (1.0, 2.0, 4.0, 8.0, 16.0)
FFT_BAND_EDGES = (0.012, 0.025, 0.050, 0.095, 0.170, 0.280, 0.420)
LMIN_S2_IDX = 4
PTOT_IDX = 39
DIRS6 = ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1))
FULL13_MOVES = {
    1: (-2, 0, 0), 2: (-1, 0, 0), 3: (1, 0, 0), 4: (2, 0, 0),
    5: (0, -2, 0), 6: (0, -1, 0), 7: (0, 1, 0), 8: (0, 2, 0),
    9: (0, 0, -2), 10: (0, 0, -1), 11: (0, 0, 1), 12: (0, 0, 2),
}
AXIS_ACTIONS = {0: (1, 2, 3, 4), 1: (5, 6, 7, 8), 2: (9, 10, 11, 12)}


class SEMInterface(Protocol):
    """Exact microscope interface protocol from ``scripts/afas_rl_v2.py``."""

    def get_focus(self) -> tuple[float, float]: ...
    def set_focus_safe(self, coarse_dac: float, fine_dac: float) -> None: ...
    def get_stigmation(self) -> tuple[float, float]: ...
    def set_stigmation(self, stig_x_dac: float, stig_y_dac: float) -> None: ...
    def get_mag(self) -> float: ...


CONFIG = {
    "Z_STEP_DAC": None,
    "STIG_STEP_DAC": None,
    "STEP_DAC_MIN": 8.0,
    "STEP_DAC_MAX": 120.0,
    "MAX_STEPS_TO_TAKE": 25,
    "MAX_TIME_SEC": 120.0,
    "STIG_MAX_DAC": 2000.0,
    "FOCUS_MIN_DAC": 0.0,
    "FOCUS_MAX_DAC": 65535.0,
    "SETTLE_T_MIN": 0.15,
    "SETTLE_ALPHA": 0.005,
    "SETTLE_MAX": 2.0,
    "BUNDLE_DIR": _DEFAULT_BUNDLE,
    "ACTION_MODE": "jump",  # "jump" or "full13"
    "STOP_THRESH": 0.92,
    "VERBOSE": True,
}

_FOCUS_POW_A = 183.40371332855995
_FOCUS_POW_B = 0.6584962500721168
_STIG_POW_A = 156.13890309516043
_STIG_POW_B = 0.5584962500721166

_HANN_CACHE: dict[tuple[int, int], np.ndarray] = {}
_FFT_GEOM_CACHE: dict[tuple[int, int], dict] = {}
_POLAR_MASK_CACHE: dict[tuple[int, int], np.ndarray] = {}


def _hann2d(shape: tuple[int, int]) -> np.ndarray:
    w = _HANN_CACHE.get(shape)
    if w is None:
        w = np.outer(np.hanning(shape[0]), np.hanning(shape[1])).astype(np.float32)
        _HANN_CACHE[shape] = w
    return w


def _fft_geom(shape: tuple[int, int]) -> dict:
    g = _FFT_GEOM_CACHE.get(shape)
    if g is not None:
        return g
    h, w = shape
    win = _hann2d(shape)
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)[None, :]
    r = np.hypot(fx, fy)
    theta = np.arctan2(fy, fx)
    c2 = np.cos(2.0 * theta).astype(np.float64)
    s2 = np.sin(2.0 * theta).astype(np.float64)
    sym_w = np.full(r.shape, 2.0, dtype=np.float64)
    sym_w[:, 0] = 1.0
    if w % 2 == 0:
        sym_w[:, -1] = 1.0
    bands = []
    for lo, hi in zip(FFT_BAND_EDGES[:-1], FFT_BAND_EDGES[1:]):
        m = (r >= lo) & (r < hi)
        wm = sym_w[m]
        bands.append((m, wm, wm * c2[m], wm * s2[m], float(wm.sum())))
    noise_mask = r >= FFT_BAND_EDGES[-1]
    g = {"win": win, "bands": bands, "noise_mask": noise_mask}
    _FFT_GEOM_CACHE[shape] = g
    return g


def _polar_total_u8(img_u8: np.ndarray) -> float:
    """Exact replica of sem_fastgym.features polar_total (7x7 median + Hann + r in [6, 63])."""
    med = cv2.medianBlur(img_u8, 7).astype(np.float32)
    h, w = med.shape
    mask = _POLAR_MASK_CACHE.get((h, w))
    if mask is None:
        cy, cx = h // 2, w // 2
        Y, X = np.ogrid[:h, :w]
        r = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
        mask = (r >= 6.0) & (r <= 63.0)
        _POLAR_MASK_CACHE[(h, w)] = mask
    mag = np.abs(np.fft.fftshift(np.fft.fft2(med * _hann2d((h, w)))))
    return float(mag[mask].sum())


def extract_phys40_standalone(img_u8: np.ndarray) -> np.ndarray:
    """Bit-exact standalone 40-D physics descriptor (pure NumPy + OpenCV)."""
    if img_u8.dtype != np.uint8:
        img_u8 = np.clip(np.rint(img_u8), 0, 255).astype(np.uint8)
    out = np.empty(40, dtype=np.float32)
    f = img_u8.astype(np.float32)

    idx = 0
    for sigma in ST_SIGMAS:
        bl = cv2.GaussianBlur(f, (0, 0), sigma)
        gx = cv2.Sobel(bl, cv2.CV_32F, 1, 0, ksize=3).astype(np.float64)
        gy = cv2.Sobel(bl, cv2.CV_32F, 0, 1, ksize=3).astype(np.float64)
        a = float(np.mean(gx * gx))
        b = float(np.mean(gx * gy))
        c = float(np.mean(gy * gy))
        tr = a + c
        diff = a - c
        disc = float(np.hypot(diff, 2.0 * b))
        lmax = max(0.5 * (tr + disc), 1e-12)
        lmin = max(0.5 * (tr - disc), 1e-12)
        denom = max(tr, 1e-12)
        out[idx] = math.log(lmin)
        out[idx + 1] = math.log(lmax)
        out[idx + 2] = diff / denom
        out[idx + 3] = (2.0 * b) / denom
        idx += 4

    geom = _fft_geom(img_u8.shape)
    fw = (f - float(f.mean())) * geom["win"]
    P = np.abs(np.fft.rfft2(fw)).astype(np.float64) ** 2
    for m, wm, wmc2, wms2, wsum in geom["bands"]:
        Pm = P[m]
        ptot = float(np.dot(Pm, wm))
        pmean = max(ptot / max(wsum, 1.0), 1e-12)
        denom = max(ptot, 1e-12)
        out[idx] = math.log(pmean)
        out[idx + 1] = float(np.dot(Pm, wmc2) / denom)
        out[idx + 2] = float(np.dot(Pm, wms2) / denom)
        idx += 3

    noise_floor = float(np.median(P[geom["noise_mask"]]) / math.log(2.0))
    out[38] = math.log(max(noise_floor, 1e-12))
    out[39] = math.log(max(_polar_total_u8(img_u8), 1e-12))
    return out


def prepare_roi(img: np.ndarray, target_hw: tuple[int, int] = (388, 388)) -> np.ndarray:
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    th, tw = target_hw
    h, w = img.shape[:2]
    if h < th or w < tw:
        scale = max(th / float(h), tw / float(w))
        img = cv2.resize(img, (int(np.ceil(w * scale)), int(np.ceil(h * scale))), interpolation=cv2.INTER_CUBIC)
        h, w = img.shape[:2]
    top, left = (h - th) // 2, (w - tw) // 2
    crop = img[top:top + th, left:left + tw]
    if crop.dtype == np.uint16:
        crop = (crop // 256).astype(np.uint8)
    elif crop.dtype != np.uint8:
        crop = np.clip(np.rint(crop), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(crop)


def _fast_quad_step(positions: np.ndarray, lmin_vals: np.ndarray, best_pos: np.ndarray) -> tuple[np.ndarray, float]:
    if len(positions) < 4:
        return np.zeros(3, dtype=np.float32), 0.0
    X = positions.astype(np.float64) - best_pos.astype(np.float64)[None, :]
    v = lmin_vals.astype(np.float64)
    A = np.column_stack([
        np.ones(len(X)), X[:, 0], X[:, 1], X[:, 2],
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
    g, h = theta[1:4], theta[4:7]
    step = np.zeros(3, dtype=np.float32)
    for ax in range(3):
        if h[ax] > 0.02:
            step[ax] = float(np.clip(g[ax] / h[ax], -4.0, 4.0))
        elif abs(g[ax]) > 0.015:
            step[ax] = float(np.sign(g[ax]) * 2.0)
    return step, 1.0


def build_flat_obs(positions: list[tuple[int, int, int]], phys_list: list[np.ndarray]) -> np.ndarray:
    """Build single 2240-D float32 observation vector for single-input ONNX inference."""
    pos_all = np.asarray(positions, dtype=np.float32)
    p40_all = np.asarray(phys_list, dtype=np.float32)
    T = len(pos_all)
    lmin_all = p40_all[:, LMIN_S2_IDX]
    best_orig_idx = int(np.argmax(lmin_all))
    p_cur_full = tuple(int(v) for v in pos_all[-1])
    p_best_full = tuple(int(v) for v in pos_all[best_orig_idx])

    seen_lmin = {positions[k]: float(p40_all[k, LMIN_S2_IDX]) for k in range(T)}
    seen_ptot = {positions[k]: float(p40_all[k, PTOT_IDX]) for k in range(T)}

    ctx = np.zeros(CTX_DIM_V2, dtype=np.float32)
    best_lmin = float(p40_all[best_orig_idx, LMIN_S2_IDX])
    best_ptot = float(p40_all[best_orig_idx, PTOT_IDX])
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
    q_step, q_valid = _fast_quad_step(pos_all, lmin_all, pos_all[best_orig_idx])
    ctx[25:28] = q_step / 4.0
    ctx[28] = q_valid
    ctx[29:32] = np.clip((pos_all[-1] - pos_all[best_orig_idx]) / 5.0, -3.0, 3.0)

    if T > MAX_SEQ:
        keep_set = {0, best_orig_idx, T - 1}
        nb_targets = {(p_best_full[0] + d[0], p_best_full[1] + d[1], p_best_full[2] + d[2]) for d in DIRS6}
        for k in range(T - 1, -1, -1):
            if positions[k] in nb_targets and len(keep_set) < MAX_SEQ:
                keep_set.add(k)
        for k in range(T - 1, -1, -1):
            if len(keep_set) >= MAX_SEQ:
                break
            keep_set.add(k)
        keep = sorted(keep_set)
        pos = pos_all[keep]
        p40 = p40_all[keep]
        cur_local = len(keep) - 1
        best_local = keep.index(best_orig_idx)
    else:
        pos = pos_all
        p40 = p40_all
        cur_local = T - 1
        best_local = best_orig_idx

    L = len(pos)
    rel_p_cur = np.clip((pos - pos[cur_local:cur_local + 1]) / 5.0, -3.0, 3.0)
    rel_p_best = np.clip((pos - pos[best_local:best_local + 1]) / 5.0, -3.0, 3.0)
    diff_cur = np.clip(p40 - p40[cur_local:cur_local + 1], -6.0, 6.0)
    diff_best = np.clip(p40 - p40[best_local:best_local + 1], -6.0, 6.0)
    roles = np.zeros((L, 5), dtype=np.float32)
    roles[cur_local, 0] = 1.0
    roles[best_local, 1] = 1.0
    roles[0, 2] = 1.0
    roles[:, 3] = np.linspace(0.0, 1.0, L, dtype=np.float32) if L > 1 else 1.0
    roles[:, 4] = math.log1p(T) / 4.0

    feats = np.concatenate([rel_p_cur, rel_p_best, diff_cur, diff_best, roles], axis=1).astype(np.float32)
    tokens = np.zeros((MAX_SEQ, TOKEN_DIM_V2), dtype=np.float32)
    mask = np.zeros((MAX_SEQ,), dtype=np.float32)
    tokens[:L] = feats
    mask[:L] = 1.0
    return np.concatenate([tokens.reshape(-1), mask, ctx], axis=0).astype(np.float32)


class PhysV2ONNXPolicy:
    """Exported ONNX PhysTrajTransformerV2 policy (CPUExecutionProvider, zero PyTorch)."""

    def __init__(self, bundle_dir: str | os.PathLike | None = None) -> None:
        bundle = os.path.abspath(bundle_dir or CONFIG["BUNDLE_DIR"])
        meta_path = os.path.join(bundle, "deploy_meta.json")
        onnx_path = os.path.join(bundle, "policy.onnx")
        for p in (meta_path, onnx_path):
            if not os.path.isfile(p):
                raise FileNotFoundError(f"deployment bundle missing {p}")
        with open(meta_path, "r", encoding="utf-8") as fh:
            self.meta = json.load(fh)
        self.bundle_dir = bundle
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 1
        sess_opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(onnx_path, sess_options=sess_opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.image_hw = tuple(self.meta.get("expected_image_shape", [388, 388]))

    def infer(self, flat_obs: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
        outs = self.session.run(None, {self.input_name: flat_obs.reshape(1, -1).astype(np.float32)})
        delta_best = outs[0][0]
        std_best = np.exp(outs[1][0])
        stop_logits = outs[2][0]
        p_cur = float(1.0 / (1.0 + math.exp(-float(stop_logits[0]))))
        p_best = float(1.0 / (1.0 + math.exp(-float(stop_logits[1]))))
        return delta_best, std_best, p_cur, p_best

    def select_target(
        self,
        positions: list[tuple[int, int, int]],
        phys_list: list[np.ndarray],
        blocked: set[tuple[int, int, int]],
        steps_remaining: int,
        *,
        mode: str = "jump",
        stop_thresh: float = 0.92,
    ) -> tuple[str, tuple[int, int, int] | None]:
        flat_obs = build_flat_obs(positions, phys_list)
        delta_best, std_best, p_cur, p_best = self.infer(flat_obs)
        cur_pos = positions[-1]
        best_idx = int(np.argmax([p[LMIN_S2_IDX] for p in phys_list]))
        best_pos = positions[best_idx]
        best_val = float(phys_list[best_idx][LMIN_S2_IDX])
        val_map = {positions[i]: float(phys_list[i][LMIN_S2_IDX]) for i in range(len(positions))}
        visited = set(positions) | blocked

        if steps_remaining <= 0:
            return "stop", None

        # Match the evaluation policy before confidence or neighbor checks.
        # One remaining single-axis acquisition cannot complete a partial return.
        if mode == "full13" and steps_remaining == 1:
            back = tuple(a - b for a, b in zip(best_pos, cur_pos))
            if back != (0, 0, 0) and back in FULL13_MOVES.values():
                return "move", best_pos
            return "stop", None

        unvis_nbs = []
        for ax in (0, 1, 2):
            for sgn in (-1, 1):
                c = list(best_pos); c[ax] += sgn
                t = tuple(c)
                if t not in visited:
                    unvis_nbs.append((ax, sgn, t))
        n_nb_done = 6 - len(unvis_nbs)

        target: tuple[int, int, int] | None = None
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
                            diag[ax] = 1; n_asym += 1
                        elif dn < 0.25 * dp:
                            diag[ax] = -1; n_asym += 1
                if n_asym >= 2:
                    cand = (best_pos[0] + diag[0], best_pos[1] + diag[1], best_pos[2] + diag[2])
                    if cand not in visited:
                        target = cand
            if target is None:
                if cur_pos == best_pos:
                    return "stop", None
                target = best_pos
        elif n_nb_done >= 3 and p_best >= stop_thresh and float(np.max(np.abs(delta_best))) < 0.45:
            if cur_pos == best_pos:
                return "stop", None
            target = best_pos
        elif steps_remaining == 1:
            if cur_pos != best_pos:
                return "move", best_pos
            return "stop", None
        elif len(set(positions)) == 1:
            for dz in (1, -1):
                t = (cur_pos[0] + dz, cur_pos[1], cur_pos[2])
                if t not in blocked:
                    target = t
                    break
        else:
            step_vec = [int(np.clip(int(round(float(delta_best[a]))), -3, 3)) for a in range(3)]
            pred_target = (best_pos[0] + step_vec[0], best_pos[1] + step_vec[1], best_pos[2] + step_vec[2])
            if n_nb_done < 4 and pred_target not in visited:
                target = pred_target
            else:
                for ax in np.argsort(-std_best):
                    ax = int(ax)
                    pref_sign = 1 if delta_best[ax] >= 0 else -1
                    for sgn in (pref_sign, -pref_sign):
                        c = list(best_pos); c[ax] += sgn
                        t = tuple(c)
                        if t not in visited:
                            target = t
                            break
                    if target is not None:
                        break
                if target is None:
                    if cur_pos == best_pos:
                        return "stop", None
                    target = best_pos

        if target is None or target == cur_pos:
            return "stop", None
        if mode == "jump":
            return "move", target

        # Convert target into single-axis full13 move
        diff = [target[a] - cur_pos[a] for a in range(3)]
        axes_sorted = sorted([a for a in range(3) if diff[a] != 0], key=lambda a: -abs(diff[a]))
        candidates = []
        for ax in axes_sorted:
            d = diff[ax]
            nc, nf, pf, pc = AXIS_ACTIONS[ax]
            step_a = (pc if d >= 2 else pf) if d > 0 else (nc if d <= -2 else nf)
            mv = FULL13_MOVES[step_a]
            nxt = (cur_pos[0] + mv[0], cur_pos[1] + mv[1], cur_pos[2] + mv[2])
            if nxt not in blocked:
                candidates.append(nxt)
            if abs(d) >= 2:
                fine_a = pf if d > 0 else nf
                mvf = FULL13_MOVES[fine_a]
                nxtf = (cur_pos[0] + mvf[0], cur_pos[1] + mvf[1], cur_pos[2] + mvf[2])
                if nxtf not in blocked:
                    candidates.append(nxtf)
        if not candidates:
            return "stop", None
        if target == best_pos:
            return "move", candidates[0]
        for nxt in candidates:
            if nxt not in visited:
                return "move", nxt
        return "move", candidates[0]


def resolve_step_dac(mag: float | None) -> tuple[float, float]:
    m_val = float(mag) if mag is not None and float(mag) > 0 else 25000.0
    m_kx = m_val / 1000.0
    lo, hi = float(CONFIG["STEP_DAC_MIN"]), float(CONFIG["STEP_DAC_MAX"])
    z_dac = float(CONFIG["Z_STEP_DAC"]) if CONFIG["Z_STEP_DAC"] is not None else float(np.clip(_FOCUS_POW_A * (m_kx ** (-_FOCUS_POW_B)), lo, hi))
    s_dac = float(CONFIG["STIG_STEP_DAC"]) if CONFIG["STIG_STEP_DAC"] is not None else float(np.clip(_STIG_POW_A * (m_kx ** (-_STIG_POW_B)), lo, hi))
    return max(z_dac, 1.0), max(s_dac, 1.0)


def run_rl_pipeline(
    sem: SEMInterface,
    roi_coords=None,
    *,
    grab_image_fn: Callable[[object], np.ndarray],
    bundle_dir: str | os.PathLike | None = None,
    mag: float | None = None,
    policy: PhysV2ONNXPolicy | None = None,
    stats: dict | None = None,
) -> tuple[float, float, float]:
    """Drop-in replacement for ``scripts/afas_rl_v2.py::run_rl_pipeline``."""
    if policy is None:
        policy = PhysV2ONNXPolicy(bundle_dir or CONFIG["BUNDLE_DIR"])
    cur_z, cur_f = sem.get_focus()
    cur_sx, cur_sy = sem.get_stigmation()
    if mag is None:
        try:
            mag = float(sem.get_mag())
        except Exception:
            mag = 25000.0
    z_dac, s_dac = resolve_step_dac(mag)
    start_state = (cur_z, cur_sx, cur_sy)
    t_start = time.time()

    rel_pos = (0, 0, 0)
    positions: list[tuple[int, int, int]] = []
    phys_list: list[np.ndarray] = []
    blocked: set[tuple[int, int, int]] = set()
    max_steps = int(CONFIG["MAX_STEPS_TO_TAKE"])
    mode = str(CONFIG["ACTION_MODE"])
    stop_reason = "max_steps"
    moves = 0

    for step in range(max_steps):
        if time.time() - t_start >= CONFIG["MAX_TIME_SEC"]:
            stop_reason = "timeout"
            break
        raw = grab_image_fn(roi_coords)
        img = prepare_roi(raw, policy.image_hw)
        p40 = extract_phys40_standalone(img)
        if not positions or rel_pos != positions[-1]:
            positions.append(rel_pos)
            phys_list.append(p40)
        rem = max_steps - (step + 1)
        kind, target = policy.select_target(
            positions, phys_list, blocked, rem, mode=mode, stop_thresh=float(CONFIG["STOP_THRESH"])
        )
        if kind == "stop" or target is None:
            stop_reason = "agent_stop"
            break
        dz, dx, dy = target[0] - rel_pos[0], target[1] - rel_pos[1], target[2] - rel_pos[2]
        if dz != 0:
            new_z = float(np.clip(cur_z + dz * z_dac, CONFIG["FOCUS_MIN_DAC"], CONFIG["FOCUS_MAX_DAC"]))
            sem.set_focus_safe(new_z, cur_f)
            cur_z = new_z
        if dx != 0 or dy != 0:
            new_sx = float(np.clip(cur_sx + dx * s_dac, -CONFIG["STIG_MAX_DAC"], CONFIG["STIG_MAX_DAC"]))
            new_sy = float(np.clip(cur_sy + dy * s_dac, -CONFIG["STIG_MAX_DAC"], CONFIG["STIG_MAX_DAC"]))
            sem.set_stigmation(new_sx, new_sy)
            cur_sx, cur_sy = new_sx, new_sy
        new_rel = (
            int(round((cur_z - start_state[0]) / z_dac)),
            int(round((cur_sx - start_state[1]) / s_dac)),
            int(round((cur_sy - start_state[2]) / s_dac)),
        )
        if new_rel == rel_pos:
            blocked.add(target)
        else:
            rel_pos = new_rel
        moves += 1

    if stats is not None:
        stats.update({
            "stop_reason": stop_reason,
            "moves": moves,
            "elapsed_sec": round(time.time() - t_start, 3),
            "mag": mag,
            "z_step_dac": round(z_dac, 2),
            "stig_step_dac": round(s_dac, 2),
            "start_z": start_state[0], "start_sx": start_state[1], "start_sy": start_state[2],
            "final_z": cur_z, "final_sx": cur_sx, "final_sy": cur_sy,
        })
    return cur_z, cur_sx, cur_sy


def self_check(bundle_dir: str | os.PathLike | None = None) -> int:
    policy = PhysV2ONNXPolicy(bundle_dir or CONFIG["BUNDLE_DIR"])
    h, w = policy.image_hw
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:h, :w]
    sharp = np.clip(
        128.0 + 45.0 * np.sin(0.22 * xx) * np.cos(0.19 * yy) + 25.0 * np.sin(0.41 * xx + 0.37 * yy)
        + rng.normal(0.0, 6.0, size=(h, w)), 0, 255
    ).astype(np.uint8)
    frames = [cv2.GaussianBlur(sharp, (15, 15), 4.0), cv2.GaussianBlur(sharp, (9, 9), 2.0), sharp]
    positions = [(0, 0, 0), (1, 0, 0), (2, 0, 0)]
    phys_list = [extract_phys40_standalone(prepare_roi(im, (h, w))) for im in frames]
    flat = build_flat_obs(positions, phys_list)
    assert flat.shape == (FLAT_OBS_DIM,) and np.all(np.isfinite(flat))
    d, sd, pc, pb = policy.infer(flat)
    print(f"Bundle    : {policy.bundle_dir}")
    print(f"Obs dim   : {FLAT_OBS_DIM} (MAX_SEQ={MAX_SEQ}, TOKEN_DIM={TOKEN_DIM_V2}, CTX_DIM={CTX_DIM_V2})")
    print(f"Outputs   : delta={np.round(d, 3).tolist()} std={np.round(sd, 3).tolist()} P_cur={pc:.3f} P_best={pb:.3f}")
    print("SELF-CHECK OK")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Drop-in ONNX SEM-FASTGym PhysTrajTransformerV2 controller")
    p.add_argument("--bundle", type=str, default=None)
    p.add_argument("--self-check", action="store_true")
    args = p.parse_args(argv)
    if args.self_check:
        return self_check(args.bundle)
    p.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
