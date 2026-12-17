"""Physics-grounded multi-scale structure tensor & 2D FFT descriptors for SEM-FASTGym.

Pure NumPy + OpenCV implementation (zero PyTorch dependency) so the exact same
feature extractor runs during training, fast cached evaluation, live SEMSimulator
verification, and ONNX deployment inside ``afas_rl_v2.py``.
"""

from __future__ import annotations

import cv2
import numpy as np

from sem_fastgym.features import DEFAULT_POLAR_CONFIG, fft_polar_features

ST_SIGMAS: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 16.0)
FFT_BAND_EDGES: tuple[float, ...] = (0.012, 0.025, 0.050, 0.095, 0.170, 0.280, 0.420)
PHYS40_DIM = 40

_FFT_GEOM_CACHE: dict[tuple[int, int], dict] = {}


def _fft_geom(shape: tuple[int, int]) -> dict:
    g = _FFT_GEOM_CACHE.get(shape)
    if g is not None:
        return g
    h, w = shape
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)[None, :]
    r = np.hypot(fx, fy)
    theta = np.arctan2(fy, fx)
    c2 = np.cos(2.0 * theta).astype(np.float64)
    s2 = np.sin(2.0 * theta).astype(np.float64)
    # Weight non-DC / non-Nyquist interior columns by 2 to match full 2D FFT symmetry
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


def extract_phys40(img_u8: np.ndarray, *, polar_total: float | None = None) -> np.ndarray:
    """Extract 40-D shift-invariant multi-scale physics descriptor from a grayscale uint8 image.

    Layout (40 floats):
      * [0:20]  5 scales (sigma = 1, 2, 4, 8, 16) x (log_lmin, log_lmax, aniso_c, aniso_s)
      * [20:38] 6 FFT radial bands x (log_power, power_aniso_c2, power_aniso_s2)
      * [38]    log_noise_floor (r >= 0.42 cycles/px)
      * [39]    log_polar_total (exact repo mid-band FFT magnitude after 7x7 median filter)
    """
    if img_u8.dtype != np.uint8:
        img_u8 = np.clip(np.rint(img_u8), 0, 255).astype(np.uint8)
    out = np.empty(PHYS40_DIM, dtype=np.float32)
    f = img_u8.astype(np.float32)

    # 1. Multi-scale structure tensors (sigma = 1, 2, 4, 8, 16)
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
        out[idx] = np.log(lmin)
        out[idx + 1] = np.log(lmax)
        out[idx + 2] = diff / denom
        out[idx + 3] = (2.0 * b) / denom
        idx += 4

    # 2. Multi-band 2D FFT radial power & power-weighted angular anisotropy
    geom = _fft_geom(img_u8.shape)
    fw = (f - float(f.mean())) * geom["win"]
    P = np.abs(np.fft.rfft2(fw)).astype(np.float64) ** 2
    for m, wm, wmc2, wms2, wsum in geom["bands"]:
        Pm = P[m]
        ptot = float(np.dot(Pm, wm))
        pmean = max(ptot / max(wsum, 1.0), 1e-12)
        denom = max(ptot, 1e-12)
        out[idx] = np.log(pmean)
        out[idx + 1] = float(np.dot(Pm, wmc2) / denom)
        out[idx + 2] = float(np.dot(Pm, wms2) / denom)
        idx += 3

    noise_floor = float(np.median(P[geom["noise_mask"]]) / np.log(2.0))
    out[38] = np.log(max(noise_floor, 1e-12))

    if polar_total is None:
        polar_total = float(fft_polar_features(img_u8, polar=DEFAULT_POLAR_CONFIG)[1])
    out[39] = np.log(max(float(polar_total), 1e-12))
    return out


def extract_all_frame_features(img_u8: np.ndarray) -> dict[str, np.ndarray | float]:
    """Compute repo features, classical sharpness measures, and phys40 for one micrograph."""
    repo = fft_polar_features(img_u8, polar=DEFAULT_POLAR_CONFIG)
    f64 = img_u8.astype(np.float64)
    mean = float(f64.mean())
    var = float(f64.var())
    normvar = var / max(mean, 1e-9) ** 2
    gx = cv2.Sobel(f64, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(f64, cv2.CV_64F, 0, 1, ksize=3)
    tenengrad = float(np.mean(gx * gx + gy * gy))
    laplacian = float(cv2.Laplacian(f64, cv2.CV_64F, ksize=3).var())
    brenner = float(np.mean((f64[:, 2:] - f64[:, :-2]) ** 2))
    var_med3 = float(cv2.medianBlur(img_u8, 3).astype(np.float64).var())

    # Mid-pass FFT power (matches baselines/tables.py)
    img_m7 = cv2.medianBlur(img_u8, 7)
    psd = np.abs(np.fft.fftshift(np.fft.fft2(img_m7.astype(np.float32)))) ** 2
    h, w = psd.shape
    cy, cx = h // 2, w // 2
    Y, X = np.ogrid[:h, :w]
    r2 = (X - cx) ** 2 + (Y - cy) ** 2
    fft_midpass = float(np.sum(psd[(r2 >= 36) & (r2 <= 8100)]))

    phys40 = extract_phys40(img_u8, polar_total=float(repo[1]))
    return {
        "repo": repo.astype(np.float64),
        "phys40": phys40,
        "variance": var,
        "normvar": normvar,
        "tenengrad": tenengrad,
        "laplacian": laplacian,
        "brenner": brenner,
        "variance_med3": var_med3,
        "fft_midpass": fft_midpass,
    }
