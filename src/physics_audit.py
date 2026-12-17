"""Fast parallel physics & sharpness landscape audit across all 40 SEM-FASTGym V1.0 volumes."""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

REPO = Path(os.environ.get("SEM_FASTGYM_REPO", Path(__file__).resolve().parents[1] / "SEM-FASTGym"))
sys.path.insert(0, str(REPO))

from sem_fastgym.features import DEFAULT_POLAR_CONFIG, fft_polar_features  # noqa: E402
from sem_fastgym.oob_synth import GridImages  # noqa: E402


_FFT_CACHE: dict[tuple[int, int], dict] = {}


def _fft_geom(shape: tuple[int, int]) -> dict:
    g = _FFT_CACHE.get(shape)
    if g is not None:
        return g
    h, w = shape
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)[None, :]
    r = np.hypot(fx, fy)
    theta = np.arctan2(fy, fx)
    c2 = np.cos(2.0 * theta).astype(np.float32)
    s2 = np.sin(2.0 * theta).astype(np.float32)
    # 6 radial frequency bands (cycles/pixel): from very low to high + noise band
    edges = [0.015, 0.035, 0.070, 0.125, 0.200, 0.300, 0.420]
    masks = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (r >= lo) & (r < hi)
        masks.append(m)
    noise_mask = r >= 0.420
    g = {
        "win": win,
        "masks": masks,
        "noise_mask": noise_mask,
        "c2": c2,
        "s2": s2,
        "fx2_p_fy2": (fx**2 + fy**2).astype(np.float32),
        "fx2_m_fy2": (fx**2 - fy**2).astype(np.float32),
        "2fxfy": (2.0 * fx * fy).astype(np.float32),
    }
    _FFT_CACHE[shape] = g
    return g


def extract_rich_physics(img_u8: np.ndarray) -> dict[str, np.ndarray | float]:
    """Compute classical, repo-default, and physics-grounded spectral/tensor features."""
    # Repo default (steer_lmin_s2, polar_total)
    repo_f = fft_polar_features(img_u8, polar=DEFAULT_POLAR_CONFIG)
    f = img_u8.astype(np.float32)
    mean = float(f.mean())
    var = float(f.var())
    normvar = var / max(mean, 1.0)

    # Tenengrad, Laplacian, Brenner
    gx0 = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
    gy0 = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    tenengrad = float(np.mean(gx0 * gx0 + gy0 * gy0))
    lap = cv2.Laplacian(f, cv2.CV_32F, ksize=3)
    laplacian = float(lap.var())
    brenner = float(np.mean((f[:, 2:] - f[:, :-2]) ** 2))

    # Multi-scale structure tensors (sigma = 1.0, 2.0, 4.0)
    st_feats = []
    for sigma in (1.0, 2.0, 4.0):
        bl = cv2.GaussianBlur(f, (0, 0), sigma)
        gx = cv2.Sobel(bl, cv2.CV_32F, 1, 0, ksize=3).astype(np.float64)
        gy = cv2.Sobel(bl, cv2.CV_32F, 0, 1, ksize=3).astype(np.float64)
        a = float(np.mean(gx * gx))
        b = float(np.mean(gx * gy))
        c = float(np.mean(gy * gy))
        tr = a + c
        diff = a - c
        disc = float(np.hypot(diff, 2.0 * b))
        lmax = 0.5 * (tr + disc)
        lmin = max(0.5 * (tr - disc), 1e-12)
        # Normalized anisotropy components (a-c)/(a+c) and 2b/(a+c)
        aniso_c = diff / max(tr, 1e-12)
        aniso_s = (2.0 * b) / max(tr, 1e-12)
        st_feats.extend([np.log(lmin), np.log(max(lmax, 1e-12)), aniso_c, aniso_s])

    # 2D FFT multi-band power + angular anisotropy (cos 2theta, sin 2theta)
    geom = _fft_geom(img_u8.shape)
    fw = (f - mean) * geom["win"]
    P = np.abs(np.fft.rfft2(fw)) ** 2
    noise_floor = float(np.median(P[geom["noise_mask"]]) / np.log(2.0))
    log_noise = float(np.log(max(noise_floor, 1e-12)))

    band_log_p = []
    band_log_p_net = []
    band_c2 = []
    band_s2 = []
    for m in geom["masks"]:
        Pm = P[m]
        p_mean = float(np.mean(Pm))
        p_net = max(p_mean - noise_floor, 1e-6 * max(noise_floor, 1.0))
        log_pm = np.log(np.maximum(Pm, 1e-12))
        band_log_p.append(float(np.log(max(p_mean, 1e-12))))
        band_log_p_net.append(float(np.log(p_net)))
        # Anisotropy of log-power spectrum in this radial band (directly proportional to alpha_1, alpha_2!)
        c2m = geom["c2"][m]
        s2m = geom["s2"][m]
        band_c2.append(float(2.0 * np.mean(log_pm * c2m)))
        band_s2.append(float(2.0 * np.mean(log_pm * s2m)))

    return {
        "steer_lmin_s2": float(repo_f[0]),
        "polar_total": float(repo_f[1]),
        "var": var,
        "normvar": normvar,
        "tenengrad": tenengrad,
        "laplacian": laplacian,
        "brenner": brenner,
        "log_noise": log_noise,
        "st": np.array(st_feats, dtype=np.float32),
        "band_log_p": np.array(band_log_p, dtype=np.float32),
        "band_log_p_net": np.array(band_log_p_net, dtype=np.float32),
        "band_c2": np.array(band_c2, dtype=np.float32),
        "band_s2": np.array(band_s2, dtype=np.float32),
    }


def process_volume(vid: str) -> dict:
    cv2.setNumThreads(1)
    root = REPO / "data" / "sem_fastgym_v1"
    gi = GridImages(root, vid, cache_size=2000)
    nz, nx, ny = gi.size
    hz, hx, hy = gi.half
    scalars = {
        k: np.zeros((nz, nx, ny), dtype=np.float64)
        for k in ("steer_lmin_s2", "polar_total", "normvar", "tenengrad", "laplacian", "brenner", "fft_net_mid")
    }
    c2_arr = np.zeros((nz, nx, ny, 6), dtype=np.float32)
    s2_arr = np.zeros((nz, nx, ny, 6), dtype=np.float32)
    bp_arr = np.zeros((nz, nx, ny, 6), dtype=np.float32)
    bpn_arr = np.zeros((nz, nx, ny, 6), dtype=np.float32)
    st_arr = np.zeros((nz, nx, ny, 12), dtype=np.float32)

    for oz, ox, oy in gi.offsets():
        iz, ix, iy = oz + hz, ox + hx, oy + hy
        res = extract_rich_physics(gi.image((oz, ox, oy)))
        for k in ("steer_lmin_s2", "polar_total", "normvar", "tenengrad", "laplacian", "brenner"):
            scalars[k][iz, ix, iy] = res[k]
        # Sum of noise-subtracted log-power across mid-high bands 1..4
        scalars["fft_net_mid"][iz, ix, iy] = float(np.sum(res["band_log_p_net"][1:5]))
        c2_arr[iz, ix, iy] = res["band_c2"]
        s2_arr[iz, ix, iy] = res["band_s2"]
        bp_arr[iz, ix, iy] = res["band_log_p"]
        bpn_arr[iz, ix, iy] = res["band_log_p_net"]
        st_arr[iz, ix, iy] = res["st"]

    # Check global argmax distance to center (hz, hx, hy) for each metric
    center = (hz, hx, hy)
    summary = {"volume_id": vid, "shape": [nz, nx, ny], "metrics": {}}
    for k, arr in scalars.items():
        argmax = tuple(int(v) for v in np.unravel_index(np.argmax(arr), arr.shape))
        dist = sum(abs(a - b) for a, b in zip(argmax, center))
        # Check if center is strict 6-neighbor local max
        cval = arr[center]
        nb_max = max(
            arr[center[0] + dz, center[1] + dx, center[2] + dy]
            for dz, dx, dy in [(-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)]
        )
        # Count total 6-neighbor local maxima in interior
        n_lmax = 0
        for iz in range(nz):
            for ix in range(nx):
                for iy in range(ny):
                    v = arr[iz, ix, iy]
                    is_max = True
                    for dz, dx, dy in [(-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)]:
                        jz, jx, jy = iz + dz, ix + dx, iy + dy
                        if 0 <= jz < nz and 0 <= jx < nx and 0 <= jy < ny and arr[jz, jx, jy] > v:
                            is_max = False
                            break
                    if is_max:
                        n_lmax += 1
        summary["metrics"][k] = {
            "argmax_offset": [argmax[0] - hz, argmax[1] - hx, argmax[2] - hy],
            "argmax_l1": dist,
            "center_is_local_max": bool(cval >= nb_max),
            "n_local_maxima": n_lmax,
        }

    # Check Z-differential anisotropy correlation with (x, y)!
    # For every (iz, ix, iy) with iz+1 < nz, compute dc2 = c2[iz+1] - c2[iz], ds2 = s2[iz+1] - s2[iz]
    # Use band 2 (mid-freq 0.07..0.125) and check linear R^2 predicting (ox, oy) from (dc2, ds2)
    dc2 = (c2_arr[1:, :, :, 2] - c2_arr[:-1, :, :, 2]).reshape(-1)
    ds2 = (s2_arr[1:, :, :, 2] - s2_arr[:-1, :, :, 2]).reshape(-1)
    OX = np.broadcast_to(np.arange(-hx, hx + 1)[None, :, None], (nz - 1, nx, ny)).reshape(-1)
    OY = np.broadcast_to(np.arange(-hy, hy + 1)[None, None, :], (nz - 1, nx, ny)).reshape(-1)
    X_des = np.column_stack([dc2, ds2, np.ones_like(dc2)])
    bx, *_ = np.linalg.lstsq(X_des, OX, rcond=None)
    by, *_ = np.linalg.lstsq(X_des, OY, rcond=None)
    r2_x = 1.0 - float(np.var(OX - X_des @ bx) / max(np.var(OX), 1e-12))
    r2_y = 1.0 - float(np.var(OY - X_des @ by) / max(np.var(OY), 1e-12))
    summary["dz_aniso_r2"] = {"r2_x": round(r2_x, 4), "r2_y": round(r2_y, 4)}
    return summary


def main():
    t0 = time.time()
    vids = sorted(p.name for p in (REPO / "data" / "sem_fastgym_v1").iterdir() if p.is_dir() and p.name.startswith("vol_"))
    with ProcessPoolExecutor(max_workers=40) as ex:
        results = list(ex.map(process_volume, vids))
    elapsed = time.time() - t0
    print(f"Audited {len(results)} volumes in {elapsed:.1f}s\n")

    metric_names = ["steer_lmin_s2", "polar_total", "normvar", "tenengrad", "laplacian", "brenner", "fft_net_mid"]
    print(f"{'Metric':<15} {'Exact(d=0)':>11} {'Within1':>9} {'MeanL1':>8} {'CenterLocMax':>13} {'Mean#LocMax':>12}")
    for m in metric_names:
        d0 = sum(1 for r in results if r["metrics"][m]["argmax_l1"] == 0)
        d1 = sum(1 for r in results if r["metrics"][m]["argmax_l1"] <= 1)
        ml1 = np.mean([r["metrics"][m]["argmax_l1"] for r in results])
        clm = sum(1 for r in results if r["metrics"][m]["center_is_local_max"])
        nlm = np.mean([r["metrics"][m]["n_local_maxima"] for r in results])
        print(f"{m:<15} {d0:>7}/40   {d1:>5}/40  {ml1:>8.2f} {clm:>9}/40   {nlm:>11.2f}")

    r2x = [r["dz_aniso_r2"]["r2_x"] for r in results]
    r2y = [r["dz_aniso_r2"]["r2_y"] for r in results]
    print(f"\nSingle-dz-step FFT anisotropy -> (x, y) R^2 across 40 vols: median R2_x={np.median(r2x):.3f}, median R2_y={np.median(r2y):.3f}")
    print("\nHard volumes (where steer_lmin_s2 argmax_l1 > 0 OR polar_total argmax_l1 > 0):")
    for r in results:
        ml = r["metrics"]["steer_lmin_s2"]["argmax_l1"]
        mp = r["metrics"]["polar_total"]["argmax_l1"]
        mf = r["metrics"]["fft_net_mid"]["argmax_l1"]
        if ml > 0 or mp > 0 or mf > 0:
            print(
                f"  {r['volume_id']}: lmin={r['metrics']['steer_lmin_s2']['argmax_offset']} "
                f"ptot={r['metrics']['polar_total']['argmax_offset']} "
                f"fft_net={r['metrics']['fft_net_mid']['argmax_offset']} "
                f"r2=({r['dz_aniso_r2']['r2_x']:.2f},{r['dz_aniso_r2']['r2_y']:.2f})"
            )

    out_path = Path(__file__).resolve().parents[1] / "results" / "physics_audit.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
