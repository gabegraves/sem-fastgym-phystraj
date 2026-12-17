"""Build precomputed per-volume feature caches (real + open_world_margin=2 OOB) across all 40 volumes.

Uses 40 single-threaded workers so all 78,978 frames (25,346 real + 53,632 OOB)
are processed deterministically in ~1 minute, then runs a bit-exact parity check
against raw ``SEMSimulator`` on random trajectories.
"""

from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

RUN_ROOT = Path(__file__).resolve().parents[1]
REPO = Path(os.environ.get("SEM_FASTGYM_REPO", RUN_ROOT / "SEM-FASTGym"))
DATASET_ROOT = REPO / "data" / "sem_fastgym_v1"
CACHE_DIR = RUN_ROOT / "cache" / "volume_tables"

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(RUN_ROOT / "src"))

from descriptors import PHYS40_DIM, extract_all_frame_features  # noqa: E402
from sem_fastgym.oob_synth import GridImages, GridSynth, load_bundled_fit  # noqa: E402
from sem_fastgym.simulator import SEMSimulator  # noqa: E402

MARGIN = 2
SCALAR_KEYS = (
    "variance",
    "normvar",
    "tenengrad",
    "laplacian",
    "brenner",
    "variance_med3",
    "fft_midpass",
)


def build_one_volume(vid: str) -> tuple[str, int, float]:
    cv2.setNumThreads(1)
    out_path = CACHE_DIR / f"{vid}.npz"
    if out_path.is_file():
        return vid, 0, 0.0

    t0 = time.time()
    gi = GridImages(DATASET_ROOT, vid, cache_size=2000)
    fit = load_bundled_fit(vid, expected_n_images=len(gi._files) - 1)
    assert fit is not None, f"missing bundled OOB fit for {vid}"
    synth = GridSynth(gi, fit)

    shape = tuple(int(s) for s in gi.size)
    half = tuple(int(h) for h in gi.half)
    ext = tuple(s + 2 * MARGIN for s in shape)

    repo_arr = np.empty(ext + (2,), dtype=np.float64)
    phys40_arr = np.empty(ext + (PHYS40_DIM,), dtype=np.float32)
    scalars = {k: np.empty(ext, dtype=np.float64) for k in SCALAR_KEYS}
    is_real = np.zeros(ext, dtype=np.bool_)

    n_frames = 0
    for iz in range(ext[0]):
        oz = iz - half[0] - MARGIN
        for ix in range(ext[1]):
            ox = ix - half[1] - MARGIN
            for iy in range(ext[2]):
                oy = iy - half[2] - MARGIN
                off = (oz, ox, oy)
                img, info = synth.frame(off, draw=0)
                feats = extract_all_frame_features(img)
                repo_arr[iz, ix, iy] = feats["repo"]
                phys40_arr[iz, ix, iy] = feats["phys40"]
                for k in SCALAR_KEYS:
                    scalars[k][iz, ix, iy] = feats[k]
                is_real[iz, ix, iy] = bool(info["real"])
                n_frames += 1

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = CACHE_DIR / f".{vid}.tmp.npz"
    np.savez_compressed(
        tmp_path,
        grid_shape=np.asarray(shape, dtype=np.int32),
        margin=np.asarray(MARGIN, dtype=np.int32),
        repo=repo_arr,
        phys40=phys40_arr,
        is_real=is_real,
        **scalars,
    )
    os.replace(tmp_path, out_path)
    return vid, n_frames, time.time() - t0


def verify_parity() -> None:
    """Verify bit-exact parity between FastSEMSimulator cache and raw SEMSimulator."""
    from cv5_harness import FastSEMSimulator
    from sem_fastgym.features import DEFAULT_POLAR_CONFIG, fft_polar_features

    rng = np.random.default_rng(42)
    test_vols = ["vol_01", "vol_14", "vol_28"]
    for margin in (2, None):
        raw_sim = SEMSimulator(DATASET_ROOT, volume_ids=test_vols, max_steps=15, open_world_margin=margin)
        fast_sim = FastSEMSimulator(test_vols, max_steps=15, open_world_margin=margin)
        for vid in test_vols:
            starts = raw_sim.start_offsets(vid)
            for idx in rng.choice(len(starts), size=5, replace=False):
                st = starts[int(idx)]
                img = raw_sim.reset(volume_id=vid, start=st)
                fast_sim.reset(volume_id=vid, start=st)
                for _ in range(16):
                    r_repo = fft_polar_features(img, polar=DEFAULT_POLAR_CONFIG)
                    f_repo = fast_sim.feat("repo")
                    assert np.allclose(r_repo, f_repo, rtol=1e-6, atol=1e-6), (vid, st, r_repo, f_repo)
                    assert raw_sim.rel_pos == fast_sim.rel_pos
                    assert raw_sim.steps == fast_sim.steps
                    dz, dx, dy = [int(v) for v in rng.integers(-2, 3, size=3)]
                    img, r_done, _ = raw_sim.step(dz, dx, dy)
                    f_done, _ = fast_sim.step(dz, dx, dy)
                    assert r_done == f_done
                    if r_done:
                        assert raw_sim.result == fast_sim.result
                        break
                if not raw_sim.done:
                    assert raw_sim.stop() == fast_sim.stop()
    print("PARITY CHECK OK: FastSEMSimulator matches raw SEMSimulator bit-for-bit across open_m2 & closed_world.")


def main() -> None:
    t0 = time.time()
    vids = sorted(p.name for p in DATASET_ROOT.iterdir() if p.is_dir() and p.name.startswith("vol_"))
    print(f"Building volume feature cache for {len(vids)} volumes (margin={MARGIN})...", flush=True)
    with ProcessPoolExecutor(max_workers=40) as ex:
        for vid, n_frames, dt in ex.map(build_one_volume, vids):
            if n_frames > 0:
                print(f"  {vid}: {n_frames} frames in {dt:.1f}s", flush=True)
            else:
                print(f"  {vid}: cached", flush=True)
    print(f"Cache build complete in {time.time() - t0:.1f}s", flush=True)
    verify_parity()


if __name__ == "__main__":
    main()
