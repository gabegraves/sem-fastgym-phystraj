"""Train the final all-40 real-only deployment PhysTrajTransformerV2 and export drop-in ONNX bundle.

NOTE: This all-40 checkpoint is STRICTLY for deployment (matching pretrained/plain47_64_64_32).
All benchmark accuracy numbers in REPORT.md come exclusively from strict 5-fold OOF CV.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch

RUN_ROOT = Path(__file__).resolve().parents[1]
REPO = Path(os.environ.get("SEM_FASTGYM_REPO", RUN_ROOT / "SEM-FASTGym"))
DATASET_ROOT = REPO / "data" / "sem_fastgym_v1"

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(RUN_ROOT / "src"))

from export_onnx_and_verify import DEPLOY_DIR, export_bundle  # noqa: E402
from train_phys_v2 import train_fold_v2  # noqa: E402


def main() -> None:
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    print("Using GPU:", torch.cuda.get_device_name(0) if dev.startswith("cuda") else "cpu", flush=True)
    all_vids = sorted(d.name for d in DATASET_ROOT.iterdir() if d.is_dir() and d.name.startswith("vol_"))
    assert len(all_vids) == 40
    ckpt = train_fold_v2(
        fold=99,
        train_ids=all_vids,
        device=dev,
        train_oob=False,
        model_tag="phys40_v2_deploy_all40",
        n_offline_trajs=28000,
        dagger_rounds=3,
        dagger_trajs=6000,
        seed=42,
        overwrite=False,
    )
    export_bundle(ckpt, DEPLOY_DIR / "phys40_v2_onnx", "phys40_v2_deploy_all40")


if __name__ == "__main__":
    main()
