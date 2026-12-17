"""Recompute the film's decisions on recorded micrographs with both ONNX exports."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from deploy.afas_phys_v2 import (
    FULL13_MOVES,
    LMIN_S2_IDX,
    PhysV2ONNXPolicy,
    extract_phys40_standalone,
    prepare_roi,
)

ROOT = Path(__file__).resolve().parent
EXAMPLE = ROOT / "example"
START = (-3, -3, 3)
CAP = 10


def image_path(position):
    z, x, y = position
    # vol_01 filenames use DAC offsets. The policy sees only relative lattice displacements.
    return EXAMPLE / f"img_Z{20 * z}_X{60 * x}_Y{60 * y}.png"


def replay(policy, mode, simulator=None):
    positions, descriptors, path = [], [], []
    rel = (0, 0, 0)
    if simulator is not None:
        live = simulator.reset(start=START)
    for frame in range(1, CAP + 1):
        position = tuple(a + b for a, b in zip(START, rel))
        path.append(list(position))
        image = cv2.imread(str(image_path(position)), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Left the recorded example at {position}")
        if simulator is not None:
            np.testing.assert_array_equal(image, live)
        positions.append(rel)
        descriptors.append(
            extract_phys40_standalone(prepare_roi(image, policy.image_hw))
        )
        action, target = policy.select_target(
            positions, descriptors, set(), CAP - frame, mode=mode
        )
        sharpness = descriptors[-1][LMIN_S2_IDX]
        print(f"  {frame:2d}  {position!s:14}  {sharpness:.3f}  {action}")
        if action == "stop":
            if simulator is not None and not simulator.stop().success:
                raise ValueError("Simulator rejected stop")
            if position != (0, 0, 0):
                raise ValueError(f"Wrong stop at {position}")
            return path
        move = tuple(a - b for a, b in zip(target, rel))
        if mode == "full13" and move not in FULL13_MOVES.values():
            raise ValueError(f"Invalid single-axis move {move}")
        if simulator is not None:
            live, done, _ = simulator.move_to(*target)
            if done or simulator.rel_pos != target:
                raise ValueError(f"Unexpected simulator outcome at {target}")
        rel = target
    raise ValueError("Frame limit reached without a stop")


def check_last_frame(policy):
    """Use a legal path through the bundled images, separate from scored episodes."""
    path = [(-1, 0, 0), (0, 0, 0), (1, 0, 0), (0, 0, 0), (0, 0, 1), (0, -1, 1)]
    features = [
        extract_phys40_standalone(
            prepare_roi(cv2.imread(str(image_path(p)), cv2.IMREAD_GRAYSCALE), policy.image_hw)
        )
        for p in path
    ]
    positions = [(z + 1, x, y) for z, x, y in path]
    # Only the penultimate position is one legal move away from the best frame.
    for n, expected in [(6, ("stop", None)), (5, ("move", (1, 0, 0)))]:
        actual = policy.select_target(positions[:n], features[:n], set(), 1, mode="full13")
        if actual != expected:
            raise ValueError(f"Last single-axis move: expected {expected}, got {actual}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, help="Optional SEM-FASTGym V1.0 dataset root"
    )
    args = parser.parse_args()
    cv2.setNumThreads(1)
    simulator = None
    if args.data:
        from sem_fastgym import SEMSimulator

        simulator = SEMSimulator(
            args.data, volume_id="vol_01", max_steps=CAP, open_world_margin=2
        )
    expected = json.loads((EXAMPLE / "paths.json").read_text())
    print("vol_01    frame   target-relative Z X Y    sharpness    decision")
    for label, bundle in (
        ("fold0", "phys40_v2_fold0_onnx"),
        ("all40", "phys40_v2_onnx"),
    ):
        policy = PhysV2ONNXPolicy(ROOT / "deploy" / bundle)
        check_last_frame(policy)
        for mode in ("jump", "full13"):
            key = f"{label}_{mode}"
            print(key)
            actual = replay(policy, mode, simulator)
            if actual != expected[key]:
                raise ValueError(f"{key} differs from the recorded path")
            print(f"{key}   exact stop in {len(actual)} frames")
    print("4/4 paths matched")


if __name__ == "__main__":
    main()
