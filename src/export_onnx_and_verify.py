"""Export PhysTrajTransformerV2 to single-input ONNX, verify PyTorch vs ONNX parity,
benchmark CPU latency, and verify end-to-end equivalence on raw SEMSimulator micrographs.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

RUN_ROOT = Path(__file__).resolve().parents[1]
REPO = Path(os.environ.get("SEM_FASTGYM_REPO", RUN_ROOT / "SEM-FASTGym"))
DATASET_ROOT = REPO / "data" / "sem_fastgym_v1"
DEPLOY_DIR = RUN_ROOT / "deploy"

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(RUN_ROOT / "src"))
sys.path.insert(0, str(DEPLOY_DIR))

from afas_phys_v2 import (  # noqa: E402
    FLAT_OBS_DIM,
    PhysV2ONNXPolicy,
    build_flat_obs,
    extract_phys40_standalone,
    self_check,
)
from cv5_harness import FastSEMSimulator, load_folds, load_volume_table  # noqa: E402
from phys_transformer_v2 import (  # noqa: E402
    CTX_DIM_V2,
    MAX_SEQ,
    TOKEN_DIM_V2,
    PhysTrajTransformerV2,
    build_v2_inputs,
)
from sem_fastgym.simulator import SEMSimulator  # noqa: E402
from train_phys_v2 import choose_jump_action_v2  # noqa: E402


class SingleInputOnnxWrapper(nn.Module):
    """Wraps PhysTrajTransformerV2 to accept one flat float32 vector [B, 2240]."""

    def __init__(self, core: PhysTrajTransformerV2) -> None:
        super().__init__()
        self.core = core
        self.tok_end = MAX_SEQ * TOKEN_DIM_V2
        self.msk_end = self.tok_end + MAX_SEQ

    def forward(self, flat_obs: torch.Tensor):
        B = flat_obs.shape[0]
        tokens = flat_obs[:, :self.tok_end].reshape(B, MAX_SEQ, TOKEN_DIM_V2)
        mask = flat_obs[:, self.tok_end:self.msk_end]
        ctx = flat_obs[:, self.msk_end:]
        return self.core(tokens, mask, ctx)


def export_bundle(ckpt_path: Path, out_dir: Path, model_id: str) -> dict:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    core = PhysTrajTransformerV2(
        in_dim=ckpt["in_dim"],
        ctx_dim=ckpt["ctx_dim"],
        d_model=ckpt["d_model"],
        n_heads=4,
        n_layers=ckpt["n_layers"],
        d_ff=2 * ckpt["d_model"],
        dropout=0.0,
    )
    core.load_state_dict(ckpt["state_dict"])
    core.eval()
    wrapper = SingleInputOnnxWrapper(core).eval()

    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "policy.onnx"
    dummy = torch.zeros(1, FLAT_OBS_DIM, dtype=torch.float32)
    torch.onnx.export(
        wrapper,
        dummy,
        str(onnx_path),
        input_names=["flat_obs"],
        output_names=["delta_best", "log_std", "stop_logits", "act13_logits"],
        opset_version=17,
        dynamic_axes={"flat_obs": {0: "batch"}},
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(onnx_path)))

    meta = {
        "model_id": model_id,
        "architecture": "PhysTrajTransformerV2",
        "observation_dim": FLAT_OBS_DIM,
        "max_seq": MAX_SEQ,
        "token_dim": TOKEN_DIM_V2,
        "ctx_dim": CTX_DIM_V2,
        "expected_image_shape": [388, 388],
        "train_oob": bool(ckpt.get("train_oob", False)),
        "fold": ckpt.get("fold"),
        "source_ckpt": str(ckpt_path),
        "onnx_bytes": onnx_path.stat().st_size,
        "n_params": sum(p.numel() for p in core.parameters()),
    }
    (out_dir / "deploy_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # 1. Numerical parity check across 200 realistic trajectory inputs
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    max_diffs = [0.0, 0.0, 0.0, 0.0]
    for _ in range(200):
        L = int(rng.integers(1, MAX_SEQ + 1))
        pos = rng.integers(-4, 5, size=(L, 3)).astype(np.float32)
        p40 = rng.normal(0.0, 1.0, size=(L, 40)).astype(np.float32)
        flat = build_flat_obs([tuple(int(v) for v in row) for row in pos], [p40[i] for i in range(L)])
        with torch.no_grad():
            pt_outs = [o.numpy() for o in wrapper(torch.from_numpy(flat[None]))]
        ort_outs = sess.run(None, {"flat_obs": flat[None]})
        for i in range(4):
            max_diffs[i] = max(max_diffs[i], float(np.max(np.abs(pt_outs[i] - ort_outs[i]))))

    # 2. CPU ONNX latency benchmark (500 forward passes)
    x_bench = np.zeros((1, FLAT_OBS_DIM), dtype=np.float32)
    for _ in range(20):
        sess.run(None, {"flat_obs": x_bench})
    t0 = time.perf_counter()
    for _ in range(500):
        sess.run(None, {"flat_obs": x_bench})
    onnx_ms = (time.perf_counter() - t0) / 500.0 * 1000.0

    # 3. End-to-end raw SEMSimulator vs FastSEMSimulator+PyTorch parity & real feature latency!
    fold0_vals = load_folds()[0]["val"]
    policy = PhysV2ONNXPolicy(out_dir)
    raw_sim = SEMSimulator(DATASET_ROOT, volume_ids=fold0_vals, max_steps=25, open_world_margin=2)
    fast_sim = FastSEMSimulator(fold0_vals, max_steps=25, open_world_margin=2)

    feat_times = []
    e2e_matches = 0
    e2e_total = 0
    e2e_succ = 0
    e2e_steps = []
    for vid in fold0_vals:
        offs = raw_sim.start_offsets(vid)
        picks = rng.choice(len(offs), size=10, replace=False)
        for pi in picks:
            st = offs[int(pi)]
            # Run ONNX on RAW SEMSimulator (real PNG images from disk!)
            img = raw_sim.reset(volume_id=vid, start=st)
            r_pos_h, r_p40_h, r_blk = [raw_sim.rel_pos], [], set()
            t_f0 = time.perf_counter()
            r_p40_h.append(extract_phys40_standalone(img))
            feat_times.append((time.perf_counter() - t_f0) * 1000.0)
            while not raw_sim.done:
                kind, tgt = policy.select_target(r_pos_h, r_p40_h, r_blk, raw_sim.steps_remaining, mode="jump")
                if kind == "stop" or tgt is None:
                    raw_sim.stop()
                    break
                prev = raw_sim.rel_pos
                img, done, _ = raw_sim.move_to(*tgt)
                if not done:
                    if raw_sim.rel_pos == prev:
                        r_blk.add(tgt)
                    else:
                        t_f0 = time.perf_counter()
                        p40 = extract_phys40_standalone(img)
                        feat_times.append((time.perf_counter() - t_f0) * 1000.0)
                        r_pos_h.append(raw_sim.rel_pos)
                        r_p40_h.append(p40)
            res_raw = raw_sim.stop() if not raw_sim.done else raw_sim.result

            # Run PyTorch on FastSEMSimulator
            fast_sim.reset(volume_id=vid, start=st)
            f_pos_h, f_p40_h, f_blk = [fast_sim.rel_pos], [fast_sim.feat("phys40")], set()
            while not fast_sim.done:
                tk, mk, ct, _ = build_v2_inputs(np.asarray(f_pos_h, np.float32), np.asarray(f_p40_h, np.float32), max_seq=MAX_SEQ)
                with torch.no_grad():
                    dp, lsp, sp, _ = core(torch.from_numpy(tk[None]), torch.from_numpy(mk[None]), torch.from_numpy(ct[None]))
                kind, tgt = choose_jump_action_v2(
                    f_pos_h, f_p40_h, dp[0].numpy(), np.exp(lsp[0].numpy()),
                    float(torch.sigmoid(sp[0, 0])), float(torch.sigmoid(sp[0, 1])),
                    fast_sim.steps_remaining, blocked=f_blk,
                )
                if kind == "stop" or tgt is None:
                    fast_sim.stop()
                    break
                prev = fast_sim.rel_pos
                done, _ = fast_sim.move_to(*tgt)
                if not done:
                    if fast_sim.rel_pos == prev:
                        f_blk.add(tgt)
                    else:
                        f_pos_h.append(fast_sim.rel_pos)
                        f_p40_h.append(fast_sim.feat("phys40"))
            res_fast = fast_sim.stop() if not fast_sim.done else fast_sim.result

            e2e_total += 1
            if res_raw == res_fast:
                e2e_matches += 1
            e2e_succ += int(res_raw.success)
            e2e_steps.append(res_raw.steps)

    report = {
        "bundle_dir": str(out_dir),
        "onnx_bytes": meta["onnx_bytes"],
        "n_params": meta["n_params"],
        "max_abs_diff_pytorch_vs_onnx": {
            "delta_best": max_diffs[0],
            "log_std": max_diffs[1],
            "stop_logits": max_diffs[2],
            "act13_logits": max_diffs[3],
        },
        "onnx_cpu_latency_ms": round(onnx_ms, 3),
        "phys40_cpu_latency_ms": round(float(np.mean(feat_times)), 3),
        "total_step_cpu_latency_ms": round(onnx_ms + float(np.mean(feat_times)), 3),
        "raw_semsim_vs_fastsim_exact_matches": f"{e2e_matches}/{e2e_total}",
        "raw_semsim_80ep_success": round(e2e_succ / e2e_total, 4),
        "raw_semsim_80ep_mean_steps": round(float(np.mean(e2e_steps)), 2),
    }
    (out_dir / "parity_check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    assert max(max_diffs) < 1e-4, f"ONNX parity drift too high: {max_diffs}"
    assert e2e_matches == e2e_total, f"E2E mismatch: {e2e_matches}/{e2e_total}"
    assert self_check(out_dir) == 0
    return report


def main() -> None:
    ckpt_fold0 = RUN_ROOT / "models" / "phys40_v2" / "fold0" / "model.pt"
    export_bundle(ckpt_fold0, DEPLOY_DIR / "phys40_v2_fold0_onnx", "phys40_v2_fold0_oof")


if __name__ == "__main__":
    main()
