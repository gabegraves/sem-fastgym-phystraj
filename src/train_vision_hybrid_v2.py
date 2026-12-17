"""Vision CNN + Phys40 Trajectory Transformer v2 Hybrid.

Uses the exact same differenced architecture, neighborhood/quadratic
context, and active control policy as ``train_phys_v2.py``, adding a strictly fold-isolated
2-channel (96x96 spatial + central log-FFT) CNN encoder whose 32-D frame embeddings are
strictly differenced (v_k - v_cur, v_k - v_best).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

RUN_ROOT = Path(__file__).resolve().parents[1]
REPO = Path(os.environ.get("SEM_FASTGYM_REPO", RUN_ROOT / "SEM-FASTGym"))
DATASET_ROOT = REPO / "data" / "sem_fastgym_v1"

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
from phys_transformer_v2 import (  # noqa: E402
    CTX_DIM_V2,
    DIRS6,
    LMIN_S2_IDX,
    MAX_SEQ,
    TOKEN_DIM_V2,
    PhysTrajTransformerV2,
    build_v2_inputs,
)
from sem_fastgym.simulator import EpisodeResult  # noqa: E402
from train_phys_v2 import (  # noqa: E402
    FULL13_MOVES,
    augment_phys40_v2,
    choose_full13_action_v2,
    choose_jump_action_v2,
    oracle_full13,
)
from train_vision_hybrid import (  # noqa: E402
    VIS_EMB_DIM,
    ensure_vis_cache,
    train_vision_encoder_fold,
)

HYBRID_TOKEN_DIM = TOKEN_DIM_V2 + 2 * VIS_EMB_DIM  # 91 + 64 = 155


class BlendedHybridPool:
    def __init__(self, train_ids: list[str], embs: dict[str, np.ndarray], train_oob: bool = False) -> None:
        self.train_ids = list(train_ids)
        self.tables = {vid: load_volume_table(vid) for vid in self.train_ids}
        self.embs = embs
        self.margin_lim = 2 if train_oob else 0

    def sample_volume(self, rng: np.random.Generator):
        if rng.random() < 0.5:
            vid = self.train_ids[int(rng.integers(len(self.train_ids)))]
            tbl = self.tables[vid]
            eb = self.embs[vid]

            def getter(pos: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray]:
                idx = tbl.idx(pos)
                return tbl.data["phys40"][idx], eb[idx]

            return tbl.half, self.margin_lim, getter

        i, j = rng.choice(len(self.train_ids), size=2, replace=False)
        v1, v2 = self.train_ids[int(i)], self.train_ids[int(j)]
        t1, t2 = self.tables[v1], self.tables[v2]
        e1, e2 = self.embs[v1], self.embs[v2]
        alpha = float(rng.uniform(0.15, 0.85))
        half = tuple(min(t1.half[a], t2.half[a]) for a in range(3))

        def getter(pos: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray]:
            i1, i2 = t1.idx(pos), t2.idx(pos)
            p = (1.0 - alpha) * t1.data["phys40"][i1] + alpha * t2.data["phys40"][i2]
            v = (1.0 - alpha) * e1[i1] + alpha * e2[i2]
            return p, v

        return half, self.margin_lim, getter


def _traj_to_samples_hybrid(abs_positions, phys_seq, vis_seq, rng, augment=True, max_samples=7):
    T = len(abs_positions)
    if T == 0:
        return []
    pseq = augment_phys40_v2(phys_seq, rng) if augment else phys_seq
    vseq = vis_seq + rng.normal(0.0, 0.03, size=vis_seq.shape).astype(np.float32) if augment else vis_seq
    abs_arr = np.asarray(abs_positions, dtype=np.int32)
    rel_arr = abs_arr - abs_arr[0:1]
    cand_ts = sorted(set([1, min(2, T), min(3, T), min(4, T), T]))
    if T > 5 and len(cand_ts) < max_samples:
        extra = [t for t in range(1, T + 1) if t not in cand_ts]
        pick = rng.choice(extra, size=min(len(extra), max_samples - len(cand_ts)), replace=False)
        cand_ts = sorted(cand_ts + [int(v) for v in pick])
    out = []
    for t in cand_ts:
        rel_sub = rel_arr[:t].copy()
        abs_sub = abs_arr[:t].copy()
        if augment and rng.random() < 0.5:
            rel_sub = -rel_sub
            abs_sub = -abs_sub
        tk, mk, ct, best_idx = build_v2_inputs(rel_sub, pseq[:t], vision_seq=vseq[:t], max_seq=MAX_SEQ)
        cur_abs, best_abs = abs_sub[-1], abs_sub[best_idx]
        delta_best = (-best_abs).astype(np.float32)
        stp = np.array([
            1.0 if (cur_abs[0] == 0 and cur_abs[1] == 0 and cur_abs[2] == 0) else 0.0,
            1.0 if (best_abs[0] == 0 and best_abs[1] == 0 and best_abs[2] == 0) else 0.0,
        ], dtype=np.float32)
        a13 = oracle_full13((int(cur_abs[0]), int(cur_abs[1]), int(cur_abs[2])))
        out.append((tk, mk, ct, delta_best, stp, a13))
    return out


def train_hybrid_v2_fold(
    fold: int,
    train_ids: list[str],
    embs: dict[str, np.ndarray],
    *,
    device: str = "cuda:0",
    train_oob: bool = False,
    model_tag: str = "vision_phys_v2",
    n_offline_trajs: int = 20000,
    dagger_rounds: int = 3,
    dagger_trajs: int = 5000,
    seed: int = 0,
    overwrite: bool = False,
) -> Path:
    ckpt_dir = RUN_ROOT / "models" / model_tag / f"fold{fold}"
    ckpt_path = ckpt_dir / "transformer.pt"
    if ckpt_path.is_file() and not overwrite:
        return ckpt_path
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    torch.manual_seed(seed + fold)
    rng = np.random.default_rng(seed + 100 * fold)
    pool = BlendedHybridPool(train_ids, embs, train_oob=train_oob)

    tok_l, msk_l, ctx_l, del_l, stp_l, act_l = [], [], [], [], [], []
    for i in range(n_offline_trajs):
        half, mlim, getter = pool.sample_volume(rng)
        pos = tuple(int(rng.integers(-half[a], half[a] + 1)) for a in range(3))
        mode = i % 4
        p0, v0 = getter(pos)
        abs_h, phys_h, vis_h = [pos], [p0], [v0]
        visited = {pos}
        max_len = int(rng.integers(6, 16))
        clamp = lambda c: tuple(int(np.clip(c[a], -(half[a] + mlim), half[a] + mlim)) for a in range(3))
        for step in range(1, max_len):
            bp = abs_h[int(np.argmax([p[LMIN_S2_IDX] for p in phys_h]))]
            if mode == 0:
                if step == 1:
                    nxt = clamp((pos[0] + (1 if rng.random() < 0.7 else -1), pos[1], pos[2]))
                elif bp == (0, 0, 0):
                    unvis = [clamp((bp[0] + d[0], bp[1] + d[1], bp[2] + d[2])) for d in DIRS6]
                    unvis = [u for u in unvis if u not in visited]
                    nxt = unvis[int(rng.integers(len(unvis)))] if unvis else (0, 0, 0)
                else:
                    nsd = float(rng.choice([0.0, 0.4, 0.9, 1.6]))
                    pred = [int(round(rng.normal(0.0, nsd))) for _ in range(3)]
                    nxt = clamp(tuple(bp[a] + int(np.clip(pred[a] - bp[a], -3, 3)) for a in range(3)))
            elif mode == 1:
                if step == 1:
                    nxt = clamp((pos[0] + 1, pos[1], pos[2]))
                elif step == 2:
                    nxt = clamp((pos[0] - 1, pos[1], pos[2]))
                else:
                    nsd = float(rng.choice([0.0, 0.5, 1.0]))
                    pred = [int(round(rng.normal(0.0, nsd))) for _ in range(3)]
                    nxt = clamp(tuple(bp[a] + int(np.clip(pred[a] - bp[a], -3, 3)) for a in range(3)))
            elif mode == 2:
                a = int(rng.integers(1, 13)) if (rng.random() < 0.25 or pos == (0, 0, 0)) else (oracle_full13(pos) or int(rng.integers(1, 13)))
                mv = FULL13_MOVES[a]
                nxt = clamp((pos[0] + mv[0], pos[1] + mv[1], pos[2] + mv[2]))
            else:
                unvis = [clamp((bp[0] + d[0], bp[1] + d[1], bp[2] + d[2])) for d in DIRS6]
                unvis = [u for u in unvis if u not in visited]
                nxt = unvis[int(rng.integers(len(unvis)))] if (unvis and rng.random() < 0.85) else clamp((bp[0]+int(rng.integers(-2,3)), bp[1]+int(rng.integers(-2,3)), bp[2]+int(rng.integers(-2,3))))
            pos = nxt; visited.add(pos)
            pn, vn = getter(pos)
            abs_h.append(pos); phys_h.append(pn); vis_h.append(vn)
        for tk, mk, ct, dl, sp, a13 in _traj_to_samples_hybrid(abs_h, np.asarray(phys_h, np.float32), np.asarray(vis_h, np.float32), rng):
            tok_l.append(tk); msk_l.append(mk); ctx_l.append(ct); del_l.append(dl); stp_l.append(sp); act_l.append(a13)

    X_tok = np.asarray(tok_l, np.float32)
    X_msk = np.asarray(msk_l, np.float32)
    X_ctx = np.asarray(ctx_l, np.float32)
    Y_del = np.asarray(del_l, np.float32)
    Y_stp = np.asarray(stp_l, np.float32)
    Y_a13 = np.asarray(act_l, np.int64)
    print(f"  [{model_tag} fold={fold}] offline: {len(X_tok)} samples ({time.time() - t0:.1f}s)", flush=True)

    model = PhysTrajTransformerV2(in_dim=HYBRID_TOKEN_DIM, ctx_dim=CTX_DIM_V2, d_model=128, n_heads=4, n_layers=4, d_ff=256, dropout=0.08).to(device)

    def fit_epochs(epochs: int, lr: float, batch_size: int = 512):
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        t_tok = torch.from_numpy(X_tok).to(device)
        t_msk = torch.from_numpy(X_msk).to(device)
        t_ctx = torch.from_numpy(X_ctx).to(device)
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
                dp, lsp, stp, a13p = model(t_tok[b], t_msk[b], t_ctx[b])
                err = F.smooth_l1_loss(dp, t_del[b], reduction="none", beta=0.5)
                loss = 0.5 * (err * torch.exp(-2.0 * lsp) + lsp).mean() + err.mean() + 2.0 * F.binary_cross_entropy_with_logits(stp, t_stp[b]) + 0.5 * F.cross_entropy(a13p, t_a13[b])
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                tot += float(loss.detach()); nb += 1
            sched.step(); last = tot / max(nb, 1)
        return last

    l0 = fit_epochs(14, 1.2e-3)
    print(f"  [{model_tag} fold={fold}] round 0 loss={l0:.4f} ({time.time() - t0:.1f}s)", flush=True)

    for r in range(1, dagger_rounds + 1):
        model.eval()
        nt, nm, nc, nd, ns, na = [], [], [], [], [], []
        n_done = 0
        while n_done < dagger_trajs:
            bs = min(256, dagger_trajs - n_done)
            vols = [pool.sample_volume(rng) for _ in range(bs)]
            starts = [tuple(int(rng.integers(-h[a], h[a] + 1)) for a in range(3)) for h, _, _ in vols]
            abs_h, rel_h, phys_h, vis_h = [], [], [], []
            for (_, _, g), s in zip(vols, starts):
                p0, v0 = g(s)
                abs_h.append([s]); rel_h.append([(0, 0, 0)]); phys_h.append([p0]); vis_h.append([v0])
            active = [True] * bs
            use_f13 = [(n_done + j) % 3 == 2 for j in range(bs)]
            for step in range(1, 15):
                ai = [j for j in range(bs) if active[j]]
                if not ai:
                    break
                toks = np.empty((len(ai), MAX_SEQ, HYBRID_TOKEN_DIM), np.float32)
                msks = np.empty((len(ai), MAX_SEQ), np.float32)
                ctxs = np.empty((len(ai), CTX_DIM_V2), np.float32)
                for bi, j in enumerate(ai):
                    tk, mk, ct, _ = build_v2_inputs(np.asarray(rel_h[j], np.float32), np.asarray(phys_h[j], np.float32), vision_seq=np.asarray(vis_h[j], np.float32), max_seq=MAX_SEQ)
                    toks[bi] = tk; msks[bi] = mk; ctxs[bi] = ct
                with torch.no_grad():
                    dp, lsp, stp, _ = model(torch.from_numpy(toks).to(device), torch.from_numpy(msks).to(device), torch.from_numpy(ctxs).to(device))
                    d_np = dp.cpu().numpy(); sd_np = np.exp(lsp.cpu().numpy()); pr_np = torch.sigmoid(stp).cpu().numpy()
                for bi, j in enumerate(ai):
                    half, mlim, g = vols[j]; st = starts[j]; rem = 15 - step
                    if use_f13[j]:
                        a = choose_full13_action_v2(rel_h[j], phys_h[j], d_np[bi], sd_np[bi], float(pr_np[bi, 0]), float(pr_np[bi, 1]), rem, stop_thresh=0.80)
                        if a == 0:
                            active[j] = False; continue
                        mv = FULL13_MOVES[a]; cur_a = abs_h[j][-1]
                        cand = (cur_a[0] + mv[0], cur_a[1] + mv[1], cur_a[2] + mv[2])
                    else:
                        kind, tgt = choose_jump_action_v2(rel_h[j], phys_h[j], d_np[bi], sd_np[bi], float(pr_np[bi, 0]), float(pr_np[bi, 1]), rem, stop_thresh=0.80)
                        if kind == "stop" or tgt is None:
                            active[j] = False; continue
                        cand = (st[0] + tgt[0], st[1] + tgt[1], st[2] + tgt[2])
                    nxt = tuple(int(np.clip(cand[ax], -(half[ax] + mlim), half[ax] + mlim)) for ax in range(3))
                    pn, vn = g(nxt)
                    abs_h[j].append(nxt); rel_h[j].append((nxt[0]-st[0], nxt[1]-st[1], nxt[2]-st[2])); phys_h[j].append(pn); vis_h[j].append(vn)
            for j in range(bs):
                for tk, mk, ct, dl, sp, a13 in _traj_to_samples_hybrid(abs_h[j], np.asarray(phys_h[j], np.float32), np.asarray(vis_h[j], np.float32), rng, max_samples=6):
                    nt.append(tk); nm.append(mk); nc.append(ct); nd.append(dl); ns.append(sp); na.append(a13)
            n_done += bs
        X_tok = np.concatenate([X_tok, np.asarray(nt, np.float32)], axis=0)
        X_msk = np.concatenate([X_msk, np.asarray(nm, np.float32)], axis=0)
        X_ctx = np.concatenate([X_ctx, np.asarray(nc, np.float32)], axis=0)
        Y_del = np.concatenate([Y_del, np.asarray(nd, np.float32)], axis=0)
        Y_stp = np.concatenate([Y_stp, np.asarray(ns, np.float32)], axis=0)
        Y_a13 = np.concatenate([Y_a13, np.asarray(na, np.int64)], axis=0)
        lr_val = fit_epochs(8, 5e-4 if r < dagger_rounds else 2.5e-4)
        print(f"  [{model_tag} fold={fold}] DAgger round {r}: total={len(X_tok)} loss={lr_val:.4f} ({time.time() - t0:.1f}s)", flush=True)

    torch.save({"state_dict": model.cpu().state_dict(), "in_dim": HYBRID_TOKEN_DIM, "ctx_dim": CTX_DIM_V2, "d_model": 128, "n_layers": 4, "train_oob": train_oob, "fold": fold}, ckpt_path)
    return ckpt_path


def evaluate_hybrid_v2(
    ckpt_path: Path,
    embs: dict[str, np.ndarray],
    method_name: str,
    fold: int,
    *,
    action_mode: str = "jump",
    stop_thresh: float = 0.78,
    device: str = "cuda:0",
    budgets: tuple[int, ...] = DEFAULT_BUDGETS,
    margins: tuple[int | None, ...] = DEFAULT_MARGINS,
    overwrite: bool = False,
) -> dict[str, Any]:
    folds = load_folds()
    entry = next(f for f in folds if int(f["fold"]) == int(fold))
    train_ids, val_ids = list(entry["train"]), list(entry["val"])
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = PhysTrajTransformerV2(in_dim=ckpt["in_dim"], ctx_dim=ckpt["ctx_dim"], d_model=ckpt["d_model"], n_heads=4, n_layers=ckpt["n_layers"], d_ff=2 * ckpt["d_model"], dropout=0.0).to(device)
    model.load_state_dict(ckpt["state_dict"]); model.eval()
    action_space = "multi_axis_jump" if action_mode == "jump" else "full13"
    tables = {vid: load_volume_table(vid) for vid in val_ids}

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
            pairs = [(vid, st) for vid in val_ids for st in tables[vid].offsets()]
            results: list[EpisodeResult] = []
            for b0 in range(0, len(pairs), 512):
                chunk = pairs[b0:b0 + 512]
                sims, rel_h, phys_h, vis_h = [], [], [], []
                for vid, st in chunk:
                    s = FastSEMSimulator([vid], max_steps=max_steps, open_world_margin=margin)
                    s.reset(volume_id=vid, start=st)
                    sims.append(s); rel_h.append([s.rel_pos]); phys_h.append([s.feat("phys40")])
                    vis_h.append([embs[vid][tables[vid].idx(s._pos_offset)]])
                while True:
                    ai = [j for j, s in enumerate(sims) if not s.done]
                    if not ai:
                        break
                    toks = np.empty((len(ai), MAX_SEQ, ckpt["in_dim"]), np.float32)
                    msks = np.empty((len(ai), MAX_SEQ), np.float32)
                    ctxs = np.empty((len(ai), CTX_DIM_V2), np.float32)
                    for bi, j in enumerate(ai):
                        tk, mk, ct, _ = build_v2_inputs(np.asarray(rel_h[j], np.float32), np.asarray(phys_h[j], np.float32), vision_seq=np.asarray(vis_h[j], np.float32), max_seq=MAX_SEQ)
                        toks[bi] = tk; msks[bi] = mk; ctxs[bi] = ct
                    with torch.no_grad():
                        dp, lsp, stp, _ = model(torch.from_numpy(toks).to(device), torch.from_numpy(msks).to(device), torch.from_numpy(ctxs).to(device))
                        d_np = dp.cpu().numpy(); sd_np = np.exp(lsp.cpu().numpy()); pr_np = torch.sigmoid(stp).cpu().numpy()
                    for bi, j in enumerate(ai):
                        s = sims[j]
                        if action_mode == "jump":
                            kind, tgt = choose_jump_action_v2(rel_h[j], phys_h[j], d_np[bi], sd_np[bi], float(pr_np[bi, 0]), float(pr_np[bi, 1]), s.steps_remaining, stop_thresh=stop_thresh)
                            if kind == "stop" or tgt is None:
                                s.stop()
                            else:
                                done, _ = s.move_to(*tgt)
                                if not done:
                                    rel_h[j].append(s.rel_pos); phys_h[j].append(s.feat("phys40")); vis_h[j].append(embs[s.volume_id][tables[s.volume_id].idx(s._pos_offset)])
                        else:
                            a = choose_full13_action_v2(rel_h[j], phys_h[j], d_np[bi], sd_np[bi], float(pr_np[bi, 0]), float(pr_np[bi, 1]), s.steps_remaining, stop_thresh=stop_thresh)
                            if a == 0:
                                s.stop()
                            else:
                                done, _ = s.step(*FULL13_MOVES[a])
                                if not done:
                                    rel_h[j].append(s.rel_pos); phys_h[j].append(s.feat("phys40")); vis_h[j].append(embs[s.volume_id][tables[s.volume_id].idx(s._pos_offset)])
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
    p.add_argument("--model-tag", type=str, default="vision_phys_v2")
    p.add_argument("--stop-thresh", type=float, default=0.78)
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
        _, embs = train_vision_encoder_fold(k, entry["train"], all_vids, device=dev, train_oob=args.train_oob, model_tag=args.model_tag, overwrite=args.overwrite)
        ckpt = train_hybrid_v2_fold(k, entry["train"], embs, device=dev, train_oob=args.train_oob, model_tag=args.model_tag, overwrite=args.overwrite)
        for amode, mname in (
            ("jump", f"vision_phys_v2_jump{suffix}"),
            ("full13", f"vision_phys_v2_full13{suffix}"),
        ):
            out = evaluate_hybrid_v2(ckpt, embs, mname, k, action_mode=amode, stop_thresh=args.stop_thresh, device=dev, overwrite=True)
            m2, cw = out["open_m2"]["budgets"], out["closed_world"]["budgets"]
            print(
                f"  {mname:<28s} fold={k} | "
                f"open_m2 macro@10/15/25/50={m2['10']['macro_success']:.3f}/{m2['15']['macro_success']:.3f}/"
                f"{m2['25']['macro_success']:.3f}/{m2['50']['macro_success']:.3f} "
                f"(ws@15={m2['15']['wrong_stop']:.3f}, st@25={m2['25']['mean_steps']:.1f}) | "
                f"closed@10/15/25/50={cw['10']['macro_success']:.3f}/{cw['15']['macro_success']:.3f}/"
                f"{cw['25']['macro_success']:.3f}/{cw['50']['macro_success']:.3f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
