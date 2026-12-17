"""Generate all publication-grade figures, summary JSON/CSV tables, and worst-failure forensics."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RUN_ROOT = Path(__file__).resolve().parents[1]
REPO = Path(os.environ.get("SEM_FASTGYM_REPO", RUN_ROOT / "SEM-FASTGym"))
DATASET_ROOT = REPO / "data" / "sem_fastgym_v1"
RESULTS_DIR = RUN_ROOT / "results"
PLOTS_DIR = RUN_ROOT / "plots"

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(RUN_ROOT / "src"))

from cv5_harness import load_folds, summarize_cv5  # noqa: E402
from sem_fastgym.oob_synth import GridImages  # noqa: E402

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.28,
})

METHOD_STYLE: dict[str, dict[str, Any]] = {
    "phys40_v2_jump": {"label": "PhysTraj-v2 Jump (Ours, OOF)", "color": "#0b3d91", "ls": "-", "marker": "o", "lw": 2.6, "z": 10},
    "phys40_v2_full13": {"label": "PhysTraj-v2 full13 (Ours, OOF)", "color": "#00897b", "ls": "-", "marker": "s", "lw": 2.3, "z": 9},
    "bayes_quad_physics": {"label": "BayesQuad Physics (Ours, zero-train)", "color": "#ef6c00", "ls": "--", "marker": "^", "lw": 2.0, "z": 8},
    "pretrained_ppo_all40_ref": {"label": "Bundled PPO [IN-DIST all-40 ref]", "color": "#455a64", "ls": ":", "marker": "D", "lw": 2.0, "z": 7},
    "ppo_plain47_oof": {"label": "Local PPO plain47 (OOF)", "color": "#c62828", "ls": "-.", "marker": "v", "lw": 1.8, "z": 6},
    "dagger_plain47_oof": {"label": "DAgger plain47 (OOF)", "color": "#8e24aa", "ls": "--", "marker": "P", "lw": 1.6, "z": 5},
    "quadratic_line_search": {"label": "Quadratic Line Search", "color": "#6d4c41", "ls": ":", "marker": "x", "lw": 1.4, "z": 4},
    "hill_climb_lmin": {"label": "Hill Climb (steer_lmin_s2)", "color": "#2e7d32", "ls": ":", "marker": "+", "lw": 1.4, "z": 3},
    "hill_climb_classical": {"label": "Hill Climb (classical)", "color": "#78909c", "ls": ":", "marker": ".", "lw": 1.2, "z": 2},
    "nelder_mead": {"label": "Nelder-Mead (Rudnaya 2011)", "color": "#a1887f", "ls": ":", "marker": "*", "lw": 1.2, "z": 2},
    "coordinate_sweep": {"label": "Coordinate Sweep (Batten 2000)", "color": "#bdbdbd", "ls": ":", "marker": "1", "lw": 1.2, "z": 1},
}


def load_all_summaries() -> dict[str, dict[str, Any]]:
    out = {}
    for m in METHOD_STYLE:
        if (RESULTS_DIR / m).is_dir():
            s = summarize_cv5(m)
            if s["regimes"]:
                out[m] = s
    return out


def fig1_success_vs_budget(summaries: dict[str, dict]) -> None:
    budgets = [10, 15, 25, 50]
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2), sharey=True)
    for ax, mtag, title in zip(
        axes,
        ("open_m2", "closed_world"),
        ("Open-World Boundary (open_world_margin = 2)", "Closed-World Clamping (open_world_margin = None)"),
    ):
        for m, st in METHOD_STYLE.items():
            if m not in summaries or mtag not in summaries[m]["regimes"]:
                continue
            reg = summaries[m]["regimes"][mtag]
            if reg["n_folds"] < 5:
                continue
            ys = [reg["budgets"][str(b)]["macro40_success"] for b in budgets]
            stds = [reg["budgets"][str(b)]["macro_success_std"] for b in budgets]
            ax.plot(
                budgets, ys, label=st["label"], color=st["color"],
                linestyle=st["ls"], marker=st["marker"], linewidth=st["lw"], zorder=st["z"],
            )
            if m in ("phys40_v2_jump", "phys40_v2_full13", "ppo_plain47_oof"):
                ax.fill_between(
                    budgets,
                    np.clip(np.array(ys) - np.array(stds), 0, 1),
                    np.clip(np.array(ys) + np.array(stds), 0, 1),
                    color=st["color"], alpha=0.10, zorder=st["z"] - 1,
                )
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Acquisition Budget (max_steps, start frame = 1)")
        ax.set_xticks(budgets)
        ax.set_ylim(-0.02, 1.03)
    axes[0].set_ylabel("5-Fold Held-Out Macro Exact Success (40 volumes)")
    handles, labels = axes[1].get_legend_handles_labels()
    leg = fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, -0.02),
        frameon=True,
        framealpha=0.98,
        facecolor="white",
        edgecolor="#cbd5e1",
        fontsize=8.3,
    )
    leg.set_zorder(25)
    fig.suptitle("SEM-FASTGym 5-Fold CV: Exact Optimum Convergence vs Acquisition Budget", fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0.0, 0.14, 1.0, 0.95))
    fig.savefig(PLOTS_DIR / "fig1_success_vs_budget.png", bbox_inches="tight")
    plt.close(fig)


def fig2_wrong_stop_tradeoff(summaries: dict[str, dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2))
    # Panel A: Pareto @ budget 15 and 25 (open_m2) — mean_steps vs macro40_success, color=method
    ax = axes[0]
    for m, st in METHOD_STYLE.items():
        if m not in summaries or "open_m2" not in summaries[m]["regimes"]:
            continue
        reg = summaries[m]["regimes"]["open_m2"]
        if reg["n_folds"] < 5:
            continue
        b15 = reg["budgets"]["15"]
        b25 = reg["budgets"]["25"]
        ax.scatter(b15["macro40_mean_steps"], b15["macro40_success"], color=st["color"], marker=st["marker"], s=75, label=st["label"], zorder=st["z"])
        ax.scatter(b25["macro40_mean_steps"], b25["macro40_success"], color=st["color"], marker=st["marker"], s=110, edgecolors="black", linewidths=0.7, zorder=st["z"])
        ax.annotate("", xy=(b25["macro40_mean_steps"], b25["macro40_success"]), xytext=(b15["macro40_mean_steps"], b15["macro40_success"]),
                    arrowprops=dict(arrowstyle="->", color=st["color"], alpha=0.45, lw=1.1))
    ax.set_xlabel("Mean Micrograph Acquisitions per Episode (hollow=cap 15 -> outlined=cap 25)")
    ax.set_ylabel("5-Fold Macro Exact Success (open_world_margin=2)")
    ax.set_title("Speed–Accuracy Pareto Frontier (Budget 15 → 25)", fontweight="bold")
    ax.set_xlim(5, 26)
    ax.set_ylim(-0.02, 1.03)
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.34), fontsize=7.3, frameon=True, framealpha=0.95)

    # Panel B: Stacked Outcome Breakdown at Budget 15 (open_m2)
    ax2 = axes[1]
    order = [m for m in (
        "phys40_v2_jump", "phys40_v2_full13", "bayes_quad_physics",
        "pretrained_ppo_all40_ref", "ppo_plain47_oof", "dagger_plain47_oof",
        "coordinate_sweep", "nelder_mead", "hill_climb_lmin", "quadratic_line_search",
    ) if m in summaries and "open_m2" in summaries[m]["regimes"] and summaries[m]["regimes"]["open_m2"]["n_folds"] == 5]

    labels, succs, w1_ws, far_ws, truncs, lefts = [], [], [], [], [], []
    for m in order:
        b = summaries[m]["regimes"]["open_m2"]["budgets"]["15"]
        s = b["exact_success"]
        w1 = max(0.0, b["within_1"] - s)
        ws_far = max(0.0, b["wrong_stop"] - w1)
        tr = b["truncated"]
        la = b["left_area"]
        labels.append(METHOD_STYLE[m]["label"].replace(" (Ours, OOF)", " (Ours)").replace(" [IN-DIST all-40 ref]", " [IN-DIST]"))
        succs.append(s); w1_ws.append(w1); far_ws.append(ws_far); truncs.append(tr); lefts.append(la)

    y = np.arange(len(labels))
    p1 = np.array(succs)
    p2 = np.array(w1_ws)
    p3 = np.array(far_ws)
    p4 = np.array(truncs)
    p5 = np.array(lefts)
    ax2.barh(y, p1, color="#1b5e20", label="Exact Optimum (d=0)")
    ax2.barh(y, p2, left=p1, color="#66bb6a", label="Wrong Stop (within L1=1)")
    ax2.barh(y, p3, left=p1 + p2, color="#ef5350", label="Wrong Stop (d > 1)")
    ax2.barh(y, p4, left=p1 + p2 + p3, color="#ffa726", label="Truncated (budget exhausted)")
    ax2.barh(y, p5, left=p1 + p2 + p3 + p4, color="#5c6bc0", label="Left Area (OOB)")
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 1.0)
    ax2.set_xlabel("Mean of Five Fold Rates (Budget = 15)")
    ax2.set_title("Outcome & Wrong-Stop Breakdown at 15-Step Budget", fontweight="bold")
    ax2.legend(loc="lower right", fontsize=7.5, frameon=True, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "fig2_wrong_stop_tradeoff.png", bbox_inches="tight")
    plt.close(fig)


def fig3_oob_ablation(summaries: dict[str, dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0))

    # Panel A: 5-fold CV Open (margin=2) vs Closed (margin=None) at Budget 25 & 50
    ax = axes[0]
    chosen = [m for m in ("phys40_v2_jump", "phys40_v2_full13", "bayes_quad_physics", "pretrained_ppo_all40_ref", "ppo_plain47_oof", "dagger_plain47_oof")
              if m in summaries and "open_m2" in summaries[m]["regimes"] and "closed_world" in summaries[m]["regimes"] and summaries[m]["regimes"]["open_m2"]["n_folds"] == 5]
    x = np.arange(len(chosen))
    w = 0.35
    open_vals = [summaries[m]["regimes"]["open_m2"]["budgets"]["50"]["macro40_success"] for m in chosen]
    closed_vals = [summaries[m]["regimes"]["closed_world"]["budgets"]["50"]["macro40_success"] for m in chosen]
    ax.bar(x - w / 2, open_vals, width=w, color="#1565c0", label="Open-World (margin=2)")
    ax.bar(x + w / 2, closed_vals, width=w, color="#2e7d32", label="Closed-World (margin=None)")
    for i, (ov, cv) in enumerate(zip(open_vals, closed_vals)):
        diff = (cv - ov) * 100
        ax.text(i, max(ov, cv) + 0.02, f"{diff:+.1f} pp", ha="center", va="bottom", fontsize=8.5,
                color="#b71c1c" if diff < -3.0 else "#1b5e20", fontweight="bold")
    short_names = {
        "phys40_v2_jump": "PhysTraj-v2\nJump (Ours)",
        "phys40_v2_full13": "PhysTraj-v2\nfull13 (Ours)",
        "bayes_quad_physics": "BayesQuad\n(Zero-Train)",
        "pretrained_ppo_all40_ref": "Bundled PPO\n[IN-DIST all-40]",
        "ppo_plain47_oof": "Local PPO\n(OOF)",
        "dagger_plain47_oof": "DAgger\n(OOF)",
    }
    ax.set_xticks(x)
    ax.set_xticklabels([short_names.get(m, m) for m in chosen], fontsize=8.5)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("5-Fold Macro Exact Success @ Budget 50")
    ax.set_title("5-Fold OOB Robustness Audit (Open vs Closed World)", fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.94)

    # Panel B: Fold-0 Explicit OOB-Training Ablation (Real-Only vs Train-With-OOB)
    ax2 = axes[1]
    ab_methods = [
        ("phys40_v2_jump", "PhysTraj-v2\nReal-Only"),
        ("phys40_v2_jump_trainOOB", "PhysTraj-v2\nTrain-OOB"),
        ("vision_phys_v2_jump", "Vision+Phys\nReal-Only"),
        ("vision_phys_v2_jump_trainOOB", "Vision+Phys\nTrain-OOB"),
    ]
    present = []
    for m, lbl in ab_methods:
        p_o = RESULTS_DIR / m / "open_m2" / "fold0.json"
        p_c = RESULTS_DIR / m / "closed_world" / "fold0.json"
        if p_o.is_file() and p_c.is_file():
            jo = json.loads(p_o.read_text())["budgets"]["15"]["macro_success"]
            jc = json.loads(p_c.read_text())["budgets"]["15"]["macro_success"]
            present.append((lbl, jo, jc))
    if present:
        x2 = np.arange(len(present))
        ov2 = [r[1] for r in present]
        cv2 = [r[2] for r in present]
        ax2.bar(x2 - w / 2, ov2, width=w, color="#1565c0", label="Eval Open-World (margin=2)")
        ax2.bar(x2 + w / 2, cv2, width=w, color="#2e7d32", label="Eval Closed-World (margin=None)")
        for i, (_, ov, cv) in enumerate(present):
            ax2.text(i, max(ov, cv) + 0.02, f"Δ={(cv - ov) * 100:+.1f} pp", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax2.set_xticks(x2)
        ax2.set_xticklabels([r[0] for r in present], fontsize=8.5)
        ax2.set_ylim(0, 1.12)
        ax2.set_ylabel("Fold-0 Macro Exact Success @ Budget 15")
        ax2.set_title("Fold-0 Explicit OOB-Training Ablation (Budget = 15)", fontweight="bold")
        ax2.legend(loc="lower left", fontsize=8.0, frameon=True, framealpha=0.94)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "fig3_oob_shortcut_ablation.png", bbox_inches="tight")
    plt.close(fig)


def fig4_failure_forensics() -> None:
    # Gather per-volume 40-volume exact success at Budget 25 (open_m2) + worst episodes
    per_vol: dict[str, dict[str, float]] = {}
    all_episodes = []
    for m in ("phys40_v2_jump", "phys40_v2_full13", "pretrained_ppo_all40_ref"):
        per_vol[m] = {}
        for k in range(5):
            p = RESULTS_DIR / m / "open_m2" / f"fold{k}.json"
            if not p.is_file():
                continue
            rec = json.loads(p.read_text())
            b25 = rec["budgets"]["25"]
            for vid, v in b25["per_volume"].items():
                per_vol[m][vid] = v["exact_success"]
            if m == "phys40_v2_jump" and "episodes" in b25:
                all_episodes.extend(b25["episodes"])

    vids = sorted(per_vol["phys40_v2_jump"].keys(), key=lambda v: per_vol["phys40_v2_jump"][v])
    fig = plt.figure(figsize=(14.0, 9.5))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.1, 1.25], hspace=0.35)

    # Top panel: all 40 volumes sorted by phys40_v2_jump success @ 25
    ax_top = fig.add_subplot(gs[0])
    x = np.arange(len(vids))
    ax_top.bar(x - 0.27, [per_vol["phys40_v2_jump"][v] for v in vids], width=0.27, color="#0b3d91", label="PhysTraj-v2 Jump (Ours, OOF)")
    ax_top.bar(x, [per_vol["phys40_v2_full13"].get(v, 0) for v in vids], width=0.27, color="#00897b", label="PhysTraj-v2 full13 (Ours, OOF)")
    ax_top.bar(x + 0.27, [per_vol["pretrained_ppo_all40_ref"].get(v, 0) for v in vids], width=0.27, color="#90a4ae", label="Bundled PPO [IN-DIST all-40]")
    ax_top.set_xticks(x)
    ax_top.set_xticklabels(vids, rotation=60, ha="right", fontsize=7.5)
    ax_top.set_ylim(0, 1.08)
    ax_top.set_ylabel("Held-Out Exact Success @ Budget 25")
    ax_top.set_title("Per-Volume Generalization Across All 40 Hitachi SU7000 SEM Volumes (Sorted by Difficulty)", fontweight="bold")
    ax_top.legend(loc="lower right")

    # Bottom panel: 4 worst failure micrographs (distinct volumes with highest failure_distance)
    fails = [e for e in all_episodes if not e["success"]]
    fails.sort(key=lambda e: (-e["final_distance"], e["volume_id"]))
    picked = []
    seen_v = set()
    for e in fails:
        if e["volume_id"] not in seen_v:
            picked.append(e)
            seen_v.add(e["volume_id"])
        if len(picked) == 4:
            break

    gs_bot = gs[1].subgridspec(2, 4, wspace=0.14, hspace=0.28)
    for col, ep in enumerate(picked):
        vid = ep["volume_id"]
        gi = GridImages(DATASET_ROOT, vid, cache_size=16)
        foff = tuple(int(v) for v in ep["final_offset"])
        if gi.inside(foff):
            img_final = gi.image(foff)
            tag_f = f"Stopped {foff}"
        else:
            img_final = gi.image(gi.clamp(foff))
            tag_f = f"OOB {foff} (clamped)"
        img_opt = gi.image((0, 0, 0))

        ax_f = fig.add_subplot(gs_bot[0, col])
        ax_f.imshow(img_final, cmap="gray", vmin=0, vmax=255)
        ax_f.set_title(f"{vid}: {tag_f}\n{ep['outcome']} (d={ep['final_distance']}, st={ep['steps']})", fontsize=8.5, color="#b71c1c")
        ax_f.axis("off")

        ax_o = fig.add_subplot(gs_bot[1, col])
        ax_o.imshow(img_opt, cmap="gray", vmin=0, vmax=255)
        ax_o.set_title(f"{vid}: True Optimum (0,0,0)\nStart={tuple(ep['start_offset'])}", fontsize=8.5, color="#1b5e20")
        ax_o.axis("off")

    fig.savefig(PLOTS_DIR / "fig4_failure_forensics.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    summaries = load_all_summaries()
    (RESULTS_DIR / "cv5_master_summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    fig1_success_vs_budget(summaries)
    fig2_wrong_stop_tradeoff(summaries)
    fig3_oob_ablation(summaries)
    fig4_failure_forensics()
    print("Generated all 4 publication figures and cv5_master_summary.json!")

    # Print clean markdown table for REPORT.md verification
    for mtag in ("open_m2", "closed_world"):
        print(f"\n=== 5-Fold CV Master Table ({mtag}) ===")
        print(f"{'Method':<28s} {'Action':<15s} {'M@10':>6s} {'M@15':>6s} {'M@25':>6s} {'M@50':>6s} {'WS@15':>6s} {'WS@25':>6s} {'St@25':>6s} {'FD@25':>6s}")
        for m in METHOD_STYLE:
            if m not in summaries or mtag not in summaries[m]["regimes"]:
                continue
            r = summaries[m]["regimes"][mtag]
            b = r["budgets"]
            print(
                f"{m:<28s} {r['action_space']:<15s} "
                f"{b['10']['macro40_success']:6.3f} {b['15']['macro40_success']:6.3f} "
                f"{b['25']['macro40_success']:6.3f} {b['50']['macro40_success']:6.3f} "
                f"{b['15']['wrong_stop']:6.3f} {b['25']['wrong_stop']:6.3f} "
                f"{b['25']['mean_steps']:6.1f} {b['25']['failure_distance']:6.2f}"
            )


if __name__ == "__main__":
    main()
