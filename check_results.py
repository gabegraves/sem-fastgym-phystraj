"""Audit the supplied five-fold summaries without training or downloading data."""

import json
from math import isclose
from pathlib import Path
from statistics import fmean, median

RESULTS = Path(__file__).resolve().parent / "results"
OUTCOMES = ("exact_success", "wrong_stop", "left_area", "truncated")


def read(name):
    return json.loads((RESULTS / name).read_text())


def verify(condition, label):
    if not condition:
        raise ValueError(f"Inconsistent results for {label}")


def main():
    master = read("cv5_master_summary.json")
    split = read("folds_cv5.json")
    volumes = read("per_volume_budget25.json")
    folds = {v: f["fold"] for f in split["folds"] for v in f["val"]}
    verify(len(folds) == 40, "validation volumes")
    for f in split["folds"]:
        verify(
            len(f["val"]) == 8 and set(f["train"]) == folds.keys() - set(f["val"]),
            "split",
        )
    print(
        "Equal-volume exact stops (%)                   10      15      25      50   mean frames at 25"
    )
    for method, record in master.items():
        for regime, table in record["regimes"].items():
            verify(table["n_folds"] == 5, method)
            budgets = table["budgets"]
            for b in budgets.values():
                verify(isclose(b["macro_success"], b["macro40_success"]), method)
                verify(isclose(sum(b[k] for k in OUTCOMES), 1), method)
            scores = " ".join(
                f"{100 * budgets[str(n)]['macro40_success']:7.2f}"
                for n in (10, 15, 25, 50)
            )
            print(
                f"{method:27} {regime:12} {scores}   {budgets['25']['macro40_mean_steps']:6.3f}"
            )
    print(
        "\nPooled outcomes at 25 frames    exact / wrong stop / left area / truncated"
    )
    for method, regimes in volumes.items():
        for regime, rows in regimes.items():
            verify(rows.keys() == folds.keys(), method)
            summary = master[method]["regimes"][regime]["budgets"]["25"]
            counts = [0, 0, 0, 0]
            for name, row in rows.items():
                verify(row["fold"] == folds[name], name)
                n = row["n_episodes"]
                values = [n * row[k] for k in OUTCOMES]
                verify(
                    all(isclose(v, round(v)) for v in values)
                    and isclose(sum(values), n),
                    name,
                )
                counts = [c + round(v) for c, v in zip(counts, values)]
            verify(sum(counts) == split["n_images"], method)
            for key, metric in (
                ("exact_success", "success"),
                ("wrong_stop", "wrong_stop"),
                ("mean_steps", "mean_steps"),
            ):
                average = fmean(row[key] for row in rows.values())
                verify(isclose(average, summary["macro40_" + metric]), method)
            print(
                f"{method:27} {regime:12} {counts}   {100 * counts[0] / sum(counts):.2f}% exact"
            )
    joint = volumes["phys40_v2_jump"]["open_m2"]
    by_fold = [
        fmean(v["exact_success"] for v in joint.values() if v["fold"] == k)
        for k in range(5)
    ]
    print("Joint, open, 25 frames (%) by fold", [round(100 * v, 2) for v in by_fold])
    print("Folds 1–4 average (%)", round(100 * fmean(by_fold[1:]), 2))
    print(
        "Lowest volume (%)",
        round(100 * min(v["exact_success"] for v in joint.values()), 2),
    )
    physics = read("physics_audit.json")
    diagnostics = [row["metrics"]["steer_lmin_s2"] for row in physics]
    print("Peak at center", sum(d["argmax_l1"] == 0 for d in diagnostics))
    print("Multiple local peaks", sum(d["n_local_maxima"] > 1 for d in diagnostics))
    for axis in ("x", "y"):
        print(
            "Median in-sample R²",
            axis,
            median(row["dz_aniso_r2"]["r2_" + axis] for row in physics),
        )
    print("Fold 0 at 50 frames, equal-volume open / closed (%)")
    for method, regimes in read("fold0_oob_ablation_summary.json").items():
        print(
            method,
            *(
                round(100 * regimes[r]["50"]["macro_success"], 2)
                for r in ("open_m2", "closed_world")
            ),
        )


if __name__ == "__main__":
    main()
