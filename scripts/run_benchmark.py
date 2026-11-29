"""Reproduce all results: ``python scripts/run_benchmark.py``.

Writes CSVs to results/ and figures to figures/. Seeds are fixed. Requires
``python scripts/download_data.py`` to have been run first.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from saccade_benchmark.detectors import engbert_kliegl, ivt
from saccade_benchmark.io import load_all
from saccade_benchmark.plots import (
    plot_delta,
    plot_example,
    plot_study,
    plot_summary,
    plot_tuning_curve,
)
from saccade_benchmark.preprocess import (
    central_difference_velocity,
    five_point_velocity,
    speed,
)
from saccade_benchmark.splits import split_by_participant
from saccade_benchmark.study import run_study, summarize_study
from saccade_benchmark.tuning import ceiling_table, score_table, summarize, tune

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "lund2013"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
SEED = 0
IVT_GRID = [float(v) for v in range(20, 401, 10)]
EK_GRID = [x / 2 for x in range(2, 41)]  # lambda 1 .. 20


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    recs = load_all(DATA)
    train, test = split_by_participant(recs, seed=SEED)
    print(f"{len(recs)} recordings; train={len(train)} test={len(test)}")
    pd.DataFrame(
        {
            "recording": [r.name for r in recs],
            "split": ["train" if r in train else "test" for r in recs],
        }
    ).to_csv(RESULTS / "split.csv", index=False)

    vel_cd = {
        r.name: (
            central_difference_velocity(r.x_deg, r.fs),
            central_difference_velocity(r.y_deg, r.fs),
        )
        for r in recs
    }
    vel_5p = {
        r.name: (five_point_velocity(r.x_deg, r.fs), five_point_velocity(r.y_deg, r.fs))
        for r in recs
    }

    detectors = {
        "I-VT": (lambda r, p: ivt(speed(*vel_cd[r.name]), p, r.fs), IVT_GRID, "threshold (deg/s)"),
        "EK (central diff)": (
            lambda r, p: engbert_kliegl(*vel_cd[r.name], r.fs, lam=p),
            EK_GRID,
            "lambda",
        ),
        "EK (5-point velocity)": (
            lambda r, p: engbert_kliegl(*vel_5p[r.name], r.fs, lam=p),
            EK_GRID,
            "lambda",
        ),
    }

    summaries, all_scores, tuned = [], [], []
    for pso in ("exclude", "saccade", "fixation"):
        for name, (predict, grid, xlabel) in detectors.items():
            best, curve = tune(train, predict, grid, pso=pso)
            tuned.append({"detector": name, "pso": pso, "param": best})
            scores = score_table(test, predict, best, pso=pso)
            scores.insert(0, "detector", name)
            scores.insert(1, "pso", pso)
            all_scores.append(scores)
            summaries.append(summarize(scores, name).assign(pso=pso))
            print(f"[{pso}] {name}: best param on train = {best:g}")
            if pso == "exclude":
                tag = (
                    name.lower()
                    .replace(" ", "_")
                    .replace("(", "")
                    .replace(")", "")
                    .replace("-", "")
                )
                curve.to_csv(RESULTS / f"tuning_curve_{tag}.csv", index=False)
                plot_tuning_curve(curve, best, xlabel, FIGURES / f"tuning_{tag}.png")
                if name != "EK (5-point velocity)":
                    ex = next(r for r in test if r.name.startswith("TL28"))
                    plot_example(
                        ex,
                        speed(*vel_cd[ex.name]),
                        predict(ex, best),
                        f"{ex.name}: {name} @ {best:g}",
                        FIGURES / f"example_{tag}.png",
                    )
        ceil = ceiling_table(test, pso=pso)
        all_scores.append(ceil.assign(detector="Human (RA vs MN)", pso=pso))
        summaries.append(summarize(ceil, "Human (RA vs MN)").assign(pso=pso))

    pd.DataFrame(tuned).to_csv(RESULTS / "tuned_params.csv", index=False)
    pd.concat(all_scores).to_csv(RESULTS / "main_test_scores.csv", index=False)
    summary = pd.concat(summaries)
    summary.index.name = "detector"
    summary.to_csv(RESULTS / "main_summary.csv")
    main_tbl = summary[summary.pso == "exclude"]
    print(main_tbl[["kappa", "f1_saccade", "f1_fixation", "event_f1"]].round(3).to_string())
    plot_summary(main_tbl, FIGURES / "main_comparison.png")

    print("Filtering study (this takes a few minutes) ...")
    study = run_study(recs, {r.name for r in train}, seed=SEED)
    study.to_csv(RESULTS / "filtering_scores.csv", index=False)
    ssum, sdelta, kf_sg = summarize_study(study, seed=SEED)
    kf_sg.to_csv(RESULTS / "filtering_kalman_minus_savgol.csv", index=False)
    ssum.to_csv(RESULTS / "filtering_summary.csv", index=False)
    sdelta.to_csv(RESULTS / "filtering_delta_vs_none.csv", index=False)
    plot_study(ssum, "kappa", "sample-level kappa", FIGURES / "filtering_kappa.png")
    plot_study(ssum, "event_f1", "event F1", FIGURES / "filtering_event_f1.png")
    plot_delta(sdelta, "kappa", "Δ kappa vs no filter", FIGURES / "filtering_delta_kappa.png")
    plot_delta(
        sdelta, "event_f1", "Δ event F1 vs no filter", FIGURES / "filtering_delta_event_f1.png"
    )


if __name__ == "__main__":
    main()
