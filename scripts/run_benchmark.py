"""Reproduce all results: ``python scripts/run_benchmark.py``.

Writes CSVs to results/ and figures to figures/. Seeds are fixed. Requires
``python scripts/download_data.py`` to have been run first.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from saccade_benchmark.detectors import ivt
from saccade_benchmark.io import load_all
from saccade_benchmark.plots import plot_example, plot_tuning_curve
from saccade_benchmark.preprocess import central_difference_velocity, speed
from saccade_benchmark.splits import split_by_participant
from saccade_benchmark.tuning import ceiling_table, score_table, tune

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "lund2013"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
SEED = 0
IVT_GRID = [float(v) for v in range(20, 401, 10)]


def baseline_speed(rec):
    vx = central_difference_velocity(rec.x_deg, rec.fs)
    vy = central_difference_velocity(rec.y_deg, rec.fs)
    return speed(vx, vy)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    recs = load_all(DATA)
    train, test = split_by_participant(recs, seed=SEED)
    print(f"{len(recs)} recordings; train={len(train)} test={len(test)}")
    cache = {r.name: baseline_speed(r) for r in recs}

    def predict_ivt(rec, thr):
        return ivt(cache[rec.name], thr, rec.fs)

    best, curve = tune(train, predict_ivt, IVT_GRID)
    curve.to_csv(RESULTS / "ivt_tuning_curve.csv", index=False)
    print(f"I-VT best threshold on train: {best} deg/s")
    plot_tuning_curve(curve, best, "I-VT threshold (deg/s)", FIGURES / "ivt_tuning_curve.png")
    ex = test[0]
    plot_example(
        ex,
        cache[ex.name],
        predict_ivt(ex, best),
        f"{ex.name}: I-VT @ {best:g} deg/s",
        FIGURES / "example_ivt.png",
    )
    test_scores = score_table(test, predict_ivt, best)
    test_scores.insert(0, "detector", "I-VT")
    ceil = ceiling_table(test)
    test_scores.to_csv(RESULTS / "main_test_scores.csv", index=False)
    ceil.to_csv(RESULTS / "intercoder_ceiling_test.csv", index=False)
    cols = ["kappa", "f1_saccade", "f1_fixation", "event_f1", "event_precision", "event_recall"]
    summary = pd.concat(
        [test_scores[cols].mean().rename("I-VT"), ceil[cols].mean().rename("human (RA vs MN)")],
        axis=1,
    ).T
    summary.to_csv(RESULTS / "main_summary.csv")
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
