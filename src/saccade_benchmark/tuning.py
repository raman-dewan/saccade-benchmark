"""Parameter tuning on a training split and scoring on held-out recordings."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

from saccade_benchmark.evaluation import Pso, evaluate, intercoder_agreement
from saccade_benchmark.io import CODERS, Recording

# A "predictor" maps (recording, parameter) -> boolean saccade mask.
Predictor = Callable[[Recording, float], np.ndarray]


def score_table(
    recs: Sequence[Recording], predict: Predictor, param: float, pso: Pso = "exclude"
) -> pd.DataFrame:
    """One row per (recording, coder) with all metrics for parameter ``param``."""
    rows = []
    for r in recs:
        pred = predict(r, param)
        for coder in CODERS:
            s = evaluate(pred, r.labels[coder], pso)
            rows.append({"recording": r.name, "coder": coder, "param": param, **s.__dict__})
    return pd.DataFrame(rows)


def tune(
    train: Sequence[Recording],
    predict: Predictor,
    grid: Sequence[float],
    pso: Pso = "exclude",
    metric: str = "kappa",
) -> tuple[float, pd.DataFrame]:
    """Pick the grid value with the best mean ``metric`` on the training recordings."""
    curve = []
    for p in grid:
        df = score_table(train, predict, p, pso)
        curve.append({"param": p, metric: df[metric].mean()})
    curve_df = pd.DataFrame(curve)
    best = float(curve_df.loc[curve_df[metric].idxmax(), "param"])
    return best, curve_df


def ceiling_table(recs: Sequence[Recording], pso: Pso = "exclude") -> pd.DataFrame:
    """Human inter-coder agreement (MN as reference, RA scored as a detector)."""
    rows = []
    for r in recs:
        s = intercoder_agreement(r.labels["MN"], r.labels["RA"], pso)
        rows.append({"recording": r.name, "coder": "RA_vs_MN", **s.__dict__})
    return pd.DataFrame(rows)


METRICS = ["kappa", "f1_saccade", "f1_fixation", "event_f1", "event_precision", "event_recall"]


def summarize(
    df: pd.DataFrame,
    label: str,
    n_boot: int = 2000,
    seed: int = 0,
    metrics: Sequence[str] = METRICS,
) -> pd.DataFrame:
    """Mean over recordings (coders averaged first) with a 95% bootstrap CI over recordings."""
    per_rec = df.groupby("recording")[list(metrics)].mean()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(per_rec), size=(n_boot, len(per_rec)))
    rows = {}
    for m in metrics:
        vals = per_rec[m].to_numpy()
        boots = np.nanmean(vals[idx], axis=1)
        rows[m] = np.nanmean(vals)
        rows[f"{m}_lo"], rows[f"{m}_hi"] = np.nanpercentile(boots, [2.5, 97.5])
    return pd.DataFrame(rows, index=[label])
