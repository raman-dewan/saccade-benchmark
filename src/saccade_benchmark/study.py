"""The filtering study: does temporal filtering improve saccade detection under noise / low rate?

For every condition (sampling rate x added noise level x noise repetition) and every detector
(I-VT, Engbert-Kliegl) and every velocity estimator (none, Savitzky-Golay, Kalman+RTS):

1. degrade all recordings (anti-aliased downsampling first, then Gaussian noise at the new rate);
2. on the *training* recordings, grid-search the estimator's smoothing parameter *and* the
   detector parameter (threshold / lambda) to maximise mean sample-level kappa;
3. score the chosen configuration on the held-out *test* recordings.

Every method therefore gets the same tuning budget under the same degraded data.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd

from saccade_benchmark.degrade import add_noise, downsample
from saccade_benchmark.detectors import engbert_kliegl, ivt
from saccade_benchmark.evaluation import binary_truth, evaluate
from saccade_benchmark.filters import (
    sg_window_samples,
    velocity_kalman,
    velocity_none,
    velocity_savgol,
)
from saccade_benchmark.io import CODERS, Recording
from saccade_benchmark.preprocess import speed

RATES = (500, 250, 120, 60)
NOISE_SD = (0.0, 0.05, 0.1, 0.2, 0.4)  # extra white noise (deg), on top of the tracker's own
N_REPS = 3
SG_WINDOWS_MS = (10, 20, 30, 40, 60, 80)
SG_ORDERS = (2, 3)
KALMAN_Q = tuple(float(q) for q in np.logspace(3, 10, 8))  # deg^2/s^3
IVT_GRID = tuple(float(v) for v in np.geomspace(10, 1500, 40))
EK_GRID = tuple(x / 2 for x in range(2, 61))  # lambda 1 .. 30


def filter_configs(fs: float) -> dict[str, list]:
    """Candidate smoothing parameters for each estimator at sampling rate ``fs``."""
    sg = sorted({(sg_window_samples(w, fs, o), o) for w in SG_WINDOWS_MS for o in SG_ORDERS})
    return {
        "none": [None],
        "savgol": sg,  # (window samples, polyorder)
        "kalman": list(KALMAN_Q),
    }


def estimate_velocity(rec: Recording, method: str, cfg) -> tuple[np.ndarray, np.ndarray]:
    """Velocity components (deg/s) of ``rec`` using estimator ``method`` with parameter ``cfg``."""
    if method == "none":
        f = velocity_none
    elif method == "savgol":
        win, order = cfg

        def f(p, fs):
            return velocity_savgol(p, fs, window_ms=win * 1000.0 / fs, polyorder=order)
    elif method == "kalman":

        def f(p, fs):
            return velocity_kalman(p, fs, q=cfg)
    else:
        raise ValueError(method)
    return f(rec.x_deg, rec.fs), f(rec.y_deg, rec.fs)


DETECTORS: dict[str, tuple[Callable, Sequence[float]]] = {
    "I-VT": (lambda vx, vy, fs, p: ivt(speed(vx, vy), p, fs), IVT_GRID),
    "EK": (lambda vx, vy, fs, p: engbert_kliegl(vx, vy, fs, lam=p), EK_GRID),
}


class _FastKappa:
    """Vectorised sample-level kappa against both coders for tuning."""

    def __init__(self, rec: Recording):
        self.items = []
        for c in CODERS:
            truth, valid = binary_truth(rec.labels[c])
            self.items.append((truth[valid], valid))

    def mean_kappa(self, pred: np.ndarray) -> float:
        ks = []
        for t, valid in self.items:
            p = pred[valid]
            po = np.mean(t == p)
            pe = t.mean() * p.mean() + (1 - t.mean()) * (1 - p.mean())
            ks.append((po - pe) / (1 - pe) if pe < 1 else 0.0)
        return float(np.mean(ks))


@dataclass(frozen=True)
class Condition:
    """One degradation condition."""

    rate: int
    noise: float
    rep: int


def degrade_all(recs: Sequence[Recording], cond: Condition, seed: int) -> list[Recording]:
    """Downsample then add noise to every recording; deterministic given ``seed``."""
    out = []
    for i, r in enumerate(recs):
        rng = np.random.default_rng([seed, cond.rate, round(cond.noise * 1000), cond.rep, i])
        out.append(add_noise(downsample(r, cond.rate), cond.noise, rng))
    return out


def run_condition(args) -> list[dict]:
    """Tune on train, score on test for one condition (all detectors and estimators)."""
    recs, train_names, cond, seed = args
    deg = degrade_all(recs, cond, seed)
    train = [r for r in deg if r.name in train_names]
    test = [r for r in deg if r.name not in train_names]
    fs = float(cond.rate)
    fast = {r.name: _FastKappa(r) for r in train}
    vel_cache: dict = {}

    def vel(rec, method, cfg):
        key = (rec.name, method, cfg)
        if key not in vel_cache:
            vel_cache[key] = estimate_velocity(rec, method, cfg)
        return vel_cache[key]

    rows = []
    for det_name, (det, grid) in DETECTORS.items():
        for method, cfgs in filter_configs(fs).items():
            best = (-np.inf, None, None)
            for cfg in cfgs:
                vels = [vel(r, method, cfg) for r in train]
                for p in grid:
                    k = np.mean(
                        [
                            fast[r.name].mean_kappa(det(*v, fs, p))
                            for r, v in zip(train, vels, strict=True)
                        ]
                    )
                    if k > best[0]:
                        best = (k, cfg, p)
            train_kappa, cfg, p = best
            for r in test:
                pred = det(*vel(r, method, cfg), fs, p)
                for coder in CODERS:
                    s = evaluate(pred, r.labels[coder])
                    rows.append(
                        {
                            "detector": det_name,
                            "filter": method,
                            "rate": cond.rate,
                            "noise": cond.noise,
                            "rep": cond.rep,
                            "recording": r.name,
                            "coder": coder,
                            "filter_param": str(cfg),
                            "detector_param": p,
                            "train_kappa": train_kappa,
                            **s.__dict__,
                        }
                    )
    return rows


def run_study(
    recs: Sequence[Recording],
    train_names: set[str],
    seed: int = 0,
    rates: Sequence[int] = RATES,
    noises: Sequence[float] = NOISE_SD,
    n_reps: int = N_REPS,
    workers: int | None = None,
) -> pd.DataFrame:
    """Run all conditions (in parallel) and return one long results table."""
    conds = [Condition(r, n, k) for r, n, k in itertools.product(rates, noises, range(n_reps))]
    jobs = [(list(recs), train_names, c, seed) for c in conds]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(run_condition, jobs))
    return pd.DataFrame([row for res in results for row in res])


def summarize_study(
    df: pd.DataFrame, n_boot: int = 2000, seed: int = 0
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Aggregate the long table.

    Returns ``(summary, delta, kalman_vs_savgol)``. ``summary`` has, per
    detector/filter/rate/noise, the mean over test recordings (reps and coders averaged first)
    with a 95% bootstrap CI over recordings. ``delta`` holds the *paired* per-recording
    difference to the unfiltered baseline (filter minus none) with a bootstrap CI and the number
    of recordings that improved; ``kalman_vs_savgol`` is the same paired comparison of
    Kalman+RTS minus Savitzky-Golay.
    """
    keys = ["detector", "filter", "rate", "noise"]
    metrics = ["kappa", "event_f1", "f1_saccade"]
    per_rec = df.groupby([*keys, "recording"])[metrics].mean().reset_index()
    rng = np.random.default_rng(seed)

    def boot(vals: np.ndarray) -> tuple[float, float, float]:
        idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
        b = np.nanmean(vals[idx], axis=1)
        return float(np.nanmean(vals)), *np.nanpercentile(b, [2.5, 97.5])

    srows = []
    for k, g in per_rec.groupby(keys):
        row = dict(zip(keys, k, strict=True))
        for m in metrics:
            row[m], row[f"{m}_lo"], row[f"{m}_hi"] = boot(g[m].to_numpy())
        srows.append(row)

    def paired(target: list[str], reference: str) -> pd.DataFrame:
        ref = per_rec[per_rec["filter"] == reference].set_index(
            ["detector", "rate", "noise", "recording"]
        )
        rows = []
        for k, g in per_rec[per_rec["filter"].isin(target)].groupby(keys):
            row = dict(zip(keys, k, strict=True))
            b = ref.loc[[(row["detector"], row["rate"], row["noise"], r) for r in g["recording"]]]
            for m in metrics:
                d = g[m].to_numpy() - b[m].to_numpy()
                row[f"d_{m}"], row[f"d_{m}_lo"], row[f"d_{m}_hi"] = boot(d)
                if m == "kappa":
                    row["n_improved"], row["n_recordings"] = int((d > 0).sum()), len(d)
            rows.append(row)
        return pd.DataFrame(rows)

    return (
        pd.DataFrame(srows),
        paired(["savgol", "kalman"], "none"),
        paired(["kalman"], "savgol"),
    )
