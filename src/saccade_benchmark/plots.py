"""Figures."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from saccade_benchmark.io import SACCADE, Recording  # noqa: E402


def plot_tuning_curve(curve: pd.DataFrame, best: float, xlabel: str, path) -> None:
    """Training-set kappa against the detector parameter."""
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.plot(curve["param"], curve["kappa"], "-o", ms=3)
    ax.axvline(best, color="tab:red", ls="--", label=f"best = {best:g}")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("mean sample-level kappa (train)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_example(
    rec: Recording, speed: np.ndarray, pred: np.ndarray, title: str, path, window_s=(0.0, 4.0)
) -> None:
    """Speed trace with coder saccades (shaded, MN) and detector saccades (bars)."""
    t = np.arange(len(rec)) / rec.fs
    sel = (t >= window_s[0]) & (t < window_s[1])
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.plot(t[sel], speed[sel], lw=0.8, color="k")
    ax.fill_between(
        t[sel],
        0,
        1,
        where=(rec.labels["MN"] == SACCADE)[sel],
        transform=ax.get_xaxis_transform(),
        color="tab:green",
        alpha=0.3,
        label="coder MN saccade",
    )
    ax.fill_between(
        t[sel],
        0.9,
        1,
        where=pred[sel],
        transform=ax.get_xaxis_transform(),
        color="tab:red",
        label="detector saccade",
    )
    ax.set_xlabel("time (s)")
    ax.set_ylabel("speed (deg/s)")
    ax.set_title(title, fontsize=9)
    ax.legend(loc="upper right", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_summary(summary: pd.DataFrame, path) -> None:
    """Bar chart of kappa and event F1 per detector with bootstrap CIs over recordings."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, m, title in zip(
        axes,
        ["kappa", "event_f1"],
        ["Sample-level kappa", "Event-level F1 (IoU >= 0.5)"],
        strict=True,
    ):
        y = np.arange(len(summary))
        err = np.vstack([summary[m] - summary[f"{m}_lo"], summary[f"{m}_hi"] - summary[m]])
        ax.barh(y, summary[m], xerr=err, color="tab:blue", alpha=0.8, capsize=3)
        ax.set_yticks(y, summary.index)
        ax.set_title(title, fontsize=10)
        ax.set_xlim(0, 1)
        ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
