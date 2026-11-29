"""Signal degradation: anti-aliased downsampling and additive Gaussian noise."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy.signal import resample_poly

from saccade_benchmark.io import Recording


def downsample(rec: Recording, fs_new: float) -> Recording:
    """Resample to ``fs_new`` Hz with an anti-aliasing FIR low-pass (polyphase resampling).

    Lost samples (NaN) are interpolated before filtering and re-applied afterwards at the
    nearest original sample. Labels are taken from the original sample nearest in time to each
    new sample.
    """
    if fs_new == rec.fs:
        return rec
    frac = Fraction(fs_new / rec.fs).limit_denominator(1000)
    up, down = frac.numerator, frac.denominator
    n_new = int(np.ceil(len(rec) * up / down))
    src_idx = np.minimum(np.round(np.arange(n_new) * down / up).astype(int), len(rec) - 1)

    def rs(x: np.ndarray) -> np.ndarray:
        bad = ~np.isfinite(x)
        idx = np.arange(len(x))
        filled = np.interp(idx, idx[~bad], x[~bad]) if bad.any() else x
        y = resample_poly(filled, up, down, padtype="line")[:n_new]
        y[bad[src_idx]] = np.nan
        return y

    return Recording(
        name=rec.name,
        participant=rec.participant,
        fs=float(fs_new),
        x_deg=rs(rec.x_deg),
        y_deg=rs(rec.y_deg),
        labels={c: lab[src_idx] for c, lab in rec.labels.items()},
    )


def add_noise(rec: Recording, sd_deg: float, rng: np.random.Generator) -> Recording:
    """Add i.i.d. Gaussian noise (std ``sd_deg`` in degrees) to each gaze coordinate."""
    if sd_deg <= 0:
        return rec
    return Recording(
        name=rec.name,
        participant=rec.participant,
        fs=rec.fs,
        x_deg=rec.x_deg + rng.normal(0.0, sd_deg, len(rec)),
        y_deg=rec.y_deg + rng.normal(0.0, sd_deg, len(rec)),
        labels=rec.labels,
    )
