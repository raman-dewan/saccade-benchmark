"""Event detectors. All return a boolean per-sample mask that is True for saccade samples."""

from __future__ import annotations

import math

import numpy as np

from saccade_benchmark.events import remove_short


def ivt(speed: np.ndarray, threshold: float, fs: float, min_duration_ms: float = 0.0) -> np.ndarray:
    """I-VT velocity-threshold identification (Salvucci & Goldberg, 2000).

    A sample is a saccade sample if its gaze speed exceeds ``threshold`` (deg/s). Optionally,
    runs shorter than ``min_duration_ms`` are discarded. NaN speed (lost samples) is never
    a saccade.

    Args:
        speed: gaze speed in deg/s.
        threshold: velocity threshold in deg/s.
        fs: sampling rate in Hz.
        min_duration_ms: minimum saccade duration; 0 disables it.
    """
    with np.errstate(invalid="ignore"):
        mask = np.asarray(speed, float) > threshold
    if min_duration_ms > 0:
        mask = remove_short(mask, math.ceil(min_duration_ms * fs / 1000.0))
    return mask


def noise_sigma(v: np.ndarray) -> float:
    """Median-based velocity noise estimate of Engbert & Kliegl (2003).

    ``sigma = sqrt(median(v^2) - median(v)^2)``. Unlike the standard deviation it is hardly
    affected by the (rare, fast) saccade samples. For Gaussian noise it returns about 0.6745 x the
    true standard deviation, which is why typical lambda values (~5-6) are larger than 3-4.
    NaNs are ignored.
    """
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan")
    var = np.median(v**2) - np.median(v) ** 2
    return float(np.sqrt(max(var, 0.0)))


def engbert_kliegl(
    vx: np.ndarray,
    vy: np.ndarray,
    fs: float,
    lam: float = 6.0,
    min_duration_ms: float = 6.0,
) -> np.ndarray:
    """Engbert & Kliegl (2003) adaptive-threshold (micro)saccade detector.

    Per recording, the velocity noise level of each axis is estimated with the median-based
    :func:`noise_sigma`; the detection threshold is ``lam`` times that (an ellipse in velocity
    space). A sample is a saccade sample if
    ``(vx / (lam*sx))^2 + (vy / (lam*sy))^2 > 1``. Runs shorter than ``min_duration_ms``
    (default 6 ms = 3 samples at 500 Hz, as in the original paper) are discarded.

    Args:
        vx, vy: velocity components (deg/s), from any velocity estimator.
        fs: sampling rate in Hz.
        lam: threshold multiplier lambda.
        min_duration_ms: minimum saccade duration in ms.
    """
    sx, sy = noise_sigma(vx), noise_sigma(vy)
    if not (np.isfinite(sx) and np.isfinite(sy)) or sx == 0 or sy == 0:
        return np.zeros(len(vx), bool)
    with np.errstate(invalid="ignore"):
        mask = (np.asarray(vx) / (lam * sx)) ** 2 + (np.asarray(vy) / (lam * sy)) ** 2 > 1.0
    if min_duration_ms > 0:
        mask = remove_short(mask, math.ceil(min_duration_ms * fs / 1000.0 - 1e-9))
    return mask
