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
