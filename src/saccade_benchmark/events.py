"""Helpers to turn boolean sample masks into events and back."""

from __future__ import annotations

import numpy as np


def mask_to_events(mask: np.ndarray) -> list[tuple[int, int]]:
    """Runs of True in ``mask`` as half-open ``(start, stop)`` index pairs."""
    m = np.asarray(mask, bool).astype(np.int8)
    d = np.diff(np.concatenate(([0], m, [0])))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist(), strict=True))


def events_to_mask(events: list[tuple[int, int]], n: int) -> np.ndarray:
    """Inverse of :func:`mask_to_events`."""
    mask = np.zeros(n, bool)
    for a, b in events:
        mask[a:b] = True
    return mask


def remove_short(mask: np.ndarray, min_samples: int) -> np.ndarray:
    """Drop True-runs shorter than ``min_samples``."""
    out = np.asarray(mask, bool).copy()
    for a, b in mask_to_events(out):
        if b - a < min_samples:
            out[a:b] = False
    return out
