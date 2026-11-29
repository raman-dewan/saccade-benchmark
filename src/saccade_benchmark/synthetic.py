"""Synthetic gaze signals with known saccades, for tests and sanity checks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SyntheticTrace:
    """A synthetic horizontal/vertical gaze trace and its ground-truth saccades."""

    x: np.ndarray  # degrees
    y: np.ndarray
    fs: float
    saccades: list[tuple[int, int]]  # half-open sample intervals of the true movement

    @property
    def truth_mask(self) -> np.ndarray:
        m = np.zeros(len(self.x), bool)
        for a, b in self.saccades:
            m[a:b] = True
        return m


def minimum_jerk(n: int) -> np.ndarray:
    """Normalised minimum-jerk position profile (0 -> 1) over ``n`` samples."""
    tau = np.linspace(0.0, 1.0, n)
    return 10 * tau**3 - 15 * tau**4 + 6 * tau**5


def make_trace(
    fs: float = 500.0,
    fixation_ms: float = 300.0,
    amplitudes: tuple[float, ...] = (8.0, -6.0, 10.0, -12.0),
    duration_ms: float = 50.0,
    noise_sd: float = 0.0,
    seed: int = 0,
) -> SyntheticTrace:
    """Alternating fixations and diagonal minimum-jerk saccades.

    ``duration_ms`` is the saccade duration; peak speed of an A-degree saccade is
    ``1.875 * A / duration`` (e.g. ~375 deg/s for 10 deg in 50 ms).
    """
    rng = np.random.default_rng(seed)
    nfix = round(fixation_ms * fs / 1000)
    nsac = round(duration_ms * fs / 1000)
    x, y, sacs = [], [], []
    px = py = 0.0
    pos = 0
    x.append(np.full(nfix, px))
    y.append(np.full(nfix, py))
    pos += nfix
    for a in amplitudes:
        prof = minimum_jerk(nsac)
        x.append(px + a * prof)
        y.append(py + 0.5 * a * prof)
        sacs.append((pos, pos + nsac))
        pos += nsac
        px += a
        py += 0.5 * a
        x.append(np.full(nfix, px))
        y.append(np.full(nfix, py))
        pos += nfix
    x = np.concatenate(x)
    y = np.concatenate(y)
    if noise_sd > 0:
        x = x + rng.normal(0, noise_sd, x.shape)
        y = y + rng.normal(0, noise_sd, y.shape)
    return SyntheticTrace(x, y, fs, sacs)
