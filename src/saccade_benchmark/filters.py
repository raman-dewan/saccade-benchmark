"""Velocity estimators with optional temporal filtering.

All estimators take a position trace in degrees (NaN = lost samples) and return velocity in
deg/s. Samples that are lost, or adjacent to a lost sample, get NaN velocity so that every
method is scored on exactly the same samples.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.signal import savgol_filter

from saccade_benchmark.preprocess import central_difference_velocity


def _fill_gaps(pos: np.ndarray) -> np.ndarray:
    """Linear interpolation across NaN gaps (constant extrapolation at the ends)."""
    pos = np.asarray(pos, float)
    bad = ~np.isfinite(pos)
    if not bad.any():
        return pos
    if bad.all():
        return np.zeros_like(pos)
    idx = np.arange(len(pos))
    return np.interp(idx, idx[~bad], pos[~bad])


def _mask_gaps(vel: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """NaN the velocity at lost samples and at their immediate neighbours."""
    bad = ~np.isfinite(pos)
    bad = bad | np.roll(bad, 1) | np.roll(bad, -1)
    out = vel.copy()
    out[bad] = np.nan
    return out


def velocity_none(pos: np.ndarray, fs: float) -> np.ndarray:
    """Baseline: central-difference velocity, no filtering."""
    return _mask_gaps(central_difference_velocity(_fill_gaps(pos), fs), pos)


def sg_window_samples(window_ms: float, fs: float, polyorder: int) -> int:
    """Odd window length in samples for ``window_ms``, at least ``polyorder + 1`` (odd)."""
    n = max(round(window_ms * fs / 1000.0), polyorder + 1)
    return n if n % 2 == 1 else n + 1


def velocity_savgol(pos: np.ndarray, fs: float, window_ms: float, polyorder: int = 2) -> np.ndarray:
    """Savitzky-Golay derivative: fit a polynomial in a sliding window, differentiate it.

    ``window_ms`` is converted to an odd number of samples (never below ``polyorder + 1``;
    with order 2 and 3 samples this reduces to the central difference).
    """
    w = sg_window_samples(window_ms, fs, polyorder)
    filled = _fill_gaps(pos)
    if w > len(filled):
        raise ValueError("window longer than signal")
    v = savgol_filter(filled, w, polyorder, deriv=1, delta=1.0 / fs, mode="interp")
    return _mask_gaps(v, pos)


def estimate_noise_variance(pos: np.ndarray) -> float:
    """Robust white-noise variance from second differences.

    For white noise of variance s^2 the second difference has variance 6 s^2; the MAD makes the
    estimate insensitive to saccades. NaNs are ignored.
    """
    d2 = np.diff(np.asarray(pos, float), n=2)
    d2 = d2[np.isfinite(d2)]
    if d2.size == 0:
        return 1e-4
    mad = np.median(np.abs(d2 - np.median(d2)))
    sd = 1.4826 * mad / math.sqrt(6.0)
    return max(sd * sd, 1e-8)


def kalman_rts(
    pos: np.ndarray, fs: float, q: float, r: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Constant-velocity Kalman filter followed by a Rauch-Tung-Striebel smoother.

    State ``[position, velocity]``; dynamics ``p' = p + v dt``, ``v' = v`` driven by white
    acceleration noise with power spectral density ``q`` (deg^2/s^3), giving the standard
    discrete process covariance ``q * [[dt^3/3, dt^2/2], [dt^2/2, dt]]``. Measurement is
    position with variance ``r`` (deg^2; estimated from the data with
    :func:`estimate_noise_variance` if None). NaN measurements skip the update step, so
    gaps are bridged by the motion model.

    Returns:
        (smoothed position, smoothed velocity), both of the input length.
    """
    z = np.asarray(pos, float)
    n = len(z)
    if r is None:
        r = estimate_noise_variance(z)
    dt = 1.0 / fs
    q11, q12, q22 = q * dt**3 / 3.0, q * dt**2 / 2.0, q * dt
    first = np.flatnonzero(np.isfinite(z))
    if first.size == 0:
        return np.full(n, np.nan), np.full(n, np.nan)
    # filtered (xf) and predicted (xp) means / covariances, stored per step
    xf_p, xf_v = [0.0] * n, [0.0] * n
    pf = [(0.0, 0.0, 0.0)] * n
    xp_p, xp_v = [0.0] * n, [0.0] * n
    pp = [(0.0, 0.0, 0.0)] * n
    p_, v_ = float(z[first[0]]), 0.0
    c11, c12, c22 = r, 0.0, 1e4  # weak prior on velocity
    zl = z.tolist()
    for k in range(n):
        if k > 0:  # predict
            p_ = p_ + v_ * dt
            c11, c12, c22 = (
                c11 + dt * (2.0 * c12 + dt * c22) + q11,
                c12 + dt * c22 + q12,
                c22 + q22,
            )
        xp_p[k], xp_v[k], pp[k] = p_, v_, (c11, c12, c22)
        zk = zl[k]
        if zk == zk:  # update (not NaN)
            s = c11 + r
            k1, k2 = c11 / s, c12 / s
            innov = zk - p_
            p_ += k1 * innov
            v_ += k2 * innov
            c11, c12, c22 = (1 - k1) * c11, c12 - k1 * c12, c22 - k2 * c12
        xf_p[k], xf_v[k], pf[k] = p_, v_, (c11, c12, c22)
    # RTS backward pass
    sp, sv = xf_p[:], xf_v[:]
    for k in range(n - 2, -1, -1):
        f11, f12, f22 = pf[k]
        m11, m12, m22 = pp[k + 1]
        # gain G = Pf F^T Pp^-1 with F = [[1, dt], [0, 1]]
        a11, a12 = f11 + dt * f12, f12  # (Pf F^T) row 1
        a21, a22 = f12 + dt * f22, f22  # row 2
        det = m11 * m22 - m12 * m12
        i11, i12, i22 = m22 / det, -m12 / det, m11 / det
        g11, g12 = a11 * i11 + a12 * i12, a11 * i12 + a12 * i22
        g21, g22 = a21 * i11 + a22 * i12, a21 * i12 + a22 * i22
        dp, dv = sp[k + 1] - xp_p[k + 1], sv[k + 1] - xp_v[k + 1]
        sp[k] = xf_p[k] + g11 * dp + g12 * dv
        sv[k] = xf_v[k] + g21 * dp + g22 * dv
    return np.asarray(sp), np.asarray(sv)


def velocity_kalman(pos: np.ndarray, fs: float, q: float) -> np.ndarray:
    """Velocity from the constant-velocity Kalman filter + RTS smoother (see :func:`kalman_rts`)."""
    _, v = kalman_rts(pos, fs, q)
    return _mask_gaps(v, pos)
