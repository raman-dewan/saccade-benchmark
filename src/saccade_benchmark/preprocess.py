"""Pixel-to-degree conversion and velocity estimation."""

from __future__ import annotations

import numpy as np


def pixels_to_degrees(
    x_px: np.ndarray,
    y_px: np.ndarray,
    view_dist: float,
    screen_dim: np.ndarray,
    screen_res: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert gaze position in pixels to angular position in degrees.

    The eye sits on the screen normal through the screen centre at distance ``view_dist`` (m).
    A point at metric offset (X, Y) from the screen centre has azimuth atan(X / d) and
    elevation atan(Y / sqrt(X^2 + d^2)) (Fick angles), so velocities in deg/s are not
    distorted for peripheral gaze the way a per-axis small-angle conversion would be.

    Args:
        x_px, y_px: gaze in pixels (origin top-left, y down).
        view_dist: eye-to-screen distance in metres.
        screen_dim: physical (width, height) in metres.
        screen_res: (width, height) in pixels.
    """
    X = (np.asarray(x_px, float) - screen_res[0] / 2) * (screen_dim[0] / screen_res[0])
    Y = (np.asarray(y_px, float) - screen_res[1] / 2) * (screen_dim[1] / screen_res[1])
    az = np.degrees(np.arctan2(X, view_dist))
    el = np.degrees(np.arctan2(Y, np.hypot(X, view_dist)))
    return az, el


def central_difference_velocity(pos: np.ndarray, fs: float) -> np.ndarray:
    """Velocity (units/s) by central difference: (p[i+1] - p[i-1]) / (2 / fs).

    One-sided differences are used at the two ends. NaN gaps propagate to their neighbours.
    """
    return np.gradient(np.asarray(pos, float), 1.0 / fs)


def speed(vx: np.ndarray, vy: np.ndarray) -> np.ndarray:
    """Euclidean gaze speed from velocity components."""
    return np.hypot(vx, vy)


def five_point_velocity(pos: np.ndarray, fs: float) -> np.ndarray:
    """Engbert & Kliegl's (2003) smoothed velocity over five samples.

    ``v[i] = (p[i+2] + p[i+1] - p[i-1] - p[i-2]) * fs / 6``. It averages two central-difference
    estimates, so it is a mild low-pass differentiator. The two samples at each end are NaN.
    """
    p = np.asarray(pos, float)
    v = np.full(p.shape, np.nan)
    v[2:-2] = (p[4:] + p[3:-1] - p[1:-3] - p[:-4]) * fs / 6.0
    return v
