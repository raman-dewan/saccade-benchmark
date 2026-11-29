"""Tests on synthetic signals only; the real dataset is never required."""

import numpy as np
import pytest

from saccade_benchmark.degrade import add_noise, downsample
from saccade_benchmark.detectors import engbert_kliegl, ivt, noise_sigma
from saccade_benchmark.evaluation import (
    cohen_kappa,
    evaluate,
    f1_score,
    intercoder_agreement,
    match_events,
)
from saccade_benchmark.events import mask_to_events, remove_short
from saccade_benchmark.filters import (
    kalman_rts,
    sg_window_samples,
    velocity_kalman,
    velocity_none,
    velocity_savgol,
)
from saccade_benchmark.io import Recording
from saccade_benchmark.preprocess import (
    central_difference_velocity,
    five_point_velocity,
    pixels_to_degrees,
    speed,
)
from saccade_benchmark.synthetic import make_trace


def test_pixels_to_degrees_centre_and_scale():
    dim, res = np.array([0.38, 0.30]), np.array([1024.0, 768.0])
    ax, ay = pixels_to_degrees(np.array([512.0]), np.array([384.0]), 0.67, dim, res)
    assert ax[0] == pytest.approx(0) and ay[0] == pytest.approx(0)
    # Right edge of the screen: atan(0.19 / 0.67) = 15.83 deg
    ax, _ = pixels_to_degrees(np.array([1024.0]), np.array([384.0]), 0.67, dim, res)
    assert ax[0] == pytest.approx(np.degrees(np.arctan(0.19 / 0.67)))


def test_central_difference_of_ramp():
    fs = 500.0
    t = np.arange(100) / fs
    v = central_difference_velocity(20.0 * t, fs)
    assert np.allclose(v, 20.0)


def test_mask_events_roundtrip():
    m = np.array([0, 1, 1, 0, 0, 1, 0, 1, 1, 1], bool)
    assert mask_to_events(m) == [(1, 3), (5, 6), (7, 10)]
    assert not remove_short(m, 2)[5]


def test_ivt_recovers_synthetic_saccades():
    tr = make_trace(noise_sd=0.0)
    v = speed(central_difference_velocity(tr.x, tr.fs), central_difference_velocity(tr.y, tr.fs))
    ev = mask_to_events(ivt(v, 30.0, tr.fs))
    assert len(ev) == len(tr.saccades)
    for (t0, t1), (d0, d1) in zip(tr.saccades, ev, strict=True):
        assert abs(d0 - t0) <= 4 and abs(d1 - t1) <= 4  # within 8 ms at 500 Hz


def test_ivt_with_noise_still_finds_saccades():
    tr = make_trace(noise_sd=0.02, seed=1)
    v = speed(central_difference_velocity(tr.x, tr.fs), central_difference_velocity(tr.y, tr.fs))
    scores = evaluate(ivt(v, 60.0, tr.fs), np.where(tr.truth_mask, 2, 1))
    assert scores.event_f1 == 1.0 and scores.kappa > 0.8


def test_ivt_ignores_nan_and_min_duration():
    v = np.array([0, 100, np.nan, 100, 100, 100, 0.0])
    assert ivt(v, 50, 500.0).tolist() == [False, True, False, True, True, True, False]
    assert ivt(v, 50, 500.0, min_duration_ms=6).tolist() == [False] * 3 + [True] * 3 + [False]


def test_kappa_and_f1_known_values():
    a = np.array([1, 1, 0, 0, 0, 0, 1, 0], bool)
    assert cohen_kappa(a, a) == 1.0
    assert cohen_kappa(a, ~a) == pytest.approx(-0.46875 / 0.53125)  # po=0, pe=0.46875
    b = np.array([1, 0, 0, 0, 0, 0, 1, 1], bool)
    # tp=2 fp=1 fn=1 -> F1 = 4/6 ; po=6/8, pe=.375*.375+.625*.625
    assert f1_score(a, b) == pytest.approx(2 / 3)
    assert cohen_kappa(a, b) == pytest.approx((0.75 - 0.53125) / (1 - 0.53125))


def test_event_matching_is_one_to_one_with_iou():
    true = [(10, 20), (50, 60)]
    pred = [(11, 21), (30, 40), (52, 53)]
    assert match_events(true, pred, 0.5) == [(0, 0)]


def test_excluded_labels_do_not_count():
    labels = np.array([1, 1, 2, 2, 1, 1, 5, 5, 5, 1])
    pred = np.array([0, 0, 1, 1, 0, 0, 1, 1, 1, 0], bool)  # saccade over the blink: ignored
    s = evaluate(pred, labels)
    assert s.kappa == 1.0 and s.event_f1 == 1.0 and s.n_pred_events == 1


def test_intercoder_perfect_agreement():
    labels = np.array([1, 1, 2, 2, 1, 5, 1])
    assert intercoder_agreement(labels, labels).kappa == 1.0


def _components(tr):
    return (
        central_difference_velocity(tr.x, tr.fs),
        central_difference_velocity(tr.y, tr.fs),
    )


def test_ek_recovers_synthetic_saccades():
    tr = make_trace(noise_sd=0.01, seed=2)
    vx, vy = _components(tr)
    ev = mask_to_events(engbert_kliegl(vx, vy, tr.fs, lam=6.0))
    assert len(ev) == len(tr.saccades)
    for (t0, t1), (d0, d1) in zip(tr.saccades, ev, strict=True):
        assert abs(d0 - t0) <= 4 and abs(d1 - t1) <= 4


def test_ek_threshold_adapts_to_noise_level():
    """With 4x more noise a fixed-lambda EK still finds the saccades; a fixed I-VT threshold
    tuned for low noise produces many false alarms."""
    tr = make_trace(noise_sd=0.04, seed=3, amplitudes=(10.0, -12.0, 12.0, -10.0))
    vx, vy = _components(tr)
    truth = np.where(tr.truth_mask, 2, 1)
    ek = evaluate(engbert_kliegl(vx, vy, tr.fs, lam=6.0), truth)
    fixed = evaluate(ivt(speed(vx, vy), 15.0, tr.fs), truth)
    assert ek.event_f1 == 1.0
    assert fixed.event_precision < 0.5


def test_ek_min_duration_removes_single_sample_spike():
    n = 400
    rng = np.random.default_rng(0)
    vx, vy = rng.normal(0, 5, n), rng.normal(0, 5, n)
    vx[200] = 500.0  # one-sample artefact
    assert not engbert_kliegl(vx, vy, 500.0, lam=6.0, min_duration_ms=6).any()
    assert engbert_kliegl(vx, vy, 500.0, lam=6.0, min_duration_ms=0)[200]


def test_noise_sigma_is_robust_and_scales_as_0p6745_sd():
    rng = np.random.default_rng(0)
    v = rng.normal(0, 7.0, 20000)
    # median(v^2) of a Gaussian is 0.455 sd^2, so the estimator returns ~0.6745 * sd
    assert noise_sigma(v) == pytest.approx(0.6745 * 7.0, rel=0.05)
    v[:200] = 800.0  # 1% saccade-like samples barely move the median-based estimate
    assert noise_sigma(v) == pytest.approx(0.6745 * 7.0, rel=0.1)


def test_five_point_velocity_of_ramp_and_edges():
    fs = 500.0
    v = five_point_velocity(20.0 * np.arange(50) / fs, fs)
    assert np.allclose(v[2:-2], 20.0) and np.isnan(v[:2]).all() and np.isnan(v[-2:]).all()


# ---------------------------------------------------------------- filtering (v0.3.0)


def test_kalman_rts_tracks_clean_constant_velocity():
    fs = 250.0
    t = np.arange(500) / fs
    pos = 3.0 + 12.0 * t
    p, v = kalman_rts(pos, fs, q=1e3, r=1e-6)
    assert np.allclose(p, pos, atol=1e-2)
    assert np.allclose(v[10:-10], 12.0, atol=0.05)


def test_kalman_rts_reduces_noise_and_beats_filter_only_at_start():
    fs = 500.0
    t = np.arange(1000) / fs
    rng = np.random.default_rng(0)
    truth = 5.0 * t
    z = truth + rng.normal(0, 0.1, t.size)
    p, v = kalman_rts(z, fs, q=10.0)
    assert np.std(p - truth) < 0.5 * np.std(z - truth)
    # RTS smoothing uses future data: velocity near the start is as good as in the middle
    assert abs(np.mean(v[:50]) - 5.0) < 1.0


def test_kalman_bridges_nan_gaps():
    fs = 250.0
    pos = 2.0 * np.arange(200) / fs
    pos_gap = pos.copy()
    pos_gap[80:90] = np.nan
    p, _ = kalman_rts(pos_gap, fs, q=1e2, r=1e-4)
    assert np.allclose(p[80:90], pos[80:90], atol=0.05)


def test_savgol_velocity_of_quadratic_is_exact():
    fs = 500.0
    t = np.arange(200) / fs
    v = velocity_savgol(1.0 + 3.0 * t + 40.0 * t**2, fs, window_ms=30, polyorder=2)
    assert np.allclose(v[5:-5], 3.0 + 80.0 * t[5:-5], atol=1e-6)


def test_savgol_window_mapping():
    assert sg_window_samples(20, 500, 2) == 11
    assert sg_window_samples(10, 60, 2) == 3  # never below polyorder + 1, always odd


def test_filtering_reduces_noise_in_velocity_on_synthetic_saccades():
    tr = make_trace(noise_sd=0.05, seed=5)
    truth_v = np.gradient(make_trace(noise_sd=0.0).x, 1 / tr.fs)
    raw = velocity_none(tr.x, tr.fs)
    for v in (velocity_savgol(tr.x, tr.fs, 30), velocity_kalman(tr.x, tr.fs, q=1e5)):
        assert np.nanstd(v - truth_v) < np.nanstd(raw - truth_v)


def test_downsample_rate_length_and_antialiasing():
    fs = 500.0
    t = np.arange(5000) / fs
    # 100 Hz tone would alias into the 60 Hz band if not low-pass filtered (Nyquist = 30 Hz)
    x = np.sin(2 * np.pi * 100 * t)
    rec = Recording("s", "s", fs, x, x.copy(), {"MN": np.ones(5000, int), "RA": np.ones(5000, int)})
    low = downsample(rec, 60.0)
    assert low.fs == 60.0 and abs(len(low) - 600) <= 1
    assert np.std(low.x_deg[30:-30]) < 0.05  # strongly attenuated, not aliased
    assert downsample(rec, 500.0) is rec


def test_add_noise_is_seeded_and_has_requested_sd():
    n = 20000
    rec = Recording("s", "s", 500.0, np.zeros(n), np.zeros(n), {})
    a = add_noise(rec, 0.2, np.random.default_rng(1))
    b = add_noise(rec, 0.2, np.random.default_rng(1))
    assert np.array_equal(a.x_deg, b.x_deg) and np.std(a.x_deg) == pytest.approx(0.2, rel=0.03)
