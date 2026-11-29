"""Compare I-VT at the 45 deg/s threshold used by Andersson et al. (2017) on all 14 recordings.

Published (image stimuli, Tables 4 and 7): coders MN/RA have 376/372 saccades (mean 30/31 ms);
I-VT@45 deg/s finds 373 saccades (mean 41 ms), saccade kappa .75; human-human saccade kappa .95.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from saccade_benchmark.detectors import ivt
from saccade_benchmark.evaluation import evaluate
from saccade_benchmark.events import mask_to_events
from saccade_benchmark.io import SACCADE, load_all
from saccade_benchmark.preprocess import central_difference_velocity, speed

recs = load_all(Path(__file__).resolve().parents[1] / "data" / "lund2013")
ev = {"MN": [], "RA": [], "IVT": []}
for r in recs:
    sp = speed(
        central_difference_velocity(r.x_deg, r.fs), central_difference_velocity(r.y_deg, r.fs)
    )
    pred = ivt(sp, 45.0, r.fs)
    ev["IVT"] += [b - a for a, b in mask_to_events(pred)]
    for c in ("MN", "RA"):
        ev[c] += [b - a for a, b in mask_to_events(r.labels[c] == SACCADE)]
for k, v in ev.items():
    print(f"{k}: n={len(v)}, mean duration={np.mean(v) * 1000 / 500:.0f} ms")
for pso in ("exclude", "fixation", "saccade"):
    ks = [
        evaluate(
            ivt(
                speed(
                    central_difference_velocity(r.x_deg, r.fs),
                    central_difference_velocity(r.y_deg, r.fs),
                ),
                45.0,
                r.fs,
            ),
            r.labels[c],
            pso,
        ).kappa
        for r in recs
        for c in ("MN", "RA")
    ]
    print(f"I-VT@45 saccade kappa (PSO={pso}): {np.nanmean(ks):.2f}")

print("\nWhy raw I-VT finds ~3x more saccades than the published I-VT (noise fragmentation):")
for md in (0, 6, 12, 20):
    lens = []
    for r in recs:
        sp = speed(
            central_difference_velocity(r.x_deg, r.fs), central_difference_velocity(r.y_deg, r.fs)
        )
        lens += [b - a for a, b in mask_to_events(ivt(sp, 45.0, r.fs, md))]
    print(f"I-VT@45, min duration {md:2d} ms: n={len(lens)}, mean {np.mean(lens) * 2:.0f} ms")
