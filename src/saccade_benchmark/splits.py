"""Train/test splitting by participant (never by sample, never splitting a participant)."""

from __future__ import annotations

import numpy as np

from saccade_benchmark.io import Recording


def split_by_participant(
    recs: list[Recording], test_fraction: float = 0.35, seed: int = 0
) -> tuple[list[Recording], list[Recording]]:
    """Split recordings into train/test so that no participant appears in both.

    Participants are shuffled with a fixed seed and ~``test_fraction`` of them go to test.
    """
    people = sorted({r.participant for r in recs})
    rng = np.random.default_rng(seed)
    rng.shuffle(people)
    n_test = max(1, round(test_fraction * len(people)))
    test_people = set(people[:n_test])
    train = [r for r in recs if r.participant not in test_people]
    test = [r for r in recs if r.participant in test_people]
    return train, test
