"""Sample-level and event-level evaluation against human labels.

Scoring conventions (documented in the README):

* Ground truth is reduced to a binary problem: saccade (1) vs fixation (0).
* Samples a coder labelled blink, pursuit or undefined are *excluded* from scoring
  (the detectors under test do not model them). PSO samples are handled by ``pso``:
  ``"exclude"`` (default), ``"saccade"`` or ``"fixation"``.
* Event matching: a predicted and a true saccade match if their temporal intersection-over-union
  is >= 0.5; matching is one-to-one (greedy by descending IoU). Predicted events whose samples
  are mostly excluded samples are ignored (neither TP nor FP).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from saccade_benchmark.events import mask_to_events
from saccade_benchmark.io import FIXATION, PSO, SACCADE

Pso = Literal["exclude", "saccade", "fixation"]


def binary_truth(labels: np.ndarray, pso: Pso = "exclude") -> tuple[np.ndarray, np.ndarray]:
    """Return ``(is_saccade, valid)`` boolean arrays from raw coder labels."""
    labels = np.asarray(labels)
    valid = (labels == FIXATION) | (labels == SACCADE)
    sac = labels == SACCADE
    if pso == "saccade":
        valid |= labels == PSO
        sac = sac | (labels == PSO)
    elif pso == "fixation":
        valid |= labels == PSO
    return sac, valid


def cohen_kappa(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Cohen's kappa for two binary label vectors; NaN if undefined."""
    y_true = np.asarray(y_true, bool)
    y_pred = np.asarray(y_pred, bool)
    n = len(y_true)
    if n == 0:
        return float("nan")
    po = np.mean(y_true == y_pred)
    pe = y_true.mean() * y_pred.mean() + (1 - y_true.mean()) * (1 - y_pred.mean())
    if pe == 1.0:
        return float("nan")
    return float((po - pe) / (1 - pe))


def f1_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """F1 of the positive class; NaN when there are no positives in truth and prediction."""
    y_true = np.asarray(y_true, bool)
    y_pred = np.asarray(y_pred, bool)
    tp = np.sum(y_true & y_pred)
    fp = np.sum(~y_true & y_pred)
    fn = np.sum(y_true & ~y_pred)
    denom = 2 * tp + fp + fn
    return float("nan") if denom == 0 else float(2 * tp / denom)


def match_events(
    true_events: list[tuple[int, int]],
    pred_events: list[tuple[int, int]],
    iou_threshold: float = 0.5,
) -> list[tuple[int, int]]:
    """One-to-one matching of events by IoU; returns ``(true_idx, pred_idx)`` pairs."""
    cands = []
    for i, (a0, a1) in enumerate(true_events):
        for j, (b0, b1) in enumerate(pred_events):
            inter = min(a1, b1) - max(a0, b0)
            if inter <= 0:
                continue
            iou = inter / ((a1 - a0) + (b1 - b0) - inter)
            if iou >= iou_threshold:
                cands.append((iou, i, j))
    cands.sort(reverse=True)
    used_t, used_p, pairs = set(), set(), []
    for _, i, j in cands:
        if i not in used_t and j not in used_p:
            used_t.add(i)
            used_p.add(j)
            pairs.append((i, j))
    return pairs


@dataclass
class Scores:
    """Metrics for one prediction against one coder."""

    kappa: float
    f1_saccade: float
    f1_fixation: float
    event_f1: float
    event_precision: float
    event_recall: float
    n_true_events: int
    n_pred_events: int


def evaluate(
    pred_saccade: np.ndarray,
    labels: np.ndarray,
    pso: Pso = "exclude",
    iou_threshold: float = 0.5,
) -> Scores:
    """Score a boolean saccade mask against one coder's raw labels."""
    pred = np.asarray(pred_saccade, bool)
    truth, valid = binary_truth(labels, pso)
    t, p = truth[valid], pred[valid]
    kappa = cohen_kappa(t, p)
    f1s = f1_score(t, p)
    f1f = f1_score(~t, ~p)

    true_events = mask_to_events(truth & valid)
    pred_events = [
        (a, b) for a, b in mask_to_events(pred) if valid[a:b].mean() >= 0.5
    ]  # ignore events lying in excluded regions
    pairs = match_events(true_events, pred_events, iou_threshold)
    tp = len(pairs)
    prec = tp / len(pred_events) if pred_events else float("nan")
    rec = tp / len(true_events) if true_events else float("nan")
    denom = len(pred_events) + len(true_events)
    ev_f1 = 2 * tp / denom if denom else float("nan")
    return Scores(kappa, f1s, f1f, ev_f1, prec, rec, len(true_events), len(pred_events))


def intercoder_agreement(labels_a: np.ndarray, labels_b: np.ndarray, pso: Pso = "exclude"):
    """Agreement of coder B with coder A (the 'ceiling'): scores B as a detector, A as truth.

    Samples are scored only where *both* coders gave a fixation/saccade (or PSO per ``pso``).
    Events of B are matched to events of A with the same IoU rule.
    """
    ta, va = binary_truth(labels_a, pso)
    tb, vb = binary_truth(labels_b, pso)
    both = va & vb
    # Express B as a mask over A's valid samples; mark non-both samples invalid via labels.
    masked_labels = np.where(both, np.where(ta, SACCADE, FIXATION), 0)
    return evaluate(tb & both, masked_labels, pso="exclude")
