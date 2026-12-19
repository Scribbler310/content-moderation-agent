"""Decision rules for probabilistic classifiers, tuned on dev only.

Plain argmax favours whatever the training mix favoured. Multiplying each class probability by a
weight before the argmax moves the decision boundaries; the weights are chosen to maximise dev
macro F1 by coordinate search, then frozen and applied unchanged to eval_v1.
"""
from __future__ import annotations

import numpy as np

from eval import LABELS
from eval.metrics import macro_f1


def apply_weights(probs: np.ndarray, weights: np.ndarray) -> list[str]:
    return [LABELS[i] for i in np.argmax(probs * weights, axis=1)]


def tune_weights(probs_dev: np.ndarray, y_dev: list[str], grid=None, rounds: int = 3, balanced: bool = True) -> tuple[np.ndarray, float]:
    """balanced=True: optimise class-balanced macro F1, matching eval_v1's equal label mix rather than dev's (spam is 1% of dev)."""
    grid = np.exp(np.linspace(np.log(0.25), np.log(4.0), 25)) if grid is None else grid
    w = np.ones(len(LABELS))
    best = macro_f1(y_dev, apply_weights(probs_dev, w), balanced=balanced)
    for _ in range(rounds):
        for c in range(1, len(LABELS)):  # class 0 stays at 1.0: only ratios matter
            for g in grid:
                trial = w.copy()
                trial[c] = g
                f = macro_f1(y_dev, apply_weights(probs_dev, trial), balanced=balanced)
                if f > best + 1e-9:
                    best, w = f, trial
    return w, float(best)
