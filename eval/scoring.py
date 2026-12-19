"""Metrics for continuous scores on eval_scores_v1 (rater fractions from Civil Comments).

A pipeline's `abuse` score (0-1) is compared with the fraction of raters who called the post
toxic. Ranking (does it order posts like raters do?), separation (clear ok vs clear toxic),
calibration (does 0.3 mean about 30% of raters?) and borderline behaviour (does it hedge on
posts raters disagreed about, or answer 0 or 1 with false confidence?).
"""
from __future__ import annotations

import numpy as np


def rank(a: np.ndarray) -> np.ndarray:
    """Average ranks (ties share the mean rank), like scipy.stats.rankdata."""
    order = np.argsort(a, kind="mergesort")
    r = np.empty(len(a))
    r[order] = np.arange(1, len(a) + 1)
    vals, inv = np.unique(a, return_inverse=True)
    sums = np.bincount(inv, weights=r)
    counts = np.bincount(inv)
    return (sums / counts)[inv]


def spearman(x, y) -> float:
    rx, ry = rank(np.asarray(x, float)), rank(np.asarray(y, float))
    return float(np.corrcoef(rx, ry)[0, 1])


def auc(scores_neg, scores_pos) -> float:
    """Probability that a random positive scores above a random negative (ties count half)."""
    s = np.concatenate([scores_neg, scores_pos])
    r = rank(s)
    n0, n1 = len(scores_neg), len(scores_pos)
    return float((r[n0:].sum() - n1 * (n1 + 1) / 2) / (n0 * n1))


def calibration(pred, target, n_bins: int = 10) -> dict:
    """Bin by predicted score; compare mean prediction with mean rater fraction in each bin."""
    pred, target = np.asarray(pred, float), np.asarray(target, float)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(pred, edges[1:-1]), 0, n_bins - 1)
    bins, ece = [], 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            gap = abs(pred[m].mean() - target[m].mean())
            ece += m.mean() * gap
            bins.append({"lo": float(edges[b]), "hi": float(edges[b + 1]), "n": int(m.sum()),
                         "mean_pred": float(pred[m].mean()), "mean_rater_fraction": float(target[m].mean())})
    return {"ece": float(ece), "mae": float(np.abs(pred - target).mean()), "bins": bins}


def score_report(rows: list[dict], abuse: np.ndarray, targeted: np.ndarray | None = None) -> dict:
    """rows: eval_scores_v1 records; abuse/targeted: the pipeline's scores in the same order."""
    abuse = np.asarray(abuse, float)
    tox = np.array([r["toxicity"] for r in rows])
    grp = np.array([r["group"] for r in rows])
    border = np.char.startswith(grp.astype(str), "borderline")
    out = {
        "n": len(rows),
        "spearman_all": spearman(abuse, tox),
        "spearman_borderline": spearman(abuse[border], tox[border]),
        "auc_anchor_ok_vs_toxic": auc(abuse[grp == "anchor_ok"], abuse[grp == "anchor_toxic"]),
        "calibration_all": calibration(abuse, tox),
        "borderline_confident_rate": float(np.mean((abuse[border] < 0.05) | (abuse[border] > 0.95))),
        "mean_score_by_group": {str(g): float(abuse[grp == g].mean()) for g in sorted(set(grp))},
    }
    if targeted is not None:
        tg = np.array([r["targeted"] for r in rows])
        out["spearman_targeted_all"] = spearman(np.asarray(targeted, float), tg)
    return out
