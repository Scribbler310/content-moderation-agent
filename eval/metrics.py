"""Per-label precision/recall/F1, macro F1, confusion matrix, per-slice scores, bootstrap CIs.

Written out by hand (not sklearn) so the math is visible; tests/test_metrics.py checks it
against scikit-learn on toy data.
"""
from __future__ import annotations

import numpy as np

from eval import LABELS


def confusion(y_true: list[str], y_pred: list[str], labels: list[str] = LABELS, balanced: bool = False) -> np.ndarray:
    """Rows = true label, columns = predicted label. Predictions outside `labels` (e.g. 'invalid') count as wrong for every label.

    balanced=True rescales each row to the same total, i.e. scores as if every true label were equally
    common. Used when tuning on dev, whose label mix differs from the balanced eval set.
    """
    idx = {l: i for i, l in enumerate(labels)}
    m = np.zeros((len(labels), len(labels) + 1), dtype=float if balanced else int)  # last column: invalid / unknown
    for t, p in zip(y_true, y_pred):
        if t in idx:
            m[idx[t], idx.get(p, len(labels))] += 1
    if balanced:
        rows = m.sum(axis=1, keepdims=True)
        m = np.divide(m, rows, out=np.zeros_like(m), where=rows > 0)
    return m


def per_label(y_true: list[str], y_pred: list[str], labels: list[str] = LABELS, balanced: bool = False) -> dict[str, dict[str, float]]:
    m = confusion(y_true, y_pred, labels, balanced)
    out = {}
    for i, l in enumerate(labels):
        tp = m[i, i]
        fp = m[:, i].sum() - tp
        fn = m[i, :].sum() - tp
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        out[l] = {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(round(m[i, :].sum())) if not balanced else 1}
    return out


def macro_f1(y_true, y_pred, labels=LABELS, balanced: bool = False) -> float:
    return float(np.mean([v["f1"] for v in per_label(y_true, y_pred, labels, balanced).values()]))


def micro_f1(y_true, y_pred) -> float:
    """For single-label classification micro F1 equals accuracy (invalid outputs count as wrong)."""
    return float(np.mean([t == p for t, p in zip(y_true, y_pred)]))


def bootstrap_ci(y_true, y_pred, stat=macro_f1, n: int = 1000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap: resample posts with replacement, recompute the statistic, take the 2.5/97.5 percentiles."""
    rng = np.random.default_rng(seed)
    yt, yp = np.asarray(y_true, dtype=object), np.asarray(y_pred, dtype=object)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(yt), len(yt))
        vals.append(stat(list(yt[i]), list(yp[i])))
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def report(rows: list[dict], y_pred: list[str], n_boot: int = 1000) -> dict:
    """rows: eval records with 'label' and 'slice'. Returns everything the run record stores."""
    y_true = [r["label"] for r in rows]
    lo, hi = bootstrap_ci(y_true, y_pred, n=n_boot)
    out = {
        "n": len(rows),
        "macro_f1": macro_f1(y_true, y_pred),
        "macro_f1_ci95": [lo, hi],
        "accuracy": micro_f1(y_true, y_pred),
        "invalid_rate": float(np.mean([p not in LABELS for p in y_pred])),
        "per_label": per_label(y_true, y_pred),
        "confusion": {"labels": LABELS + ["invalid"], "rows_true": LABELS, "matrix": confusion(y_true, y_pred).tolist()},
        "slices": {},
    }
    for s in sorted({r["slice"] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r["slice"] == s]
        st, sp = [y_true[i] for i in idx], [y_pred[i] for i in idx]
        present = [l for l in LABELS if l in st]
        out["slices"][s] = {"n": len(idx), "accuracy": micro_f1(st, sp),
                            "macro_f1_present_labels": macro_f1(st, sp, present) if present else None}
    return out


def paired_bootstrap_diff(y_true, pred_a, pred_b, stat=macro_f1, n: int = 1000, seed: int = 0) -> dict:
    """Difference stat(A) - stat(B) on the SAME resampled posts each time.

    Pairing removes the shared "easy or hard sample" noise, so it detects differences that two
    separate, overlapping confidence intervals would hide.
    """
    rng = np.random.default_rng(seed)
    yt, a, b = (np.asarray(v, dtype=object) for v in (y_true, pred_a, pred_b))
    d = []
    for _ in range(n):
        i = rng.integers(0, len(yt), len(yt))
        d.append(stat(list(yt[i]), list(a[i])) - stat(list(yt[i]), list(b[i])))
    return {"diff": float(stat(list(yt), list(a)) - stat(list(yt), list(b))),
            "ci95": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))],
            "p_a_not_better": float(np.mean(np.asarray(d) <= 0))}
