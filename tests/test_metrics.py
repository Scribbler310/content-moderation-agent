"""The hand-written metrics must agree with scikit-learn."""
import numpy as np
import pytest
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from eval import LABELS
from eval.metrics import bootstrap_ci, confusion, macro_f1, micro_f1, per_label
from eval.thresholds import apply_weights, tune_weights

rng = np.random.default_rng(0)
Y_TRUE = list(rng.choice(LABELS, 300))
Y_PRED = [t if rng.random() < 0.7 else rng.choice(LABELS) for t in Y_TRUE]


def test_per_label_matches_sklearn():
    p, r, f, s = precision_recall_fscore_support(Y_TRUE, Y_PRED, labels=LABELS, zero_division=0)
    ours = per_label(Y_TRUE, Y_PRED)
    for i, l in enumerate(LABELS):
        assert ours[l]["precision"] == pytest.approx(p[i])
        assert ours[l]["recall"] == pytest.approx(r[i])
        assert ours[l]["f1"] == pytest.approx(f[i])
        assert ours[l]["support"] == s[i]


def test_macro_and_micro_match_sklearn():
    assert macro_f1(Y_TRUE, Y_PRED) == pytest.approx(f1_score(Y_TRUE, Y_PRED, labels=LABELS, average="macro"))
    assert micro_f1(Y_TRUE, Y_PRED) == pytest.approx(accuracy_score(Y_TRUE, Y_PRED))
    assert micro_f1(Y_TRUE, Y_PRED) == pytest.approx(f1_score(Y_TRUE, Y_PRED, labels=LABELS, average="micro"))


def test_confusion_matches_sklearn_and_counts_invalid():
    assert (confusion(Y_TRUE, Y_PRED)[:, :4] == confusion_matrix(Y_TRUE, Y_PRED, labels=LABELS)).all()
    m = confusion(["ok", "spam"], ["invalid", "spam"])
    assert m[LABELS.index("ok"), 4] == 1 and m.sum() == 2


def test_invalid_prediction_hurts_recall_not_other_precision():
    pl = per_label(["ok", "ok"], ["ok", "invalid"])
    assert pl["ok"]["recall"] == 0.5 and pl["ok"]["precision"] == 1.0


def test_zero_division_is_zero():
    pl = per_label(["ok"], ["ok"])
    assert pl["spam"] == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0}


def test_bootstrap_ci_brackets_point_estimate():
    lo, hi = bootstrap_ci(Y_TRUE, Y_PRED, n=200)
    assert lo <= macro_f1(Y_TRUE, Y_PRED) <= hi and hi - lo < 0.2


def test_threshold_tuning_never_lowers_dev_score():
    probs = rng.dirichlet(np.ones(4), 300)
    w, best = tune_weights(probs, Y_TRUE, rounds=1)
    assert best >= macro_f1(Y_TRUE, apply_weights(probs, np.ones(4)), balanced=True)
    assert w[0] == 1.0


def test_balanced_confusion_equals_sklearn_with_inverse_frequency_weights():
    from sklearn.utils.class_weight import compute_sample_weight
    sw = compute_sample_weight("balanced", Y_TRUE)
    expected = f1_score(Y_TRUE, Y_PRED, labels=LABELS, average="macro", sample_weight=sw)
    assert macro_f1(Y_TRUE, Y_PRED, balanced=True) == pytest.approx(expected)


def test_scoring_metrics_match_scipy_and_sklearn():
    from scipy.stats import rankdata, spearmanr
    from sklearn.metrics import roc_auc_score
    from eval.scoring import auc, calibration, rank, spearman
    x = rng.integers(0, 5, 200).astype(float)          # heavy ties, like rater fractions
    y = x + rng.normal(0, 1, 200)
    assert np.allclose(rank(x), rankdata(x))
    assert spearman(x, y) == pytest.approx(spearmanr(x, y).statistic)
    neg, pos = rng.random(50), rng.random(60) + 0.3
    assert auc(neg, pos) == pytest.approx(roc_auc_score([0] * 50 + [1] * 60, np.r_[neg, pos]))
    c = calibration(np.full(10, 0.3), np.full(10, 0.3))
    assert c["ece"] == pytest.approx(0) and c["mae"] == pytest.approx(0)


def test_paired_bootstrap_detects_identical_and_better():
    from eval.metrics import paired_bootstrap_diff
    same = paired_bootstrap_diff(Y_TRUE, Y_PRED, Y_PRED, n=100)
    assert same["diff"] == 0 and same["ci95"] == [0.0, 0.0]
    better = paired_bootstrap_diff(Y_TRUE, Y_TRUE, Y_PRED, n=100)
    assert better["ci95"][0] > 0 and better["p_a_not_better"] == 0
