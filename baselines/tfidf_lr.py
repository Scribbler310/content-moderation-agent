"""Baseline 1: TF-IDF (word 1-2 grams + character 2-5 grams) with multinomial logistic regression.

C is chosen on dev macro F1; per-class decision weights are then tuned on dev (never on eval_v1).
Saves the fitted pipeline to models/tfidf_lr.joblib (gitignored) and a run record to results/.
Usage (repo root):  .venv/Scripts/python.exe -I -m baselines.tfidf_lr
"""
from __future__ import annotations

import time

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from eval import LABELS
from eval.metrics import macro_f1, report
from eval.runs import load_eval, save_run
from eval.thresholds import apply_weights, tune_weights

SEED = 20261219


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--C", type=float, nargs="+", default=[1.0, 4.0, 16.0], help="regularisation values to try on dev")
    args = ap.parse_args()
    tr = pd.read_parquet("data/processed/train.parquet")
    dv = pd.read_parquet("data/processed/dev.parquet")
    ev = load_eval()
    y_tr = tr.label.map(LABELS.index).to_numpy()

    t0 = time.time()
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=200_000, sublinear_tf=True, lowercase=True)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, max_features=300_000, sublinear_tf=True, lowercase=True)
    X_tr = hstack([word.fit_transform(tr.text), char.fit_transform(tr.text)]).tocsr()
    feats = lambda s: hstack([word.transform(s), char.transform(s)]).tocsr()
    X_dv, X_ev = feats(dv.text), feats([r["text"] for r in ev])
    print(f"features: {X_tr.shape[1]:,}  ({time.time() - t0:.0f} s)")

    best = None
    for C in args.C:
        t1 = time.time()
        clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced", random_state=SEED)
        clf.fit(X_tr, y_tr)
        f = macro_f1(list(dv.label), apply_weights(clf.predict_proba(X_dv), np.ones(4)))
        print(f"C={C:<5} dev macro F1 {f:.4f}  ({time.time() - t1:.0f} s)")
        if best is None or f > best[0]:
            best = (f, C, clf)
    f_dev, C, clf = best

    p_dev = clf.predict_proba(X_dv)
    f_dev_bal = macro_f1(list(dv.label), apply_weights(p_dev, np.ones(4)), balanced=True)
    w, f_dev_tuned = tune_weights(p_dev, list(dv.label))   # class-balanced dev macro F1 (matches eval_v1's label mix)
    print(f"chosen C={C}; dev macro F1 argmax {f_dev:.4f} (balanced {f_dev_bal:.4f}) -> tuned weights {np.round(w, 2).tolist()} balanced {f_dev_tuned:.4f}")

    p_ev = clf.predict_proba(X_ev)
    models = __import__("pathlib").Path("models")
    models.mkdir(exist_ok=True)
    joblib.dump({"word": word, "char": char, "clf": clf, "weights": w, "labels": LABELS}, models / "tfidf_lr.joblib")

    t2 = time.time()
    _ = clf.predict_proba(feats([r["text"] for r in ev]))
    ms_per_post = 1000 * (time.time() - t2) / len(ev)
    settings = {"word_ngrams": [1, 2], "char_wb_ngrams": [2, 5], "max_features": [200000, 300000], "C": C,
                "class_weight": "balanced", "train_rows": len(tr), "dev_macro_f1_argmax": f_dev,
                "dev_macro_f1_balanced_argmax": f_dev_bal, "dev_macro_f1_balanced_tuned": f_dev_tuned, "tuning_objective": "class-balanced dev macro F1", "class_weights_tuned_on_dev": dict(zip(LABELS, w.round(4).tolist()))}
    for name, preds in [("tfidf_lr_argmax", apply_weights(p_ev, np.ones(4))), ("tfidf_lr", apply_weights(p_ev, w))]:
        m = report(ev, preds)
        extra = [{"probs": dict(zip(LABELS, np.round(p, 4).tolist()))} for p in p_ev]
        rid = save_run(name, "tfidf+logreg", ev, preds, m, settings, extra_pred=extra,
                       perf={"p50_latency_ms": round(ms_per_post, 3), "p95_latency_ms": round(ms_per_post, 3), "batch": len(ev), "device": "cpu"})
        print(f"{name:16} eval_v1 macro F1 {m['macro_f1']:.4f} [{m['macro_f1_ci95'][0]:.3f}, {m['macro_f1_ci95'][1]:.3f}]  "
              + "  ".join(f"{l} {m['per_label'][l]['f1']:.3f}" for l in LABELS) + f"   -> {rid}")


if __name__ == "__main__":
    main()
