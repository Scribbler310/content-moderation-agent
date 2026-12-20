"""Abstention scoring (preregistered as descriptive, docs/PREREGISTRATION.md).

    python -m eval.abstain

A pipeline may answer "uncertain, send to human review" when its confidence is below a threshold. The threshold
is chosen on dev_router only, by a rule fixed here before any test-set number is looked at: the lowest threshold
at which accuracy on the posts the pipeline still decides reaches 90% on dev_router (or the threshold that
maximises it, if 90% is never reached). Confidence: calibrated softmax for the classifier, the model's own
reported confidence for agent v2.

Reported per eval set: coverage (share decided), accuracy on decided posts, confident-wrong rate (wrong with
confidence at or above the threshold, as a share of all posts), and the abstention rate. Confident wrong answers
are kept separate from abstentions: in moderation a confident wrong removal or a confident miss costs more than
a post sent to a person. Writes results/abstention.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from eval.router import cal_conf, correct, load_pair, probs_from_scores

ROOT = Path(__file__).resolve().parent.parent
TARGET = 0.90
EVALS = ["eval_v1", "ood_hatecheck_v1", "ood_mhs_v1", "robust_v1"]


def conf_correct(eval_name: str):
    rows, clf, ag = load_pair(eval_name)
    out = {}
    for name, src, cf in (("classifier", clf, lambda d: cal_conf(probs_from_scores(d["scores"]), d["pred"])),
                          ("agent_v2", ag, lambda d: float(d.get("conf") or 0.0))):
        y, c = [], []
        for r in rows:
            d = src.get(r["id"])
            if d is None:
                continue
            k = correct(r, d["pred"])
            if k < 0:
                continue
            y.append(k); c.append(cf(d))
        out[name] = (np.array(y), np.array(c))
    return out


def choose_threshold(y: np.ndarray, c: np.ndarray) -> float:
    best_t, best_acc = 0.0, -1.0
    for t in np.round(np.arange(0.0, 1.0, 0.01), 2):
        keep = c >= t
        if keep.sum() < 0.2 * len(y):         # never abstain on more than 80% of posts
            break
        acc = y[keep].mean()
        if acc >= TARGET:
            return float(t)
        if acc > best_acc:
            best_t, best_acc = float(t), acc
    return best_t


def summary(y, c, t):
    keep = c >= t
    return {"n": int(len(y)), "threshold": t, "coverage": round(float(keep.mean()), 4),
            "acc_decided": round(float(y[keep].mean()), 4) if keep.any() else None, "acc_no_abstention": round(float(y.mean()), 4),
            "confident_wrong_rate": round(float(((y == 0) & keep).mean()), 4), "abstain_rate": round(float((~keep).mean()), 4)}


def main():
    dev = conf_correct("dev_router")
    th = {k: choose_threshold(*v) for k, v in dev.items()}
    rep = {"rule": f"lowest threshold with >= {TARGET:.0%} accuracy on decided dev_router posts", "thresholds": th,
           "dev_router": {k: summary(*v, th[k]) for k, v in dev.items()}, "eval": {}}
    for ev in EVALS:
        try:
            cc = conf_correct(ev)
        except Exception as e:
            rep["eval"][ev] = {"error": str(e)[:200]}
            continue
        rep["eval"][ev] = {k: summary(*v, th[k]) for k, v in cc.items()}
    (ROOT / "results" / "abstention.json").write_text(json.dumps(rep, indent=1), newline="\n")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
