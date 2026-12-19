"""Calibrate the classifier's confidence with temperature scaling, fitted on dev.

softmax(logits / T): T > 1 softens overconfident probabilities. T is fitted by minimising
negative log-likelihood on dev (never on eval). Only the confidence used for routing changes; the
classifier's labels (weighted argmax of the raw probabilities) stay exactly as before.

Writes models/clf_deberta-v3-small/calibration.json, results/calibration_deberta-v3-small.json and
per-post calibrated confidences for eval_v1 (results/calibration/eval_v1_conf.jsonl).
Usage: .venv-train/Scripts/python.exe -m eval.calibrate
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from eval import LABELS
from eval.runs import load_eval
from eval.scoring import score_report

CLF = Path("models/clf_deberta-v3-small")


def logits(model, tok, texts, device, bs=128):
    out = []
    order = np.argsort([len(t) for t in texts])
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            j = order[i:i + bs]
            enc = tok([texts[k] for k in j], truncation=True, max_length=128, padding=True, return_tensors="pt").to(device)
            out.append((j, model(**enc).logits.float().cpu().numpy()))
    z = np.zeros((len(texts), 4), dtype=np.float64)
    for j, l in out:
        z[j] = l
    return z


def softmax(z, T=1.0):
    z = z / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def nll(z, y, T):
    p = softmax(z, T)
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())


def fit_T(z, y):
    grid = np.exp(np.linspace(np.log(0.5), np.log(5), 200))
    return float(grid[np.argmin([nll(z, y, t) for t in grid])])


def conf_ece(conf, correct, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(e)


def main():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(CLF)
    model = AutoModelForSequenceClassification.from_pretrained(CLF, dtype=torch.float32).to(dev).eval()
    w = json.loads((CLF / "decision_weights.json").read_text())
    W = np.array([w[l] for l in LABELS])
    dv = pd.read_parquet("data/processed/dev.parquet")
    z_dev = logits(model, tok, list(dv.text), dev)
    y_dev = np.array([LABELS.index(l) for l in dv.label])
    T = fit_T(z_dev, y_dev)
    ev = load_eval()
    z_ev = logits(model, tok, [r["text"] for r in ev], dev)
    y_ev = np.array([LABELS.index(r["label"]) for r in ev])
    sc = load_eval("eval_scores_v1")
    z_sc = logits(model, tok, [r["text"] for r in sc], dev)

    def routing_conf(z, T):
        p_raw, p_cal = softmax(z), softmax(z, T)
        lab = np.argmax(p_raw * W, 1)                   # the classifier's label is unchanged
        return lab, p_cal[np.arange(len(z)), lab]

    rep = {"temperature": T, "fitted_on": "dev (15,268 posts), NLL"}
    for name, z, y in [("dev", z_dev, y_dev), ("eval_v1", z_ev, y_ev)]:
        for tag, t in [("raw", 1.0), ("calibrated", T)]:
            lab, c = routing_conf(z, t)
            rep[f"{name}_{tag}"] = {"nll": nll(z, y, t), "routing_conf_ece": conf_ece(c, lab == y), "mean_conf": float(c.mean()),
                                   "accuracy": float((lab == y).mean())}
    for tag, t in [("raw", 1.0), ("calibrated", T)]:
        p = softmax(z_sc, t)
        abuse = p[:, 0] + p[:, 1]
        r = score_report(sc, abuse, p[:, 1])
        rep[f"eval_scores_v1_{tag}"] = {k: r[k] for k in ["spearman_all", "spearman_borderline", "borderline_confident_rate"]} | {"ece": r["calibration_all"]["ece"]}
    (CLF / "calibration.json").write_text(json.dumps({"temperature": T}))
    Path("results").joinpath("calibration_deberta-v3-small.json").write_text(json.dumps(rep, indent=1), newline="\n")
    lab, c = routing_conf(z_ev, T)
    Path("results/calibration").mkdir(parents=True, exist_ok=True)
    with open("results/calibration/eval_v1_conf.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r, l, cc, raw in zip(ev, lab, c, softmax(z_ev)[np.arange(len(ev)), lab]):
            f.write(json.dumps({"id": r["id"], "clf_label": LABELS[l], "conf_raw": round(float(raw), 5), "conf_cal": round(float(cc), 5)}) + "\n")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
