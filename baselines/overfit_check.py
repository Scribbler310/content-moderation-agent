"""Overfitting check: score every saved epoch checkpoint the same way on train, dev, test and eval_v1.

The training log's "train loss" is a running average with dropout on, taken while the weights
change, so it is not comparable with dev numbers. Here every split is scored in eval mode with the
same code: mean cross-entropy (unweighted), class-balanced macro F1 (argmax), accuracy, mean top
probability and top-label calibration error (ECE). A train/dev gap that widens across epochs, or
dev loss rising while train loss falls, is overfitting.

Usage (repo root):
  .venv-train/Scripts/python.exe -m baselines.overfit_check --base microsoft/deberta-v3-small --ckpt-dir checkpoints
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from baselines.finetune import predict
from eval import LABELS
from eval.metrics import macro_f1
from eval.runs import load_eval

SEED = 20261219


def top_ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    conf, pred = p.max(1), p.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def score(p: np.ndarray, labels: list[str]) -> dict:
    y = np.array([LABELS.index(l) for l in labels])
    nll = -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1))
    pred = [LABELS[i] for i in p.argmax(1)]
    return {"n": len(y), "loss": float(nll.mean()), "macro_f1_balanced": macro_f1(labels, pred, balanced=True),
            "accuracy": float((p.argmax(1) == y).mean()), "mean_top_prob": float(p.max(1).mean()), "ece": top_ece(p, y)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="microsoft/deberta-v3-small")
    ap.add_argument("--ckpt-dir", default="checkpoints")
    ap.add_argument("--train-sample", type=int, default=15000, help="random train rows to score (same size as dev)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr = pd.read_parquet("data/processed/train.parquet").sample(n=a.train_sample, random_state=SEED)
    splits = {"train_sample": (list(tr.text), list(tr.label))}
    for s in ["dev", "test"]:
        df = pd.read_parquet(f"data/processed/{s}.parquet")
        splits[s] = (list(df.text), list(df.label))
    ev = load_eval()
    splits["eval_v1"] = ([r["text"] for r in ev], [r["label"] for r in ev])
    tok = AutoTokenizer.from_pretrained(a.base)
    model = AutoModelForSequenceClassification.from_pretrained(a.base, num_labels=4, dtype=torch.float32).to(dev).eval()
    ckpts = sorted(Path(a.ckpt_dir).glob("epoch*.pt"), key=lambda p: int(re.findall(r"\d+", p.stem)[0]))
    rows = []
    for c in ckpts:
        model.load_state_dict(torch.load(c, map_location=dev))
        t = time.time()
        r = {"epoch": int(re.findall(r"\d+", c.stem)[0])}
        for name, (x, y) in splits.items():
            r[name] = score(predict(model, tok, x, dev), y)
        rows.append(r)
        print(f"epoch {r['epoch']} ({time.time() - t:.0f} s): " + "  ".join(
            f"{k} loss {r[k]['loss']:.3f} F1 {r[k]['macro_f1_balanced']:.3f} ECE {r[k]['ece']:.3f}" for k in splits), flush=True)
    for r in rows:
        r["gap_train_dev_f1"] = r["train_sample"]["macro_f1_balanced"] - r["dev"]["macro_f1_balanced"]
        r["gap_dev_train_loss"] = r["dev"]["loss"] - r["train_sample"]["loss"]
    out = Path(a.out or f"results/overfit_{a.base.split('/')[-1]}_{Path(a.ckpt_dir).name}.json")
    out.write_text(json.dumps({"base": a.base, "ckpt_dir": a.ckpt_dir, "epochs": rows}, indent=1), newline="\n")
    print(out)


if __name__ == "__main__":
    main()
