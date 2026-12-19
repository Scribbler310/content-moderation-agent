"""Cascade threshold sweep, computed offline from full per-post runs.

For a threshold t, a post keeps the classifier's label when its (calibrated) confidence is >= t and
otherwise takes the fallback pipeline's label from that pipeline's own full run on eval_v1. Latency
per post = classifier latency + fallback latency if escalated; cost per 1,000 posts = classifier cost
+ escalated share x fallback cost. This equals running the cascade, up to the run-to-run
nondeterminism of batched LLM decoding (DECISIONS D2.1).

Usage: python -m eval.sweep --fallback agent agent_v2 decision-d3 [--conf cal|raw]
Writes results/sweep.csv and results/sweep_f1_vs_cost.png, results/sweep_f1_vs_p95.png.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path

import numpy as np

from eval.metrics import macro_f1

THRESHOLDS = [0.0, 0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99, 1.01]


def latest(pipeline: str):
    """Newest full eval_v1 run of a pipeline (dev-sample and subset runs are skipped)."""
    for f in sorted(glob.glob(f"results/runs/*_{pipeline}.json"), reverse=True):
        run = json.loads(Path(f).read_text())
        if run.get("eval_version") == "eval_v1" and not run.get("subset") and run["metrics"]["n"] == 1907:
            break
    else:
        raise SystemExit(f"no full eval_v1 run for {pipeline}")
    rid = Path(f).stem
    preds = {(d := json.loads(l))["id"]: d for l in open(f"results/preds/{rid}.jsonl", encoding="utf-8")}
    return run, preds


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fallback", nargs="+", default=["agent"])
    ap.add_argument("--conf", default="cal", choices=["cal", "raw"])
    a = ap.parse_args(argv)
    crun, cpred = latest("classifier")
    conf = {(d := json.loads(l))["id"]: d for l in open("results/calibration/eval_v1_conf.jsonl")}
    ids = sorted(cpred)
    y = [cpred[i]["label"] for i in ids]
    c_lat = {i: cpred[i]["latency_ms"] for i in ids} if "latency_ms" in cpred[ids[0]] else {i: crun["perf"]["p50_latency_ms"] for i in ids}
    c_cost = crun["perf"]["cost_per_1k_local_usd"] or 0.0
    rows = []
    for fb in a.fallback:
        frun, fpred = latest(fb)
        f_local = frun["perf"]["cost_per_1k_local_usd"] or 0.0
        f_hosted = frun["perf"]["cost_per_1k_hosted_usd"] or 0.0
        for t in THRESHOLDS:
            esc = [conf[i][f"conf_{a.conf}"] < t for i in ids]
            pred = [fpred[i]["pred"] if e else cpred[i]["pred"] for i, e in zip(ids, esc)]
            lat = [c_lat[i] + (fpred[i]["latency_ms"] if e else 0) for i, e in zip(ids, esc)]
            share = float(np.mean(esc))
            rows.append({"fallback": fb, "conf": a.conf, "threshold": t, "escalated": round(share, 4),
                         "macro_f1": round(macro_f1(y, pred), 4), "p50_ms": round(float(np.percentile(lat, 50)), 1),
                         "p95_ms": round(float(np.percentile(lat, 95)), 1),
                         "local_usd_per_1k": round(c_cost + share * f_local, 6), "hosted_usd_per_1k": round(share * f_hosted, 4)})
    out = Path("results/sweep.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    plot(rows)
    for r in rows:
        print(r)


def plot(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = ["#2a78b5", "#e4572e", "#4b9b5f", "#8e6bbf"]
    for xkey, xlabel, fname, logx in [("local_usd_per_1k", "local energy cost per 1,000 posts (USD, estimated)", "sweep_f1_vs_cost.png", True),
                                      ("p95_ms", "p95 latency per post (ms)", "sweep_f1_vs_p95.png", True)]:
        fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=130)
        for k, fb in enumerate(dict.fromkeys(r["fallback"] for r in rows)):
            rs = [r for r in rows if r["fallback"] == fb]
            ax.plot([max(r[xkey], 1e-5) for r in rs], [r["macro_f1"] for r in rs], "-o", ms=4, lw=2, color=colors[k % 4], label=f"classifier, then {fb}")
            for r in rs:
                if r["threshold"] in (0.5, 0.7, 0.9):
                    ax.annotate(f"t={r['threshold']}", (max(r[xkey], 1e-5), r["macro_f1"]), textcoords="offset points", xytext=(4, -10), fontsize=7, color="#555")
        if logx:
            ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("macro F1 on eval_v1")
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
        ax.set_title("Cascade: escalate posts below a confidence threshold t", fontsize=10, loc="left")
        fig.tight_layout()
        fig.savefig(Path("results") / fname)
        plt.close(fig)


if __name__ == "__main__":
    main()
