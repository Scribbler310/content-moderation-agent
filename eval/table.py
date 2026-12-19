"""Markdown tables from run records: per-label P/R/F1, confusion matrices, per-slice accuracy.

Usage (repo root):  .venv/Scripts/python.exe -m eval.table RUN_ID [RUN_ID ...] > results/baselines.md
RUN_ID can be a prefix-free pipeline name too: the latest run of that pipeline is used.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from eval import LABELS

RUNS = Path("results/runs")


def load(ref: str) -> dict:
    p = RUNS / f"{ref}.json"
    if p.exists():
        return json.loads(p.read_text())
    cands = sorted(q for q in RUNS.glob("*.json") if json.loads(q.read_text())["pipeline"] == ref)
    if not cands:
        raise SystemExit(f"no run {ref}")
    return json.loads(cands[-1].read_text())


def main(refs: list[str]) -> None:
    runs = [load(r) for r in refs]
    print("## Overall (eval_v1)\n")
    print("| Pipeline | Model | macro F1 [95% CI] | accuracy | invalid | p50 ms/post | p95 ms/post | run |")
    print("|---|---|---|---|---|---|---|---|")
    for r in runs:
        m, p = r["metrics"], r.get("perf", {})
        print(f"| {r['pipeline']} | {r['model']} | {m['macro_f1']:.3f} [{m['macro_f1_ci95'][0]:.3f}, {m['macro_f1_ci95'][1]:.3f}] | "
              f"{m['accuracy']:.3f} | {m['invalid_rate']:.1%} | {p.get('p50_latency_ms', '')} | {p.get('p95_latency_ms', '')} | `{r['run_id']}` |")
    print("\n## Per label: precision / recall / F1\n")
    print("| Pipeline | " + " | ".join(LABELS) + " |")
    print("|---|" + "---|" * len(LABELS))
    for r in runs:
        pl = r["metrics"]["per_label"]
        print(f"| {r['pipeline']} | " + " | ".join(f"{pl[l]['precision']:.2f} / {pl[l]['recall']:.2f} / **{pl[l]['f1']:.2f}**" for l in LABELS) + " |")
    slices = sorted({s for r in runs for s in r["metrics"]["slices"]})
    print("\n## Per slice: accuracy (n)\n")
    print("| Pipeline | " + " | ".join(slices) + " |")
    print("|---|" + "---|" * len(slices))
    for r in runs:
        sl = r["metrics"]["slices"]
        print(f"| {r['pipeline']} | " + " | ".join(f"{sl[s]['accuracy']:.2f} ({sl[s]['n']})" for s in slices) + " |")
    for r in runs:
        c = r["metrics"]["confusion"]
        print(f"\n## Confusion matrix: {r['pipeline']} (rows = true, columns = predicted)\n")
        print("| true \\ pred | " + " | ".join(c["labels"]) + " |")
        print("|---|" + "---|" * len(c["labels"]))
        for lab, row in zip(c["rows_true"], c["matrix"]):
            print(f"| **{lab}** | " + " | ".join(str(v) for v in row) + " |")


if __name__ == "__main__":
    main(sys.argv[1:])
