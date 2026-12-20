"""Load eval sets and save run records (small JSON + one summary CSV row + per-post predictions)."""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import time
from pathlib import Path

RESULTS = Path("results")
EVAL_DIR = Path("data/eval")
STRESS_DIR = Path("data/processed/stress")   # built by scripts/make_stress.py; checksums in data/eval/STRESS_SHA256SUMS


def frozen_sha256(filename: str, sums: str = "SHA256SUMS") -> str | None:
    """Checksum recorded for a frozen eval file in data/eval/SHA256SUMS (None if the file is not frozen)."""
    for line in (EVAL_DIR / sums).read_text().splitlines():
        sha, _, name = line.partition("  ")
        if name.strip() == filename:
            return sha
    return None


def load_eval(version: str = "eval_v1", subset: str | None = None) -> list[dict]:
    stress = version.startswith(("ood_", "robust_", "slang_"))
    path = (STRESS_DIR if stress else EVAL_DIR) / f"{version}.jsonl"
    data = path.read_bytes()
    expected = frozen_sha256(path.name, "STRESS_SHA256SUMS" if stress else "SHA256SUMS")
    if expected and hashlib.sha256(data).hexdigest() != expected:
        raise RuntimeError(f"{path} does not match its SHA-256: the frozen eval set was modified")
    rows = [json.loads(line) for line in data.decode("utf-8").splitlines() if line]
    if subset:
        ids = set(Path(subset).read_text().split())
        rows = [r for r in rows if r["id"] in ids]
    return rows


def git_commit() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
        dirty = subprocess.call(["git", "diff", "--quiet", "HEAD"]) != 0
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


SUMMARY_FIELDS = ["run_id", "time", "pipeline", "model", "prompt_version", "eval_version", "subset", "n", "git_commit",
                  "macro_f1", "macro_f1_lo", "macro_f1_hi", "accuracy", "invalid_rate",
                  "f1_toxic", "f1_harassment", "f1_spam", "f1_ok", "recall_toxic", "recall_harassment", "recall_spam", "recall_ok",
                  "p50_latency_ms", "p95_latency_ms", "cost_per_1k_local_usd", "cost_per_1k_hosted_usd"]


def save_run(pipeline: str, model: str, rows: list[dict], preds: list[str], metrics: dict, settings: dict,
             prompt_version: str = "", eval_version: str = "eval_v1", subset: str = "", extra_pred: list[dict] | None = None,
             perf: dict | None = None) -> str:
    run_id = f"{time.strftime('%Y%m%d-%H%M%S')}_{pipeline}".replace(":", "-")   # ":" is not a file name character on Windows
    rec = {"run_id": run_id, "pipeline": pipeline, "model": model, "prompt_version": prompt_version,
           "eval_version": eval_version, "subset": subset, "git_commit": git_commit(), "settings": settings,
           "metrics": metrics, "perf": perf or {}}
    (RESULTS / "runs").mkdir(parents=True, exist_ok=True)
    (RESULTS / "preds").mkdir(parents=True, exist_ok=True)
    (RESULTS / "runs" / f"{run_id}.json").write_text(json.dumps(rec, indent=1), newline="\n")
    with open(RESULTS / "preds" / f"{run_id}.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for i, (r, p) in enumerate(zip(rows, preds)):
            f.write(json.dumps({"id": r["id"], "label": r["label"], "pred": p, **((extra_pred or [{}] * len(rows))[i])}) + "\n")
    pl, perf = metrics["per_label"], perf or {}
    row = {"run_id": run_id, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "pipeline": pipeline, "model": model,
           "prompt_version": prompt_version, "eval_version": eval_version, "subset": subset, "n": metrics["n"],
           "git_commit": rec["git_commit"], "macro_f1": round(metrics["macro_f1"], 4),
           "macro_f1_lo": round(metrics["macro_f1_ci95"][0], 4), "macro_f1_hi": round(metrics["macro_f1_ci95"][1], 4),
           "accuracy": round(metrics["accuracy"], 4), "invalid_rate": round(metrics["invalid_rate"], 4),
           **{f"f1_{l}": round(pl[l]["f1"], 4) for l in pl}, **{f"recall_{l}": round(pl[l]["recall"], 4) for l in pl},
           "p50_latency_ms": perf.get("p50_latency_ms", ""), "p95_latency_ms": perf.get("p95_latency_ms", ""),
           "cost_per_1k_local_usd": perf.get("cost_per_1k_local_usd", ""), "cost_per_1k_hosted_usd": perf.get("cost_per_1k_hosted_usd", "")}
    path = RESULTS / "summary.csv"
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS, lineterminator="\n")
        if new:
            w.writeheader()
        w.writerow(row)
    return run_id
