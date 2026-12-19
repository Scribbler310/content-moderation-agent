"""eval-full: score the gate's pipelines on the whole frozen eval_v1 set and append one row per
pipeline to results/history.csv, so quality can be tracked commit by commit.

    python -m eval.full                # classifier live, LLM pipelines replay cache/llm (fails on a miss)
    python -m eval.full --live         # LLM cache misses call the local servers (needs scripts/start-llm.ps1)
    python -m eval.full --only classifier agent_v2

The CI gate (eval/gate.py) checks a 200-post subset on every push; this is the slower, local check.
"""
from __future__ import annotations

import argparse
import csv
import time
from datetime import datetime, timezone
from pathlib import Path

from eval import LABELS
from eval.gate import GATE, build
from eval.metrics import report
from eval.runs import git_commit, load_eval

HISTORY = Path(__file__).resolve().parent.parent / "results" / "history.csv"
FIELDS = ["utc", "commit", "eval", "n", "pipeline", "mode", "macro_f1", "f1_ci_low", "f1_ci_high",
          *[f"recall_{l}" for l in LABELS], "invalid_rate", "seconds"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="call the local LLM servers on cache misses")
    ap.add_argument("--only", nargs="*", help="pipeline names from the gate list")
    ap.add_argument("--device", default=None, help="classifier device (default: cuda if available)")
    a = ap.parse_args(argv)

    import torch
    from mod.llm import Cache, CacheMiss
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    rows = load_eval("eval_v1")
    commit, utc = git_commit(), datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    cache = Cache(read_only=not a.live)
    out, failed = [], []
    for entry in GATE:
        if a.only and entry["name"] not in a.only:
            continue
        pipe = build(entry, replay=not a.live, seed=False, cache=cache, device=device, replay_tools=False)
        t = time.perf_counter()
        try:
            preds = [pipe.predict(r["text"]).label for r in rows]
        except CacheMiss as e:
            failed.append(f"{entry['name']}: cache miss ({e}); rerun with --live and the servers up")
            continue
        m = report(rows, preds, n_boot=1000)
        mode = f"live ({device})" if entry["kind"] == "classifier" else ("live LLM" if a.live else "replayed LLM cache")
        out.append({"utc": utc, "commit": commit, "eval": "eval_v1", "n": len(rows), "pipeline": entry["name"],
                    "mode": mode, "macro_f1": round(m["macro_f1"], 4),
                    "f1_ci_low": round(m["macro_f1_ci95"][0], 4), "f1_ci_high": round(m["macro_f1_ci95"][1], 4),
                    **{f"recall_{l}": round(m["per_label"][l]["recall"], 4) for l in LABELS},
                    "invalid_rate": round(m["invalid_rate"], 4), "seconds": round(time.perf_counter() - t, 1)})
        print(f"{entry['name']:12} {mode:20} macro F1 {out[-1]['macro_f1']:.3f} "
              f"[{out[-1]['f1_ci_low']:.3f}, {out[-1]['f1_ci_high']:.3f}]")
    new = not HISTORY.exists()
    with HISTORY.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS, lineterminator="\n")
        if new:
            w.writeheader()
        w.writerows(out)
    print(f"appended {len(out)} rows to {HISTORY.name}")
    for msg in failed:
        print("FAILED", msg)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
