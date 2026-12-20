"""Run any pipeline on a frozen eval set and save the run.

Examples (repo root, .venv-train python):
  python -m eval.cli run --pipeline classifier
  python -m eval.cli run --pipeline plain --model qwen3-4b --limit 40
  python -m eval.cli run --pipeline agent --model qwen3-4b --workers 8
  python -m eval.cli run --pipeline decision --model d3:4b --workers 2
  python -m eval.cli run --pipeline cascade --fallback agent --model qwen3-4b --threshold 0.9
  python -m eval.cli run --pipeline plain --eval eval_scores_v1        # scoring metrics instead of labels
  python -m eval.cli run --pipeline plain --replay                      # cache only; fail on a miss (CI)

Every LLM response is cached (cache/llm/), so a rerun of the same prompt version is free.
Local cost is only computed when most responses were fresh (a replayed run has no real energy use).
No paid API is called anywhere: the hosted cost is a reference price applied to the token counts.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from eval import cost
from eval.metrics import report
from eval.runs import RESULTS, git_commit, load_eval, save_run
from eval.scoring import score_report


def build(a):
    from mod.llm import Cache, Client, DECISION_BASE_URL, LLM_BASE_URL
    from mod import pipelines as P
    seed = Cache(Path(a.seed_cache)) if a.seed_cache else None
    cache = Cache(Path(a.cache_dir) if a.cache_dir else None, read_only=a.replay, seed_from=seed)

    def llm(kind):
        if kind == "decision":
            return P.Decision(Client(a.model, DECISION_BASE_URL, cache, replay_only=a.replay))
        client = Client(a.model, LLM_BASE_URL, cache, replay_only=a.replay)
        if kind == "plain":
            return P.PlainPrompt(client)
        if kind == "agent":
            retr = None
            if a.agent_version == "v2" and not a.no_retrieval:
                from mod.retrieval import Retriever
                retr = Retriever(mode=a.retrieval)
            return P.Agent(client, P.Classifier(device=a.device) if not a.no_classifier_tool else None, version=a.agent_version, retriever=retr,
                           exclude_tools=tuple(a.exclude_tool or ()), max_round_tokens=a.round_tokens, final_tokens=a.final_tokens)
        raise SystemExit(f"unknown pipeline {kind}")

    if a.pipeline == "classifier":
        return P.Classifier(device=a.device)
    if a.pipeline == "cascade":
        fb = llm(a.fallback)
        clf = fb.classifier if getattr(fb, "classifier", None) is not None else P.Classifier(device=a.device)
        return P.Cascade(clf, fb, a.threshold)
    return llm(a.pipeline)


STRESS_SETS = ["ood_hatecheck_v1", "ood_mhs_v1", "robust_v1", "slang_v1"]


def pct(xs, q):
    return round(float(np.percentile(xs, q)), 1) if len(xs) else None


def dev_sample(per_label: int = 100, seed: int = 20261219) -> list[dict]:
    """Stratified sample of the dev split, for iterating on prompts without touching eval_v1."""
    import pandas as pd
    dv = pd.read_parquet("data/processed/dev.parquet")
    s = dv.groupby("label", group_keys=False).sample(n=per_label, random_state=seed).sort_values("id")
    return [{"id": r.id, "text": r.text, "label": r.label, "source": r.source, "slice": "dev"} for r in s.itertuples()]


def dev_router(per_label: int = 500, seed: int = 7) -> list[dict]:
    """Training data for the router (eval/router.py): 2,000 dev posts, disjoint from dev_sample (used for agent v2)."""
    import pandas as pd
    dv = pd.read_parquet("data/processed/dev.parquet")
    dv = dv[~dv.id.isin({r["id"] for r in dev_sample()})]
    s = pd.concat([g.sample(n=min(per_label, len(g)), random_state=seed)        # dev has fewer spam posts
                   for _, g in dv.groupby("label")]).sort_values("id")
    return [{"id": r.id, "text": r.text, "label": r.label, "source": r.source, "slice": "dev"} for r in s.itertuples()]


def run(a) -> None:
    rows = dev_sample() if a.eval == "dev_sample" else dev_router() if a.eval == "dev_router" else load_eval(a.eval, a.subset)
    if a.limit:
        rows = rows[: a.limit] if a.eval != "eval_v1" else _stratified(rows, a.limit)
    if a.lexicon:            # living-lexicon experiment: must be set before mod.lexicon is imported
        os.environ["MOD_LEXICON_DIR"] = str(Path(a.lexicon).resolve())
    pipe = build(a)
    name = pipe.name if pipe.name != "cascade" else f"cascade-{pipe.fallback.name}"
    if a.pipeline == "decision":
        name = f"decision-{a.model.split(':')[0]}"
    elif a.pipeline in ("plain", "agent") and a.model != "qwen3-4b":
        name += f"@{a.model}"
    if a.lexicon:
        name += "+lexicon"
    if getattr(a, "retrieval", "v1") == "v2":
        name += "+ret2"
    if getattr(a, "tag", None):
        name += f"+{a.tag}"
    print(f"{name} [{pipe.model}] on {a.eval}: {len(rows)} posts, {a.workers} workers", file=sys.stderr)

    pipe.predict("warm-up post: hello everyone")   # load weights / KV slots before timing (not cached in results)
    results = [None] * len(rows)
    done = [0]

    def one(i):
        results[i] = pipe.predict(rows[i]["text"])
        done[0] += 1
        if done[0] % 50 == 0:
            print(f"  {done[0]}/{len(rows)}", file=sys.stderr)

    with cost.PowerSampler() as ps, ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, range(len(rows))))
    power = ps.summary()

    lat = [r.latency_ms for r in results]
    pt, ct = sum(r.prompt_tokens for r in results), sum(r.completion_tokens for r in results)
    calls, hits = sum(r.llm_calls for r in results), sum(r.cache_hits for r in results)
    hit_rate = hits / calls if calls else 0.0
    fresh = hit_rate < 0.5
    perf = {
        "n": len(rows), "workers": a.workers, "wall_seconds": power["seconds"],
        "posts_per_second": round(len(rows) / power["seconds"], 2) if power["seconds"] else None,
        "p50_latency_ms": pct(lat, 50), "p95_latency_ms": pct(lat, 95),
        "prompt_tokens": pt, "completion_tokens": ct,
        "prompt_tokens_per_post": round(pt / len(rows), 1), "completion_tokens_per_post": round(ct / len(rows), 1),
        "llm_calls": calls, "cache_hit_rate": round(hit_rate, 4),
        "retries": sum(r.retries for r in results), "invalid": sum(r.invalid for r in results),
        "errors": sum(bool(r.error) and not r.invalid for r in results),
        "tool_calls": _count([t for r in results for t in r.tools_used]),
        "paths": _count([r.path for r in results]),
        "power": power,
        "cost_per_1k_local_usd": round(cost.local_cost_per_1k(power, len(rows)), 6) if fresh and "wall_kwh_est" in power else None,
        "cost_per_1k_hosted_usd": round(cost.hosted_cost_per_1k(pt, ct, len(rows)), 6) if calls else 0.0,
        "cost_note": "local = estimated wall energy x electricity rate (latency is from the original calls when replayed); "
                     "hosted = token counts x reference price, nothing billed",
    }
    if not fresh:
        perf["cost_note"] += "; local cost omitted because responses came from the cache"
    settings = {"workers": a.workers, "limit": a.limit, "replay": a.replay, "threshold": a.threshold if a.pipeline == "cascade" else None,
                "fallback": a.fallback if a.pipeline == "cascade" else None, "device": a.device,
                "prompt_hash": getattr(pipe, "prompt_hash", ""), "cost_constants": cost.constants()}
    extra = [{"conf": r.confidence, "scores": r.scores, "path": r.path, "tools": r.tools_used, "reason": r.reason[:200],
              "section": r.policy_section, "latency_ms": round(r.latency_ms, 1), "invalid": r.invalid, "error": r.error} for r in results]

    if a.eval in STRESS_SETS:
        # stress sets: save per-post outputs; eval/stress_report.py scores them (accept sets, slices, strengths)
        rid = f"{time.strftime('%Y%m%d-%H%M%S')}_{name}_{a.eval}".replace(":", "-")   # model tags like qwen3.5:9b; ":" is not a file name character on Windows
        d = RESULTS / "stress"
        d.mkdir(parents=True, exist_ok=True)
        with (d / f"{rid}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for row, r, e in zip(rows, results, extra):
                f.write(json.dumps({"id": row["id"], "pred": r.label, **{k: e[k] for k in ("conf", "scores", "path", "tools", "latency_ms", "invalid")}}) + "\n")
        (d / f"{rid}.json").write_text(json.dumps({"run_id": rid, "pipeline": name, "model": pipe.model, "prompt_version": getattr(pipe, "prompt_version", ""),
                                                   "eval_version": a.eval, "subset": a.subset, "git_commit": git_commit(), "settings": settings, "perf": perf}, indent=1), newline="\n")
        print(rid)
    elif a.eval in ("eval_v1", "dev_sample", "dev_router"):
        preds = [r.label for r in results]
        metrics = report(rows, preds)
        rid = save_run(name, pipe.model, rows, preds, metrics, settings, getattr(pipe, "prompt_version", ""),
                       a.eval, a.subset or (f"limit{a.limit}" if a.limit else ""), extra, perf)
        pl = metrics["per_label"]
        print(f"{rid}\n  macro F1 {metrics['macro_f1']:.3f} [{metrics['macro_f1_ci95'][0]:.3f}, {metrics['macro_f1_ci95'][1]:.3f}]  "
              + "  ".join(f"{l} {pl[l]['f1']:.2f}" for l in pl) + f"  invalid {metrics['invalid_rate']:.1%}")
    else:
        abuse = np.array([r.scores.get("abuse", np.nan) for r in results], float)
        targeted = np.array([r.scores.get("targeted", np.nan) for r in results], float)
        ok = ~np.isnan(abuse)
        keep = [r for r, k in zip(rows, ok) if k]
        rep = score_report(keep, abuse[ok], targeted[ok]) if ok.sum() > 10 else {}
        rep["missing_scores"] = int((~ok).sum())
        rid = f"{time.strftime('%Y%m%d-%H%M%S')}_{name}_scores"
        (RESULTS / "scores").mkdir(parents=True, exist_ok=True)
        (RESULTS / "scores" / f"{rid}.json").write_text(json.dumps(
            {"run_id": rid, "pipeline": name, "model": pipe.model, "prompt_version": getattr(pipe, "prompt_version", ""),
             "eval_version": a.eval, "git_commit": git_commit(), "settings": settings, "metrics": rep, "perf": perf}, indent=1), newline="\n")
        print(f"{rid}\n  spearman all {rep.get('spearman_all', float('nan')):.3f}  borderline {rep.get('spearman_borderline', float('nan')):.3f}  "
              f"ECE {rep.get('calibration_all', {}).get('ece', float('nan')):.3f}  missing {rep['missing_scores']}")
    print(f"  p50 {perf['p50_latency_ms']} ms  p95 {perf['p95_latency_ms']} ms  {perf['posts_per_second']} posts/s  "
          f"tokens/post {perf['prompt_tokens_per_post']}+{perf['completion_tokens_per_post']}  "
          f"local ${perf['cost_per_1k_local_usd']}/1k  hosted-ref ${perf['cost_per_1k_hosted_usd']}/1k  "
          f"GPU util {power.get('gpu_util_mean')}  cache hits {hit_rate:.0%}  invalid {perf['invalid']}  errors {perf['errors']}")


def _count(xs):
    out = {}
    for x in xs:
        out[x] = out.get(x, 0) + 1
    return out


def _stratified(rows, k):
    """First k posts taking labels in turn (deterministic), for quick smoke runs."""
    by = {}
    for r in rows:
        by.setdefault(r["label"], []).append(r)
    out, i = [], 0
    while len(out) < k and any(i < len(v) for v in by.values()):
        for l in sorted(by):
            if i < len(by[l]) and len(out) < k:
                out.append(by[l][i])
        i += 1
    return out


def main(argv=None) -> None:
    a = build_parser().parse_args(argv)
    if a.cmd == "run":
        run(a)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m eval.cli")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run one pipeline on an eval set")
    r.add_argument("--pipeline", required=True, choices=["classifier", "plain", "agent", "decision", "cascade"])
    r.add_argument("--model", default="qwen3-4b", help="llama-server alias, or Ollama model for --pipeline decision")
    r.add_argument("--fallback", default="agent", choices=["plain", "agent", "decision"], help="cascade only")
    r.add_argument("--threshold", type=float, default=0.9, help="cascade only")
    r.add_argument("--eval", default="eval_v1", choices=["eval_v1", "eval_scores_v1", "dev_sample", "dev_router", *STRESS_SETS])
    r.add_argument("--agent-version", default="v1", choices=["v1", "v2"])
    r.add_argument("--no-retrieval", action="store_true", help="agent v2 without the similar_examples tool")
    r.add_argument("--subset", default=None, help="file of post ids, one per line")
    r.add_argument("--limit", type=int, default=0, help="first N posts (label-stratified on eval_v1)")
    r.add_argument("--workers", type=int, default=8)
    r.add_argument("--device", default=None, help="classifier device (cuda/cpu)")
    r.add_argument("--lexicon", help="lexicon folder (approved.jsonl, examples.jsonl) for the agent, e.g. data/lexicon_experiments/slang_v1")
    r.add_argument("--retrieval", choices=["v1", "v2"], default="v1", help="similar_examples output: v1 (Phase 3) or v2 (corrected, Phase 3b)")
    r.add_argument("--round-tokens", type=int, default=300, help="agent: max tokens per tool round (raise for thinking models)")
    r.add_argument("--final-tokens", type=int, default=400, help="agent: max tokens for the final verdict")
    r.add_argument("--tag", default=None, help="suffix for the run name, e.g. think")
    r.add_argument("--exclude-tool", nargs="*", help="agent ablation: tool names to remove, e.g. match_terms")
    r.add_argument("--no-classifier-tool", action="store_true", help="agent without the classifier_score tool")
    r.add_argument("--replay", action="store_true", help="answer only from the cache; fail on a miss")
    r.add_argument("--cache-dir", default=None)
    r.add_argument("--seed-cache", default=None, help="read-through cache: copy hits from here into --cache-dir (used to build cache/ci)")
    return ap


if __name__ == "__main__":
    main()
