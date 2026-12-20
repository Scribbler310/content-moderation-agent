"""Replay a saved agent run from the response cache and record what each tool told the model (Amendment A2).

    python -m scripts.trace_agent NAME EVAL SUBSET [eval.cli run flags...]
    e.g. python -m scripts.trace_agent agent_v2 ood_hatecheck_v1 data/eval/hatecheck_406.txt --pipeline agent --agent-version v2

No generation: every model call must be a cache hit (a miss stops the post and is counted). Settings read at
import (LLM_REASONING_EFFORT) must match the original run, so each run is traced in its own process.
Writes results/raw/traces/NAME__EVAL.jsonl (gitignored: reasons can quote the post). Per post: the tools in
call order, the classifier's probabilities and top label as shown to the model, match_terms categories and
flags, similar_examples' vote, the verdict, stated confidence, reason and policy section.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "raw" / "traces"


def summarise(name: str, out: dict) -> dict:
    if name == "classifier_score":
        return {"probs": out.get("probabilities"), "top": out.get("top_label")}
    if name == "match_terms":
        return {"cats": sorted((out.get("matches") or {}).keys()), "obfuscated": out.get("obfuscation_detected"),
                "second_person": out.get("second_person_mentions"), "quoted": out.get("has_quoted_span"), "glossary": bool(out.get("glossary"))}
    if name == "similar_examples":
        if "similarity_weighted_votes" in out:
            v = out["similarity_weighted_votes"]
            return {"vote": max(v, key=v.get) if v else None, "votes": v}
        nb = [n["label"] for n in out.get("neighbours", [])]
        return {"vote": None if out.get("evidence") == "weak" else (max(set(nb), key=nb.count) if nb else None), "evidence": out.get("evidence")}
    if name == "check_links":
        return {k: out.get(k) for k in ("links", "suspicious") if k in out}
    return {}


def main():
    name, ev, subset, *flags = sys.argv[1:]
    from eval.cli import build, build_parser
    from eval.runs import load_eval
    from mod.llm import CacheMiss
    a = build_parser().parse_args(["run", "--eval", ev, "--replay", *flags])
    pipe = build(a)
    log: list = []
    orig = pipe._run_tool

    def hook(tool, text):
        out = orig(tool, text)
        log.append((tool, summarise(tool, out)))
        return out
    pipe._run_tool = hook
    ids = {l.strip() for l in (ROOT / subset).read_text().splitlines() if l.strip()}
    rows = [r for r in load_eval(ev) if r["id"] in ids]
    OUT.mkdir(parents=True, exist_ok=True)
    miss = 0
    with open(OUT / f"{name.replace(':', '-')}__{ev}.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            log.clear()
            try:
                res = pipe.predict(r["text"])
            except CacheMiss:
                miss += 1
                continue
            f.write(json.dumps({"id": r["id"], "label": res.label, "conf": res.confidence, "reason": res.reason, "policy_section": res.policy_section,
                                "path": res.path, "tools": [[t, s] for t, s in log]}, ensure_ascii=False) + "\n")
    print(f"{name} {ev}: {len(rows) - miss} traced, {miss} cache misses", file=sys.stderr)


if __name__ == "__main__":
    main()
