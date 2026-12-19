"""CI regression gate on the 200-post stratified subset of eval_v1 (data/eval/ci_subset_v1.txt).

- The classifier runs for real on CPU when its weights are present (models/clf_deberta-v3-small,
  downloaded in CI from a GitHub release asset). Without them it replays the committed
  probabilities in cache/ci/classifier_probs.jsonl, and the report says so.
- LLM pipelines replay committed responses from cache/ci/ (no model server in CI). A changed
  prompt, tool or setting means a cache miss, which fails the gate with instructions to refresh.
- Fails when any pipeline's macro F1 drops by more than F1_MARGIN, or any label's recall by more
  than RECALL_MARGIN, against results/ci_baseline.json.

Usage (repo root):
  python -m eval.gate                       # check
  python -m eval.gate --refresh             # locally: rebuild cache/ci from cache/llm (needs the models) and the baseline
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

from eval import LABELS
from eval.metrics import report
from eval.runs import git_commit, load_eval

ROOT = Path(__file__).resolve().parent.parent
SUBSET = ROOT / "data" / "eval" / "ci_subset_v1.txt"
CI_CACHE = ROOT / "cache" / "ci"
BASELINE = ROOT / "results" / "ci_baseline.json"
CLF_DIR = ROOT / "models" / "clf_deberta-v3-small"
F1_MARGIN = 0.02        # 200 posts, deterministic replay: a real change, not noise, moves these numbers
RECALL_MARGIN = 0.04    # 50 posts per label: 0.04 = two posts

# the pipelines the gate protects; LLM entries replay cache/ci
GATE = [
    {"name": "classifier", "kind": "classifier"},
    {"name": "plain", "kind": "plain", "model": "qwen3-4b"},
    {"name": "agent_v2", "kind": "agent", "version": "v2", "model": "qwen3-4b"},
    {"name": "decision-d3", "kind": "decision", "model": "d3:4b"},
]


class ReplayClassifier:
    """Classifier stand-in from committed probabilities (used only when weights are unavailable)."""
    name, model, prompt_version = "classifier", "clf_deberta-v3-small (replayed probabilities)", ""

    def __init__(self):
        self.p = {json.loads(l)["id"]: json.loads(l)["probs"] for l in (CI_CACHE / "classifier_probs.jsonl").read_text().splitlines() if l}
        w = json.loads((CI_CACHE / "classifier_weights.json").read_text())
        self.w = np.array([w[l] for l in LABELS])


def build(entry: dict, replay: bool, seed: bool, cache=None, device: str = "cpu", replay_tools: bool | None = None):
    from mod import pipelines as P
    from mod.llm import Cache, Client, DECISION_BASE_URL, LLM_BASE_URL
    cache = cache or Cache(CI_CACHE / "llm", read_only=replay, seed_from=Cache() if seed else None)
    replay_tools = replay if replay_tools is None else replay_tools
    if entry["kind"] == "classifier":
        return P.Classifier(device=device) if CLF_DIR.exists() and not os.environ.get("GATE_REPLAY_CLASSIFIER") else ReplayClassifier()
    if entry["kind"] == "decision":
        return P.Decision(Client(entry["model"], DECISION_BASE_URL, cache, replay_only=replay))
    client = Client(entry["model"], LLM_BASE_URL, cache, replay_only=replay)
    if entry["kind"] == "plain":
        return P.PlainPrompt(client)
    if replay_tools:
        # CI: tool outputs come from cache/ci/tool_outputs.jsonl, so the replayed conversation matches byte for byte
        agent = P.Agent(client, _Stub(), version=entry.get("version", "v1"), retriever=_Stub() if entry.get("version") == "v2" else None)
        agent._run_tool = _replayed_tool(agent)
        return agent
    from mod.retrieval import Retriever
    return P.Agent(client, P.Classifier(), version=entry.get("version", "v1"),
                   retriever=Retriever() if entry.get("version") == "v2" else None)


class _Stub:
    """Placeholder so the agent offers the same tool list; its outputs are replayed, never computed."""
    model = "replayed"


def _replayed_tool(agent):
    """In CI without the classifier or retrieval index, tool results cannot be recomputed. The cached
    model responses only match if the tool outputs are identical, so the agent replays them from
    cache/ci/tool_outputs.jsonl (written locally by --refresh)."""
    store = {}
    path = CI_CACHE / "tool_outputs.jsonl"
    if path.exists():
        for l in path.read_text(encoding="utf-8").splitlines():
            d = json.loads(l)
            store[(d["text_sha"], d["tool"])] = d["output"]
    import hashlib
    original = agent._run_tool

    def run(name, text):
        k = (hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], name)
        if k in store:
            return store[k]
        if name in ("match_terms", "check_links"):
            return original(name, text)
        return {"error": f"no recorded output for {name}"}
    return run


def run_gate(replay: bool = True, seed: bool = False) -> dict:
    rows = load_eval("eval_v1", str(SUBSET))
    out = {"commit": git_commit(), "n": len(rows), "pipelines": {}}
    for entry in GATE:
        pipe = build(entry, replay, seed)
        if isinstance(pipe, ReplayClassifier):
            preds = [LABELS[int(np.argmax(np.array([pipe.p[r["id"]][l] for l in LABELS]) * pipe.w))] for r in rows]
            mode = "replayed probabilities (classifier weights not available)"
        else:
            from mod.llm import CacheMiss
            try:
                preds = [pipe.predict(r["text"]).label for r in rows]
            except CacheMiss as e:
                out["pipelines"][entry["name"]] = {"error": f"cache miss: {e}. Run `python -m eval.gate --refresh` locally and commit cache/ci."}
                continue
            mode = "real (CPU)" if entry["kind"] == "classifier" else "replayed LLM cache"
        m = report(rows, preds, n_boot=200)
        out["pipelines"][entry["name"]] = {"mode": mode, "macro_f1": round(m["macro_f1"], 4),
                                           "recall": {l: round(m["per_label"][l]["recall"], 4) for l in LABELS},
                                           "invalid_rate": m["invalid_rate"]}
    return out


def compare(cur: dict, base: dict) -> list[str]:
    fails = []
    for name, b in base["pipelines"].items():
        c = cur["pipelines"].get(name)
        if c is None or "error" in c:
            fails.append(f"{name}: {c['error'] if c else 'missing'}")
            continue
        if c["macro_f1"] < b["macro_f1"] - F1_MARGIN:
            fails.append(f"{name}: macro F1 {c['macro_f1']:.3f} < baseline {b['macro_f1']:.3f} - {F1_MARGIN}")
        for l in LABELS:
            if c["recall"][l] < b["recall"][l] - RECALL_MARGIN:
                fails.append(f"{name}: {l} recall {c['recall'][l]:.3f} < baseline {b['recall'][l]:.3f} - {RECALL_MARGIN}")
    return fails


def markdown(cur: dict, base: dict | None, fails: list[str]) -> str:
    lines = [f"### Moderation eval gate: {'FAILED' if fails else 'passed'}", "",
             f"200-post stratified subset of eval_v1, commit `{cur['commit']}`. Margins: macro F1 {F1_MARGIN}, per-label recall {RECALL_MARGIN}.", "",
             "| Pipeline | mode | macro F1 (baseline) | " + " | ".join(f"{l} recall" for l in LABELS) + " |",
             "|---|---|---|" + "---|" * len(LABELS)]
    for name, c in cur["pipelines"].items():
        if "error" in c:
            lines.append(f"| {name} | error | {c['error']} |" + " |" * len(LABELS))
            continue
        b = (base or {}).get("pipelines", {}).get(name)
        bf = f" ({b['macro_f1']:.3f})" if b else ""
        lines.append(f"| {name} | {c['mode']} | {c['macro_f1']:.3f}{bf} | " + " | ".join(f"{c['recall'][l]:.2f}" for l in LABELS) + " |")
    if fails:
        lines += ["", "**Failures:**", *[f"- {f}" for f in fails]]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eval.gate")
    ap.add_argument("--refresh", action="store_true", help="rebuild cache/ci from cache/llm (calls models on misses) and rewrite the baseline")
    a = ap.parse_args(argv)
    if a.refresh:
        cur = run_gate(replay=False, seed=True)
        _write_ci_extras()
        BASELINE.write_text(json.dumps(cur, indent=1) + "\n", newline="\n")
        print(markdown(cur, None, []))
        return 0
    cur = run_gate(replay=True)
    base = json.loads(BASELINE.read_text())
    fails = compare(cur, base)
    md = markdown(cur, base, fails)
    print(md)
    (ROOT / "results" / "ci_report.md").write_text(md, newline="\n")
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(md)
    return 1 if fails else 0


def _write_ci_extras():
    """Committed stand-ins for things CI cannot recompute without weights: classifier probabilities,
    decision weights, and the agent's tool outputs on the subset."""
    import hashlib
    from mod import pipelines as P
    from mod.retrieval import Retriever
    from mod.tools import check_links, classifier_score, match_terms
    rows = load_eval("eval_v1", str(SUBSET))
    clf, retr = P.Classifier(), Retriever()
    CI_CACHE.mkdir(parents=True, exist_ok=True)
    with open(CI_CACHE / "classifier_probs.jsonl", "w", encoding="utf-8", newline="\n") as f, \
         open(CI_CACHE / "tool_outputs.jsonl", "w", encoding="utf-8", newline="\n") as g:
        for r in rows:
            p = clf.probs(r["text"])
            f.write(json.dumps({"id": r["id"], "probs": p}) + "\n")
            sha = hashlib.sha256(r["text"].encode("utf-8")).hexdigest()[:16]
            for name, out in [("classifier_score", classifier_score(p)), ("similar_examples", retr.query(r["text"])),
                              ("match_terms", match_terms(r["text"])), ("check_links", check_links(r["text"]))]:
                g.write(json.dumps({"text_sha": sha, "tool": name, "output": out}, ensure_ascii=False) + "\n")
    (CI_CACHE / "classifier_weights.json").write_text((CLF_DIR / "decision_weights.json").read_text())


if __name__ == "__main__":
    sys.exit(main())
