"""Trace one post through every pipeline, recording each intermediate step, for the pipeline walkthrough page.

Replays from the response cache where possible (free); writes results/trace_<id>.json.
Usage: .venv-train/Scripts/python.exe scripts/trace_example.py <post id> [--cascade-cache cache/llm-cascade] [--decision]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.runs import load_eval  # noqa: E402
from mod import pipelines as P  # noqa: E402
from mod import prompts  # noqa: E402
from mod.llm import Cache, Client, DECISION_BASE_URL, LLM_BASE_URL  # noqa: E402


class Recorder:
    """Wraps Client.chat / Client.decide and keeps every request and response."""

    def __init__(self, client: Client):
        self.c, self.steps = client, []
        self.model = client.model

    def chat(self, messages, schema=None, tools=None, max_tokens=400):
        resp, hit, ms = self.c.chat(messages, schema=schema, tools=tools, max_tokens=max_tokens)
        m = resp["choices"][0]["message"]
        self.steps.append({"kind": "chat", "constrained_json": schema is not None, "tools_offered": [t["function"]["name"] for t in tools or []],
                           "n_messages_in": len(messages), "last_message_in": _short(messages[-1]),
                           "tool_calls": [c["function"]["name"] for c in m.get("tool_calls") or []],
                           "content": m.get("content") or "", "usage": resp.get("usage"), "latency_ms": round(ms, 1), "cache_hit": hit})
        return resp, hit, ms

    def decide(self, state, questions):
        resp, hit, ms = self.c.decide(state, questions)
        self.steps.append({"kind": "systemone", "answers": resp.get("answers"), "usage": resp.get("usage"), "latency_ms": round(ms, 1), "cache_hit": hit})
        return resp, hit, ms


def _short(m):
    c = m.get("content") or ""
    return {"role": m["role"], "content": c if m["role"] == "tool" else c[:300]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("post_id")
    ap.add_argument("--cascade-cache", default="cache/llm-cascade")
    ap.add_argument("--decision", action="store_true", help="also trace the d3:4b decision model (needs Ollama)")
    a = ap.parse_args()
    row = next(r for r in load_eval("eval_v1") if r["id"] == a.post_id)
    text = row["text"]
    out = {"post": {"id": row["id"], "text": text, "label": row["label"], "source": row["source"], "slice": row.get("slice")}}

    clf = P.Classifier()
    from mod.tools import check_links, match_terms
    enc = clf.tok([text], truncation=True, max_length=128)
    out["tokens"] = {"count": len(enc["input_ids"][0]), "pieces": clf.tok.convert_ids_to_tokens(enc["input_ids"][0])[:40]}
    r = clf.predict(text)
    out["classifier"] = {"probs": r.probs, "weights": dict(zip(P.LABELS, clf.weights.tolist())), "label": r.label,
                         "confidence": r.confidence, "scores": r.scores}
    out["tools"] = {"match_terms": match_terms(text), "check_links": check_links(text)}

    cache = Cache()
    rec = Recorder(Client("qwen3-4b", LLM_BASE_URL, cache))
    plain = P.PlainPrompt(rec)
    out["plain"] = {"system_prompt_chars": len(plain.system), "user_message": prompts.user_message(text)[:400],
                    "result": plain.predict(text).model_dump(), "steps": rec.steps}

    rec = Recorder(Client("qwen3-4b", LLM_BASE_URL, cache))
    agent = P.Agent(rec, clf)
    out["agent"] = {"result": agent.predict(text).model_dump(), "steps": rec.steps}

    rec = Recorder(Client("qwen3-4b", LLM_BASE_URL, Cache(Path(a.cascade_cache))))
    casc = P.Cascade(clf, P.Agent(rec, clf), 0.9)
    out["cascade"] = {"threshold": 0.9, "result": casc.predict(text).model_dump(), "steps": rec.steps}

    if a.decision:
        rec = Recorder(Client("d3:4b", DECISION_BASE_URL, cache))
        out["decision"] = {"result": P.Decision(rec).predict(text).model_dump(), "steps": rec.steps}

    path = Path("results") / f"trace_{a.post_id}.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
    print(path)


if __name__ == "__main__":
    main()
