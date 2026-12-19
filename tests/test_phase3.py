"""Tests for Phase 3 pieces: read-through cache, agent_v2 tool forcing, temperature scaling, gate comparison."""
import json

import httpx
import numpy as np
import pytest

from eval.calibrate import conf_ece, fit_T, nll, softmax
from eval.gate import compare
from mod.llm import Cache, Client
from mod.pipelines import Agent

GOOD = {"label": "ok", "confidence": 0.9, "policy_section": "P4", "reason": "civil", "scores": {"abuse": 0.1, "targeted": 0.0, "spam": 0.0}}


def test_read_through_cache_copies_hits(tmp_path):
    parent, child = Cache(tmp_path / "llm"), Cache(tmp_path / "ci", seed_from=Cache(tmp_path / "llm"))
    k = Cache.key("chat", {"x": 1})
    parent.put(k, {"response": {"a": 1}})
    assert child.get(k) == {"response": {"a": 1}}
    assert child.path(k).exists()                       # copied into the CI cache
    assert child.get(Cache.key("chat", {"x": 2})) is None


def test_agent_v2_forces_a_tool_in_round_one(tmp_path):
    bodies = []

    def h(req):
        b = json.loads(req.content)
        bodies.append(b)
        if b.get("tools") and len(bodies) == 1:
            msg = {"content": "", "tool_calls": [{"id": "1", "type": "function", "function": {"name": "match_terms", "arguments": "{}"}}]}
        elif b.get("response_format"):
            msg = {"content": json.dumps(GOOD)}
        else:
            msg = {"content": "done"}
        return httpx.Response(200, json={"choices": [{"message": msg}], "usage": {"prompt_tokens": 5, "completion_tokens": 2}})

    c = Client("m", "http://t/v1", Cache(tmp_path))
    c.http = httpx.Client(transport=httpx.MockTransport(h))
    res = Agent(c, None, version="v2").predict("hello there")
    assert bodies[0]["tool_choice"] == "required"
    assert bodies[1]["tool_choice"] == "auto"
    assert res.label == "ok" and res.tools_used == ["match_terms"]
    v1_bodies = []
    c2 = Client("m", "http://t/v1", Cache(tmp_path / "v1"))
    c2.http = httpx.Client(transport=httpx.MockTransport(lambda r: (v1_bodies.append(json.loads(r.content)), h(r))[1]))
    Agent(c2, None).predict("hello there")
    assert v1_bodies[0]["tool_choice"] == "auto"         # v1 requests unchanged, so its cache stays valid


def test_temperature_scaling_recovers_overconfidence():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 4000)
    true_logits = rng.normal(0, 1, (4000, 4))
    true_logits[np.arange(4000), y] += 1.5
    p_true = softmax(true_logits)
    y = np.array([rng.choice(4, p=p) for p in p_true])  # labels drawn from the true probabilities
    over = true_logits * 3                               # a model 3x too confident
    T = fit_T(over, y)
    assert 2.4 < T < 3.6
    assert nll(over, y, T) < nll(over, y, 1.0)
    conf = softmax(over, T).max(1)
    correct = softmax(over).argmax(1) == y
    assert conf_ece(conf, correct) < conf_ece(softmax(over).max(1), correct)


def test_gate_compare_margins():
    base = {"pipelines": {"clf": {"macro_f1": 0.80, "recall": {"toxic": 0.7, "harassment": 0.7, "spam": 0.9, "ok": 0.8}}}}
    same = json.loads(json.dumps(base))
    assert compare(same, base) == []
    small = json.loads(json.dumps(base))
    small["pipelines"]["clf"]["macro_f1"] = 0.785           # within the 0.02 margin
    assert compare(small, base) == []
    drop = json.loads(json.dumps(base))
    drop["pipelines"]["clf"]["recall"]["spam"] = 0.84        # spam recall fell by 0.06
    assert any("spam recall" in f for f in compare(drop, base))
    assert compare({"pipelines": {}}, base) == ["clf: missing"]
