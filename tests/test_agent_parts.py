"""Tests for the output schema, the agent tools, the LLM response cache, the invalid-output fallback and the cost math."""
import json

import httpx
import pytest
from pydantic import ValidationError

from eval import cost
from mod.llm import Cache, CacheMiss, Client
from mod.pipelines import PlainPrompt
from mod.schema import Result, Verdict, verdict_json_schema
from mod.tools import TOOL_SPECS, check_links, classifier_score, match_terms

GOOD = {"label": "ok", "confidence": 0.9, "policy_section": "P4", "reason": "civil", "scores": {"abuse": 0.1, "targeted": 0.0, "spam": 0.0}}


# ---------- schema ----------
def test_verdict_accepts_valid():
    assert Verdict.model_validate(GOOD).label == "ok"


@pytest.mark.parametrize("patch", [{"label": "rude"}, {"confidence": 1.5}, {"policy_section": "P9"},
                                   {"scores": {"abuse": 2, "targeted": 0, "spam": 0}}, {"reason": "x" * 401}])
def test_verdict_rejects_invalid(patch):
    with pytest.raises(ValidationError):
        Verdict.model_validate({**GOOD, **patch})


def test_json_schema_matches_pydantic_fields():
    s = verdict_json_schema()
    assert set(s["required"]) == set(Verdict.model_fields)
    assert s["properties"]["label"]["enum"] == ["toxic", "harassment", "spam", "ok"]
    assert "$defs" not in json.dumps(s)          # flat schema for the llama-server grammar
    assert s["properties"]["reason"]["maxLength"] <= Verdict.model_fields["reason"].metadata[0].max_length


# ---------- tools ----------
def test_match_terms_plain_and_obfuscated():
    assert "insult" in match_terms("you are an idiot")["matches"]
    r = match_terms("what an 1d10t, total l o s e r")
    assert r["obfuscation_detected"]
    assert any("(obfuscated)" in m for m in r["matches"]["insult"])
    assert match_terms("f*ck this")["matches"].get("profanity")


def test_match_terms_clean_and_signals():
    r = match_terms("Lovely weather in the park today.")
    assert r["matches"] == {} and not r["obfuscation_detected"]
    assert match_terms('you said "great job" to you')["second_person_mentions"] == 2
    assert match_terms('he wrote "nice work" yesterday')["has_quoted_span"]


def test_check_links_flags():
    r = check_links("WIN NOW at http://bit.ly/abc and prizes.xyz or call 555 123 4567")
    flags = {f for item in r["links"] for f in item["flags"]}
    assert {"url_shortener", "suspicious_tld:.xyz"} <= flags
    assert r["phone_numbers"] == 1 and r["link_count"] == 2
    assert "well_known_site" in check_links("see https://en.wikipedia.org/wiki/River")["links"][0]["flags"]
    assert check_links("no links here")["link_count"] == 0


def test_tools_do_not_echo_post_and_specs_have_no_args():
    text = "a unique sentence about rivers and lakes with idiot in it"
    for out in (match_terms(text), check_links(text)):
        assert text not in json.dumps(out)
    assert classifier_score({"toxic": 0.1, "harassment": 0.2, "spam": 0.0, "ok": 0.7})["top_label"] == "ok"
    assert all(t["function"]["parameters"]["properties"] == {} for t in TOOL_SPECS)


# ---------- cache ----------
def _client(tmp_path, handler, **kw):
    c = Client("m", "http://test/v1", Cache(tmp_path), **kw)
    c.http = httpx.Client(transport=httpx.MockTransport(handler))
    return c


def _chat_reply(content):
    return {"choices": [{"message": {"content": content}}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}


def test_cache_hit_on_identical_request(tmp_path):
    calls = []

    def h(req):
        calls.append(json.loads(req.content))
        return httpx.Response(200, json=_chat_reply(json.dumps(GOOD)))

    c = _client(tmp_path, h)
    m = [{"role": "user", "content": "hi"}]
    r1, hit1, _ = c.chat(m)
    r2, hit2, _ = c.chat(m)
    assert (hit1, hit2) == (False, True) and r1 == r2 and len(calls) == 1
    assert calls[0]["temperature"] == 0 and calls[0]["seed"] == 20261219
    c.chat([{"role": "user", "content": "hi!"}])          # any change to the prompt is a miss
    assert len(calls) == 2


def test_cache_key_covers_model_and_settings():
    b = {"model": "a", "messages": [], "temperature": 0}
    assert Cache.key("chat", b) != Cache.key("chat", {**b, "model": "b"})
    assert Cache.key("chat", b) != Cache.key("systemone", b)
    assert Cache.key("chat", b) == Cache.key("chat", dict(reversed(list(b.items()))))   # key order does not matter


def test_replay_only_raises_on_miss(tmp_path):
    c = _client(tmp_path, lambda r: httpx.Response(500), replay_only=True)
    with pytest.raises(CacheMiss):
        c.chat([{"role": "user", "content": "x"}])


# ---------- invalid output: one retry, then counted fallback ----------
def test_invalid_json_retry_then_success(tmp_path):
    replies = iter(["not json", json.dumps(GOOD)])
    p = PlainPrompt(_client(tmp_path, lambda r: httpx.Response(200, json=_chat_reply(next(replies)))))
    res = p.predict("a post")
    assert res.label == "ok" and res.retries == 1 and not res.invalid and res.llm_calls == 2


def test_invalid_twice_is_counted_fallback(tmp_path):
    p = PlainPrompt(_client(tmp_path, lambda r: httpx.Response(200, json=_chat_reply('{"label": "rude"}'))))
    res = p.predict("a post")
    assert res.label == "invalid" and res.invalid and res.llm_calls == 2


def test_result_defaults():
    r = Result(label="ok")
    assert r.tools_used == [] and r.latency_ms == 0 and not r.invalid


# ---------- cost ----------
def test_cost_math():
    power = {"wall_kwh_est": 0.5}
    assert cost.local_cost_per_1k(power, 1000, rate=0.2) == pytest.approx(0.1)
    assert cost.local_cost_per_1k({}, 1000) is None
    price = {"input_per_mtok": 1.0, "output_per_mtok": 2.0}
    assert cost.hosted_cost_per_1k(1_000_000, 500_000, 2000, price) == pytest.approx(1.0)
