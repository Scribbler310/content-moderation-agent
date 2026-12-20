"""API tests with fake pipelines (no model weights, no LLM)."""
import json
import logging

import pytest
from fastapi.testclient import TestClient

from api.app import Service, create_app
from mod.schema import Result


class FakeClassifier:
    model = "fake-clf"

    def __init__(self, conf=0.95, label="ok"):
        self.conf, self.label = conf, label

    def predict_batch(self, texts):
        out = []
        for t in texts:
            conf = 0.3 if "unsure" in t else self.conf
            out.append(Result(label="toxic" if "rude" in t else self.label, confidence=conf, path="classifier",
                              scores={"abuse": 0.1, "targeted": 0.0, "spam": 0.0}))
        return out


class FakeAgent:
    def __init__(self, fail=False):
        self.fail, self.calls = fail, 0

    def predict(self, text):
        self.calls += 1
        if self.fail:
            return Result(label="invalid", invalid=True, error="ConnectError", path="agent")
        return Result(label="harassment", confidence=0.97, path="agent", reason="aimed at a person", policy_section="P4",
                      scores={"abuse": 0.8, "targeted": 0.9, "spam": 0.0})


def client(agent=None):
    return TestClient(create_app(Service(classifier=FakeClassifier(), agent=agent)))


def test_single_post_and_request_id_roundtrip():
    with client() as c:
        r = c.post("/moderate", json={"text": "hello there"}, headers={"X-Request-ID": "abc-123"})
        assert r.status_code == 200
        assert r.headers["X-Request-ID"] == "abc-123"
        body = r.json()
        assert body["request_id"] == "abc-123" and body["results"][0]["label"] == "ok"
        assert body["results"][0]["needs_review"] is False and body["results"][0]["path"] == "classifier"


def test_unsafe_request_id_is_replaced():
    with client() as c:
        r = c.post("/moderate", json={"text": "hi"}, headers={"X-Request-ID": "bad id\nwith newline"})
        assert r.headers["X-Request-ID"] != "bad id\nwith newline" and len(r.headers["X-Request-ID"]) == 32


def test_batch_keeps_order_and_ids_and_flags_review():
    with client() as c:
        posts = [{"id": "a", "text": "fine"}, {"id": "b", "text": "rude words"}, {"id": "c", "text": "unsure case"}]
        res = c.post("/moderate", json={"posts": posts}).json()["results"]
        assert [x["id"] for x in res] == ["a", "b", "c"]
        assert [x["label"] for x in res] == ["ok", "toxic", "ok"]
        assert [x["needs_review"] for x in res] == [False, False, True]


@pytest.mark.parametrize("payload", [{}, {"text": ""}, {"text": "x", "posts": [{"text": "y"}]}, {"posts": []},
                                     {"posts": [{"text": "x"}] * 65}, {"text": "x" * 5001}])
def test_invalid_requests_are_422_and_never_echo_text(payload):
    with client() as c:
        r = c.post("/moderate", json=payload)
        assert r.status_code == 422
        assert "xxxxx" not in r.text and '"input"' not in r.text


def test_escalation_to_agent_only_below_threshold(monkeypatch):
    import api.app as A
    monkeypatch.setattr(A, "ESCALATE_THRESHOLD", 0.5)
    agent = FakeAgent()
    with client(agent) as c:
        res = c.post("/moderate", json={"posts": [{"text": "fine"}, {"text": "unsure case"}]}).json()["results"]
    assert agent.calls == 1
    assert res[0]["path"] == "classifier" and res[1]["path"] == "classifier->agent"
    assert res[1]["label"] == "harassment" and res[1]["reason"] == "aimed at a person" and res[1]["needs_review"] is False


def test_llm_failure_falls_back_to_classifier():
    with client(FakeAgent(fail=True)) as c:
        res = c.post("/moderate", json={"text": "unsure case"}).json()["results"][0]
        assert res["path"] == "classifier" and res["degraded"] is True and res["label"] == "ok"
        assert "moderation_llm_fallbacks_total 1.0" in c.get("/metrics").text


def test_healthz_and_metrics():
    with client() as c:
        h = c.get("/healthz")
        assert h.status_code == 200 and h.json()["status"] == "ok"
        c.post("/moderate", json={"posts": [{"text": "fine"}, {"text": "rude"}]})
        m = c.get("/metrics").text
        assert 'moderation_posts_total{label="toxic",path="classifier"} 1.0' in m
        assert "moderation_ready 1.0" in m and "moderation_request_seconds_bucket" in m


def test_logs_never_contain_post_text(capsys):
    secret = "zebra-unique-phrase-42"
    with client() as c:
        c.post("/moderate", json={"text": f"rude {secret}"})
        c.post("/moderate", json={"text": secret * 300})       # too long: 422
    out = capsys.readouterr().out
    assert secret not in out
    lines = [json.loads(l) for l in out.splitlines() if l.startswith("{")]
    assert any(l.get("posts") == 1 and l["labels"]["toxic"] == 1 for l in lines)


def test_agent_answer_after_a_retry_is_used():
    class RetriedAgent(FakeAgent):
        def predict(self, text):
            r = super().predict(text)
            r.error, r.retries = "invalid output: JSONDecodeError", 1      # first attempt failed, second succeeded
            return r
    with client(RetriedAgent()) as c:
        res = c.post("/moderate", json={"text": "unsure case"}).json()["results"][0]
        assert res["path"] == "classifier->agent" and res["degraded"] is False
