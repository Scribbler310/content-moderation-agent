"""Moderation API (Phase 4).

    uvicorn api.app:app --host 0.0.0.0 --port 8000

Endpoints
  POST /moderate          one post {"text": ...} or a batch {"posts": [{"id": ..., "text": ...}, ...]} (at most 64)
  GET  /healthz           liveness and readiness: 200 once the classifier is loaded
  GET  /metrics           Prometheus metrics

Behaviour (DECISIONS D3.6, D3.11, D3.12, D4.x)
  The fine-tuned classifier decides by default. needs_review is set when its calibrated confidence is below the
  review threshold chosen on dev (0.72 for the classifier, 0.96 for the agent): those posts should go to a person.
  Optional escalation (MOD_ESCALATE=agent): posts below MOD_ESCALATE_THRESHOLD go to the LLM agent (agent v2 without
  the retrieval tool) at LLM_BASE_URL. If the LLM is unreachable the classifier's answer is returned and the response
  says so (degraded=true); moderation never fails because the LLM is down.

Privacy: post text is never logged. Logs are one JSON line per request with the request id, counts, labels and
timing. Every response carries X-Request-ID (taken from the request if it is a safe id, generated otherwise).
"""
from __future__ import annotations

import json
import logging
import os
import re
import sys
import time
import uuid
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field, model_validator

MAX_CHARS = int(os.environ.get("MOD_MAX_CHARS", "5000"))
MAX_BATCH = int(os.environ.get("MOD_MAX_BATCH", "64"))
REVIEW_CLASSIFIER = float(os.environ.get("MOD_REVIEW_THRESHOLD", "0.72"))      # D3.11, chosen on dev_router
REVIEW_AGENT = float(os.environ.get("MOD_REVIEW_THRESHOLD_AGENT", "0.96"))     # D3.11
ESCALATE = os.environ.get("MOD_ESCALATE", "none")                               # none | agent
ESCALATE_THRESHOLD = float(os.environ.get("MOD_ESCALATE_THRESHOLD", "0.5"))     # D3.6: optional cascade at 0.5
SAFE_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")

log = logging.getLogger("moderation")


def _json_logger() -> None:
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(logging.Formatter("%(message)s"))
    log.handlers[:] = [h]
    log.setLevel(logging.INFO)
    log.propagate = False


# ---------- request and response models ----------

class Post(BaseModel):
    id: str | None = Field(default=None, max_length=128)
    text: str = Field(min_length=1, max_length=MAX_CHARS)


class ModerateRequest(BaseModel):
    text: str | None = Field(default=None, min_length=1, max_length=MAX_CHARS)
    posts: list[Post] | None = Field(default=None, min_length=1, max_length=MAX_BATCH)

    @model_validator(mode="after")
    def one_of(self):
        if (self.text is None) == (self.posts is None):
            raise ValueError("send either 'text' (one post) or 'posts' (a batch), not both")
        return self


class Decision(BaseModel):
    id: str | None = None
    label: Literal["toxic", "harassment", "spam", "ok"]
    confidence: float
    needs_review: bool
    scores: dict[str, float]
    path: str
    reason: str | None = None
    policy_section: str | None = None
    degraded: bool = False


class ModerateResponse(BaseModel):
    request_id: str
    model: str
    results: list[Decision]


# ---------- metrics ----------

class Metrics:
    def __init__(self):
        self.registry = CollectorRegistry()
        r = self.registry
        self.requests = Counter("moderation_requests_total", "HTTP requests", ["endpoint", "status"], registry=r)
        self.posts = Counter("moderation_posts_total", "Posts decided", ["label", "path"], registry=r)
        self.review = Counter("moderation_needs_review_total", "Posts flagged for human review", registry=r)
        self.escalations = Counter("moderation_escalations_total", "Posts sent to the LLM agent", registry=r)
        self.degraded = Counter("moderation_llm_fallbacks_total", "Escalations answered by the classifier because the LLM failed", registry=r)
        self.latency = Histogram("moderation_request_seconds", "Request latency", ["endpoint"], registry=r,
                                 buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30))
        self.batch = Histogram("moderation_batch_size", "Posts per request", registry=r, buckets=(1, 2, 4, 8, 16, 32, 64))
        self.ready = Gauge("moderation_ready", "1 when the classifier is loaded", registry=r)


# ---------- the service ----------

class Service:
    """Wraps the pipelines; constructed once. Tests pass a fake classifier and agent."""

    def __init__(self, classifier=None, agent=None):
        self.classifier, self.agent = classifier, agent

    def load(self):
        if self.classifier is None:
            from mod.pipelines import Classifier
            self.classifier = Classifier(device=os.environ.get("MOD_DEVICE", "cpu"))
        if ESCALATE == "agent" and self.agent is None:
            from mod.llm import LLM_BASE_URL, Client, NullCache
            from mod.pipelines import Agent
            model = os.environ.get("LLM_MODEL", "qwen3-4b")
            client = Client(model, LLM_BASE_URL, NullCache(), timeout=float(os.environ.get("LLM_TIMEOUT", "60")))
            self.agent = Agent(client, self.classifier, version="v2", retriever=None)

    @property
    def model_name(self) -> str:
        m = getattr(self.classifier, "model", "classifier")
        return f"{m}+agent_v2" if self.agent is not None else m

    def decide(self, texts: list[str], m: Metrics) -> list[Decision]:
        first = self.classifier.predict_batch(texts)
        out = []
        for text, r in zip(texts, first):
            d = Decision(label=r.label, confidence=round(r.confidence, 4), needs_review=r.confidence < REVIEW_CLASSIFIER,
                         scores={k: round(v, 4) for k, v in r.scores.items()}, path="classifier")
            if self.agent is not None and r.confidence < ESCALATE_THRESHOLD:
                m.escalations.inc()
                a = self.agent.predict(text)
                if a.invalid or a.label not in ("toxic", "harassment", "spam", "ok"):   # a retried-then-valid answer keeps its error note; judge the outcome
                    m.degraded.inc()
                    d.degraded = True
                else:
                    d = Decision(label=a.label, confidence=round(a.confidence or 0.0, 4), needs_review=(a.confidence or 0.0) < REVIEW_AGENT,
                                 scores={k: round(v, 4) for k, v in (a.scores or {}).items()}, path="classifier->agent",
                                 reason=a.reason, policy_section=a.policy_section)
            out.append(d)
        return out


def create_app(service: Service | None = None) -> FastAPI:
    svc = service or Service()
    metrics = Metrics()
    _json_logger()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        svc.load()
        metrics.ready.set(1)
        yield
        metrics.ready.set(0)

    app = FastAPI(title="Content moderation API", version="1.0.0", lifespan=lifespan)

    @app.middleware("http")
    async def request_id(request: Request, call_next):
        rid = request.headers.get("x-request-id", "")
        rid = rid if SAFE_ID.match(rid) else uuid.uuid4().hex
        request.state.rid = rid
        t = time.perf_counter()
        try:
            resp = await call_next(request)
        except Exception:
            metrics.requests.labels(request.url.path, "500").inc()
            log.info(json.dumps({"request_id": rid, "path": request.url.path, "status": 500, "error": "unhandled"}))
            resp = JSONResponse({"detail": "internal error", "request_id": rid}, status_code=500)
        dt = time.perf_counter() - t
        if request.url.path != "/metrics":
            metrics.requests.labels(request.url.path, str(resp.status_code)).inc()
            metrics.latency.labels(request.url.path).observe(dt)
        resp.headers["X-Request-ID"] = rid
        return resp

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc: RequestValidationError):
        # FastAPI's default 422 body echoes the rejected input; return only where and why, never the text
        errs = [{"loc": list(e.get("loc", [])), "msg": e.get("msg", ""), "type": e.get("type", "")} for e in exc.errors()]
        return JSONResponse({"detail": errs, "request_id": getattr(request.state, "rid", None)}, status_code=422)

    @app.post("/moderate", response_model=ModerateResponse)
    def moderate(body: ModerateRequest, request: Request):
        posts = [Post(text=body.text)] if body.text is not None else body.posts
        metrics.batch.observe(len(posts))
        t = time.perf_counter()
        try:
            decisions = svc.decide([p.text for p in posts], metrics)
        except Exception as e:      # never echo input text in errors
            log.info(json.dumps({"request_id": request.state.rid, "path": "/moderate", "status": 500, "error": type(e).__name__}))
            raise HTTPException(status_code=500, detail="moderation failed")
        for p, d in zip(posts, decisions):
            d.id = p.id
            metrics.posts.labels(d.label, d.path).inc()
            if d.needs_review:
                metrics.review.inc()
        log.info(json.dumps({"request_id": request.state.rid, "path": "/moderate", "status": 200, "posts": len(posts),
                             "chars": sum(len(p.text) for p in posts),
                             "labels": {l: sum(d.label == l for d in decisions) for l in ("toxic", "harassment", "spam", "ok")},
                             "needs_review": sum(d.needs_review for d in decisions), "escalated": sum(d.path != "classifier" for d in decisions),
                             "ms": round(1000 * (time.perf_counter() - t), 1)}))
        return ModerateResponse(request_id=request.state.rid, model=svc.model_name, results=decisions)

    @app.get("/healthz")
    def healthz():
        ok = svc.classifier is not None
        return JSONResponse({"status": "ok" if ok else "loading", "model": svc.model_name if ok else None,
                             "escalation": ESCALATE}, status_code=200 if ok else 503)

    @app.get("/metrics")
    def prom():
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()
