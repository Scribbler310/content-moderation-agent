"""OpenAI-compatible chat client (llama-server) and Ollama decision client, with a response cache.

The cache key is a hash of everything that can change the answer: endpoint kind, model, the full
request body (messages, tools, schema, sampling settings). Reruns are free; a changed prompt is a
cache miss by construction. Entries are small JSON files under cache/llm/ (gitignored); the CI
subset's entries are copied to cache/ci/ and committed.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "http://127.0.0.1:8081/v1")
DECISION_BASE_URL = os.environ.get("DECISION_BASE_URL", "http://127.0.0.1:11434")
SEED = 20261219
# Optional thinking control for thinking models served by Ollama's /v1 (e.g. qwen3.5: "none" turns thinking off).
# Sent only when set, so request bodies and cache keys of runs without it are unchanged. Ollama docs checked 2026-12-19.
REASONING_EFFORT = os.environ.get("LLM_REASONING_EFFORT") or None


class Cache:
    def __init__(self, root: Path | None = None, read_only: bool = False, seed_from: "Cache | None" = None):
        self.root = root or Path(os.environ.get("LLM_CACHE_DIR", ROOT / "cache" / "llm"))
        self.read_only = read_only
        self.seed_from = seed_from     # read-through: a miss here that hits seed_from is copied here (builds cache/ci)
        self._lock = threading.Lock()

    @staticmethod
    def key(kind: str, body: dict) -> str:
        return hashlib.sha256((kind + "\n" + json.dumps(body, sort_keys=True, ensure_ascii=False)).encode("utf-8")).hexdigest()

    def path(self, k: str) -> Path:
        return self.root / k[:2] / f"{k}.json"

    def get(self, k: str) -> dict | None:
        p = self.path(k)
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
        if self.seed_from is not None:
            v = self.seed_from.get(k)
            if v is not None:
                self.put(k, v)
            return v
        return None

    def put(self, k: str, value: dict) -> None:
        if self.read_only:
            return
        p = self.path(k)
        with self._lock:
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
            tmp.replace(p)


class NullCache:
    """No caching (the API service: every request goes to the LLM, nothing is written to disk)."""

    def get(self, k: str) -> None:
        return None

    def put(self, k: str, value: dict) -> None:
        pass


class CacheMiss(RuntimeError):
    """Raised in replay mode (CI) when a needed response is not in the cache."""


class Client:
    def __init__(self, model: str, base_url: str = LLM_BASE_URL, cache: Cache | None = None, replay_only: bool = False, timeout: float = 120):
        self.model, self.base_url = model, base_url.rstrip("/")
        self.cache = cache or Cache()
        self.replay_only = replay_only
        self.http = httpx.Client(timeout=timeout)

    def _call(self, kind: str, url: str, body: dict) -> tuple[dict, bool, float]:
        k = Cache.key(kind, body)
        hit = self.cache.get(k)
        if hit is not None:
            return hit["response"], True, hit.get("latency_ms", 0.0)
        if self.replay_only:
            raise CacheMiss(f"{kind} response not cached (key {k[:12]}); refresh the cache locally")
        t = time.perf_counter()
        r = self.http.post(url, json=body)
        r.raise_for_status()
        ms = 1000 * (time.perf_counter() - t)
        resp = r.json()
        self.cache.put(k, {"kind": kind, "response": resp, "latency_ms": ms, "time": time.strftime("%Y-%m-%d %H:%M:%S")})
        return resp, False, ms

    def chat(self, messages: list[dict], schema: dict | None = None, tools: list[dict] | None = None,
             max_tokens: int = 400, tool_choice: str = "auto") -> tuple[dict, bool, float]:
        body = {"model": self.model, "messages": messages, "temperature": 0, "seed": SEED, "max_tokens": max_tokens}
        if REASONING_EFFORT:
            body["reasoning_effort"] = REASONING_EFFORT
        if schema is not None:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "verdict", "schema": schema, "strict": True}}
        if tools:
            body["tools"], body["tool_choice"] = tools, tool_choice
        return self._call("chat", f"{self.base_url}/chat/completions", body)

    def decide(self, state: dict, questions: dict) -> tuple[dict, bool, float]:
        """Ollama decision models: POST /v1/systemone (probabilities, no generation)."""
        body = {"model": self.model, "state": state, "questions": questions, "keep_alive": "30m"}
        return self._call("systemone", f"{self.base_url}/v1/systemone", body)
