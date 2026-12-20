"""The five pipelines. Each has .name, .model, .prompt_version and .predict(text) -> Result.

classifier : fine-tuned DeBERTa-v3-small with dev-tuned decision weights
plain      : one LLM call with policy + few-shot examples, grammar-constrained JSON
agent      : LLM with tools (match_terms, check_links, classifier_score), at most MAX_TOOL_ROUNDS,
             then a grammar-constrained final verdict
decision   : Ollama decision model (choice over 4 labels + 3 yes/no score questions)
cascade    : classifier decides when its calibrated top probability >= threshold, else escalates
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np
from pydantic import ValidationError

from eval import LABELS
from mod import prompts
from mod.llm import CacheMiss, Client, DECISION_BASE_URL
from mod.schema import Result, Verdict, verdict_json_schema
from mod.tools import TOOL_SPECS, check_links, classifier_score, match_terms

ROOT = Path(__file__).resolve().parent.parent
MAX_TOOL_ROUNDS = 3


class Classifier:
    name = "classifier"
    prompt_version = ""

    def __init__(self, path: str | Path = ROOT / "models" / "clf_deberta-v3-small", device: str | None = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tok = AutoTokenizer.from_pretrained(path)
        self.net = AutoModelForSequenceClassification.from_pretrained(path, dtype=torch.float32).to(self.device).eval()
        w = json.loads((Path(path) / "decision_weights.json").read_text())
        self.weights = np.array([w[l] for l in LABELS])
        cal = Path(path) / "calibration.json"      # temperature from eval/calibrate.py (Phase 3); 1.0 = raw
        self.temperature = json.loads(cal.read_text())["temperature"] if cal.exists() else 1.0
        self.model = Path(path).name
        self._lock = threading.Lock()   # one GPU forward at a time when the harness runs posts in threads

    def probs(self, text: str) -> dict[str, float]:
        enc = self.tok([text], truncation=True, max_length=128, return_tensors="pt").to(self.device)
        with self._lock, self.torch.no_grad():
            p = self.torch.softmax(self.net(**enc).logits.float(), -1)[0].cpu().numpy()
        return dict(zip(LABELS, p.tolist()))

    def predict(self, text: str) -> Result:
        t = time.perf_counter()
        p = self.probs(text)
        arr = np.array([p[l] for l in LABELS])
        label = LABELS[int(np.argmax(arr * self.weights))]
        cal = arr ** (1 / self.temperature)                 # = softmax(logits / T): calibrated confidence for routing
        cal = cal / cal.sum()
        return Result(label=label, confidence=float(cal[LABELS.index(label)]), probs=p, path="classifier",
                      scores={"abuse": p["toxic"] + p["harassment"], "targeted": p["harassment"], "spam": p["spam"]},
                      latency_ms=1000 * (time.perf_counter() - t))


    def predict_batch(self, texts: list[str], batch_size: int = 32) -> list[Result]:
        """Same decision as predict(), one forward pass per batch (the API's batch endpoint)."""
        out: list[Result] = []
        for i in range(0, len(texts), batch_size):
            chunk = texts[i:i + batch_size]
            t = time.perf_counter()
            enc = self.tok(chunk, truncation=True, max_length=128, padding=True, return_tensors="pt").to(self.device)
            with self._lock, self.torch.no_grad():
                P = self.torch.softmax(self.net(**enc).logits.float(), -1).cpu().numpy()
            ms = 1000 * (time.perf_counter() - t) / len(chunk)
            for arr in P:
                p = dict(zip(LABELS, arr.tolist()))
                label = LABELS[int(np.argmax(arr * self.weights))]
                cal = arr ** (1 / self.temperature)
                cal = cal / cal.sum()
                out.append(Result(label=label, confidence=float(cal[LABELS.index(label)]), probs=p, path="classifier",
                                  scores={"abuse": p["toxic"] + p["harassment"], "targeted": p["harassment"], "spam": p["spam"]},
                                  latency_ms=ms))
        return out


def _parse_verdict(content: str) -> Verdict:
    return Verdict.model_validate(json.loads(content))


def _usage(resp: dict) -> tuple[int, int]:
    u = resp.get("usage") or {}
    return int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0))


class _LLMBase:
    def __init__(self, client: Client):
        self.client = client
        self.model = client.model

    def _final(self, messages: list[dict], res: Result) -> Result:
        """Grammar-constrained verdict call; one retry on an invalid result, then a counted fallback."""
        for attempt in range(2):
            try:
                resp, hit, ms = self.client.chat(messages, schema=verdict_json_schema(), max_tokens=getattr(self, "final_tokens", 400))
            except CacheMiss:
                raise
            except Exception as e:  # network or server error
                res.error = f"{type(e).__name__}: {e}"[:200]
                res.retries += attempt
                continue
            pt, ct = _usage(resp)
            res.prompt_tokens += pt
            res.completion_tokens += ct
            res.llm_calls += 1
            res.cache_hits += int(hit)
            res.latency_ms += ms
            try:
                v = _parse_verdict(resp["choices"][0]["message"]["content"] or "")
                res.label, res.confidence, res.reason, res.policy_section = v.label, v.confidence, v.reason, v.policy_section
                res.scores = v.scores.model_dump()
                return res
            except (ValidationError, json.JSONDecodeError, KeyError, TypeError) as e:
                res.error = f"invalid output: {type(e).__name__}"
                res.retries += 1 if attempt == 0 else 0
                messages = messages + [{"role": "user", "content": "Your previous answer was not valid. Reply again with only the JSON object."}]
        res.label, res.invalid = "invalid", True
        return res


class PlainPrompt(_LLMBase):
    name = "plain"
    prompt_version = prompts.PLAIN_VERSION

    def __init__(self, client: Client):
        super().__init__(client)
        self.system = prompts.plain_system()
        self.prompt_hash = prompts.version_hash(self.system, json.dumps(verdict_json_schema(), sort_keys=True))

    def predict(self, text: str) -> Result:
        res = Result(label="invalid", path="plain")
        msgs = [{"role": "system", "content": self.system}, {"role": "user", "content": prompts.user_message(text)}]
        return self._final(msgs, res)


class Agent(_LLMBase):
    name = "agent"
    prompt_version = prompts.AGENT_VERSION

    def __init__(self, client: Client, classifier: Classifier | None = None, version: str = "v1", retriever=None, max_round_tokens: int = 300,
                 exclude_tools: tuple[str, ...] = (), final_tokens: int = 400):
        super().__init__(client)
        self.classifier, self.retriever, self.version = classifier, retriever, version
        self.tools = [t for t in TOOL_SPECS if classifier is not None or t["function"]["name"] != "classifier_score"]
        if version == "v2":
            from mod.retrieval import SIMILAR_SPEC
            if retriever is not None:
                self.tools = self.tools + [SIMILAR_SPEC]
            self.system, self.prompt_version, self.first_choice = prompts.agent_v2_system(), prompts.AGENT_V2_VERSION, "required"
            self.name = "agent_v2"
        else:
            self.system, self.first_choice = prompts.agent_system(), "auto"
        if exclude_tools:      # ablation (Phase 3 extension): e.g. without the hand-written term list
            self.tools = [t for t in self.tools if t["function"]["name"] not in exclude_tools]
            self.name += "-no_" + "-".join(sorted(exclude_tools))
        self.max_round_tokens, self.final_tokens = max_round_tokens, final_tokens
        self.prompt_hash = prompts.version_hash(self.system, json.dumps(self.tools, sort_keys=True), json.dumps(verdict_json_schema(), sort_keys=True))

    def _run_tool(self, name: str, text: str) -> dict:
        if name == "match_terms":
            return match_terms(text)
        if name == "check_links":
            return check_links(text)
        if name == "classifier_score" and self.classifier is not None:
            return classifier_score(self.classifier.probs(text))
        if name == "similar_examples" and self.retriever is not None:
            return self.retriever.query(text)
        return {"error": f"unknown tool {name}"}

    def predict(self, text: str) -> Result:
        res = Result(label="invalid", path="agent")
        msgs = [{"role": "system", "content": self.system}, {"role": "user", "content": prompts.user_message(text)}]
        for rnd in range(MAX_TOOL_ROUNDS):
            try:
                resp, hit, ms = self.client.chat(msgs, tools=self.tools, max_tokens=self.max_round_tokens,
                                                 **({"tool_choice": self.first_choice} if rnd == 0 and self.first_choice != "auto" else {}))
            except CacheMiss:
                raise
            except Exception as e:
                res.error = f"{type(e).__name__}: {e}"[:200]
                break
            pt, ct = _usage(resp)
            res.prompt_tokens += pt
            res.completion_tokens += ct
            res.llm_calls += 1
            res.cache_hits += int(hit)
            res.latency_ms += ms
            msg = resp["choices"][0]["message"]
            calls = msg.get("tool_calls") or []
            if not calls and rnd == 0 and self.version == "v2":
                # llama-server b13468 does not enforce tool_choice "required" with this chat template
                # (GUIDE T12), so the evidence is gathered here instead of skipping investigation.
                evidence = {}
                for name in [t["function"]["name"] for t in self.tools]:
                    t = time.perf_counter()
                    evidence[name] = self._run_tool(name, text)
                    res.latency_ms += 1000 * (time.perf_counter() - t)
                    res.tools_used.append(name)
                msgs.append({"role": "user", "content": "Evidence gathered automatically from the tools:\n" + json.dumps(evidence, ensure_ascii=False)})
                res.path = "agent:auto_evidence"
                break
            if not calls:
                break
            msgs.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls})
            for c in calls:
                name = c["function"]["name"]
                t = time.perf_counter()
                out = self._run_tool(name, text)
                res.latency_ms += 1000 * (time.perf_counter() - t)
                res.tools_used.append(name)
                msgs.append({"role": "tool", "tool_call_id": c.get("id", name), "content": json.dumps(out, ensure_ascii=False)})
        msgs.append({"role": "user", "content": prompts.OUTPUT_RULES})
        return self._final(msgs, res)


class Decision:
    name = "decision"
    prompt_version = prompts.DECISION_VERSION

    def __init__(self, client: Client):
        self.client = client
        self.model = client.model
        self.questions = {
            "label": {"type": "choice", "instructions": prompts.DECISION_INSTRUCTIONS, "criteria": prompts.DECISION_CRITERIA},
            **{k: {"type": "noul", "instructions": q} for k, q in prompts.DECISION_YESNO.items()},
        }
        self.prompt_hash = prompts.version_hash(json.dumps(self.questions, sort_keys=True))

    def predict(self, text: str) -> Result:
        res = Result(label="invalid", path="decision")
        try:
            resp, hit, ms = self.client.decide({"post": text}, self.questions)
        except CacheMiss:
            raise
        except Exception as e:
            res.error, res.invalid = f"{type(e).__name__}: {e}"[:200], True
            return res
        a = resp.get("answers", {})
        res.llm_calls, res.cache_hits, res.latency_ms = 1, int(hit), ms
        res.prompt_tokens = int((resp.get("usage") or {}).get("input_tokens", 0))
        try:
            p = {l: float(a["label"]["probabilities"][l]) for l in LABELS}
            res.probs, res.label = p, max(p, key=p.get)
            res.confidence = p[res.label]
            res.scores = {k: float(a[k]["noul"]) for k in prompts.DECISION_YESNO}
        except (KeyError, TypeError, ValueError) as e:
            res.label, res.invalid, res.error = "invalid", True, f"bad answer shape: {e}"
        return res


class Cascade:
    """Classifier first; posts whose top classifier probability is below `threshold` go to `fallback`."""
    name = "cascade"

    def __init__(self, classifier: Classifier, fallback, threshold: float = 0.9):
        self.classifier, self.fallback, self.threshold = classifier, fallback, threshold
        self.model = f"{classifier.model}+{fallback.model}"
        self.prompt_version = getattr(fallback, "prompt_version", "")
        self.prompt_hash = getattr(fallback, "prompt_hash", "")

    def predict(self, text: str) -> Result:
        first = self.classifier.predict(text)
        if first.confidence is not None and first.confidence >= self.threshold:
            return first
        second = self.fallback.predict(text)
        second.path = f"classifier->{second.path}"
        second.latency_ms += first.latency_ms
        return second
