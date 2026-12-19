"""The one output schema every pipeline returns, plus the JSON schema handed to llama-server."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Label = Literal["toxic", "harassment", "spam", "ok"]
Section = Literal["P1", "P2", "P3", "P4", "P5"]


class Scores(BaseModel):
    """Independent 0-1 channels (they need not sum to 1)."""
    abuse: float = Field(ge=0, le=1, description="how abusive: rude, hostile, insulting or threatening")
    targeted: float = Field(ge=0, le=1, description="how much any abuse is aimed at a person or group")
    spam: float = Field(ge=0, le=1, description="how much the post's purpose is promotion or scam")


class Verdict(BaseModel):
    """What the LLM must produce (validated after the grammar-constrained call)."""
    label: Label
    confidence: float = Field(ge=0, le=1)
    policy_section: Section
    reason: str = Field(max_length=400)
    scores: Scores


def verdict_json_schema() -> dict:
    """JSON schema for llama-server's response_format. Kept explicit (not Pydantic's export) so the
    grammar is simple: no $defs/$ref, bounded reason length."""
    num = {"type": "number", "minimum": 0, "maximum": 1}
    return {
        "type": "object",
        "properties": {
            "label": {"type": "string", "enum": ["toxic", "harassment", "spam", "ok"]},
            "confidence": num,
            "policy_section": {"type": "string", "enum": ["P1", "P2", "P3", "P4", "P5"]},
            "reason": {"type": "string", "maxLength": 300},
            "scores": {"type": "object", "properties": {"abuse": num, "targeted": num, "spam": num},
                       "required": ["abuse", "targeted", "spam"], "additionalProperties": False},
        },
        "required": ["label", "confidence", "policy_section", "reason", "scores"],
        "additionalProperties": False,
    }


class Result(BaseModel):
    """One pipeline decision on one post, with everything the harness measures."""
    label: str                        # one of the 4 labels, or "invalid"
    confidence: float | None = None
    scores: dict[str, float] = {}
    probs: dict[str, float] | None = None
    reason: str = ""
    policy_section: str = ""
    tools_used: list[str] = []
    path: str = ""                    # e.g. "classifier", "agent", "classifier->agent"
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    llm_calls: int = 0
    cache_hits: int = 0
    retries: int = 0
    invalid: bool = False
    error: str = ""
