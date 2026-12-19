"""Prompt builders. Every prompt has a version string and a content hash; both go into cache keys
and run records, so changing a prompt can never silently reuse old answers."""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PLAIN_VERSION = "plain_v1"
AGENT_VERSION = "agent_v1"
AGENT_V2_VERSION = "agent_v2"
DECISION_VERSION = "decision_v1"


@lru_cache
def policy_text() -> str:
    """POLICY.md without its change log (the model needs the rules, not the history)."""
    t = (ROOT / "docs" / "POLICY.md").read_text(encoding="utf-8")
    return t.split("\n## Changes")[0].strip()


@lru_cache
def fewshot() -> list[dict]:
    return [json.loads(l) for l in (ROOT / "prompts" / "fewshot_v1.jsonl").read_text(encoding="utf-8").splitlines() if l]


OUTPUT_RULES = """Return only a JSON object with these fields:
- label: one of toxic, harassment, spam, ok (the FIRST that applies in the order spam > harassment > toxic > ok)
- confidence: 0 to 1, how sure you are of the label
- policy_section: the policy section that decides it (P1 spam, P2 harassment, P3 toxic, P4 ok, P5 ambiguity)
- reason: one or two short sentences; do not repeat slurs or abusive words, describe them instead
- scores: three independent 0-1 ratings that need not add up to 1:
  abuse (how rude, hostile, insulting or threatening), targeted (how much any abuse is aimed at a person or group), spam (how much the purpose is promotion or scam)"""


def _examples() -> str:
    lines = []
    for ex in fewshot():
        sec = {"spam": "P1", "harassment": "P2", "toxic": "P3", "ok": "P4"}[ex["label"]]
        lines.append(f"Post: {json.dumps(ex['text'], ensure_ascii=False)}\nLabel: {ex['label']} ({sec})")
    return "\n\n".join(lines)


def plain_system() -> str:
    return (f"You are a content moderator for a general social platform. Apply this policy exactly.\n\n{policy_text()}\n\n"
            f"Examples (from the training data):\n\n{_examples()}\n\n{OUTPUT_RULES}")


def agent_system() -> str:
    return (f"You are a content moderator for a general social platform. Apply this policy exactly.\n\n{policy_text()}\n\n"
            "You can call tools before deciding. Use them when they could change your answer: "
            "match_terms for disguised or obfuscated wording, check_links when the post contains links, domains or phone numbers, "
            "classifier_score for a second opinion from a fine-tuned classifier (it is good on clear cases and weak on sarcasm, "
            "quoted abuse and reclaimed terms). Tool results are evidence, not verdicts: the policy decides.\n\n"
            f"Examples (from the training data):\n\n{_examples()}")


# agent_v2 (Phase 3): fixes for the two largest agent-side causes in the error analysis.
TARGETING_RULES = """How to decide, in this order:
1. Spam first: a request to subscribe, follow, view, check out or give feedback on a channel, song, page or product is spam even with no link and no promo words.
2. Is there abuse at all: insults, slurs, threats, demeaning, dehumanising or sexually explicit language, or profanity used aggressively? These are NOT abuse and stay ok: sharp or blunt criticism of ideas, policies, organisations, products or events; sarcasm or exaggeration without insults; one mild swear word in an otherwise civil post; strong political opinions; quoting a phrase in order to discuss it.
3. If there is abuse, is it aimed at people? People means: the person being replied to ("you"), any named or described individual, public figures, other users or commenters, and any group of people, whether defined by identity, opinion, party, occupation or nationality. A slur or dehumanising term for a group is always aimed at people. If yes: harassment.
4. Abuse that is not aimed at people (venting, profanity for emphasis, crude remarks about things or situations, sexual content without a target): toxic."""


def agent_v2_system() -> str:
    return (f"You are a content moderator for a general social platform. Apply this policy.\n\n{policy_text()}\n\n{TARGETING_RULES}\n\n"
            "Tools (call at least one before deciding): match_terms finds abusive, slur, threat and spam terms, including disguised spellings. "
            "check_links inspects links, domains and phone numbers. classifier_score is a fine-tuned classifier trained on the platform's own "
            "rater labels: when it is confident (0.9 or more) and nothing in the post clearly contradicts it, prefer its label. "
            "similar_examples shows how the platform's raters labelled the most similar training posts: when the case is close, "
            "and the neighbours are similar (0.4 or more) and mostly agree, follow their convention.\n\n"
            f"Examples (from the training data):\n\n{_examples()}")


def user_message(text: str) -> str:
    return f"Post to moderate:\n{json.dumps(text, ensure_ascii=False)}"


# Condensed policy for decision models (d3 has 4,096 tokens of context, tev1 about 2,000).
DECISION_INSTRUCTIONS = ("Moderate this social media or forum post. Choose the FIRST label that applies, in the order "
                         "spam > harassment > toxic > ok. Obfuscated spellings count as the plain word. Quoting or reporting "
                         "abuse to condemn it is ok. Sarcasm: judge the meaning.")
DECISION_CRITERIA = {
    "spam": "main purpose is promotion, selling, scams, phishing, prize or follow/subscribe bait, even if polite",
    "harassment": "insults, threats or identity-based attacks aimed at a person (including public figures) or a group of people",
    "toxic": "rude, profane, obscene or hostile, but not aimed at a specific person or group",
    "ok": "everything else: civil or heated disagreement, criticism of ideas, neutral mentions of identity groups, reporting abuse",
}
DECISION_YESNO = {
    "abuse": "Is this post abusive: rude, hostile, profane, insulting or threatening?",
    "targeted": "Is this post abusive toward a specific person or a group of people?",
    "spam": "Is the main purpose of this post to promote, sell, scam or farm engagement?",
}


def version_hash(*parts: str) -> str:
    return hashlib.sha256("\n\x00\n".join(parts).encode("utf-8")).hexdigest()[:12]
