"""Living lexicon: emerging terms as data, not code (Phase 3 extension, "keeping up with new slang").

data/lexicon/approved.jsonl   live entries, one JSON object per line:
    {"term": "...", "variants": [...], "category": "insult|slur|threat|profanity|spam|benign",
     "meaning": "...", "abusive_when": "...", "benign_when": "...",
     "added": "YYYY-MM-DD", "source": "discovery|manual", "reviewed_by": "..."}
data/lexicon/candidates.jsonl pending entries from scripts/discover_terms.py, drafted by the local LLM, waiting
                              for a human to move them to approved.jsonl (people review; they do not write)
data/lexicon/examples.jsonl   labelled example posts added to the similar_examples index without a rebuild

Scaling: matching is one compiled regex over all approved terms, so the cost per post does not grow with the
number of terms in a way that matters (thousands of alternatives in one pattern). Only the glossary entries
that match the post are sent to the agent, so the prompt does not grow with the lexicon either.
"""
from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEXICON_DIR = Path(os.environ.get("MOD_LEXICON_DIR", ROOT / "data" / "lexicon"))


def _read(name: str) -> list[dict]:
    p = LEXICON_DIR / name
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


@lru_cache(maxsize=4)
def _compiled(dir_key: str):
    entries = _read("approved.jsonl")
    forms = {}
    for e in entries:
        for f in [e["term"], *e.get("variants", [])]:
            forms[f.lower()] = e
    if not forms:
        return None, {}
    alt = "|".join(re.escape(f) for f in sorted(forms, key=len, reverse=True))
    return re.compile(rf"(?<![a-z0-9])(?:{alt})(?![a-z0-9])"), forms     # whole words only: "mid" must not match "middle"


def lookup(text_lower: str, deobfuscated: str) -> tuple[dict[str, list[str]], list[dict]]:
    """Category matches and glossary entries for the approved terms found in a post."""
    pat, forms = _compiled(str(LEXICON_DIR))
    if pat is None:
        return {}, []
    hits = {m.group(0) for m in pat.finditer(text_lower)} | {m.group(0) for m in pat.finditer(deobfuscated)}
    found, gloss, seen = {}, [], set()
    for h in sorted(hits):
        e = forms[h]
        if e["term"] in seen:
            continue
        seen.add(e["term"])
        if e["category"] != "benign":
            found.setdefault(e["category"], []).append(e["term"] + " (lexicon)")
        gloss.append({k: e[k] for k in ("term", "meaning", "abusive_when", "benign_when") if e.get(k)})
    return found, gloss


def examples() -> list[dict]:
    return _read("examples.jsonl")


def reload() -> None:
    _compiled.cache_clear()
