"""Agent tools. All offline and deterministic, so eval runs are repeatable.

- match_terms: finds abusive, threatening and spam phrases, including obfuscated spellings
  (f*ck, sh1t, s p a c e d letters, symbol substitutions), and says what each match is.
- check_links: extracts URLs, bare domains and phone numbers, and flags shorteners, IP hosts,
  suspicious TLDs, link counts and promo patterns, from local lists only (no web calls).
- classifier_score: the fine-tuned classifier's probabilities (passed in, to keep tools pure).
Results are returned as short dicts; they never echo the full post back.
"""
from __future__ import annotations

import re
from urllib.parse import urlparse

LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s", "!": "i", "|": "i", "+": "t"})

# stems, matched after de-obfuscation; categories tell the agent what kind of term it is
TERMS = {
    "profanity": ["fuck", "shit", "crap", "damn", "piss", "bastard", "bullshit", "wtf", "stfu"],
    "insult": ["idiot", "stupid", "moron", "dumb", "loser", "retard", "imbecile", "scum", "trash", "pathetic", "clown",
               "asshole", "jerk", "bitch", "dick", "cunt", "whore", "slut", "pig", "freak", "dumbass", "jackass"],
    "slur": ["nigger", "nigga", "faggot", "fag", "kike", "spic", "chink", "tranny", "dyke", "wetback", "raghead", "towelhead"],
    "threat": ["kill you", "kill yourself", "kys", "shoot you", "hang you", "beat you", "hurt you", "die in", "should die",
               "get gassed", "burn in hell", "watch your back", "find you", "rape"],
    "spam": ["subscribe", "check out my", "check my", "my channel", "follow me", "free", "win", "winner", "prize", "claim",
             "click here", "click", "promo", "discount", "offer", "txt", "text to", "call now", "cash", "bitcoin", "crypto",
             "giveaway", "dm me", "earn money", "work from home", "limited time", "visit"],
    "self_reference_reclaim": ["queer", "my nigga", "us gays", "as a gay", "as a black", "as a woman", "as a muslim"],
}
SHORTENERS = {"bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly", "is.gd", "buff.ly", "rebrand.ly", "cutt.ly", "shorturl.at", "tiny.cc", "rb.gy", "lnkd.in", "adf.ly"}
SUSPICIOUS_TLDS = {"xyz", "top", "click", "loan", "work", "win", "bid", "info", "biz", "ru", "tk", "ml", "ga", "cf", "gq", "zip", "mov", "icu", "buzz"}
WELL_KNOWN = {"wikipedia.org", "en.wikipedia.org", "youtube.com", "youtu.be", "google.com", "reddit.com", "twitter.com", "x.com",
              "facebook.com", "instagram.com", "github.com", "nytimes.com", "bbc.co.uk", "bbc.com", "cnn.com", "theguardian.com",
              "reuters.com", "apnews.com", "gov.uk", "nih.gov", "who.int"}

URL_RE = re.compile(r"\b(?:https?://|www\.)[^\s<>\"']+", re.I)
DOMAIN_RE = re.compile(r"\b(?:[a-z0-9-]+\.)+(?:com|net|org|co|uk|ly|io|me|tv|info|biz|xyz|top|ru|gl|gd|at|cc|gy|in|us|de|click|win|loan)\b(?:/[^\s]*)?", re.I)
PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d[\d\s-]{6,}\d)(?!\d)")
SPACED_RE = re.compile(r"\b(?:[a-z][\s.\-_*]){2,}[a-z]\b", re.I)


def _deobfuscate(text: str) -> str:
    t = text.lower()
    t = SPACED_RE.sub(lambda m: re.sub(r"[\s.\-_*]", "", m.group(0)), t)       # "s h i t" -> "shit"
    t = t.translate(LEET)
    t = re.sub(r"(?<=[a-z])[\*#]+(?=[a-z])", "", t)                            # "f**k" -> "fk" (handled by fuzzy below)
    t = re.sub(r"(.)\1{2,}", r"\1\1", t)                                        # "stuuuupid" -> "stuupid"
    return t


FUZZY = {"fk": "fuck", "fck": "fuck", "fuk": "fuck", "fking": "fucking", "sht": "shit", "btch": "bitch", "cnt": "cunt", "fggt": "faggot", "ngga": "nigga", "azz": "ass", "stuupid": "stupid"}


def match_terms(text: str) -> dict:
    raw = text.lower()
    clean = _deobfuscate(text)
    for k, v in FUZZY.items():
        clean = re.sub(rf"\b{k}\b", v, clean)
    found: dict[str, list[str]] = {}
    for cat, terms in TERMS.items():
        for term in terms:
            pat = rf"\b{re.escape(term)}\w*" if " " not in term else re.escape(term)
            if re.search(pat, clean):
                obf = not re.search(pat, raw)          # only matched after de-obfuscation
                found.setdefault(cat, []).append(term + (" (obfuscated)" if obf else ""))
    from mod.lexicon import lookup          # living lexicon (data/lexicon/approved.jsonl); empty = unchanged output
    lex_found, glossary = lookup(raw, clean)
    for cat, terms in lex_found.items():
        found.setdefault(cat, []).extend(terms)
    second_person = len(re.findall(r"\b(you|your|you're|ur|u)\b", raw))
    quoted = bool(re.search(r"[\"“”]([^\"“”]{3,120})[\"“”]", text))
    out = {"matches": found, "obfuscation_detected": any("(obfuscated)" in m for v in found.values() for m in v),
            "second_person_mentions": second_person, "has_quoted_span": quoted,
            "note": "Matches are evidence only: quoting, reporting or reclaimed use can make them ok."}
    if glossary:                            # only when a lexicon term matched, so cached requests for other posts stay valid
        out["glossary"] = glossary
    return out


def check_links(text: str) -> dict:
    urls = URL_RE.findall(text)
    bare = [d for d in DOMAIN_RE.findall(text) if not any(d in u for u in urls)]
    items = []
    for u in urls + bare:
        host = urlparse(u if "://" in u else "http://" + u).hostname or ""
        host = host.lower().removeprefix("www.")
        tld = host.rsplit(".", 1)[-1] if "." in host else ""
        flags = []
        if host in SHORTENERS:
            flags.append("url_shortener")
        if re.fullmatch(r"\d+\.\d+\.\d+\.\d+", host):
            flags.append("ip_address_host")
        if tld in SUSPICIOUS_TLDS:
            flags.append(f"suspicious_tld:.{tld}")
        if host in WELL_KNOWN or any(host.endswith("." + w) for w in WELL_KNOWN):
            flags.append("well_known_site")
        if re.search(r"(ref=|aff|promo|coupon|bonus|free|win|\?r=)", u, re.I):
            flags.append("referral_or_promo_pattern")
        items.append({"domain": host, "flags": flags})
    phones = PHONE_RE.findall(text)
    return {"links": items[:10], "link_count": len(items), "phone_numbers": len(phones),
            "shouting_ratio": round(sum(c.isupper() for c in text) / max(1, sum(c.isalpha() for c in text)), 2),
            "note": "Offline heuristics only; a relevant link in a discussion is not spam."}


def classifier_score(probs: dict[str, float]) -> dict:
    top = max(probs, key=probs.get)
    return {"probabilities": {k: round(v, 3) for k, v in probs.items()}, "top_label": top,
            "note": "Fine-tuned DeBERTa-v3-small (eval_v1 macro F1 0.81); overconfident on borderline posts; weak on sarcasm, quotes and reclaimed terms."}


TOOL_SPECS = [
    {"type": "function", "function": {"name": "match_terms",
        "description": "Find abusive, threatening, slur and spam terms in the post, including obfuscated spellings. Returns categories of matches.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}},
    {"type": "function", "function": {"name": "check_links",
        "description": "Offline check of links, domains and phone numbers in the post (shorteners, suspicious TLDs, promo patterns).",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}},
    {"type": "function", "function": {"name": "classifier_score",
        "description": "Get a fine-tuned classifier's probabilities for toxic, harassment, spam and ok for this post.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}},
]
