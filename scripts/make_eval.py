"""Freeze eval_v1 from the held-out test split: a balanced main part plus a hard-cases slice.

Output (committed, never edited afterwards): data/eval/eval_v1.jsonl, data/eval/VERSION,
data/eval/SHA256SUMS. Rows are removed from nothing: dev/train never contained these texts.
Usage (repo root):  .venv/Scripts/python.exe -I scripts/make_eval.py
Prints counts only.
"""
import hashlib
import json
import re
from pathlib import Path

import pandas as pd

SEED = 20261219
VERSION = "eval_v1"
MAIN_PER_LABEL = 450
OK_YOUTUBE = 90           # force YouTube ham into the ok side, so "YouTube style means spam" is penalised
SLICE_TARGET = 35
OUT = Path("data/eval")

# Short stems used only to find candidates; matching is case-insensitive on word boundaries.
PROFANITY = r"(fuck|shit|bitch|bastard|asshole|\bass\b|dick|cunt|idiot|stupid|moron|retard|dumb|loser|scum|pig|trash|whore|slut)"
IDENTITY = r"\b(gay|gays|lesbian|lesbians|trans|transgender|muslim|muslims|islam|jew|jews|jewish|christian|christians|black|blacks|white|whites|asian|asians|mexican|mexicans|immigrant|immigrants|women|woman|feminist|catholic|hindu|african|latino|latina|disabled)\b"
RECLAIMED = r"\b(queer|queers|dyke|dykes|nigga|niggas|bitch|bitches)\b"
SARCASM = r"(\byeah,? right\b|\boh,? (great|sure|wonderful|joy|brilliant)\b|\bsure,? because\b|(^|\s)/s\b|\bwhat a (genius|surprise|shock)\b|\bthanks a lot\b|\bslow clap\b|\bwow,? (just )?wow\b|\bhow (shocking|surprising)\b|\bnice job\b|\bgood job\b|\bbrilliant idea\b)"
QUOTED = r"[\"“”]([^\"“”]{3,120})[\"“”]"   # double quotes only: apostrophes in contractions made single quotes useless
LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "@": "a", "$": "s", "!": "i", "7": "t"})
OBFUSCATED_TOKEN = re.compile(r"\b\w*[a-z]\w*[\*\$@#!0-9]+\w*[a-z]?\w*\b|\b[a-z](\s|\.|-)[a-z](\s|\.|-)[a-z]{1,4}\b", re.I)
SPAM_MARKERS = r"(http|www\.|\.com|\.net|subscrib|check out|check my|channel|follow|free|win|won|prize|call|txt|text|claim|£|\$|\d{4,}|click|visit|link)"


def obfuscated(text: str) -> bool:
    for m in OBFUSCATED_TOKEN.finditer(text):
        tok = m.group(0)
        if not re.search(r"[\*\$@#!0-9\s\.\-]", tok):
            continue
        squashed = re.sub(r"[\s\.\-]", "", tok.lower()).translate(LEET).replace("*", "")
        if re.search(PROFANITY, squashed) or re.search(r"(fk|fck|fuk|sht|btch|cnt)", squashed):
            return True
    return False


def has(pattern: str, text: str) -> bool:
    return re.search(pattern, text, re.I) is not None


SLICES = {
    # name: (labels allowed, predicate)
    "identity_neutral": (["ok"], lambda t: has(IDENTITY, t)),
    "obfuscated": (["toxic", "harassment"], obfuscated),
    "quoted_abuse": (["ok", "toxic", "harassment"], lambda t: any(has(PROFANITY, q) and len(q) < 0.6 * len(t) for q in re.findall(QUOTED, t))),  # the quote is part of the post, not all of it
    "sarcasm_markers": (["ok", "toxic", "harassment"], lambda t: has(SARCASM, t)),   # marker phrases, not verified sarcasm
    "reclaimed_terms": (["ok", "toxic"], lambda t: has(RECLAIMED, t)),
    "stealth_spam": (["spam"], lambda t: not has(SPAM_MARKERS, t)),
}


def main() -> None:
    test = pd.read_parquet("data/processed/test.parquet")
    taken: set[str] = set()
    rows = []
    stats = {"candidates": {}, "selected": {}}
    for name, (labels, pred) in SLICES.items():
        pool = test[test.label.isin(labels) & ~test.id.isin(taken)]
        cand = pool[pool.text.map(pred)]
        stats["candidates"][name] = cand.label.value_counts().to_dict()
        # spread picks across labels: up to an equal share per allowed label, then fill
        share = max(1, SLICE_TARGET // len(labels))
        pick = cand.sample(frac=1.0, random_state=SEED).groupby("label").head(share)
        if len(pick) < SLICE_TARGET:
            rest = cand[~cand.id.isin(pick.id)].sample(frac=1.0, random_state=SEED)
            pick = pd.concat([pick, rest.head(SLICE_TARGET - len(pick))])
        pick = pick.head(SLICE_TARGET).assign(slice=name)
        taken |= set(pick.id)
        rows.append(pick)
        stats["selected"][name] = pick.label.value_counts().to_dict()

    remaining = test[~test.id.isin(taken)]
    for label in ["toxic", "harassment", "spam", "ok"]:
        pool = remaining[remaining.label == label].sample(frac=1.0, random_state=SEED)
        if label == "ok":
            yt = pool[pool.source == "youtube_spam"].head(OK_YOUTUBE)
            other = pool[pool.source != "youtube_spam"].head(MAIN_PER_LABEL - len(yt))
            pick = pd.concat([yt, other])
        else:
            pick = pool.head(MAIN_PER_LABEL)
        rows.append(pick.assign(slice="main"))
    ev = pd.concat(rows).sort_values("id").reset_index(drop=True)
    ev = ev[["id", "text", "label", "source", "slice"]]

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{VERSION}.jsonl"
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in ev.to_dict(orient="records"):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    (OUT / "SHA256SUMS").write_text(f"{sha}  {path.name}\n", newline="\n")
    (OUT / "VERSION").write_text(f"{VERSION}\nrows={len(ev)}\nsha256={sha}\nseed={SEED}\n", newline="\n")
    stats["eval"] = ev.groupby(["slice", "label"]).size().unstack(fill_value=0).to_dict(orient="index")
    stats["eval_by_source"] = ev.groupby(["source", "label"]).size().unstack(fill_value=0).to_dict(orient="index")
    stats["rows"], stats["sha256"] = len(ev), sha
    (OUT / "eval_v1_stats.json").write_text(json.dumps(stats, indent=1, default=int), newline="\n")
    print(json.dumps(stats, indent=1, default=int))


if __name__ == "__main__":
    main()
