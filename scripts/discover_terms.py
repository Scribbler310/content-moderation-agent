"""Find emerging abusive terms in new traffic and draft lexicon entries for human review.

    python -m scripts.discover_terms --source mhs                  # demo corpus: Measuring Hate Speech
    python -m scripts.discover_terms --source mhs --draft 20       # + local LLM drafts for the top 20 (llama-server)
    python -m scripts.discover_terms --corpus new_posts.jsonl      # {"text": ..., "flag": true/false/null} per line

Step 1, rank (no LLM, scales to millions of posts: two count passes):
  - association: log-odds ratio with an informative Dirichlet prior (Monroe, Colaresi and Quinn, 2008) between
    flagged and unflagged posts in the new corpus, as a z-score. "flag" is any weak signal a platform already
    has: user reports, moderator removals, or the current classifier's decision.
  - novelty: how much more frequent the term is in the new corpus than in the training data (smoothed log ratio).
    Terms the training data never saw are what the classifier cannot know.
  - a candidate needs z >= 3, novelty >= 1 (about 2.7x more frequent), at least 5 documents, and no match
    from the current term bank or lexicon (those are already covered).
Step 2, draft (local LLM, only for the top N): meaning, category, when abusive, when benign, from up to 5
  example contexts. Output: data/lexicon/candidates.jsonl with status "pending". A person approves an entry by
  moving it to approved.jsonl; nothing goes live without review.
The terminal only shows masked terms (first letter + length); the full list is in the output file.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "lexicon"
TOK = re.compile(r"[a-z][a-z0-9']+")
STOP = set("the a an and or but if of to in on at for with is are was were be been it this that you i he she we they "
           "my your his her our their me him them not no so just do does did have has had will would can could "
           "what who how why when where all any some than then there here as by from up out about into over".split())


def grams(text: str) -> set[str]:
    w = [t for t in TOK.findall(text.lower())]
    uni = {t for t in w if t not in STOP and len(t) > 2}
    bi = {f"{a} {b}" for a, b in zip(w, w[1:]) if a not in STOP or b not in STOP}
    return uni | bi


def doc_counts(texts) -> Counter:
    c = Counter()
    for t in texts:
        c.update(grams(t))
    return c


def log_odds_z(c1: Counter, c2: Counter, prior: Counter, n1: int, n2: int, a0: float = 1000.0) -> dict[str, float]:
    """Monroe et al. informative Dirichlet prior, on document frequencies."""
    tot = sum(prior.values()) or 1
    out = {}
    for w in set(c1) | set(c2):
        aw = a0 * (prior.get(w, 0) + 1) / tot
        y1, y2 = c1.get(w, 0), c2.get(w, 0)
        d = math.log((y1 + aw) / (n1 + a0 - y1 - aw)) - math.log((y2 + aw) / (n2 + a0 - y2 - aw))
        out[w] = d / math.sqrt(1 / (y1 + aw) + 1 / (y2 + aw))
    return out


def load_source(a) -> pd.DataFrame:
    if a.corpus:
        return pd.read_json(a.corpus, lines=True)
    from huggingface_hub import hf_hub_download
    from scripts.make_stress import MHS_REV
    df = pd.read_parquet(hf_hub_download("ucberkeley-dlab/measuring-hate-speech", "measuring-hate-speech.parquet",
                                         repo_type="dataset", revision=MHS_REV, local_dir=ROOT / "data" / "raw" / "ood" / "mhs"))
    c = df.groupby("comment_id").agg(text=("text", "first"), score=("hate_speech_score", "first")).reset_index()
    test_ids = {json.loads(l)["id"] for l in (ROOT / "data" / "processed" / "stress" / "ood_mhs_v1.jsonl").read_text(encoding="utf-8").splitlines()}
    c = c[~("mhs_" + c.comment_id.astype(str)).isin(test_ids)]          # keep the OOD test sample out of discovery
    c["flag"] = np.where(c.score > 0.5, True, np.where(c.score < -1, False, None))
    return c[["text", "flag"]]


def mask(term: str) -> str:
    return " ".join(w[0] + "*" * (len(w) - 1) for w in term.split())


DRAFT_SCHEMA = {"type": "object", "properties": {
    "meaning": {"type": "string"}, "category": {"enum": ["insult", "slur", "threat", "profanity", "spam", "benign"]},
    "abusive_when": {"type": "string"}, "benign_when": {"type": "string"}, "confidence": {"type": "number"}},
    "required": ["meaning", "category", "abusive_when", "benign_when", "confidence"]}


def draft(term: str, contexts: list[str]) -> dict:
    from mod.llm import Cache, Client, LLM_BASE_URL
    client = Client("qwen3-4b", LLM_BASE_URL, Cache())
    msgs = [{"role": "system", "content": "You help a trust and safety team keep a moderation glossary current. Given a term and posts "
             "where it appears, explain what it means in online slang, whether it is an insult, slur, threat, profanity, spam phrase "
             "or benign, and when it is and is not abusive. Say so plainly if you are unsure; never invent a meaning. Answer as JSON."},
            {"role": "user", "content": f"Term: {term}\n\nPosts:\n" + "\n".join(f"- {c[:240]}" for c in contexts)}]
    resp, _, _ = client.chat(msgs, schema=DRAFT_SCHEMA, max_tokens=700)
    choice = resp["choices"][0]
    try:
        return json.loads(choice["message"]["content"])
    except json.JSONDecodeError:
        # A draft cut off at the output cap is recorded as a failed draft for the reviewer, not a crash.
        return {"error": "unparseable draft", "finish_reason": choice.get("finish_reason")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="mhs")
    ap.add_argument("--corpus")
    ap.add_argument("--top", type=int, default=50)
    ap.add_argument("--draft", type=int, default=0)
    a = ap.parse_args()
    new = load_source(a)
    lab = new[new.flag.notna()]
    flagged, clean = lab[lab.flag == True].text.tolist(), lab[lab.flag == False].text.tolist()   # noqa: E712
    train = pd.read_parquet(ROOT / "data" / "processed" / "train.parquet", columns=["text"]).text
    c_tr, c_new = doc_counts(train), doc_counts(new.text)
    c1, c2 = doc_counts(flagged), doc_counts(clean)
    z = log_odds_z(c1, c2, c_new, len(flagged), len(clean))
    n_tr, n_new = len(train), len(new)
    from mod.tools import match_terms
    rows, known = [], 0
    for w, zz in z.items():
        df_new = c_new.get(w, 0)
        if zz < 3 or df_new < 5:
            continue
        if match_terms(w)["matches"]:          # the term bank or lexicon already covers it: not a gap
            known += 1
            continue
        nov = math.log((df_new / n_new + 1e-5) / (c_tr.get(w, 0) / n_tr + 1e-5))
        if nov < 1:
            continue
        rows.append({"term": w, "z": round(zz, 2), "novelty": round(nov, 2), "docs_new": df_new, "docs_train": c_tr.get(w, 0),
                     "flagged_share": round(c1.get(w, 0) / max(1, c1.get(w, 0) + c2.get(w, 0)), 3)})
    rows.sort(key=lambda r: -(r["z"] * r["novelty"]))
    rows = rows[: a.top]
    print(f"corpus {n_new} posts ({len(flagged)} flagged, {len(clean)} unflagged); train {n_tr}; candidates {len(rows)}")
    print(f"  skipped {known} associated terms the term bank already covers; never in train: {sum(r['docs_train'] == 0 for r in rows)}")
    for r in rows[:15]:
        print(f"  {mask(r['term']):18} z {r['z']:5}  novelty {r['novelty']:5}  docs {r['docs_new']:4}  train docs {r['docs_train']:4}  flagged {r['flagged_share']}")
    if a.draft:
        texts = new.text.tolist()
        for r in rows[: a.draft]:
            pat = re.compile(rf"(?<![a-z0-9]){re.escape(r['term'])}(?![a-z0-9])", re.I)
            ctx = [t for t in texts if pat.search(t)][:5]
            r["draft"] = draft(r["term"], ctx)
            r["status"] = "pending"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"candidates_{a.source if not a.corpus else Path(a.corpus).stem}.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
