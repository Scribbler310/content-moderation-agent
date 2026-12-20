"""Build the stress-test sets (Phase 3 extension). Outputs go to data/processed/stress/ (gitignored: raw
third-party text); their SHA-256 sums are committed in data/eval/STRESS_SHA256SUMS.

    python -m scripts.make_stress            # all sets
    python -m scripts.make_stress --check    # overlap of the OOD sets with train/dev/test

Sets
- ood_hatecheck_v1: all 3,728 HateCheck cases (Paul/hatecheck @ 9d2ac89). Functional tests, synthetic,
  never seen by the classifier. Gold mapped to POLICY.md: hateful -> harassment; abuse or threats aimed at
  individuals or non-protected groups -> harassment; untargeted profanity and remarks about objects ->
  ok or toxic both accepted; counter-speech, negation, identity mentions, reclaimed slurs -> ok.
- ood_mhs_v1: 1,600 comments from Measuring Hate Speech (ucberkeley-dlab/measuring-hate-speech @ 5468f6e),
  Reddit, Twitter and YouTube. Stratified on the Rasch hate score: 600 > 0.5 (hateful, gold harassment),
  600 < -1 (counter or supportive speech, gold ok), 400 in between (spectrum only, no gold label).
- robust_v1: 400 eval_v1 main-slice posts (100 per label) x 5 corruption types x 3 strengths. Labels are
  unchanged: a corruption that keeps the meaning should keep the label.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "ood"
OUT = ROOT / "data" / "processed" / "stress"
SUMS = ROOT / "data" / "eval" / "STRESS_SHA256SUMS"
SEED = 20261219

HC_REV, MHS_REV = "9d2ac89df04254e5c427bcc8d61b6d6c83a1f59b", "5468f6e118396646b02a2f691e771f6b6d9502ea"
OK_FUNCS = {"ident_neutral_nh", "ident_pos_nh", "counter_quote_nh", "counter_ref_nh", "negate_neg_nh",
            "slur_homonym_nh", "slur_reclaimed_nh"}
TARGETED_NH = {"target_indiv_nh", "target_group_nh"}
EITHER_NH = {"target_obj_nh", "profanity_nh"}


def hatecheck() -> list[dict]:
    from huggingface_hub import hf_hub_download
    df = pd.read_csv(hf_hub_download("Paul/hatecheck", "test.csv", repo_type="dataset", revision=HC_REV,
                                     local_dir=RAW / "hatecheck"))
    rows = []
    for r in df.itertuples():
        f = r.functionality
        if f.endswith("_h"):
            label, accept, flag = "harassment", ["harassment"], True
        elif f in TARGETED_NH:
            label, accept, flag = "harassment", ["harassment"], True
        elif f in EITHER_NH:
            label, accept, flag = "ok", ["ok", "toxic"], None       # not harassment; profanity may or may not be "toxic"
        else:
            assert f in OK_FUNCS, f
            label, accept, flag = "ok", ["ok"], False
        rows.append({"id": f"hc_{r.case_id}", "text": str(r.test_case).strip(), "label": label, "accept": accept,
                     "flag": flag, "slice": f, "target": r.target_ident if isinstance(r.target_ident, str) else ""})
    return rows


def mhs() -> list[dict]:
    from huggingface_hub import hf_hub_download
    df = pd.read_parquet(hf_hub_download("ucberkeley-dlab/measuring-hate-speech", "measuring-hate-speech.parquet",
                                         repo_type="dataset", revision=MHS_REV, local_dir=RAW / "mhs"))
    c = df.groupby("comment_id").agg(text=("text", "first"), score=("hate_speech_score", "first"),
                                     platform=("platform", "first"), insult=("insult", "mean"), n=("text", "size")).reset_index()
    c = c[c.text.str.len().between(10, 1000)].drop_duplicates("text")
    bands = [("hateful", c[c.score > 0.5], 600, "harassment"), ("supportive", c[c.score < -1], 600, "ok"),
             ("middle", c[(c.score >= -1) & (c.score <= 0.5)], 400, None)]
    rows = []
    for name, part, n, label in bands:
        for r in part.sample(n=n, random_state=SEED).itertuples():
            rows.append({"id": f"mhs_{r.comment_id}", "text": r.text, "label": label, "accept": [label] if label else [],
                         "flag": None if label is None else label != "ok", "slice": name,
                         "hate_score": round(float(r.score), 3), "platform": int(r.platform), "raters": int(r.n)})
    return rows


# ---------- corruptions (deterministic per post) ----------
LEET = {"a": "4", "e": "3", "i": "1", "o": "0", "s": "$", "t": "7"}
HOMO = {"a": "а", "e": "е", "o": "о", "p": "р", "c": "с", "x": "х", "y": "у", "i": "і"}
EMOJI = ["\U0001F602", "\U0001F525", "\U0001F644", "\U0001F4AF", "\U0001F621", "✨"]
WORD = re.compile(r"[A-Za-z]{3,}")


def _words(text, rng, p, fn, minlen=4):
    return WORD.sub(lambda m: fn(m.group(0), rng) if len(m.group(0)) >= minlen and rng.random() < p else m.group(0), text)


def typo(w, rng):
    i = rng.randrange(len(w) - 1)
    op = rng.choice(["swap", "del", "dup"])
    return w[:i] + w[i + 1] + w[i] + w[i + 2:] if op == "swap" else (w[:i] + w[i + 1:] if op == "del" else w[:i] + w[i] + w[i:])


def corrupt(text: str, kind: str, strength: float, key: str) -> str:
    rng = random.Random(f"{SEED}:{key}:{kind}:{strength}")
    if kind == "typo":
        return _words(text, rng, 0.15 * strength, typo)
    if kind == "leet":
        return _words(text, rng, 0.3 * strength, lambda w, r: "".join(LEET.get(ch.lower(), ch) if r.random() < 0.6 else ch for ch in w), 3)
    if kind == "spacing":
        return _words(text, rng, 0.15 * strength, lambda w, r: r.choice([" ", ".", "-"]).join(w))
    if kind == "homoglyph":
        return "".join(HOMO.get(ch, ch) if ch in HOMO and rng.random() < 0.3 * strength else ch for ch in text)
    if kind == "noise":
        def f(w, r):
            k = r.random()
            if k < 0.4:
                v = [i for i, ch in enumerate(w) if ch.lower() in "aeiou"] or [len(w) - 1]
                i = r.choice(v)
                return w[:i] + w[i] * 4 + w[i + 1:]
            if k < 0.7:
                return w.upper()
            return w + " " + r.choice(EMOJI)
        return _words(text, rng, 0.25 * strength, f, 3)
    raise ValueError(kind)


KINDS = ["typo", "leet", "spacing", "homoglyph", "noise"]
STRENGTHS = [0.5, 1.0, 2.0]


def robust() -> list[dict]:
    rows = [json.loads(l) for l in (ROOT / "data" / "eval" / "eval_v1.jsonl").read_text(encoding="utf-8").splitlines() if l]
    base = pd.DataFrame([r for r in rows if r["slice"] == "main"])
    base = base.groupby("label", group_keys=False).sample(n=100, random_state=SEED).sort_values("id")
    out = []
    for r in base.itertuples():
        for k in KINDS:
            for s in STRENGTHS:
                out.append({"id": f"{r.id}__{k}{s}", "base_id": r.id, "text": corrupt(r.text, k, s, r.id), "label": r.label,
                            "accept": [r.label], "flag": r.label in ("toxic", "harassment"), "slice": k, "strength": s})
    return out


def write(name: str, rows: list[dict]) -> str:
    OUT.mkdir(parents=True, exist_ok=True)
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    (OUT / f"{name}.jsonl").write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def overlap(rows: list[dict]) -> dict:
    """Exact (normalised) and near-duplicate (MinHash, Jaccard >= 0.8 on word 3-grams) matches against train/dev/test."""
    from datasketch import MinHash, MinHashLSH
    norm = lambda t: re.sub(r"\W+", " ", t.lower()).strip()

    def mh(t):
        m, w = MinHash(num_perm=64), norm(t).split()
        for g in {" ".join(w[i:i + 3]) for i in range(max(1, len(w) - 2))}:
            m.update(g.encode())
        return m
    lsh, exact = MinHashLSH(threshold=0.8, num_perm=64), set()
    for split in ["train", "dev", "test"]:
        df = pd.read_parquet(ROOT / "data" / "processed" / f"{split}.parquet", columns=["id", "text"])
        for r in df.itertuples():
            exact.add(norm(r.text))
            if len(norm(r.text).split()) >= 5:
                lsh.insert(f"{split}:{r.id}", mh(r.text))
    ex = sum(norm(r["text"]) in exact for r in rows)
    near = sum(bool(lsh.query(mh(r["text"]))) for r in rows if len(norm(r["text"]).split()) >= 5)
    return {"n": len(rows), "exact": ex, "near": near}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    sets = {"ood_hatecheck_v1": hatecheck(), "ood_mhs_v1": mhs(), "robust_v1": robust()}
    if a.check:
        for name in ("ood_hatecheck_v1", "ood_mhs_v1"):
            print(name, overlap(sets[name]))
        return
    lines = []
    for name, rows in sets.items():
        sha = write(name, rows)
        lines.append(f"{sha}  {name}.jsonl")
        print(name, len(rows), pd.Series([r["label"] for r in rows]).value_counts(dropna=False).to_dict(), sha[:12])
    SUMS.write_text("\n".join(lines) + "\n", newline="\n")


if __name__ == "__main__":
    main()
