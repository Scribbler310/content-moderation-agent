"""Map every source to one label scheme, clean, dedupe (exact and near-duplicate), and split.

Labels (single-label, precedence spam > harassment > toxic > ok): see docs/POLICY.md and DATA.md.
Output (gitignored): data/processed/{train,dev,test}.parquet and data/processed/stats.json
Usage (repo root):  .venv/Scripts/python.exe -I scripts/build_dataset.py
Prints counts only, never post text.
"""
import glob
import hashlib
import html
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from datasketch import MinHash, MinHashLSH

SEED = 20261219
RAW = Path("data/raw")
OUT = Path("data/processed")
CAP_PER_SOURCE_LABEL = 30_000   # Civil Comments alone has 1.4M ok rows; a capped random sample is plenty
MAX_CHARS = 1_000               # longer posts are dropped (keeps LLM prompts and eval cost bounded)
MIN_CHARS = 3
NEAR_DUP_THRESHOLD = 0.8        # estimated Jaccard similarity of word 3-gram shingles
TEST_FRAC = {"spam": 0.30, "harassment": 0.10, "toxic": 0.10, "ok": 0.10}  # spam is scarce: a larger test share keeps eval_v1 balanced
DEV_FRAC = 0.10
LABELS = ["toxic", "harassment", "spam", "ok"]


def civil() -> pd.DataFrame:
    df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(RAW / "google__civil_comments/data/*.parquet")))], ignore_index=True)
    harass = df[["insult", "threat", "identity_attack"]].max(axis=1) >= 0.5
    toxic = ~harass & (df[["toxicity", "severe_toxicity", "obscene", "sexual_explicit"]].max(axis=1) >= 0.5)
    ok = df[["toxicity", "severe_toxicity", "obscene", "threat", "insult", "identity_attack", "sexual_explicit"]].max(axis=1) < 0.1
    df["label"] = np.select([harass, toxic, ok], ["harassment", "toxic", "ok"], default="")
    df["source_id"] = "civil:" + df.index.astype(str)
    return df[df.label != ""][["text", "label", "source_id"]].assign(source="civil_comments")


def jigsaw() -> pd.DataFrame:
    df = pd.read_csv(RAW / "thesofakillers__jigsaw-toxic-comment-classification-challenge/train.csv")
    harass = df[["insult", "threat", "identity_hate"]].max(axis=1) == 1
    toxic = ~harass & (df[["toxic", "severe_toxic", "obscene"]].max(axis=1) == 1)
    df["label"] = np.select([harass, toxic], ["harassment", "toxic"], default="ok")
    return df.rename(columns={"comment_text": "text"}).assign(source="jigsaw", source_id="jigsaw:" + df["id"])[["text", "label", "source", "source_id"]]


def hatexplain() -> pd.DataFrame:
    rows = []
    names = {0: "harassment", 1: "ok", 2: "toxic"}  # hatespeech, normal, offensive
    for f in sorted(glob.glob(str(RAW / "Hate-speech-CNERG__hatexplain/plain_text/*/*.parquet"))):
        for r in pd.read_parquet(f).itertuples():
            votes = np.bincount(np.asarray(r.annotators["label"]), minlength=3)
            if votes.max() >= 2:  # majority of 3 annotators; posts with three different labels are dropped
                rows.append({"text": " ".join(r.post_tokens), "label": names[int(votes.argmax())], "source_id": f"hatexplain:{r.id}"})
    return pd.DataFrame(rows).assign(source="hatexplain")


def youtube() -> pd.DataFrame:
    df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(RAW / "PritRai75__youtube-spam-collection-audited/data/*.csv")))], ignore_index=True)
    df["label"] = np.where(df.label_corrected == 1, "spam", "ok")  # audited labels, not the originals
    return df.rename(columns={"content": "text"}).assign(source="youtube_spam", source_id="youtube:" + df["comment_id"])[["text", "label", "source", "source_id"]]


def sms() -> pd.DataFrame:
    df = pd.read_parquet(glob.glob(str(RAW / "ucirvine__sms_spam/plain_text/*.parquet"))[0])
    df["source_id"] = "sms:" + df.index.astype(str)
    df = df[df.label == 1]  # spam side only: SMS "ham" reads unlike forum posts and would teach a style shortcut
    return df.rename(columns={"sms": "text"}).assign(label="spam", source="sms_spam")[["text", "label", "source", "source_id"]]


def clean(t: str) -> str:
    t = html.unescape(str(t))
    t = unicodedata.normalize("NFKC", t).replace("\ufeff", "")    # byte-order marks left in YouTube exports
    t = t.strip()
    if t.startswith('"') and t.endswith('"') and '""' in t:          # Jigsaw CSV artifact: wrapped in quotes, inner quotes doubled
        t = t[1:-1].replace('""', '"')
    t = re.sub(r"<[^>]{1,20}>", " ", t) if "<br" in t else t   # stray HTML line breaks (YouTube)
    return re.sub(r"\s+", " ", t).strip()


def norm_key(t: str) -> str:
    """Aggressive normalization for exact-duplicate detection."""
    t = t.lower()
    t = re.sub(r"https?://\S+|www\.\S+", " url ", t)
    t = re.sub(r"[^a-z0-9 ]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def shingles(key: str) -> set[str]:
    w = key.split()
    return {" ".join(w[i:i + 3]) for i in range(max(1, len(w) - 2))}


def find(parent: list[int], i: int) -> int:
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def main() -> None:
    stats: dict = {"params": {k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float, dict, list, str))}}
    parts = [civil(), jigsaw(), hatexplain(), youtube(), sms()]
    df = pd.concat(parts, ignore_index=True)
    stats["mapped"] = df.groupby(["source", "label"]).size().unstack(fill_value=0).to_dict(orient="index")

    # random sample of up to CAP rows per (source, label): seeded shuffle, then the first CAP of each group
    df = df.sample(frac=1.0, random_state=SEED).groupby(["source", "label"]).head(CAP_PER_SOURCE_LABEL).reset_index(drop=True)
    df["text"] = df["text"].map(clean)
    n0 = len(df)
    df = df[df.text.str.len().between(MIN_CHARS, MAX_CHARS)].reset_index(drop=True)
    stats["dropped_length"] = n0 - len(df)

    # 1) exact duplicates after normalization
    df["key"] = df.text.map(norm_key)
    df = df[df.key.str.len() > 0].reset_index(drop=True)
    # 2) near duplicates: MinHash LSH on word 3-grams, merged with union-find into clusters
    parent = list(range(len(df)))
    first_by_key: dict[str, int] = {}
    for i, k in enumerate(df.key):
        if k in first_by_key:
            parent[find(parent, i)] = find(parent, first_by_key[k])
        else:
            first_by_key[k] = i
    lsh = MinHashLSH(threshold=NEAR_DUP_THRESHOLD, num_perm=64)
    for key, idx in first_by_key.items():
        if len(key.split()) < 4:   # very short texts: exact match only (3-gram Jaccard is meaningless)
            continue
        m = MinHash(num_perm=64, seed=1)
        m.update_batch([s.encode() for s in shingles(key)])
        for j in lsh.query(m):
            parent[find(parent, idx)] = find(parent, j)
        lsh.insert(idx, m)
    df["cluster"] = [find(parent, i) for i in range(len(df))]

    # one row per cluster; clusters whose members disagree on the label are dropped as label noise
    g = df.groupby("cluster")
    n_labels = g.label.nunique()
    stats["clusters_total"] = int(len(n_labels))
    stats["rows_before_dedupe"] = int(len(df))
    stats["clusters_conflicting_labels_dropped"] = int((n_labels > 1).sum())
    keep = df[df.cluster.isin(n_labels[n_labels == 1].index)]
    sizes = keep.groupby("cluster").size()
    keep = keep.sort_values("source_id").drop_duplicates("cluster").copy()
    keep["dup_count"] = keep.cluster.map(sizes).astype(int)
    stats["rows_after_dedupe"] = int(len(keep))

    # split: each row is now a unique near-duplicate cluster, so a per-row split cannot leak.
    # Deterministic: hash of (seed, source_id) gives a uniform number per row.
    u = keep.source_id.map(lambda s: int(hashlib.sha256(f"{SEED}:{s}".encode()).hexdigest()[:12], 16) / 16**12)
    test_cut = keep.label.map(TEST_FRAC)
    keep["split"] = np.where(u < test_cut, "test", np.where(u < test_cut + DEV_FRAC, "dev", "train"))
    keep["id"] = keep.source_id.map(lambda s: hashlib.sha256(s.encode()).hexdigest()[:16])

    OUT.mkdir(parents=True, exist_ok=True)
    cols = ["id", "text", "label", "source", "source_id", "dup_count", "split"]
    for s in ["train", "dev", "test"]:
        keep[keep.split == s][cols].reset_index(drop=True).to_parquet(OUT / f"{s}.parquet")
    stats["final"] = keep.groupby(["split", "label"]).size().unstack(fill_value=0).to_dict(orient="index")
    stats["final_by_source"] = keep.groupby(["source", "label"]).size().unstack(fill_value=0).to_dict(orient="index")
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2, default=int))
    print(json.dumps({k: stats[k] for k in stats if k != "params"}, indent=1, default=int))


if __name__ == "__main__":
    main()
