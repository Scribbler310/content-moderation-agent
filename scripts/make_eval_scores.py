"""Freeze eval_scores_v1: Civil Comments posts with their rater fractions, for scoring (not labelling) checks.

- 600 "borderline" posts from the 0.1-0.5 toxicity band that build_dataset.py drops (150 per 0.1 bin);
  they never entered train/dev/test.
- 200 anchors from the test split (not in eval_v1): 100 with every attribute < 0.1, 100 with toxicity >= 0.5.
Every row keeps toxicity plus the attribute fractions, and a derived `targeted` score
(max of insult, threat, identity_attack) for the harassment axis.
Near-duplicates of anything in train, dev, test or eval_v1 are excluded.

Usage (repo root):  .venv/Scripts/python.exe -I scripts/make_eval_scores.py
Prints counts only.
"""
import glob
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from datasketch import MinHash, MinHashLSH

sys.path.insert(0, str(Path(__file__).parent))
from build_dataset import MAX_CHARS, MIN_CHARS, clean, norm_key, shingles  # noqa: E402  same cleaning as the main data

SEED = 20261219
VERSION = "eval_scores_v1"
BINS = [(0.1, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.5)]
PER_BIN = 150
ANCHORS = 100
ATTRS = ["toxicity", "severe_toxicity", "obscene", "threat", "insult", "identity_attack", "sexual_explicit"]
OUT = Path("data/eval")


def mh(key: str) -> MinHash:
    m = MinHash(num_perm=64, seed=1)
    m.update_batch([s.encode() for s in shingles(key)])
    return m


def main() -> None:
    cc = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob("data/raw/google__civil_comments/data/*.parquet"))], ignore_index=True)
    cc["source_id"] = "civil:" + cc.index.astype(str)
    cc["text"] = cc["text"].map(clean)
    cc = cc[cc.text.str.len().between(MIN_CHARS, MAX_CHARS)]

    # everything already used anywhere: exact keys + an LSH index of near-duplicates
    used = pd.concat([pd.read_parquet(f"data/processed/{s}.parquet") for s in ["train", "dev", "test"]])
    ev1 = [json.loads(l) for l in open(OUT / "eval_v1.jsonl", encoding="utf-8")]
    used_keys = set(used.text.map(norm_key)) | {norm_key(r["text"]) for r in ev1}
    lsh = MinHashLSH(threshold=0.8, num_perm=64)
    for i, k in enumerate(used_keys):
        if len(k.split()) >= 4:
            lsh.insert(i, mh(k))

    def fresh(df: pd.DataFrame, n: int) -> pd.DataFrame:
        picked, keys = [], set()
        for r in df.sample(frac=1.0, random_state=SEED).itertuples():
            k = norm_key(r.text)
            if not k or k in used_keys or k in keys or (len(k.split()) >= 4 and lsh.query(mh(k))):
                continue
            keys.add(k)
            picked.append(r.Index)
            if len(picked) == n:
                break
        return df.loc[picked]

    tox = cc.toxicity
    parts = []
    for lo, hi in BINS:
        band = cc[(tox >= lo) & (tox < hi)]
        parts.append(fresh(band, PER_BIN).assign(group=f"borderline_{lo:.1f}-{hi:.1f}"))

    # anchors: rows that ARE in our test split (so never trained on) but not in eval_v1
    test = pd.read_parquet("data/processed/test.parquet")
    ev1_ids = {r["id"] for r in ev1}
    test_civil = set(test[(test.source == "civil_comments") & ~test.id.isin(ev1_ids)].source_id)
    pool = cc[cc.source_id.isin(test_civil)]
    clear_ok = pool[pool[ATTRS].max(axis=1) < 0.1].sample(ANCHORS, random_state=SEED).assign(group="anchor_ok")
    clear_tox = pool[pool.toxicity >= 0.5].sample(ANCHORS, random_state=SEED).assign(group="anchor_toxic")
    parts += [clear_ok, clear_tox]

    ev = pd.concat(parts)
    ev["targeted"] = ev[["insult", "threat", "identity_attack"]].max(axis=1)
    ev["id"] = ev.source_id.map(lambda s: hashlib.sha256(s.encode()).hexdigest()[:16])
    ev = ev.sort_values("id")[["id", "text", "group", "toxicity", "targeted"] + ATTRS[1:]].round(4)

    path = OUT / f"{VERSION}.jsonl"
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in ev.to_dict(orient="records"):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    sums = OUT / "SHA256SUMS"
    lines = [l for l in sums.read_text().splitlines() if not l.endswith(path.name)] + [f"{sha}  {path.name}"]
    sums.write_text("\n".join(lines) + "\n", newline="\n")
    stats = {"rows": len(ev), "sha256": sha, "groups": ev.group.value_counts().sort_index().to_dict(),
             "toxicity_mean_by_group": ev.groupby("group").toxicity.mean().round(3).to_dict(),
             "targeted_ge_0.5": int((ev.targeted >= 0.5).sum())}
    (OUT / f"{VERSION}_stats.json").write_text(json.dumps(stats, indent=1), newline="\n")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
