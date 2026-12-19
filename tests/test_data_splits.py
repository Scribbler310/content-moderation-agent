"""Leakage checks on the processed splits and the frozen eval set.

Skipped when data/processed/ is absent (for example in CI, where raw data is not downloaded);
the eval-set checksum test always runs.
"""
import hashlib
import json
import re
from pathlib import Path

import pytest

PROC = Path("data/processed")
EVAL = Path("data/eval/eval_v1.jsonl")
needs_data = pytest.mark.skipif(not (PROC / "train.parquet").exists(), reason="processed data not built")


def _key(t: str) -> str:
    t = re.sub(r"https?://\S+|www\.\S+", " url ", t.lower())
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", t)).strip()


@pytest.mark.parametrize("name", ["eval_v1.jsonl", "eval_scores_v1.jsonl"])
def test_frozen_eval_checksums_match(name):
    from eval.runs import frozen_sha256
    assert hashlib.sha256((Path("data/eval") / name).read_bytes()).hexdigest() == frozen_sha256(name)


def test_eval_scores_disjoint_from_eval_v1():
    a = {_key(json.loads(l)["text"]) for l in EVAL.open(encoding="utf-8")}
    b = [json.loads(l) for l in open("data/eval/eval_scores_v1.jsonl", encoding="utf-8")]
    assert not a & {_key(r["text"]) for r in b}
    assert all(0.0 <= r["toxicity"] <= 1.0 and 0.0 <= r["targeted"] <= 1.0 for r in b)


def test_eval_rows_unique():
    rows = [json.loads(line) for line in EVAL.open(encoding="utf-8")]
    assert len({r["id"] for r in rows}) == len(rows)
    assert len({_key(r["text"]) for r in rows}) == len(rows)
    assert {r["label"] for r in rows} == {"toxic", "harassment", "spam", "ok"}


@needs_data
def test_no_exact_overlap_between_splits():
    import pandas as pd
    keys = {s: set(pd.read_parquet(PROC / f"{s}.parquet").text.map(_key)) for s in ["train", "dev", "test"]}
    assert not keys["train"] & keys["dev"]
    assert not keys["train"] & keys["test"]
    assert not keys["dev"] & keys["test"]


@needs_data
def test_no_near_duplicates_of_eval_in_train_or_dev():
    import pandas as pd
    from datasketch import MinHash, MinHashLSH

    def mh(t: str) -> MinHash:
        w = _key(t).split()
        m = MinHash(num_perm=64, seed=1)
        m.update_batch([" ".join(w[i:i + 3]).encode() for i in range(max(1, len(w) - 2))])
        return m

    lsh = MinHashLSH(threshold=0.8, num_perm=64)
    for s in ["train", "dev"]:
        for i, t in enumerate(pd.read_parquet(PROC / f"{s}.parquet").text):
            if len(t.split()) >= 4:
                lsh.insert(f"{s}:{i}", mh(t))
    hits = [r["id"] for r in map(json.loads, EVAL.open(encoding="utf-8"))
            if len(r["text"].split()) >= 4 and lsh.query(mh(r["text"]))]
    assert not hits, f"{len(hits)} eval rows have near-duplicates in train/dev"


@needs_data
def test_eval_ids_only_in_test_split():
    import pandas as pd
    ids = {json.loads(line)["id"] for line in EVAL.open(encoding="utf-8")}
    for s in ["train", "dev"]:
        assert not ids & set(pd.read_parquet(PROC / f"{s}.parquet").id)
    assert ids <= set(pd.read_parquet(PROC / "test.parquet").id)
