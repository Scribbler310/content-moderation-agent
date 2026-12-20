"""similar_examples tool: the nearest labelled training posts to the current post.

Added after the Phase 3 error analysis: most agent "errors" were posts where the dataset's label
convention (crowd raters) is looser than a literal reading of POLICY.md. Showing the agent how
similar training posts were labelled lets it follow the data's convention where the policy text is
ambiguous. Vectors: the Phase 1 TF-IDF word + character features, L2-normalised, cosine similarity.
Train only (dev, test and eval are never retrieved). The index is built once and cached in models/.
"""
from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
INDEX = ROOT / "models" / "knn_train_index.npz"
META = ROOT / "models" / "knn_train_meta.parquet"
SNIPPET_CHARS = 120


class Retriever:
    def __init__(self, k: int = 6):
        import joblib
        import pandas as pd
        from scipy import sparse
        self.k, self.sparse = k, sparse
        m = joblib.load(ROOT / "models" / "tfidf_lr.joblib")
        self.word, self.char = m["word"], m["char"]
        if INDEX.exists() and META.exists():
            self.X = sparse.load_npz(INDEX)
            self.meta = pd.read_parquet(META)
        else:
            tr = pd.read_parquet(ROOT / "data" / "processed" / "train.parquet")
            self.X = self._vec(list(tr.text))
            self.meta = tr[["id", "label", "text"]].reset_index(drop=True)
            sparse.save_npz(INDEX, self.X)
            self.meta.to_parquet(META)
        from mod.lexicon import examples        # labelled posts added later (data/lexicon/examples.jsonl): appended, no rebuild
        extra = examples()
        if extra:
            self.X = sparse.vstack([self.X, self._vec([e["text"] for e in extra])]).tocsr()
            self.meta = pd.concat([self.meta, pd.DataFrame([{"id": e.get("id", f"lex_{i}"), "label": e["label"], "text": e["text"]}
                                                            for i, e in enumerate(extra)])], ignore_index=True)
        self.XT = self.X.T.tocsr()
        self._lock = threading.Lock()

    def _vec(self, texts):
        from sklearn.preprocessing import normalize
        return normalize(self.sparse.hstack([self.word.transform(texts), self.char.transform(texts)]).tocsr())

    def query(self, text: str) -> dict:
        with self._lock:
            q = self._vec([text])
            sims = (q @ self.XT).toarray()[0]
        top = np.argsort(-sims)[: self.k]
        items = [{"label": self.meta.label[i], "similarity": round(float(sims[i]), 2),
                  "snippet": self.meta.text[i][:SNIPPET_CHARS]} for i in top]
        votes: dict[str, float] = {}
        for it in items:
            votes[it["label"]] = votes.get(it["label"], 0) + it["similarity"]
        return {"neighbours": items, "similarity_weighted_votes": {k: round(v, 2) for k, v in sorted(votes.items(), key=lambda x: -x[1])},
                "note": "How the most similar training posts were labelled by human raters. Low similarity (< 0.3) means weak evidence."}


SIMILAR_SPEC = {"type": "function", "function": {"name": "similar_examples",
    "description": "Show the most similar posts from the labelled training data and their labels, to see how the platform's raters label posts like this one.",
    "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}}
