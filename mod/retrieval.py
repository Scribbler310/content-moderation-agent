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


TOP1_REF = ROOT / "models" / "knn_top1_ref_dev.npy"


class Retriever:
    """mode "v1": Phase 3 output (neighbours + similarity-weighted votes).
    mode "v2": corrected output (Phase 3b), following tool-output design rules: bounded, relative (closeness as a
    percentile of typical dev posts), located (the words each neighbour shares with the post), multi-dimensional
    (closeness, label agreement, shared wording), and it withholds the vote when the neighbours share only a
    topic word, instead of warning and leaving the vote on screen."""

    def __init__(self, k: int = 6, mode: str = "v1"):
        self.mode = mode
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
        if mode == "v2":
            from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
            self._tok, self._stop = self.word.build_analyzer(), ENGLISH_STOP_WORDS
            self.top1_ref = self._top1_reference()

    def _vec(self, texts):
        from sklearn.preprocessing import normalize
        return normalize(self.sparse.hstack([self.word.transform(texts), self.char.transform(texts)]).tocsr())

    def _top1_reference(self):
        """Top-1 similarity of 1,000 dev posts (seed 0) against train: what 'close' means for a typical post."""
        if TOP1_REF.exists():
            return np.load(TOP1_REF)
        import pandas as pd
        dev = pd.read_parquet(ROOT / "data" / "processed" / "dev.parquet").sample(1000, random_state=0)
        ref = np.sort(np.array([float((self._vec([t]) @ self.XT).max()) for t in dev.text]))
        np.save(TOP1_REF, ref)
        return ref

    def _words(self, text: str) -> set[str]:
        return {w for w in self._tok(text) if " " not in w and len(w) > 2 and w not in self._stop}

    def query(self, text: str) -> dict:
        return self.query_v2(text) if self.mode == "v2" else self.query_v1(text)

    def query_v2(self, text: str) -> dict:
        with self._lock:
            sims = (self._vec([text]) @ self.XT).toarray()[0]
        top = np.argsort(-sims)[: self.k]
        qw = self._words(text)
        items, topic_only = [], 0
        for i in top:
            shared = sorted(qw & self._words(self.meta.text[i]))
            topic_only += len(shared) <= 1
            items.append({"label": self.meta.label[i], "similarity": round(float(sims[i]), 2), "shared_words": shared[:6],
                          "snippet": self.meta.text[i][:SNIPPET_CHARS]})
        pct = int(round(100 * np.searchsorted(self.top1_ref, sims[top[0]]) / len(self.top1_ref)))
        labels = [it["label"] for it in items]
        major = max(set(labels), key=labels.count)
        agree = labels.count(major) / len(labels)
        # Levels chosen on dev_router only (scripts/validate_retrieval.py): neighbour-majority accuracy weak 0.49,
        # moderate 0.57, strong 0.76. Split neighbours, or neighbours that share only a topic word, give no vote.
        weak = agree <= 0.5 or topic_only >= 5
        out = {"closeness_percentile": pct, "neighbours_sharing_at_most_one_word": f"{topic_only} of {len(items)}",
               "label_agreement": f"{labels.count(major)} of {len(labels)} say {major}"}
        if weak:
            out["evidence"] = "weak"
            out["neighbours"] = items[:3]
            out["note"] = ("Weak evidence: the closest training posts disagree, or share only a topic word with this post rather "
                           "than its wording or intent, so no label vote is given. Decide from the post itself and the policy.")
        else:
            out["evidence"] = "strong" if agree >= 5 / 6 or (agree >= 4 / 6 and pct > 80) else "moderate"
            out["neighbours"] = items
            out["note"] = ("How the most similar training posts were labelled by human raters. closeness_percentile compares the "
                           "best match with typical posts (50 = typical). Check shared_words: a match on wording counts, a match on topic does not.")
        return out

    def query_v1(self, text: str) -> dict:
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
