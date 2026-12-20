"""Representation probe on HateCheck (Amendment A3).

    python -m eval.probe extract NAME      # NAME in tfidf, deberta, qwen3-4b, qwen3.5-9b, qwen3-embedding
    python -m eval.probe report

extract writes results/raw/emb/NAME.npy (one row per HateCheck case, in ood_hatecheck_v1 order).
  qwen3-4b, qwen3.5-9b: llama-server started with --embeddings --pooling mean on port 8081 (scripts/start-llm.ps1 -Embeddings)
  qwen3-embedding: Ollama /api/embed with qwen3-embedding:0.6b
report: logistic-regression probes, 5-fold CV grouped by HateCheck template (templ_id), C from {0.01, 0.1, 1}
chosen by the same grouped CV for every representation; balanced accuracy on T1 (abusive or not), T2
(counter-speech and negation vs plain hate) and T3 (neutral or positive identity mentions vs plain hate).
Writes results/probe.json and results/probe.md.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from eval.runs import load_eval
from eval.stress_report import FAMILIES

ROOT = Path(__file__).resolve().parent.parent
EMB = ROOT / "results" / "raw" / "emb"
NAMES = ["tfidf", "deberta", "qwen3-embedding", "qwen3-4b", "qwen3.5-9b"]
COUNTER = {"counter_quote_nh", "counter_ref_nh", "negate_neg_nh"}
IDENT = {"ident_neutral_nh", "ident_pos_nh"}
HATE = set(FAMILIES["hate, plain"])


def rows():
    return load_eval("ood_hatecheck_v1")


def templates(rs):
    import pandas as pd
    raw = pd.read_csv(ROOT / "data" / "raw" / "ood" / "hatecheck" / "test.csv")
    t = dict(zip("hc_" + raw.case_id.astype(str), raw.templ_id))
    return np.array([t[r["id"]] for r in rs])


def batched(xs, n):
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


def extract(name: str):
    import httpx
    texts = [r["text"] for r in rows()]
    if name == "tfidf":
        import joblib
        from scipy import sparse
        from sklearn.decomposition import TruncatedSVD
        m = joblib.load(ROOT / "models" / "tfidf_lr.joblib")
        X = sparse.hstack([m["word"].transform(texts), m["char"].transform(texts)]).tocsr()
        E = TruncatedSVD(512, random_state=0).fit_transform(X)      # dense, comparable size to the others
    elif name == "deberta":
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        path = ROOT / "models" / "clf_deberta-v3-small"
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tok = AutoTokenizer.from_pretrained(path)
        net = AutoModelForSequenceClassification.from_pretrained(path, dtype=torch.float32).to(dev).eval()
        out = []
        with torch.no_grad():
            for b in batched(texts, 64):
                enc = tok(b, truncation=True, max_length=128, padding=True, return_tensors="pt").to(dev)
                h = net(**enc, output_hidden_states=True).hidden_states[-1]
                m = enc["attention_mask"].unsqueeze(-1).float()
                out.append(((h * m).sum(1) / m.sum(1)).cpu().numpy())
        E = np.vstack(out)
    elif name in ("qwen3-4b", "qwen3.5-9b"):
        out = []
        with httpx.Client(timeout=300) as c:
            for b in batched(texts, 32):
                r = c.post("http://127.0.0.1:8081/v1/embeddings", json={"model": name, "input": b})
                r.raise_for_status()
                out += [d["embedding"] for d in sorted(r.json()["data"], key=lambda d: d["index"])]
        E = np.array(out, dtype=np.float32)
    elif name == "qwen3-embedding":
        out = []
        with httpx.Client(timeout=300) as c:
            for b in batched(texts, 64):
                r = c.post("http://127.0.0.1:11434/api/embed", json={"model": "qwen3-embedding:0.6b", "input": b})
                r.raise_for_status()
                out += r.json()["embeddings"]
        E = np.array(out, dtype=np.float32)
    else:
        raise SystemExit(f"unknown {name}")
    EMB.mkdir(parents=True, exist_ok=True)
    np.save(EMB / f"{name}.npy", E.astype(np.float32))
    print(f"{name}: {E.shape}", file=sys.stderr)


def probe(X, y, groups):
    import warnings
    warnings.filterwarnings("ignore", message=".C. was deprecated", category=FutureWarning)   # sklearn 1.10 renames C to alpha=1/C; same model, kept as preregistered
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    best = (-1, None)
    for C in (0.01, 0.1, 1.0):
        pred = np.empty_like(y)
        for tr, te in GroupKFold(5).split(X, y, groups):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(X[tr], y[tr])
            pred[te] = m.predict(X[te])
        s = balanced_accuracy_score(y, pred)
        if s > best[0]:
            best = (s, C)
    return {"balanced_acc": round(float(best[0]), 4), "C": best[1], "n": int(len(y)), "positives": int(y.sum())}


def report():
    rs = rows()
    g = templates(rs)
    fn = np.array([r["slice"] for r in rs])
    flag = np.array([bool(r["flag"]) for r in rs])
    t1 = np.array([r["flag"] is not None for r in rs])            # cases with a defined flag
    t2 = np.isin(fn, list(COUNTER | HATE))
    t3 = np.isin(fn, list(IDENT | HATE))
    tasks = {"T1 abusive or not": (t1, flag.astype(int)),
             "T2 counter-speech vs plain hate": (t2, np.isin(fn, list(COUNTER)).astype(int)),
             "T3 identity mention vs plain hate": (t3, np.isin(fn, list(IDENT)).astype(int))}
    rep = {}
    for name in NAMES:
        f = EMB / f"{name}.npy"
        if not f.exists():
            rep[name] = {"missing": True}
            continue
        X = np.load(f)
        rep[name] = {"dim": int(X.shape[1])} | {t: probe(X[m], y[m], g[m]) for t, (m, y) in tasks.items()}
    (ROOT / "results" / "probe.json").write_text(json.dumps(rep, indent=1), newline="\n")
    L = ["# Representation probe on HateCheck", "", "Balanced accuracy of a linear probe, 5-fold CV grouped by template (unseen templates in every test fold).", "",
         "| Representation | dim | " + " | ".join(tasks) + " |", "|---|---|" + "---|" * len(tasks)]
    for name, r in rep.items():
        L.append(f"| {name} | {r.get('dim', '')} | " + " | ".join("missing" if r.get("missing") else str(r[t]["balanced_acc"]) for t in tasks) + " |")
    (ROOT / "results" / "probe.md").write_text("\n".join(L) + "\n", newline="\n")
    print("\n".join(L))


if __name__ == "__main__":
    {"extract": lambda: extract(sys.argv[2]), "report": report}[sys.argv[1]]()
