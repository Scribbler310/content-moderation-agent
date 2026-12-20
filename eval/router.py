"""Decide before calling the LLM whether a post should go to the classifier or the agent (learning to defer).

    python -m eval.router                 # train on the dev_router runs, evaluate on eval_v1 and the stress sets

Features are cheap and computed without the LLM (about 13 ms a post on CPU):
- classifier: the 4 probabilities, calibrated confidence, top-2 margin, entropy
- familiarity: TF-IDF cosine to the nearest training posts (top-1, mean of 6), neighbour agreement with
  the classifier's label, share of words never seen in training (out-of-vocabulary rate)
- surface: term-bank hits by category, obfuscation, second-person mentions, quotes, links, shouting,
  non-ASCII share (look-alike letters), digits inside words (leetspeak), length

Two logistic regressions estimate P(classifier right) and P(agent right) from the features; a post
escalates when the predicted gain P(agent) - P(classifier) is largest. It is compared with the current
cascade rule (escalate the least confident) at the same escalation rate, so the cost is equal.
"""
from __future__ import annotations

import glob
import json
import math
import re
from pathlib import Path

import numpy as np

from eval import LABELS
from eval.runs import load_eval

ROOT = Path(__file__).resolve().parent.parent
FLAGS = {"toxic", "harassment"}
TERM_CATS = ["profanity", "insult", "slur", "threat", "spam", "self_reference_reclaim"]
WORD_RE = re.compile(r"[a-z]{2,}")


class Featurizer:
    def __init__(self):
        from mod.retrieval import Retriever
        self.r = Retriever(k=6)
        self.vocab = set(self.r.word.vocabulary_)

    def __call__(self, text: str, probs: dict, conf: float, clf_label: str) -> list[float]:
        from mod.tools import check_links, match_terms
        p = np.array([probs[l] for l in LABELS], float)
        s = np.sort(p)[::-1]
        q = self.r.query(text)
        sims = [n["similarity"] for n in q["neighbours"]]
        agree = sum(n["similarity"] for n in q["neighbours"] if n["label"] == clf_label) / (sum(sims) or 1)
        words = WORD_RE.findall(text.lower())
        oov = sum(w not in self.vocab for w in words) / max(1, len(words))
        m, ln = match_terms(text), check_links(text)
        hits = [len(m["matches"].get(c, [])) for c in TERM_CATS]
        return [*p, conf, s[0] - s[1], float(-(p * np.log(p + 1e-9)).sum()),
                sims[0], float(np.mean(sims)), agree, oov,
                *hits, float(m["obfuscation_detected"]), m["second_person_mentions"], float(m["has_quoted_span"]),
                ln["link_count"], ln["shouting_ratio"],
                sum(ord(ch) > 127 for ch in text) / max(1, len(text)),
                len(re.findall(r"[a-z]\d|\d[a-z]", text.lower())) / max(1, len(words)),
                math.log1p(len(text))]


NAMES = [*[f"p_{l}" for l in LABELS], "conf", "margin", "entropy", "sim_top1", "sim_mean", "neigh_agree", "oov_rate",
         *[f"terms_{c}" for c in TERM_CATS], "obfuscated", "second_person", "quoted", "links", "shouting",
         "non_ascii", "digits_in_words", "log_len"]


def probs_from_scores(sc: dict) -> dict:
    """The pipelines store abuse = toxic + harassment, targeted = harassment, spam; rebuild the 4 probabilities."""
    t = max(0.0, sc["abuse"] - sc["targeted"])
    return {"toxic": t, "harassment": sc["targeted"], "spam": sc["spam"], "ok": max(0.0, 1 - sc["abuse"] - sc["spam"])}


def _latest(pattern, cond):
    for f in sorted(glob.glob(str(ROOT / pattern)), reverse=True):
        meta = json.loads(Path(f).read_text())
        if cond(meta):
            return f, meta
    return None, None


def load_pair(eval_name: str, agent: str = "agent_v2"):
    """(rows, classifier outputs, agent preds) for one eval set, from the saved runs."""
    if eval_name in ("eval_v1", "dev_router"):
        out = {}
        for pipe in ("classifier", agent):
            f, meta = _latest(f"results/runs/*_{pipe}.json", lambda m: m["eval_version"] == eval_name and not m.get("subset"))
            preds = [json.loads(l) for l in Path(f.replace("runs", "preds").replace(".json", ".jsonl")).read_text(encoding="utf-8").splitlines()]
            out[pipe] = {d["id"]: d for d in preds}
        if eval_name == "dev_router":
            from eval.cli import dev_router
            rows = dev_router()
        else:
            rows = load_eval("eval_v1")
        return rows, out["classifier"], out[agent]
    out = {}
    for pipe in ("classifier", agent):
        f, meta = _latest("results/stress/*.json", lambda m: m["pipeline"] == pipe and m["eval_version"] == eval_name)
        out[pipe] = {d["id"]: d for d in map(json.loads, Path(f[:-5] + ".jsonl").read_text().splitlines())}
    rows = [r for r in load_eval(eval_name) if r["id"] in out[agent]]
    return rows, out["classifier"], out[agent]


def correct(row, pred) -> int:
    if "accept" in row:      # stress sets: the flag decision (POLICY.md accept sets for the label)
        if row.get("flag") is None:
            return int(pred != "harassment") if row.get("accept") else -1
        return int((pred in FLAGS) == row["flag"])
    return int(pred == row["label"])


T = json.loads((ROOT / "models" / "clf_deberta-v3-small" / "calibration.json").read_text())["temperature"]


def cal_conf(probs: dict, label: str) -> float:
    """Calibrated confidence recomputed from the stored probabilities (older runs stored the raw value)."""
    p = np.array([max(probs[l], 1e-9) for l in LABELS]) ** (1 / T)
    return float(p[LABELS.index(label)] / p.sum())


def featurize(fz, rows, clf):
    X, conf = [], []
    for r in rows:
        c = clf[r["id"]]
        pr = probs_from_scores(c["scores"])
        conf.append(cal_conf(pr, c["pred"]))
        X.append(fz(r["text"], pr, conf[-1], c["pred"]))
    return np.array(X, float), np.array(conf)


def curve(order, yc, ya, rates):
    """Accuracy when the first k posts in `order` go to the agent, for each escalation rate."""
    n, out = len(yc), []
    for rate in rates:
        k = int(round(rate * n))
        esc = np.zeros(n, bool); esc[order[:k]] = True
        out.append(round(float(np.where(esc, ya, yc).mean()), 4))
    return out


def main():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    fz = Featurizer()
    rows, clf, ag = load_pair("dev_router")
    X, _ = featurize(fz, rows, clf)
    yc = np.array([correct(r, clf[r["id"]]["pred"]) for r in rows]); ya = np.array([correct(r, ag[r["id"]]["pred"]) for r in rows])
    mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000))
    mc, ma = mk().fit(X, yc), mk().fit(X, ya)
    coef = dict(zip(NAMES, np.round(ma[-1].coef_[0] - mc[-1].coef_[0], 3)))
    rates = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
    rep = {"train": {"set": "dev_router", "n": len(rows), "classifier_acc": round(float(yc.mean()), 4), "agent_acc": round(float(ya.mean()), 4)},
           "gain_coefficients": dict(sorted(coef.items(), key=lambda kv: -abs(kv[1]))), "rates": rates, "eval": {}}
    for ev in ["eval_v1", "ood_hatecheck_v1", "ood_mhs_v1", "robust_v1"]:
        try:
            rows, clf, ag = load_pair(ev)
        except Exception as e:      # run not there yet
            rep["eval"][ev] = {"error": str(e)[:200]}
            continue
        yc = np.array([correct(r, clf[r["id"]]["pred"]) for r in rows]); ya = np.array([correct(r, ag[r["id"]]["pred"]) for r in rows])
        keep = (yc >= 0) & (ya >= 0)
        rows = [r for r, k in zip(rows, keep) if k]; yc, ya = yc[keep], ya[keep]
        X, conf = featurize(fz, rows, clf)
        gain = ma.predict_proba(X)[:, 1] - mc.predict_proba(X)[:, 1]
        oracle = np.argsort(-(ya.astype(int) - yc.astype(int)), kind="stable")
        rep["eval"][ev] = {"n": len(rows), "classifier_acc": round(float(yc.mean()), 4), "agent_acc": round(float(ya.mean()), 4),
                           "confidence_rule": curve(np.argsort(conf, kind="stable"), yc, ya, rates),
                           "router": curve(np.argsort(-gain, kind="stable"), yc, ya, rates),
                           "oracle": curve(oracle, yc, ya, rates)}
        # per-post final correctness at the preregistered 20% escalation rate, for the paired test (eval.confirm)
        k = int(round(0.2 * len(rows)))
        dec = {"ids": [r["id"] for r in rows]}
        for nm, order in (("confidence_rule", np.argsort(conf, kind="stable")), ("router", np.argsort(-gain, kind="stable"))):
            esc = np.zeros(len(rows), bool); esc[order[:k]] = True
            dec[nm] = np.where(esc, ya, yc).astype(int).tolist()
        (ROOT / "results" / "raw").mkdir(exist_ok=True)
        (ROOT / "results" / "raw" / f"router_decisions_{ev}.json").write_text(json.dumps(dec), newline="\n")
    (ROOT / "results" / "router.json").write_text(json.dumps(rep, indent=1), newline="\n")
    print(json.dumps({k: v for k, v in rep.items() if k != "gain_coefficients"}, indent=1))
    print("top gain features:", list(rep["gain_coefficients"].items())[:8])


if __name__ == "__main__":
    main()
