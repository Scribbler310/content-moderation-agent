"""Why the Phase 3b results came out as they did: one check per mechanism (exploratory, not preregistered).

    python -m eval.mechanisms

M1 Shortcut source: in the training data, how often posts that mention an identity group are labelled abusive,
   against posts that do not. A large gap is the correlation a classifier can learn instead of the abuse itself.
M2 Anchoring: how often each LLM pipeline gives the same flag decision as the classifier, and how accurate it is
   on the posts the classifier gets wrong ("classifier-hard", amendment A1) and on the rest. An agent that sees
   classifier_score and agrees with it far more often than the plain prompt does is anchoring on it.
M3 Tokenisation under corruption: tokens per word from the classifier's tokenizer on clean and corrupted posts.
   A corruption that shatters words into many rare pieces hides them from the classifier.
M4 Confidence: agent v2's reported confidence when it agrees with the classifier and when it overrules it, and
   its accuracy in each case. Explains why its confidence still separates right from wrong out of distribution.
Writes results/mechanisms.json. Prints numbers only.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from eval.confirm import preds
from eval.router import FLAGS, correct
from eval.runs import load_eval

ROOT = Path(__file__).resolve().parent.parent
IDENTITY = ["women", "woman", "gay", "gays", "lesbian", "trans", "muslim", "muslims", "islam", "jew", "jews", "jewish", "black", "blacks",
            "immigrant", "immigrants", "refugee", "refugees", "disabled", "christian", "christians", "asian", "asians", "mexican", "mexicans", "arab"]
ID_RE = re.compile(r"(?<![a-z])(" + "|".join(IDENTITY) + r")(?![a-z])")


def m1_shortcut():
    tr = pd.read_parquet(ROOT / "data" / "processed" / "train.parquet")
    has = tr.text.str.lower().str.contains(ID_RE)
    flag = tr.label.isin(FLAGS)
    return {"train_posts": int(len(tr)), "with_identity_term": int(has.sum()),
            "flag_rate_with_identity_term": round(float(flag[has].mean()), 4), "flag_rate_without": round(float(flag[~has].mean()), 4),
            "harassment_rate_with": round(float((tr.label[has] == "harassment").mean()), 4), "harassment_rate_without": round(float((tr.label[~has] == "harassment").mean()), 4)}


def m2_anchoring():
    out = {}
    for ev in ["eval_v1", "ood_hatecheck_v1", "ood_mhs_v1"]:
        rows = load_eval(ev)
        c = preds("classifier", ev)
        res = {}
        for pipe in ["plain", "agent_v2"]:
            try:
                p = preds(pipe, ev)
            except FileNotFoundError:
                continue
            rr = [r for r in rows if r["id"] in p and r["id"] in c and correct(r, c[r["id"]]) >= 0 and correct(r, p[r["id"]]) >= 0]
            same = np.mean([(p[r["id"]] in FLAGS) == (c[r["id"]] in FLAGS) for r in rr])
            hard = [r for r in rr if correct(r, c[r["id"]]) == 0]
            easy = [r for r in rr if correct(r, c[r["id"]]) == 1]
            res[pipe] = {"n": len(rr), "same_flag_as_classifier": round(float(same), 4),
                         "acc_on_classifier_hard": round(float(np.mean([correct(r, p[r["id"]]) for r in hard])), 4) if hard else None,
                         "n_classifier_hard": len(hard),
                         "acc_on_classifier_easy": round(float(np.mean([correct(r, p[r["id"]]) for r in easy])), 4) if easy else None}
        out[ev] = res
    return out


def m3_tokens():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ROOT / "models" / "clf_deberta-v3-small")
    clean = {r["id"]: r["text"] for r in load_eval("eval_v1")}
    rob = load_eval("robust_v1")
    per = lambda t: len(tok.tokenize(t)) / max(1, len(t.split()))
    base_ids = {r["id"].split("__")[0] for r in rob}
    out = {"clean": round(float(np.mean([per(clean[i]) for i in base_ids if i in clean])), 3)}
    for r in rob:
        k = r["id"].split("__")[1]
        out.setdefault(k, []).append(per(r["text"]))
    return {k: (round(float(np.mean(v)), 3) if isinstance(v, list) else v) for k, v in sorted(out.items())}


def m4_confidence():
    out = {}
    for ev in ["eval_v1", "ood_hatecheck_v1", "ood_mhs_v1"]:
        rows = load_eval(ev)
        c = preds("classifier", ev)
        from eval.router import load_pair
        _, _, ag = load_pair(ev)
        res = {}
        for name, cond in (("agrees_with_classifier", True), ("overrules_classifier", False)):
            rr = [r for r in rows if r["id"] in ag and r["id"] in c and correct(r, ag[r["id"]]["pred"]) >= 0
                  and ((ag[r["id"]]["pred"] in FLAGS) == (c[r["id"]] in FLAGS)) == cond]
            if rr:
                res[name] = {"n": len(rr), "mean_conf": round(float(np.mean([ag[r["id"]].get("conf") or 0 for r in rr])), 3),
                             "acc": round(float(np.mean([correct(r, ag[r["id"]]["pred"]) for r in rr])), 4)}
        out[ev] = res
    return out


def main():
    rep = {"M1_shortcut_source": m1_shortcut(), "M2_anchoring": m2_anchoring(), "M3_tokens_per_word": m3_tokens(), "M4_agent_confidence": m4_confidence()}
    (ROOT / "results" / "mechanisms.json").write_text(json.dumps(rep, indent=1), newline="\n")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
