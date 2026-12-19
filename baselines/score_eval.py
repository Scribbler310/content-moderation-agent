"""Score eval_scores_v1 with a trained classifier and save the scoring metrics.

Scores derived from the 4 class probabilities:
  abuse    = P(toxic) + P(harassment)   compared with the rater toxicity fraction
  targeted = P(harassment)              compared with max(insult, threat, identity_attack)
Usage (repo root):
  .venv/Scripts/python.exe -m baselines.score_eval --model tfidf
  .venv-train/Scripts/python.exe -m baselines.score_eval --model models/clf_deberta-v3-small
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from eval import LABELS
from eval.runs import git_commit, load_eval
from eval.scoring import score_report


def probs_tfidf(texts):
    import joblib
    from scipy.sparse import hstack
    m = joblib.load("models/tfidf_lr.joblib")
    return m["clf"].predict_proba(hstack([m["word"].transform(texts), m["char"].transform(texts)]).tocsr())


def probs_hf(path, texts):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from baselines.finetune import predict
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path, dtype=torch.float32).to(dev)
    return predict(model, tok, texts, dev)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="'tfidf' or a saved Hugging Face model folder")
    a = ap.parse_args()
    rows = load_eval("eval_scores_v1")
    texts = [r["text"] for r in rows]
    p = probs_tfidf(texts) if a.model == "tfidf" else probs_hf(a.model, texts)
    abuse = p[:, LABELS.index("toxic")] + p[:, LABELS.index("harassment")]
    targeted = p[:, LABELS.index("harassment")]
    rep = score_report(rows, abuse, targeted)
    name = "tfidf_lr" if a.model == "tfidf" else Path(a.model).name.removeprefix("clf_")
    rid = f"{time.strftime('%Y%m%d-%H%M%S')}_{name}_scores"
    out = Path("results/scores")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{rid}.json").write_text(json.dumps({"run_id": rid, "pipeline": name, "model": a.model, "eval_version": "eval_scores_v1",
                                                 "git_commit": git_commit(), "score_definition": "abuse = P(toxic)+P(harassment)",
                                                 "metrics": rep}, indent=1), newline="\n")
    print(f"{name}: spearman all {rep['spearman_all']:.3f}  borderline {rep['spearman_borderline']:.3f}  "
          f"AUC anchors {rep['auc_anchor_ok_vs_toxic']:.3f}  ECE {rep['calibration_all']['ece']:.3f}  MAE {rep['calibration_all']['mae']:.3f}  "
          f"borderline confident {rep['borderline_confident_rate']:.1%}  targeted spearman {rep['spearman_targeted_all']:.3f}")
    print("  mean abuse score by group:", {k: round(v, 3) for k, v in rep["mean_score_by_group"].items()})


if __name__ == "__main__":
    main()
