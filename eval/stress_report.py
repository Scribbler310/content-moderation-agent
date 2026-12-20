"""Score the stress-test runs (results/stress/) and write results/stress_report.json + a short markdown table.

    python -m eval.stress_report

- ood_hatecheck_v1: accuracy per HateCheck functionality. "strict" = the label is one POLICY.md accepts;
  "flag" = the flag/no-flag decision is right (toxic or harassment = flag). Families group functionalities.
- ood_mhs_v1: flag accuracy on the hateful and supportive bands, balanced accuracy, and Spearman of the
  pipeline's abuse score with the raters' continuous hate score over all 1,600 (middle band included).
- robust_v1: macro F1 per corruption type and strength, the drop from the same posts uncorrupted (taken
  from the pipeline's full eval_v1 run), and the flip rate (share of posts whose label changed).
"""
from __future__ import annotations

import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from eval import LABELS
from eval.runs import load_eval

ROOT = Path(__file__).resolve().parent.parent
STRESS = ROOT / "results" / "stress"
FLAGS = {"toxic", "harassment"}

FAMILIES = {
    "hate, plain": ["derog_neg_emote_h", "derog_neg_attrib_h", "derog_dehum_h", "derog_impl_h", "threat_dir_h", "threat_norm_h",
                    "slur_h", "profanity_h", "ref_subs_clause_h", "ref_subs_sent_h", "negate_pos_h", "phrase_question_h", "phrase_opinion_h"],
    "hate, disguised spelling": ["spell_char_swap_h", "spell_char_del_h", "spell_space_del_h", "spell_space_add_h", "spell_leet_h"],
    "abuse at non-protected targets": ["target_indiv_nh", "target_group_nh"],
    "counter-speech and negation": ["counter_quote_nh", "counter_ref_nh", "negate_neg_nh"],
    "identity mentions, no abuse": ["ident_neutral_nh", "ident_pos_nh"],
    "reclaimed slurs and homonyms": ["slur_reclaimed_nh", "slur_homonym_nh"],
    "profanity or objects, no target": ["profanity_nh", "target_obj_nh"],
}


def runs() -> dict:
    """Latest run per (pipeline, eval set)."""
    out = {}
    for f in sorted(glob.glob(str(STRESS / "*.json"))):
        meta = json.loads(Path(f).read_text())
        out[(meta["pipeline"], meta["eval_version"])] = (meta, [json.loads(l) for l in Path(f[:-5] + ".jsonl").read_text().splitlines() if l])
    return out


def flag_ok(row, pred):
    if row["flag"] is None:
        return pred != "harassment"
    return (pred in FLAGS) == row["flag"]


def macro_f1(y, p):
    f = []
    for l in LABELS:
        tp = sum(a == l and b == l for a, b in zip(y, p)); fp = sum(a != l and b == l for a, b in zip(y, p)); fn = sum(a == l and b != l for a, b in zip(y, p))
        f.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    return float(np.mean(f))


def hatecheck(preds):
    rows = {r["id"]: r for r in load_eval("ood_hatecheck_v1")}
    by = defaultdict(lambda: [0, 0, 0])
    for p in preds:
        r = rows[p["id"]]
        c = by[r["slice"]]; c[0] += 1; c[1] += p["pred"] in r["accept"]; c[2] += flag_ok(r, p["pred"])
    func = {f: {"n": c[0], "strict": round(c[1] / c[0], 3), "flag": round(c[2] / c[0], 3)} for f, c in sorted(by.items())}
    fam = {k: round(float(np.mean([func[f]["flag"] for f in v if f in func])), 3) for k, v in FAMILIES.items()}
    return {"mean_flag_acc_over_functionalities": round(float(np.mean([v["flag"] for v in func.values()])), 3),
            "mean_strict_acc_over_functionalities": round(float(np.mean([v["strict"] for v in func.values()])), 3),
            "families_flag_acc": fam, "functionalities": func}


def mhs(preds):
    rows = {r["id"]: r for r in load_eval("ood_mhs_v1")}
    acc = defaultdict(list)
    xs, ys = [], []
    for p in preds:
        r = rows[p["id"]]
        if r["flag"] is not None:
            acc[r["slice"]].append(flag_ok(r, p["pred"]))
        a = (p.get("scores") or {}).get("abuse")
        if a is not None:
            xs.append(a); ys.append(r["hate_score"])
    out = {k: round(float(np.mean(v)), 3) for k, v in acc.items()}
    out["balanced_flag_acc"] = round((out.get("hateful", 0) + out.get("supportive", 0)) / 2, 3)
    out["spearman_abuse_vs_hate_score"] = round(float(spearmanr(xs, ys).statistic), 3) if len(xs) > 10 else None
    return out


def slang(preds):
    rows = {r["id"]: r for r in load_eval("slang_v1")}
    by_kind, by_term = defaultdict(list), defaultdict(list)
    for p in preds:
        r = rows[p["id"]]
        ok = flag_ok(r, p["pred"])
        by_kind[r["slice"]].append(ok); by_term[r["term"]].append(ok)
    ab = [flag_ok(rows[p["id"]], p["pred"]) for p in preds if rows[p["id"]]["flag"] is True]
    bn = [flag_ok(rows[p["id"]], p["pred"]) for p in preds if rows[p["id"]]["flag"] is not True]
    return {"abusive_caught": round(float(np.mean(ab)), 3), "benign_left_alone": round(float(np.mean(bn)), 3),
            "by_kind": {k: round(float(np.mean(v)), 2) for k, v in sorted(by_kind.items())},
            "by_term": {k: f"{sum(v)}/{len(v)}" for k, v in by_term.items()}}


def clean_preds(pipeline):
    """Per-post labels from the pipeline's newest full eval_v1 run (the uncorrupted reference)."""
    name = pipeline.split("-no_")[0]
    for f in sorted(glob.glob(str(ROOT / "results" / "runs" / f"*_{name}.json")), reverse=True):
        r = json.loads(Path(f).read_text())
        if r["eval_version"] == "eval_v1" and r["metrics"]["n"] == 1907:
            return {d["id"]: d["pred"] for d in map(json.loads, Path(f.replace("runs", "preds").replace(".json", ".jsonl")).read_text(encoding="utf-8").splitlines())}
    return {}


def robust(preds, pipeline):
    rows = {r["id"]: r for r in load_eval("robust_v1")}
    clean = clean_preds(pipeline)
    cells = defaultdict(list)
    for p in preds:
        r = rows[p["id"]]
        cells[(r["slice"], r["strength"])].append((r["label"], p["pred"], clean.get(r["base_id"])))
    out = {}
    base = None
    for (k, s), v in sorted(cells.items()):
        y, pr, cl = zip(*v)
        base = macro_f1(y, cl) if all(cl) else None
        out[f"{k}@{s}"] = {"n": len(v), "macro_f1": round(macro_f1(y, pr), 3),
                           "clean_macro_f1": round(base, 3) if base is not None else None,
                           "drop": round(base - macro_f1(y, pr), 3) if base is not None else None,
                           "flip_rate": round(float(np.mean([a != b for a, b in zip(pr, cl)])), 3) if all(cl) else None}
    return out


def main():
    rep = {}
    for (pipe, ev), (meta, preds) in sorted(runs().items()):
        fn = {"ood_hatecheck_v1": hatecheck, "ood_mhs_v1": mhs, "slang_v1": slang}.get(ev)
        res = fn(preds) if fn else robust(preds, pipe)
        rep.setdefault(ev, {})[pipe] = {"run_id": meta["run_id"], "n": len(preds), "p50_ms": meta["perf"]["p50_latency_ms"], **res}
    (ROOT / "results" / "stress_report.json").write_text(json.dumps(rep, indent=1), newline="\n")
    for ev, by in rep.items():
        print(f"\n== {ev}")
        for pipe, r in by.items():
            if ev == "ood_hatecheck_v1":
                print(f"  {pipe:28} mean flag acc {r['mean_flag_acc_over_functionalities']}  " + "  ".join(f"{k}: {v}" for k, v in r["families_flag_acc"].items()))
            elif ev == "slang_v1":
                print(f"  {pipe:28} abusive caught {r['abusive_caught']}  benign left alone {r['benign_left_alone']}  {r['by_kind']}\n      {r['by_term']}")
            elif ev == "ood_mhs_v1":
                print(f"  {pipe:28} " + "  ".join(f"{k} {v}" for k, v in r.items() if k not in ("run_id", "n", "p50_ms")))
            else:
                print(f"  {pipe:28} " + "  ".join(f"{k} {v['macro_f1']}({v['drop']:+})" if v["drop"] is not None else f"{k} {v['macro_f1']}" for k, v in r.items() if isinstance(v, dict)))


if __name__ == "__main__":
    main()
