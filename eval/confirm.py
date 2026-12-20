"""Preregistered confirmatory analyses (docs/PREREGISTRATION.md, commit 389c5f7).

    python -m eval.confirm

Each hypothesis compares two pipelines on the same posts by per-post correctness with the exact McNemar
test; Holm correction over the family H-R1, H-M1, H-M2, H-T1, H-T2. A difference is claimed only at a
Holm-adjusted p < 0.05; otherwise the fixed wording is "no evidence of a difference". Each test also reports
the discordant pairs, the accuracy difference with a paired bootstrap interval, and the power of the
design for the observed effect (Monte Carlo), with the number of posts that would give 80% power.
Writes results/confirmatory.json and results/confirmatory.md.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
from scipy.stats import binom
from sklearn.metrics import f1_score

from eval.router import correct
from eval.runs import load_eval

ROOT = Path(__file__).resolve().parent.parent
LABELS = ["ok", "toxic", "harassment", "spam"]
ALPHA, BOOT, SEED = 0.05, 2000, 0


def preds(pipeline: str, eval_name: str) -> dict:
    """id -> pred from the latest saved run of `pipeline` on `eval_name` (full or subset runs)."""
    best = None
    for f in glob.glob(str(ROOT / "results" / "stress" / "*.json")) + glob.glob(str(ROOT / "results" / "runs" / "*.json")):
        m = json.loads(Path(f).read_text(encoding="utf-8"))
        if m.get("pipeline") == pipeline and m.get("eval_version") == eval_name and (best is None or m["run_id"] > best[1]["run_id"]):
            best = (f, m)
    if best is None:
        raise FileNotFoundError(f"no run of {pipeline} on {eval_name}")
    f = best[0]
    pf = f[:-5] + ".jsonl" if "stress" in f else f.replace("runs", "preds").replace(".json", ".jsonl")
    return {d["id"]: d["pred"] for d in map(json.loads, Path(pf).read_text(encoding="utf-8").splitlines())}


def ids_from(subset: str) -> list[str]:
    return [l.strip() for l in (ROOT / subset).read_text().splitlines() if l.strip()]


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    return 1.0 if n == 0 else float(min(1.0, 2 * binom.cdf(min(b, c), n, 0.5)))


def power(p_b: float, p_c: float, n: int, sims: int = 2000) -> float:
    """Probability that an exact McNemar test on n posts rejects at ALPHA, if the discordant rates are p_b, p_c."""
    if p_b + p_c == 0:
        return 0.0
    rng = np.random.default_rng(SEED)
    draws = rng.multinomial(n, [p_b, p_c, max(0.0, 1 - p_b - p_c)], size=sims)
    return float(np.mean([mcnemar_exact(b, c) < ALPHA for b, c, _ in draws]))


def n_for_80(p_b: float, p_c: float, n0: int) -> int | None:
    if abs(p_b - p_c) < 1e-9:
        return None
    for n in [n0, 2 * n0, 3 * n0, 5 * n0, 8 * n0, 12 * n0, 20 * n0]:
        if power(p_b, p_c, n, 500) >= 0.8:
            return n
    return None


def paired(name: str, ya: np.ndarray, yb: np.ndarray, a: str, b: str, posts: str) -> dict:
    """a is the challenger, b the reference. b_count: a right and b wrong; c_count: a wrong and b right."""
    keep = (ya >= 0) & (yb >= 0)
    ya, yb = ya[keep], yb[keep]
    n = len(ya)
    bc, cc = int(((ya == 1) & (yb == 0)).sum()), int(((ya == 0) & (yb == 1)).sum())
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, n, size=(BOOT, n))
    diffs = ya[idx].mean(1) - yb[idx].mean(1)
    return {"hypothesis": name, "challenger": a, "reference": b, "posts": posts, "n": n,
            "acc_challenger": round(float(ya.mean()), 4), "acc_reference": round(float(yb.mean()), 4),
            "diff": round(float(ya.mean() - yb.mean()), 4), "diff_ci95": [round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)],
            "challenger_right_reference_wrong": bc, "challenger_wrong_reference_right": cc, "p": round(mcnemar_exact(bc, cc), 5),
            "power_observed_effect": round(power(bc / n, cc / n, n), 3), "n_for_80pct_power": n_for_80(bc / n, cc / n, n)}


def correctness(rows, pr) -> np.ndarray:
    return np.array([correct(r, pr.get(r["id"], "missing")) for r in rows])


def macro_f1(rows, pr) -> float:
    y = [r["label"] for r in rows]
    p = [pr.get(r["id"], "invalid") for r in rows]
    return float(f1_score(y, p, labels=LABELS, average="macro", zero_division=0))


def macro_f1_diff_ci(rows, pa, pb):
    rng = np.random.default_rng(SEED)
    y = np.array([r["label"] for r in rows]); a = np.array([pa.get(r["id"], "invalid") for r in rows]); b = np.array([pb.get(r["id"], "invalid") for r in rows])
    d = []
    for _ in range(BOOT):
        i = rng.integers(0, len(y), len(y))
        d.append(f1_score(y[i], a[i], labels=LABELS, average="macro", zero_division=0) - f1_score(y[i], b[i], labels=LABELS, average="macro", zero_division=0))
    return [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]


def holm(results: list[dict]) -> None:
    ok = [r for r in results if "p" in r]
    order = sorted(range(len(ok)), key=lambda i: ok[i]["p"])
    m, running = len(ok), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * ok[i]["p"]))
        ok[i]["p_holm"] = round(running, 5)
    for r in ok:
        if r["p_holm"] < ALPHA:
            r["verdict"] = "difference: " + ("challenger better" if r["diff"] > 0 else "reference better")
        else:
            r["verdict"] = "no evidence of a difference"


def main():
    res = []
    ev400 = set(ids_from("data/eval/eval_v1_400.txt"))
    hc406 = set(ids_from("data/eval/hatecheck_406.txt"))
    ev_rows = [r for r in load_eval("eval_v1") if r["id"] in ev400]
    hc_rows = [r for r in load_eval("ood_hatecheck_v1") if r["id"] in hc406]

    def try_add(fn):
        try:
            res.append(fn())
        except FileNotFoundError as e:
            res.append({"hypothesis": fn.__name__, "missing": str(e)})

    def H_R1():
        d = json.loads((ROOT / "results" / "raw" / "router_decisions_eval_v1.json").read_text())
        return paired("H-R1", np.array(d["router"]), np.array(d["confidence_rule"]), "router@20%", "confidence_rule@20%", "eval_v1 (all)")

    def H_M1():
        a, b = preds("agent_v2@qwen3.5:9b", "eval_v1"), preds("agent_v2", "eval_v1")
        r = paired("H-M1", correctness(ev_rows, a), correctness(ev_rows, b), "agent_v2@qwen3.5:9b", "agent_v2 (qwen3-4b)", "eval_v1_400")
        r["macro_f1"] = {"challenger": round(macro_f1(ev_rows, a), 4), "reference": round(macro_f1(ev_rows, b), 4), "diff_ci95": macro_f1_diff_ci(ev_rows, a, b)}
        return r

    def H_M2():
        return paired("H-M2", correctness(hc_rows, preds("agent_v2@qwen3.5:9b", "ood_hatecheck_v1")), correctness(hc_rows, preds("agent_v2", "ood_hatecheck_v1")),
                      "agent_v2@qwen3.5:9b", "agent_v2 (qwen3-4b)", "hatecheck_406")

    def H_T1():
        return paired("H-T1 (post hoc)", correctness(hc_rows, preds("agent_v2-no_similar_examples", "ood_hatecheck_v1")),
                      correctness(hc_rows, preds("agent_v2", "ood_hatecheck_v1")), "agent_v2 without similar_examples", "agent_v2", "hatecheck_406")

    def H_T2():
        r = paired("H-T2 (post hoc)", correctness(hc_rows, preds("agent_v2+ret2", "ood_hatecheck_v1")), correctness(hc_rows, preds("agent_v2", "ood_hatecheck_v1")),
                   "agent_v2 with corrected similar_examples", "agent_v2", "hatecheck_406")
        a, b = preds("agent_v2+ret2", "eval_v1"), preds("agent_v2", "eval_v1")
        fa, fb = macro_f1(ev_rows, a), macro_f1(ev_rows, b)
        r["guard_eval_v1_400_macro_f1"] = {"challenger": round(fa, 4), "reference": round(fb, 4), "diff": round(fa - fb, 4),
                                           "diff_ci95": macro_f1_diff_ci(ev_rows, a, b), "holds": bool(fa - fb >= -0.02)}
        return r

    for fn in (H_R1, H_M1, H_M2, H_T1, H_T2):
        try_add(fn)
    holm(res)
    for r in res:
        if r["hypothesis"].startswith("H-T2") and "verdict" in r and r["verdict"].endswith("challenger better") and not r["guard_eval_v1_400_macro_f1"]["holds"]:
            r["verdict"] += ", but the guard condition fails (familiar-data macro F1 dropped by more than 0.02)"
    # secondary, not in the Holm family: ablation on familiar data
    try:
        a, b = preds("agent_v2-no_similar_examples", "eval_v1"), preds("agent_v2", "eval_v1")
        sec = {"what": "agent_v2 without similar_examples vs agent_v2 on eval_v1_400 (secondary)",
               "macro_f1": {"without": round(macro_f1(ev_rows, a), 4), "with": round(macro_f1(ev_rows, b), 4), "diff_ci95": macro_f1_diff_ci(ev_rows, a, b)}}
    except FileNotFoundError as e:
        sec = {"missing": str(e)}
    out = {"preregistration": "docs/PREREGISTRATION.md (commit 389c5f7)", "alpha": ALPHA, "results": res, "secondary": [sec]}
    (ROOT / "results" / "confirmatory.json").write_text(json.dumps(out, indent=1), newline="\n")
    lines = ["# Confirmatory results (preregistered)", "", "Exact McNemar on per-post correctness, Holm-corrected. Diff = challenger minus reference accuracy.", "",
             "| Hypothesis | Posts | n | Challenger | Reference | Diff [95% CI] | p | p (Holm) | Power | n for 80% | Verdict |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in res:
        if "missing" in r:
            lines.append(f"| {r['hypothesis']} | | | | | | | | | | not run: {r['missing']} |")
            continue
        lines.append(f"| {r['hypothesis']} | {r['posts']} | {r['n']} | {r['challenger']} {r['acc_challenger']:.3f} | {r['reference']} {r['acc_reference']:.3f} | "
                     f"{r['diff']:+.3f} [{r['diff_ci95'][0]:+.3f}, {r['diff_ci95'][1]:+.3f}] | {r['p']:.4f} | {r['p_holm']:.4f} | {r['power_observed_effect']:.2f} | "
                     f"{r['n_for_80pct_power'] or '>20x'} | {r['verdict']} |")
    (ROOT / "results" / "confirmatory.md").write_text("\n".join(lines) + "\n", newline="\n")
    print("\n".join(lines))
    print(json.dumps(out["secondary"], indent=1))


if __name__ == "__main__":
    main()
