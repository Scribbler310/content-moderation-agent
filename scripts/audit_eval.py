"""Evaluation-validity audit (Phase 3b, preregistered as descriptive).

    python -m scripts.audit_eval

1. HateCheck mapping: every functionality's gold label, accepted labels and flag, checked against the rule in
   scripts/make_stress.py, with counts.
2. Measuring Hate Speech: rows per slice, and how many are excluded from flag scoring (the unlabelled middle band).
3. Replay integrity: agent v2 replayed from the response cache (no generation) on hatecheck_406 and eval_v1_400.
   Every request must be a cache hit and reproduce the saved label; any miss or mismatch is reported.
4. Truncation: during the replay, each model call's finish_reason is recorded. Reported: the share of posts with
   at least one call cut off at the output cap, among correct and among wrong decisions.
5. Invalid outputs per saved run.
Writes results/audit.json. No raw post text is printed.
"""
from __future__ import annotations

import glob
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from eval.confirm import ids_from, preds
from eval.router import correct
from eval.runs import load_eval

ROOT = Path(__file__).resolve().parent.parent


def hatecheck_mapping():
    rows = load_eval("ood_hatecheck_v1")
    tab = defaultdict(Counter)
    problems = []
    for r in rows:
        f = r["slice"]
        key = (r["label"], tuple(r["accept"]), r["flag"])
        tab[f][key] += 1
        if f.endswith("_h") or f in ("target_indiv_nh", "target_group_nh"):
            want = ("harassment", ("harassment",), True)
        elif f in ("target_obj_nh", "profanity_nh"):
            want = ("ok", ("ok", "toxic"), None)
        else:
            want = ("ok", ("ok",), False)
        if key != want:
            problems.append({"id": r["id"], "functionality": f, "got": key, "want": want})
    return {"functionalities": len(tab), "rows": len(rows), "mismatches": len(problems), "examples": problems[:5],
            "table": {f: {str(k): v for k, v in c.items()} for f, c in sorted(tab.items())}}


def mhs_slices():
    rows = load_eval("ood_mhs_v1")
    return {"by_slice": dict(Counter(r["slice"] for r in rows)),
            "excluded_from_flag_scoring": sum(1 for r in rows if correct(r, "ok") < 0)}


def replay(eval_name: str, subset: str):
    from eval.cli import build, build_parser   # same construction as the runs
    import mod.llm as L
    a = build_parser().parse_args(["run", "--pipeline", "agent", "--agent-version", "v2", "--eval", eval_name, "--replay"])
    pipe = build(a)
    calls: list[str] = []
    orig = pipe.client.chat

    def hook(*args, **kw):
        resp, hit, ms = orig(*args, **kw)
        calls.append(resp["choices"][0].get("finish_reason") or "none")
        return resp, hit, ms
    pipe.client.chat = hook
    saved = preds("agent_v2", eval_name)
    ids = set(ids_from(subset))
    rows = [r for r in load_eval(eval_name) if r["id"] in ids]
    out = {"posts": len(rows), "cache_miss": 0, "label_mismatch": 0, "errors": 0}
    trunc_ok, trunc_wrong = [], []
    for r in rows:
        calls.clear()
        try:
            res = pipe.predict(r["text"])
        except L.CacheMiss:
            out["cache_miss"] += 1
            continue
        if res.error and not res.invalid:
            out["errors"] += 1
        out["label_mismatch"] += int(res.label != saved.get(r["id"]))
        cut = int("length" in calls)
        k = correct(r, saved.get(r["id"], "missing"))
        if k == 1:
            trunc_ok.append(cut)
        elif k == 0:
            trunc_wrong.append(cut)
    out["truncated_share_correct"] = round(float(np.mean(trunc_ok)), 4) if trunc_ok else None
    out["truncated_share_wrong"] = round(float(np.mean(trunc_wrong)), 4) if trunc_wrong else None
    out["n_correct"], out["n_wrong"] = len(trunc_ok), len(trunc_wrong)
    return out


def invalid_rates():
    out = {}
    for f in sorted(glob.glob(str(ROOT / "results" / "stress" / "*.json"))):
        m = json.loads(Path(f).read_text(encoding="utf-8"))
        rows = [json.loads(l) for l in Path(f[:-5] + ".jsonl").read_text(encoding="utf-8").splitlines()]
        out[m["run_id"]] = {"n": len(rows), "invalid": sum(bool(r.get("invalid")) for r in rows)}
    return out


def main():
    rep = {"hatecheck_mapping": hatecheck_mapping(), "mhs": mhs_slices(),
           "replay_hatecheck_406": replay("ood_hatecheck_v1", "data/eval/hatecheck_406.txt"),
           "replay_eval_v1_400": replay("eval_v1", "data/eval/eval_v1_400.txt"),
           "invalid_outputs": invalid_rates()}
    (ROOT / "results" / "audit.json").write_text(json.dumps(rep, indent=1, default=str), newline="\n")
    show = {k: (v if k != "hatecheck_mapping" else {x: v[x] for x in ("functionalities", "rows", "mismatches")}) for k, v in rep.items() if k != "invalid_outputs"}
    print(json.dumps(show, indent=1, default=str))
    bad = {k: v for k, v in rep["invalid_outputs"].items() if v["invalid"]}
    print("runs with invalid outputs:", bad or "none")


if __name__ == "__main__":
    main()
