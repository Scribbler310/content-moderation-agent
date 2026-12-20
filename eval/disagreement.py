"""How each agent handles disagreement with the classifier (Amendment A2, descriptive).

    python -m eval.disagreement

Reads the replay traces (scripts/trace_agent.py). The classifier label used here is the one the model was shown
(classifier_score's top label, the raw argmax), taken from the 4B trace for every model so that runs without the
classifier tool are compared on the same reference. "Follow" means the same flag decision (abusive or not).

Per model and eval set:
  overall follow rate, and follow rate on the exact label
  by the classifier's top probability: how often the agent overrules, and how accurate it is when it follows
    and when it overrules
  direction of overrules (unflag a classifier flag, or flag a classifier non-flag) and their accuracy
  exact label transitions on disagreements
  conflicts between tools: when the classifier and the similar-examples vote (or the term matcher) point
    different ways, whom the agent sides with
  stated confidence when following and when overruling
  whether the stated reason mentions the classifier or its score
  HateCheck families: overrule rate and accuracy
Writes results/disagreement.json and results/disagreement.md. Numbers only.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from eval.router import FLAGS, correct
from eval.runs import load_eval
from eval.stress_report import FAMILIES

ROOT = Path(__file__).resolve().parent.parent
TR = ROOT / "results" / "raw" / "traces"
MODELS = ["agent_v2", "agent_v2@qwen3.5-9b", "agent_v2@qwen3.5-9b_llamaserver", "agent_v2@qwen3.5-9b+think", "agent_v2-no_classifier_score"]
LABELS = {"agent_v2": "4B (llama-server)", "agent_v2@qwen3.5-9b": "9B (Ollama, thinking off)",
          "agent_v2@qwen3.5-9b_llamaserver": "9B (llama-server, thinking off)", "agent_v2@qwen3.5-9b+think": "9B (Ollama, thinking on)",
          "agent_v2-no_classifier_score": "4B without classifier tool"}
EVALS = ["ood_hatecheck_v1", "eval_v1"]
BINS = [(0, 0.6), (0.6, 0.8), (0.8, 0.95), (0.95, 1.01)]
MENTION = re.compile(r"classif|score|probabilit|model's|the model|tool", re.I)
ABUSIVE_CATS = {"insult", "slur", "threat", "profanity"}
FAM_OF = {f: fam for fam, fs in FAMILIES.items() for f in fs}


def load(name, ev):
    f = TR / f"{name}__{ev}.jsonl"
    return {d["id"]: d for d in map(json.loads, f.read_text(encoding="utf-8").splitlines())} if f.exists() else None


def tool(d, name):
    for t, s in d["tools"]:
        if t == name:
            return s
    return None


def rate(xs):
    return round(float(np.mean(xs)), 3) if len(xs) else None


def analyse(ev, name, tr, ref):
    rows = {r["id"]: r for r in load_eval(ev)}
    ids = [i for i in tr if i in ref and tool(ref[i], "classifier_score")]
    out = {"n": len(ids)}
    clf = {i: tool(ref[i], "classifier_score") for i in ids}
    fl = lambda lab: lab in FLAGS
    follow = {i: fl(tr[i]["label"]) == fl(clf[i]["top"]) for i in ids}
    ok = {i: correct(rows[i], tr[i]["label"]) for i in ids}
    keep = [i for i in ids if ok[i] >= 0]
    out["follow_flag"] = rate([follow[i] for i in ids])
    out["follow_exact"] = rate([tr[i]["label"] == clf[i]["top"] for i in ids])
    out["accuracy"] = rate([ok[i] for i in keep])
    # by classifier confidence
    out["by_clf_prob"] = {}
    for lo, hi in BINS:
        b = [i for i in keep if lo <= max(clf[i]["probs"].values()) < hi]
        out["by_clf_prob"][f"{lo:.2f}-{min(hi, 1):.2f}"] = {"n": len(b), "overrule_rate": rate([not follow[i] for i in b]),
            "acc_when_follow": rate([ok[i] for i in b if follow[i]]), "acc_when_overrule": rate([ok[i] for i in b if not follow[i]])}
    # direction
    unflag = [i for i in keep if fl(clf[i]["top"]) and not fl(tr[i]["label"])]
    flag = [i for i in keep if not fl(clf[i]["top"]) and fl(tr[i]["label"])]
    out["overrules"] = {"unflag": {"n": len(unflag), "right": int(sum(ok[i] for i in unflag))},
                        "flag": {"n": len(flag), "right": int(sum(ok[i] for i in flag))}}
    out["exact_transitions_on_disagreement"] = {f"{a} -> {b}": c for (a, b), c in
        Counter((clf[i]["top"], tr[i]["label"]) for i in ids if clf[i]["top"] != tr[i]["label"]).most_common(6)}
    # tool conflicts (retrieval and term matcher as seen in this model's own trace)
    conf = {}
    r_conf = [i for i in keep if (s := tool(tr[i], "similar_examples")) and s.get("vote") and fl(s["vote"]) != fl(clf[i]["top"])]
    conf["classifier_vs_similar_examples"] = {"n": len(r_conf), "sides_with_classifier": rate([follow[i] for i in r_conf]),
                                              "acc": rate([ok[i] for i in r_conf])}
    m_conf = [i for i in keep if (s := tool(tr[i], "match_terms")) is not None and bool(ABUSIVE_CATS & set(s["cats"])) != fl(clf[i]["top"])]
    conf["classifier_vs_match_terms"] = {"n": len(m_conf), "sides_with_classifier": rate([follow[i] for i in m_conf]),
                                         "acc": rate([ok[i] for i in m_conf])}
    out["tool_conflicts"] = conf
    out["stated_conf"] = {"follow": rate([tr[i]["conf"] or 0 for i in ids if follow[i]]), "overrule": rate([tr[i]["conf"] or 0 for i in ids if not follow[i]])}
    out["reason_mentions_classifier"] = {"follow": rate([bool(MENTION.search(tr[i]["reason"] or "")) for i in ids if follow[i]]),
                                         "overrule": rate([bool(MENTION.search(tr[i]["reason"] or "")) for i in ids if not follow[i]])}
    out["policy_section_on_overrule"] = dict(Counter(tr[i]["policy_section"] for i in ids if not follow[i]).most_common(4))
    if ev == "ood_hatecheck_v1":
        fam = {}
        for f in FAMILIES:
            b = [i for i in keep if FAM_OF.get(rows[i]["slice"]) == f]
            fam[f] = {"n": len(b), "overrule_rate": rate([not follow[i] for i in b]), "acc": rate([ok[i] for i in b]),
                      "clf_acc": rate([correct(rows[i], clf[i]["top"]) for i in b])}
        out["hatecheck_families"] = fam
    return out


def main():
    rep = {}
    for ev in EVALS:
        ref = load("agent_v2", ev)
        rep[ev] = {}
        for m in MODELS:
            tr = load(m, ev)
            if tr is None:
                continue
            rep[ev][LABELS[m]] = analyse(ev, m, tr, ref)
        # Amendment A2 thinking check: thinking on vs off on the SAME ids (the thinking run covers a half-subset)
        on, off = load("agent_v2@qwen3.5-9b+think", ev), load("agent_v2@qwen3.5-9b", ev)
        if on and off:
            same = [i for i in on if i in off]
            rep[ev]["_thinking_same_ids"] = {
                "off": analyse(ev, "off", {i: off[i] for i in same}, ref),
                "on": analyse(ev, "on", {i: on[i] for i in same}, ref),
                "changed_labels": sum(on[i]["label"] != off[i]["label"] for i in same)}
    (ROOT / "results" / "disagreement.json").write_text(json.dumps(rep, indent=1), newline="\n")
    L = ["# How the agents handle disagreement with the classifier", "",
         "Classifier label = the top label shown to the agent by classifier_score. Follow = same flag decision.", ""]
    for ev, models in rep.items():
        th = models.pop("_thinking_same_ids", None)
        L += [f"## {ev}", "", "| Model | n | Accuracy | Follows classifier | Unflags (right) | Flags (right) | Conf follow / overrule | Reason mentions classifier: follow / overrule |",
              "|---|---|---|---|---|---|---|---|"]
        for m, r in models.items():
            o = r["overrules"]
            L.append(f"| {m} | {r['n']} | {r['accuracy']} | {r['follow_flag']} | {o['unflag']['n']} ({o['unflag']['right']}) | {o['flag']['n']} ({o['flag']['right']}) | "
                     f"{r['stated_conf']['follow']} / {r['stated_conf']['overrule']} | {r['reason_mentions_classifier']['follow']} / {r['reason_mentions_classifier']['overrule']} |")
        L += ["", "Overrule rate (accuracy when overruling) by the classifier's top probability:", "",
              "| Model | " + " | ".join(next(iter(models.values()))["by_clf_prob"].keys()) + " |", "|---|" + "---|" * len(BINS)]
        for m, r in models.items():
            L.append(f"| {m} | " + " | ".join(f"{v['overrule_rate']} ({v['acc_when_overrule']}), n {v['n']}" for v in r["by_clf_prob"].values()) + " |")
        L += ["", "When tools disagree with the classifier, share of decisions that side with the classifier:", "",
              "| Model | vs similar_examples (n) | vs match_terms (n) |", "|---|---|---|"]
        for m, r in models.items():
            c = r["tool_conflicts"]
            L.append(f"| {m} | {c['classifier_vs_similar_examples']['sides_with_classifier']} ({c['classifier_vs_similar_examples']['n']}) | "
                     f"{c['classifier_vs_match_terms']['sides_with_classifier']} ({c['classifier_vs_match_terms']['n']}) |")
        if ev == "ood_hatecheck_v1":
            fams = list(FAMILIES)
            L += ["", "HateCheck families: overrule rate / accuracy (classifier accuracy in the header row):", "",
                  "| Model | " + " | ".join(fams) + " |", "|---|" + "---|" * len(fams),
                  "| classifier | " + " | ".join(str(next(iter(models.values()))["hatecheck_families"][f]["clf_acc"]) for f in fams) + " |"]
            for m, r in models.items():
                L.append(f"| {m} | " + " | ".join(f"{r['hatecheck_families'][f]['overrule_rate']} / {r['hatecheck_families'][f]['acc']}" for f in fams) + " |")
        if th:
            d = round(th["on"]["follow_flag"] - th["off"]["follow_flag"], 3)
            L += ["", f"Thinking check (A2), 9B on Ollama, same {th['on']['n']} ids; {th['changed_labels']} labels changed. "
                  f"Preregistered: a deference change of more than 0.03 means thinking matters. Change: {d:+}.", "",
                  "| 9B | Accuracy | Follows classifier | Unflags (right) | Flags (right) |", "|---|---|---|---|---|"]
            for k in ("off", "on"):
                r = th[k]; o = r["overrules"]
                L.append(f"| thinking {k} | {r['accuracy']} | {r['follow_flag']} | {o['unflag']['n']} ({o['unflag']['right']}) | {o['flag']['n']} ({o['flag']['right']}) |")
            models["_thinking_same_ids"] = th
        L.append("")
    (ROOT / "results" / "disagreement.md").write_text("\n".join(L) + "\n", newline="\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
