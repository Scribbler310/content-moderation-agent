"""Draw a seeded sample of agent failures on eval_v1, proportional to each confusion cell, and print
masked, truncated previews for hand coding (profanity and slurs masked, 150 characters max)."""
import glob, json, random, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mod.tools import TERMS

N, SEED = 100, 20261219
L = lambda pat: {(d := json.loads(l))["id"]: d for l in open(sorted(glob.glob(pat))[-1], encoding="utf-8")}
ag, cl = L("results/preds/*_agent.jsonl"), L("results/preds/*_classifier.jsonl")
ev = {(r := json.loads(l))["id"]: r for l in open("data/eval/eval_v1.jsonl", encoding="utf-8")}
fails = sorted(i for i in ag if ag[i]["pred"] != ag[i]["label"])
cells = {}
for i in fails:
    cells.setdefault((ag[i]["label"], ag[i]["pred"]), []).append(i)
rng = random.Random(SEED)
quota = {k: max(1, round(N * len(v) / len(fails))) for k, v in cells.items()}
while sum(quota.values()) > N:
    quota[max(quota, key=quota.get)] -= 1
sample = [i for k, v in sorted(cells.items()) for i in rng.sample(v, quota[k])]
words = [t for c in ("profanity", "insult", "slur") for t in TERMS[c] if " " not in t]
MASK = re.compile(r"\b(" + "|".join(map(re.escape, sorted(words, key=len, reverse=True))) + r")\w*", re.I)
mask = lambda s: MASK.sub(lambda m: m.group(0)[0] + "*" * (len(m.group(0)) - 1), s)
out = Path("results/error_analysis/agent_failures_sample.jsonl")
with open(out, "w", encoding="utf-8", newline="\n") as f:
    for n, i in enumerate(sample):
        a = ag[i]
        rec = {"n": n, "id": i, "label": a["label"], "agent": a["pred"], "classifier": cl[i]["pred"], "clf_conf": round(cl[i]["conf"], 2),
               "tools": a["tools"], "slice": ev[i]["slice"], "source": ev[i]["source"], "chars": len(ev[i]["text"]), "reason": a["reason"]}
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if "--print" in sys.argv:
            t = mask(ev[i]["text"]).replace("\n", " ")
            print(f"{n:3} {a['label'][:4]}>{a['pred'][:4]} clf={cl[i]['pred'][:4]} tools={len(a['tools'])} {ev[i]['source'][:8]} | {t[:150]}{'...' if len(t) > 150 else ''}"
                  f"\n      reason: {a['reason'][:110]}")
print(out, len(sample), {f"{k[0]}>{k[1]}": v for k, v in quota.items()}, file=sys.stderr)
