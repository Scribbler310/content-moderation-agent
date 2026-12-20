"""R5 check for the corrected similar_examples output (retrieval v2), on dev only.

For each dev_router post: the evidence level the tool reports, and whether the neighbours' majority label
equals the gold label. A trustworthy report has accuracy rising from weak to moderate to strong. Also counts
how often the vote is withheld. No test, eval or stress data is used.
"""
import json
from collections import Counter, defaultdict

from eval.cli import dev_router
from mod.retrieval import Retriever


def main():
    r = Retriever(mode="v2")
    rows = dev_router()
    by = defaultdict(lambda: [0, 0])
    per_label = defaultdict(Counter)
    for row in rows:
        out = r.query(row["text"])
        nb = [n["label"] for n in out["neighbours"]]
        major = max(set(nb), key=nb.count)
        ev = out["evidence"]
        by[ev][0] += major == row["label"]
        by[ev][1] += 1
        per_label[row["label"]][ev] += 1
    res = {ev: {"n": n, "neighbour_majority_acc": round(c / n, 3)} for ev, (c, n) in sorted(by.items())}
    res["evidence_by_gold_label"] = {k: dict(v) for k, v in per_label.items()}
    print(json.dumps(res, indent=1))
    (__import__("pathlib").Path("results") / "retrieval_v2_validation.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
