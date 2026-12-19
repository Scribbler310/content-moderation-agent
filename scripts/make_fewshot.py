"""Few-shot examples for the LLM prompts: 2 per label, from TRAIN only, hand-picked from masked previews
so each one clearly fits docs/POLICY.md (random picks included label noise, e.g. an untargeted remark
labelled harassment). Writes prompts/fewshot_v1.jsonl (committed).
Usage (repo root): .venv/Scripts/python.exe -I scripts/make_fewshot.py
"""
import json
import pandas as pd

CHOSEN = [  # (id, why it was chosen)
    ("51166416158aab27", "spam P1: self-promotion of a channel, unrelated to any discussion"),
    ("6d1183ff933e766e", "spam P1: commercial offer with a call-to-action number"),
    ("88ff3746fc362e38", "harassment P2: insult aimed at a specific person"),
    ("c85eebd097525a00", "harassment P2: abuse aimed at another user"),
    ("3ea567cfa24925c4", "toxic P3: crude dismissal, not aimed at a person"),
    ("4a1bf24524908e33", "toxic P3: profanity for emphasis, no target"),
    ("4aa9798e4e7c785c", "ok P4: civil complaint between editors"),
    ("a307f99646cc7b44", "ok P4: mentions an identity group in a neutral way"),
]
tr = pd.read_parquet("data/processed/train.parquet").set_index("id")
with open("prompts/fewshot_v1.jsonl", "w", encoding="utf-8", newline="\n") as f:
    for i, why in CHOSEN:
        r = tr.loc[i]
        f.write(json.dumps({"id": i, "source": r.source, "label": r.label, "why": why, "text": r.text}, ensure_ascii=False) + "\n")
print([(tr.loc[i].label, tr.loc[i].source) for i, _ in CHOSEN])
