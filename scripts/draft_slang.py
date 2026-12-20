"""How much review do LLM-drafted lexicon entries need? The local LLM drafts an entry for each slang_v1 term from
the two example posts only (never the test posts); the draft's category is compared with the reviewed entry.
Writes results/lexicon_drafts_slang_v1.json. Needs llama-server."""
from __future__ import annotations

import json
from pathlib import Path

from scripts.discover_terms import draft
from scripts.make_slang import EXAMPLES, GLOSSARY

ABUSIVE = {"insult", "slur", "threat", "profanity"}


def main():
    out, agree, polarity = [], 0, 0
    for term, ex in EXAMPLES.items():
        d = draft(term, [x for x, _ in ex])
        ref = GLOSSARY[term][1]
        same, pol = d["category"] == ref, (d["category"] in ABUSIVE) == (ref in ABUSIVE)
        agree += same; polarity += pol
        out.append({"term": term, "reviewed_category": ref, "draft": d, "same_category": same, "same_polarity": pol})
    rep = {"n": len(out), "same_category": agree, "same_abusive_vs_benign": polarity, "entries": out}
    Path("results/lexicon_drafts_slang_v1.json").write_text(json.dumps(rep, indent=1), newline="\n")
    print(f"category agrees {agree}/{len(out)}, abusive-vs-benign agrees {polarity}/{len(out)}")
    for e in out:
        print(f"  {e['term'][0]}{'*' * (len(e['term']) - 1):10} reviewed {e['reviewed_category']:9} draft {e['draft']['category']:9} conf {e['draft']['confidence']}")


if __name__ == "__main__":
    main()
