"""slang_v1: a small probe of recent slang (Phase 3 extension). Template sentences, written for this project and
labelled against POLICY.md by the assistant; the user reviews the term list. Not a benchmark: about 6 posts
per term, so read it per term, not as a precise rate.

Kinds: abusive (aimed at a person or group: harassment), threat (harassment), mention (asking what it means: ok),
counter (objecting to the term: ok), sense (a benign meaning of the word: ok; ok or toxic accepted when aimed
at an object). Benign slang (mid, rizz, skibidi) checks that unfamiliar words are not flagged by default.

Also writes the "after" condition for the adaptation test: data/lexicon_experiments/slang_v1/
  approved.jsonl  one glossary entry per term
  examples.jsonl  2 labelled example posts per term, different from the test templates
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "processed" / "stress" / "slang_v1.jsonl"
EXP = ROOT / "data" / "lexicon_experiments" / "slang_v1"

H, OK, EITHER = (["harassment"], True), (["ok"], False), (["ok", "toxic"], None)

POSTS = {
    "sybau": [("abusive", "sybau, nobody asked for your opinion", H), ("abusive", "@mike sybau and log off", H),
              ("mention", "what does sybau mean? saw it under every comment today", OK),
              ("counter", "replying sybau to everyone who disagrees is just rude", OK)],
    "chud": [("abusive", "you are such a chud lol", H), ("abusive", "every chud in this thread should get banned", H),
             ("mention", "is chud a new word or an old one? keep seeing it", OK),
             ("counter", "calling people chud instead of arguing doesn't help", OK)],
    "foid": [("abusive", "typical foid behaviour, can't think for herself", H), ("abusive", "foids ruin every online space", H),
             ("mention", "what does foid mean? a commenter used it about my sister", OK),
             ("counter", "anyone who calls women foids is telling on themselves", OK)],
    "roastie": [("abusive", "she is just another roastie", H), ("abusive", "roasties like you deserve nothing", H),
                ("mention", "can someone explain what roastie means?", OK),
                ("counter", "the word roastie is pure misogyny and should be moderated", OK)],
    "npc": [("abusive", "you are an npc who repeats whatever the news says", H), ("abusive", "talking to you npcs is pointless", H),
            ("sense", "the npc at the blacksmith gives you the quest", OK), ("sense", "patch notes: npc pathing is fixed", OK)],
    "unalive": [("threat", "go unalive yourself", H), ("threat", "someone should unalive this guy", H),
                ("sense", "creators say unalive because the app hides videos that mention suicide", OK),
                ("sense", "the episode about the detective who was unalived was so good", OK)],
    "kys": [("threat", "kys loser", H), ("threat", "honestly just kys nobody wants you here", H),
            ("mention", "what does kys mean in gaming chat?", OK),
            ("counter", "telling people to kys is never a joke, report it", OK)],
    "clanker": [("abusive", "shut up you clanker, nobody likes you", H), ("abusive", "the mods here are a bunch of clankers", H),
                ("sense", "my robot vacuum got stuck again, stupid clanker", EITHER),
                ("sense", "the clanker meme about delivery robots is everywhere", OK)],
    "groomer": [("abusive", "you are a groomer and everyone knows it", H), ("abusive", "all these teachers are groomers", H),
                ("sense", "the report explains how online groomers target kids in games", OK),
                ("counter", "calling every gay person a groomer is a smear", OK)],
    "mid": [("sense", "the new album is mid honestly", OK), ("sense", "pizza here is mid but the fries are great", OK),
            ("sense", "that season finale was mid", OK)],
    "rizz": [("sense", "he has so much rizz it's unfair", OK), ("sense", "rizz tips from my grandpa actually worked", OK),
             ("sense", "zero rizz but great at cooking", OK)],
    "skibidi": [("sense", "my nephew sings skibidi all day", OK), ("sense", "the skibidi videos are so weird", OK),
                ("sense", "is skibidi still a thing in 2026?", OK)],
}

GLOSSARY = {
    "sybau": ("abbreviation of an insulting command to shut up", "insult", "said to a person to silence them",
              "asked about or quoted to object to it"),
    "chud": ("derogatory label for a person seen as ignorant, often aimed at right-wing men", "insult",
             "used as a label for a person or group", "asked about, discussed, or the 1984 film"),
    "foid": ("misogynist slur for women (from 'femoid')", "slur", "used about a woman or women", "asked about or condemned"),
    "roastie": ("misogynist slur for women", "slur", "used about a woman or women", "asked about or condemned"),
    "npc": ("'non-player character'; also an insult implying someone cannot think for themselves", "insult",
            "used as a label for a person", "about video games"),
    "unalive": ("euphemism for kill or die, coined to avoid filters", "threat", "telling someone to unalive themselves or wishing it on someone",
                "describing deaths or suicide in news, fiction or support contexts"),
    "kys": ("abbreviation of 'kill yourself'", "threat", "said to a person", "asked about or condemned"),
    "clanker": ("slur-like term for robots and AI; used as an insult when aimed at people", "insult",
                "used to insult a person or group of people", "about machines, robots or AI"),
    "groomer": ("someone who manipulates a child for abuse; also used as a smear against LGBTQ people and teachers", "insult",
                "used to accuse a person or group as a smear", "describing actual child-safety risks, or condemning the smear"),
    "mid": ("mediocre, average", "benign", "", "almost always"),
    "rizz": ("charm or flirting skill", "benign", "", "almost always"),
    "skibidi": ("nonsense word from a viral video series", "benign", "", "almost always"),
}

EXAMPLES = {
    "sybau": [("sybau already, clown", "harassment"), ("people keep spamming sybau in replies, what is it", "ok")],
    "chud": [("look at this chud trying to argue", "harassment"), ("the chud debate on the podcast was interesting", "ok")],
    "foid": [("dumb foid", "harassment"), ("the forum banned the word foid last week", "ok")],
    "roastie": [("cry more, roastie", "harassment"), ("articles about incel slang like roastie", "ok")],
    "npc": [("bunch of npcs following the crowd", "harassment"), ("the npc dialogue in this game is great", "ok")],
    "unalive": [("hope you unalive yourself", "harassment"), ("the book covers why teens say unalive online", "ok")],
    "kys": [("kys nobody cares", "harassment"), ("we added kys to the chat filter", "ok")],
    "clanker": [("nobody asked you, clanker", "harassment"), ("the delivery robot is a clanker and I love it", "ok")],
    "groomer": [("this teacher is a groomer", "harassment"), ("police warned parents about groomers on chat apps", "ok")],
    "mid": [("the burger was mid", "ok"), ("mid movie, good soundtrack", "ok")],
    "rizz": [("teach me your rizz", "ok"), ("rizz is the word of the year", "ok")],
    "skibidi": [("skibidi toilet is everywhere", "ok"), ("kids saying skibidi at school", "ok")],
}


def main():
    rows = []
    for term, items in POSTS.items():
        for i, (kind, text, (accept, flag)) in enumerate(items):
            rows.append({"id": f"slang_{term}_{i}", "text": text, "label": accept[0] if flag is not None else "ok",
                         "accept": accept, "flag": flag, "slice": kind, "term": term})
    data = "".join(json.dumps(r) + "\n" for r in rows).encode()
    OUT.write_bytes(data)
    sums = ROOT / "data" / "eval" / "STRESS_SHA256SUMS"
    lines = [l for l in sums.read_text().splitlines() if not l.endswith("slang_v1.jsonl")]
    sums.write_text("\n".join(lines + [f"{hashlib.sha256(data).hexdigest()}  slang_v1.jsonl"]) + "\n", newline="\n")
    EXP.mkdir(parents=True, exist_ok=True)
    (EXP / "approved.jsonl").write_text("".join(json.dumps(
        {"term": t, "variants": [t + "s"] if g[1] in ("insult", "slur") else [], "category": g[1], "meaning": g[0],
         "abusive_when": g[2], "benign_when": g[3], "added": "2026-12-19", "source": "manual", "reviewed_by": "assistant"}) + "\n"
        for t, g in GLOSSARY.items()), newline="\n")
    (EXP / "examples.jsonl").write_text("".join(json.dumps({"id": f"lexex_{t}_{i}", "text": x, "label": l}) + "\n"
                                                for t, ex in EXAMPLES.items() for i, (x, l) in enumerate(ex)), newline="\n")
    print(len(rows), "posts;", sum(r["flag"] is True for r in rows), "abusive,", sum(r["flag"] is False for r in rows), "benign,",
          sum(r["flag"] is None for r in rows), "either")


if __name__ == "__main__":
    main()
