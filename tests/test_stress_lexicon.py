"""Phase 3 extension: living lexicon, stress-set corruptions, term discovery scoring."""
import importlib
import json
from collections import Counter


def _lexicon(tmp_path, monkeypatch, entries):
    (tmp_path / "approved.jsonl").write_text("".join(json.dumps(e) + "\n" for e in entries))
    monkeypatch.setenv("MOD_LEXICON_DIR", str(tmp_path))
    import mod.lexicon as L
    importlib.reload(L)
    return L


def test_lexicon_whole_words_and_glossary(tmp_path, monkeypatch):
    L = _lexicon(tmp_path, monkeypatch, [
        {"term": "mid", "category": "benign", "meaning": "mediocre", "benign_when": "always"},
        {"term": "zorp", "variants": ["zorps"], "category": "insult", "meaning": "made-up insult", "abusive_when": "aimed at a person"}])
    found, gloss = L.lookup("the middle seat", "the middle seat")
    assert found == {} and gloss == []                       # "mid" must not match inside "middle"
    found, gloss = L.lookup("you zorps are mid", "you zorps are mid")
    assert found == {"insult": ["zorp (lexicon)"]}           # benign terms add a glossary entry but no match
    assert {g["term"] for g in gloss} == {"mid", "zorp"}


def test_empty_lexicon_leaves_tool_output_unchanged(tmp_path, monkeypatch):
    """Cached agent requests (and the CI replay) depend on match_terms output staying byte-identical."""
    _lexicon(tmp_path, monkeypatch, [])
    from mod.tools import match_terms
    out = match_terms("you are an idiot, check out my channel")
    assert "glossary" not in out and set(out) == {"matches", "obfuscation_detected", "second_person_mentions", "has_quoted_span", "note"}


def test_corruptions_are_deterministic_and_change_text():
    from scripts.make_stress import KINDS, corrupt
    text = "this is a fairly ordinary sentence about the weather today"
    for k in KINDS:
        a, b = corrupt(text, k, 2.0, "id1"), corrupt(text, k, 2.0, "id1")
        assert a == b and a != text, k
    assert corrupt(text, "homoglyph", 2.0, "id1").encode("ascii", "ignore").decode() != corrupt(text, "homoglyph", 2.0, "id1")


def test_log_odds_prefers_terms_concentrated_in_flagged_posts():
    from scripts.discover_terms import log_odds_z
    c1, c2 = Counter({"zorp": 40, "the": 2500}), Counter({"zorp": 2, "the": 2500})    # realistic corpus size: the
    z = log_odds_z(c1, c2, c1 + c2, 5000, 5000)                                           # prior (a0 = 1000) is not dominant
    assert z["zorp"] > 3 > abs(z["the"])
