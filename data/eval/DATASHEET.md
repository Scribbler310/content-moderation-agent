# Datasheet: eval_v1

> Content warning: this file set contains abusive, hateful and obscene text from public research datasets.

- **Version:** eval_v1, frozen 2026-12-19. Never edited. Corrections go into eval_v2.
- **File:** `eval_v1.jsonl`, 1,907 rows, one JSON object per line: `id`, `text`, `label` (toxic, harassment, spam, ok), `source`, `slice`.
- **Checksum:** SHA-256 `8f6b09df8b60b879614aa798c75363f9e1eac8128fa124a9c236ff77cafacfdf` (also in `SHA256SUMS` and `VERSION`). `pytest tests/test_data_splits.py` checks it.
- **Built by:** `scripts/make_eval.py` (seed 20261219) from the held-out test split made by `scripts/build_dataset.py`. Nothing in it appears in train or dev, near-duplicates included.

## Composition

| Slice | toxic | harassment | spam | ok | Total | How chosen |
|---|---|---|---|---|---|---|
| main | 450 | 450 | 361 | 450 | 1,711 | random from test; ok forces in 84 YouTube comments (all left after the slices) |
| identity_neutral | | | | 35 | 35 | ok posts that mention an identity group |
| obfuscated | 20 | 15 | | | 35 | profanity spelled with symbols, digits or spaced letters |
| quoted_abuse | 13 | 16 | | 6 | 35 | a quoted span with abusive words that is only part of the post |
| sarcasm_markers | 10 | 11 | | 14 | 35 | marker phrases ("yeah right", "what a surprise", "/s"...); not verified as sarcasm |
| reclaimed_terms | 17 | | | 18 | 35 | contains a term that is often reclaimed in-group |
| stealth_spam | | | 21 | | 21 | spam with no link, number, prize word or "subscribe/channel" (all 21 candidates) |
| **total** | 510 | 492 | 382 | 523 | **1,907** | |

By source: Civil Comments 888, Jigsaw 347, HateXplain 206, YouTube 277, SMS 189.

## How the hard cases were chosen

Rules in `scripts/make_eval.py` (keyword and regex lists) find candidates in the test split. Up to 35 per slice are drawn at random, spread across the allowed labels, and each post belongs to one slice only. A short masked preview of each slice was checked by hand. After that check, quoted-abuse matching was restricted to double quotes and to quotes that are only part of the post, and the Jigsaw quoting artifact was removed in cleaning.

**Labels are the source labels, not re-annotated.** The hard slices are where source labels are least reliable (sarcasm, reclaimed terms, quoted abuse). Disagreements found in the error analysis are recorded and fixed in eval_v2, not here.

## Intended use and limits

- Comparing moderation pipelines on the same fixed posts: per-label precision, recall and F1, and per-slice scores.
- **Balanced, not prevalence-matched:** precision on a real platform, where most posts are ok, will be lower.
- English only. Sources date from 2011 (SMS) to 2019 (HateXplain), so newer slang and spam styles are missing.
- Slices have 21 to 35 posts each, so per-slice scores have wide confidence intervals (about +/-15 points) and only show large effects.

## Licenses and attribution

Each row keeps its `source`. Civil Comments: CC0. Jigsaw: CC-BY-SA-3.0 (Wikipedia text). HateXplain: CC-BY-4.0. YouTube Spam Collection: CC-BY-4.0. SMS Spam Collection: CC BY 4.0 per UCI. Because the Jigsaw rows are under CC-BY-SA-3.0, this file as a whole is shared under CC-BY-SA-3.0 with the attributions in docs/DATA.md.
