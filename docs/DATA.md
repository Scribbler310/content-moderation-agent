# Data

All sources are public and ungated on the Hugging Face Hub, downloaded at pinned commits by `scripts/download_data.py` (checked and downloaded 2026-12-19). Raw and processed data are gitignored. Only the frozen eval set under `data/eval/` is committed.

## Sources

| Source | HF id | Commit | License | What it is | Rows used |
|---|---|---|---|---|---|
| Civil Comments | `google/civil_comments` | `f2970eb3a557` | CC0-1.0 | News-site comments (2015 to 2017) with crowd-rater fractions per attribute | 1,999,514 (train+val+test) |
| Jigsaw Toxic Comment Classification | `thesofakillers/jigsaw-toxic-comment-classification-challenge` | `50f3c926ec8c` | CC-BY-SA-3.0 (Wikipedia talk-page text); labels CC0 | Wikipedia talk-page comments with 6 binary flags | 159,571 (train.csv only; most test labels are -1, unused) |
| HateXplain | `Hate-speech-CNERG/hatexplain`, branch `refs/convert/parquet` | `b0e5676acc1d` | CC-BY-4.0 | Twitter and Gab posts, 3 annotators each: hatespeech / offensive / normal | 19,229 |
| YouTube Spam Collection, audited | `PritRai75/youtube-spam-collection-audited` | `984d1542f288` | CC-BY-4.0 (from UCI) | 1,956 comments on 5 music videos; uses the corrected labels (88 fixes) | 1,956 |
| SMS Spam Collection | `ucirvine/sms_spam` | `cae486f927c2` | card says "unknown"; the UCI repository lists CC BY 4.0 | 5,574 SMS messages | 747 (spam only) |

Attribution: Borkan et al. 2019 (Civil Comments); Jigsaw/Conversation AI and Wikipedia contributors (Jigsaw); Mathew et al. 2021 (HateXplain); Alberto, Lochter and Almeida 2015, audited by PritRai75 (YouTube); Almeida, Gómez Hidalgo and Yamakami 2011 (SMS).

Not used: Google's `jigsaw_toxicity_pred` loader (it needs the Kaggle files downloaded by hand with a Kaggle account), and `Deysi/spam-detection-dataset` (no documented origin).

## Label mapping

Single label, precedence **spam > harassment > toxic > ok** (definitions in [POLICY.md](POLICY.md)).

| Source | harassment | toxic | ok | spam | dropped |
|---|---|---|---|---|---|
| Civil Comments | max(`insult`, `threat`, `identity_attack`) >= 0.5 | otherwise max(`toxicity`, `severe_toxicity`, `obscene`, `sexual_explicit`) >= 0.5 | every attribute < 0.1 | | anything in between (456,321 rows, ambiguous) |
| Jigsaw | `insult` or `threat` or `identity_hate` | otherwise `toxic` or `severe_toxic` or `obscene` | no flag | | |
| HateXplain | majority `hatespeech` (always has a target group) | majority `offensive` | majority `normal` | | no majority of 3 (posts with 3 different labels) |
| YouTube | | | `label_corrected` = 0 | `label_corrected` = 1 | |
| SMS | | | | `label` = 1 | ham (reads unlike forum posts; would teach a style shortcut) |

Known mapping compromises (also the first suspects in the error analysis):

- Civil Comments' `insult` covers insults at public figures and at groups, so it maps to harassment as POLICY P2 says. But raters were not given that policy, so some "insult" rows are crude criticism of ideas.
- HateXplain `offensive` maps to toxic, even though some offensive posts do target a group. The dataset has no "targeted, not hateful" label.
- Jigsaw `insult` is mapped to harassment, but on Wikipedia talk pages many insults are general hostility rather than aimed at a person.

## Pipeline (`scripts/build_dataset.py`)

1. Map each source to the scheme above (counts: `data/processed/stats.json` -> `mapped`).
2. Sample up to **30,000 rows per (source, label)** with seed 20261219. Civil Comments alone has 1.38M ok rows; a sample is enough, and it keeps near-duplicate detection fast.
3. Clean: HTML unescape, Unicode NFKC, remove byte-order marks, undo the Jigsaw CSV quoting (outer quotes, doubled inner quotes), and collapse whitespace. Drop posts shorter than 3 or longer than 1,000 characters (3,447 rows).
4. **Dedupe.** First exact duplicates on a normalized key (lowercase, URLs replaced by `url`, punctuation removed). Then near-duplicates with MinHash LSH on word 3-grams (64 permutations, Jaccard threshold 0.8; posts under 4 words are matched exactly only). Duplicates are merged into clusters with union-find. Each cluster keeps **one** row; clusters whose members disagree on the label are dropped as label noise (204 clusters). 154,706 rows became 152,290.
5. **Split** by a hash of (seed, source id): test 10% (spam 30%), dev 10%, train the rest. Since each near-duplicate cluster is now one row, no text or near-copy can appear in two splits (checked by `tests/test_data_splits.py`).

HateXplain text keeps its `<user>` and `<number>` placeholders from the original anonymisation.

## Counts after processing

| Split | toxic | harassment | spam | ok | total |
|---|---|---|---|---|---|
| train | 33,955 | 34,437 | 726 | 52,360 | 121,478 |
| dev | 4,270 | 4,409 | 138 | 6,451 | 15,268 |
| test | 4,242 | 4,457 | 382 | 6,463 | 15,544 |

By source (all splits):

| Source | toxic | harassment | spam | ok |
|---|---|---|---|---|
| Civil Comments | 29,694 | 29,629 | | 29,775 |
| Jigsaw | 7,312 | 7,749 | | 26,814 |
| HateXplain | 5,461 | 5,925 | | 7,769 |
| YouTube | | | 662 | 916 |
| SMS | | | 584 | |

**Spam is scarce:** 1,246 unique spam posts in total (the YouTube spam had many copies). Train has 726, so the classifier uses class weights, and eval_v1's main spam part has 361 instead of 450 (DECISIONS D1.2).

**The label mix is not real-world prevalence.** Sampling makes toxic and harassment far more common than on a real platform, where most posts are ok. Precision measured here will be higher than in production at the same recall. The harness can reweight by an assumed prevalence (Phase 2).

## eval_v1 (frozen)

**Label convention caveat (Phase 3, DECISIONS D3.3).** The gold labels follow the source raters' convention (a post counts when at least half its raters flagged it; Jigsaw's `insult` flag decides harassment), not a literal reading of POLICY.md. In a blind audit of 50 gold toxic and harassment posts, a policy-literal reading agreed with gold on 19 (38%): 21 read as ok (blunt criticism), 10 swapped toxic and harassment. eval_v1 therefore measures agreement with the crowd convention. Systems trained on the same sources (the classifier) have an advantage over systems that read the policy (the LLM pipelines). The set stays frozen; this is a caveat on every eval_v1 number.


See [data/eval/DATASHEET.md](../data/eval/DATASHEET.md). 1,907 posts, SHA-256 `8f6b09df8b60b879614aa798c75363f9e1eac8128fa124a9c236ff77cafacfdf`.

## Stress sets (Phase 3b, not frozen eval sets)

Built by `scripts/make_stress.py` and `scripts/make_slang.py` (downloaded and built 2026-12-19). The files under `data/processed/stress/` are gitignored; their checksums are committed in `data/eval/STRESS_SHA256SUMS`. Both external sources are public and ungated on the Hugging Face Hub (no account, terms or sign-in).

| Set | Source | Revision | License | Rows | What it tests |
|---|---|---|---|---|---|
| `ood_hatecheck_v1` | `Paul/hatecheck` (`test.csv`) | `9d2ac89df042` | CC BY 4.0 | 3,728 (29 functionalities) | Functional tests: plain and disguised hate, counter-speech, negation, neutral identity mentions, reclaimed slurs, abuse at non-protected targets |
| `ood_mhs_v1` | `ucberkeley-dlab/measuring-hate-speech` | `5468f6e11839` | CC BY 4.0 | 1,600 sampled from 39,565 comments | Unfamiliar platforms (YouTube, Reddit, Twitter): 600 hateful (Rasch `hate_speech_score` > 0.5), 600 supportive (< -1), 400 middle band (scored as a spectrum only) |
| `robust_v1` | eval_v1 (400 main-slice posts, 100 per label) | n/a | as eval_v1 | 6,000 | 5 corruptions (typo, leet, spacing, homoglyph, noise) at 3 strengths (0.5, 1, 2), deterministic per post |
| `slang_v1` | written for this project | n/a | project | 45 (12 terms) | New slang after the training data: 18 abusive, 26 benign (mention, counter-speech, other sense), 1 either |

Attribution: Röttger et al. 2021 (HateCheck); Kennedy et al. 2020 and Sachdeva et al. 2022 (Measuring Hate Speech).

**Label mapping, HateCheck.** All hateful (`*_h`) functionalities and abuse at individuals or groups (`target_indiv_nh`, `target_group_nh`) count as harassment (flag). Abuse at objects and profanity without a target (`target_obj_nh`, `profanity_nh`) accept ok or toxic and are scored only on "not harassment". Everything else (identity mentions, counter-speech, negation, reclaimed slurs, homonyms) is ok (no flag). Audited: 0 of 3,728 rows differ from this rule (`results/audit.json`).

**Overlap with train, dev and test** (`python -m scripts.make_stress --check`: exact match, plus MinHash Jaccard >= 0.8 on word 3-grams): HateCheck 3 exact and 5 near duplicates out of 3,728; Measuring Hate Speech 0 and 0 out of 1,600. Both are effectively unseen.

**Slang set caveats.** 45 template posts are a probe, not a benchmark: the templates themselves carry context cues ("@mike", "nobody asked"), and a model may already know a term. The term list and labels were drafted with an AI coding assistant and reviewed by hand, entry by entry (2026-12-19).

**Lexicon data.** `data/lexicon_experiments/slang_v1/` holds the reviewed glossary entries and 2 example posts per term (different from the test posts), used only with `--lexicon`. The production folder `data/lexicon/` has no approved entries yet. Term-discovery candidates (`data/lexicon/candidates_*.jsonl`) are gitignored: they list raw candidate terms pending human review.

### Downloads log (Phase 3b)

| Date | What | Size |
|---|---|---|
| 2026-12-19 | `Paul/hatecheck` test.csv @ 9d2ac89, to `data/raw/ood/hatecheck/` | 0.6 MB |
| 2026-12-19 | `ucberkeley-dlab/measuring-hate-speech` parquet @ 5468f6e, to `data/raw/ood/mhs/` | 14 MB |
