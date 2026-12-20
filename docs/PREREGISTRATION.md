# Preregistration: Phase 3b confirmatory analyses

Written and committed 2026-12-19 before any output of `scripts/run_stress2.sh`, `scripts/run_stress3.sh`, the router evaluation or the tool-correction runs existed or was read. The commit time of this file is the evidence. Anything not listed here is reported as exploratory.

## What was already seen (exploratory, not confirmatory)

- Classifier on all four stress sets.
- Plain prompt (qwen3-4b) on HateCheck, Measuring Hate Speech and robust_v1 at strength 1.0.
- Agent v2 (qwen3-4b) on robust_v1 strength 1.0 (with and without `match_terms`), Measuring Hate Speech and HateCheck.
- Observation that motivated H-T: on HateCheck the plain prompt (mean flag accuracy 0.852) beat agent v2 (0.811). The suspected cause, retrieved training neighbours carrying the classifier's identity-term shortcut, was formed after seeing this. H-T is therefore labelled **post hoc**: it is tested with a pre-specified analysis, but on data from the same set that suggested it.

Agent v2 itself was frozen (commit bed8ffc) before the stress sets were built, so every stress-set result is a test on data created after the freeze.

## Shared rules

- **Unit of evidence:** the post. Two pipelines on the same posts are compared on per-post correctness with the **exact McNemar test**.
- **Correct** means: exact label on eval_v1 and dev; flag decision (abusive or not) on the stress sets, using the accepted-label sets in `scripts/make_stress.py`.
- **Multiple comparisons:** Holm correction over the confirmatory family below (H-R1, H-M1, H-M2, H-T1, H-T2). A difference is claimed only at Holm-adjusted p < 0.05. Otherwise the fixed wording is "no evidence of a difference" with the observed effect and its 95% interval.
- **Intervals:** proportions get 95% Wilson intervals; macro F1 gets a paired bootstrap interval (2,000 resamples, seed 0).
- **Power:** before each test, the number of discordant pairs is reported, and a power estimate for the observed effect is given, so a null result can be read as "too small to tell" when it is.
- Runs with invalid outputs keep them as wrong answers (no silent drops). Truncated outputs are counted and reported per pipeline.

## Confirmatory hypotheses

**H-R1 Router beats the confidence rule.** On eval_v1, at an escalation rate of 20% (classifier keeps 80%, agent v2 decides the rest), the final decisions of the learned router are more often correct than those of the calibrated-confidence rule at the same rate. Secondary (reported, not in the Holm family): the same comparison on each stress set, and the full curve at 5, 10, 20, 30 and 50%. The router is trained only on dev_router and is frozen before it is scored on eval_v1 or any stress set.

**H-M1 Model size, familiar data.** Agent v2 with qwen3.5:9b is more often correct than with qwen3-4b on the 400-post eval_v1 subset (`data/eval/eval_v1_400.txt`). Also reported: macro F1 difference with bootstrap interval, latency and tokens.

**H-M2 Model size, unfamiliar data.** Agent v2 with qwen3.5:9b has higher flag accuracy than with qwen3-4b on the 406-case HateCheck subset (`data/eval/hatecheck_406.txt`).

**H-T1 (post hoc) The retrieval tool hurts out of distribution.** On hatecheck_406, agent v2 without `similar_examples` has higher flag accuracy than agent v2.

**H-T2 (post hoc) A corrected retrieval tool keeps the benefit without the harm.** The corrected tool follows the design rules bounded, relative, located, multi-dimensional, and validated: it reports how similar the neighbours are and how much they agree, and states plainly when no close neighbour exists. On hatecheck_406 it has higher flag accuracy than agent v2. Guard condition (must also hold to call the correction a success): on eval_v1_400 its macro F1 is not more than 0.02 below agent v2. The corrected tool is designed and checked on dev only, and frozen (tagged commit) before it runs on hatecheck_406 or eval_v1_400.

## Descriptive analyses (no significance claims)

- **Slang lexicon (slang_v1, 45 posts):** abusive caught and benign left alone for agent v2 with and without the slang lexicon, plain prompt and classifier. Expected direction: the lexicon raises abusive caught without lowering benign left alone by more than 0.1. The set is too small for a test; it is reported as a probe.
- **LLM-drafted glossary entries:** agreement of the model's drafted category and polarity with the reviewed glossary, as a measure of review burden.
- **Decision model d3** on the stress sets, alongside the other pipelines.
- **Abstention:** agent v2 and the cascade get an "uncertain, send to human review" outcome when calibrated confidence is below a threshold chosen on dev. Reported: coverage, accuracy on decided posts, and confident-wrong rate (wrong with confidence at or above the threshold), kept separate from abstentions.
- **Evaluation audit:** HateCheck label mapping, replay-cache integrity, and truncation rates in passed against failed decisions.

## Amendment A1 (2026-12-19, before any output of the tool-correction runs, run_stress3.sh or eval.confirm was read)

- **Classifier-hard covariate (descriptive).** For every comparison, also report accuracy on the posts the classifier gets wrong ("classifier-hard") and on the rest. This shows whether a pipeline adds value where the cheap model fails, which is what a cascade or router needs, rather than on posts the classifier already handles. No significance claims.
- **Excluded-tool check.** For every ablation run, count calls to the excluded tool; any call would void the ablation. (Checked for the two finished ablations: 0 calls.)

## Amendment A2 (2026-12-19, exploratory follow-up, written before these runs)

Question: why does qwen3.5:9b defer to classifier_score less than qwen3-4b? Deference = share of posts where the agent's flag decision equals the classifier's, on hatecheck_406 (4B: 0.931; 9B via Ollama, thinking off: 0.860).

- **Serving confound.** Run the 9B on llama-server (the 4B's server and template engine, `--reasoning off`) on hatecheck_406 and eval_v1_400. If the server explains the gap, its HateCheck deference will be 0.92 or more; if it stays near 0.86 (within 0.03), the server is not the explanation.
- **Thinking confound.** Run the 9B on Ollama with thinking on (larger budgets: 2,048 tokens per round and for the verdict) on half-subsets (`hatecheck_203`, `eval_v1_200`: every second id of the 406 and 400 subsets, for GPU time). Compared on the same ids with the thinking-off run: a deference change of more than 0.03 means thinking matters.
- **Disagreement traces.** For every agent run, replay from cache and record each tool's output, the verdict, its stated confidence, its reason and policy section. Report how often the agent overrules the classifier by classifier confidence, by direction, by HateCheck family, by what the other tools said, and whether its reason addresses the classifier.

All descriptive; no significance claims.

## Amendment A3 (2026-12-20, representation probe, written before any embedding was extracted)

Question: does the 4B fail on counter-speech because it cannot tell it apart from hate (perception), or because it defers to the classifier although its representation separates them (decision)?

- **Representations of each HateCheck case** (the post text alone, no prompt): qwen3-4b and qwen3.5-9b final layer, mean-pooled (llama-server `--embeddings --pooling mean`, options checked in its `--help`); the fine-tuned DeBERTa classifier's final layer (mean-pooled); qwen3-embedding 0.6B (a purpose-built embedding model, via Ollama); and TF-IDF (word and character counts) as a lexical control.
- **Probe:** standardised logistic regression, C chosen from {0.01, 0.1, 1} by the same grouped CV for every representation; 5-fold cross-validation grouped by HateCheck template (`templ_id`, 845 templates), so test folds contain only unseen templates. Metric: balanced accuracy.
- **Tasks:** (T1) abusive or not, all 3,728 cases; (T2) counter-speech and negation (`counter_quote_nh`, `counter_ref_nh`, `negate_neg_nh`) against plain hate (the "hate, plain" family); (T3) neutral or positive identity mentions (`ident_neutral_nh`, `ident_pos_nh`) against plain hate.
- **Reading:** if the 4B probe reaches 0.90 or more on T2 while the 4B agent leaves only 7% of counter-speech alone, the 4B represents the difference and the failure is in the decision (deferring). If it is 0.70 or less, it is a perception limit. Any gain is read relative to the TF-IDF control: separation that word counts already give is lexical, not understanding.
- Descriptive; no significance claims. Limitations stated in advance: mean pooling of the raw text is not the representation the agent uses when it decides (that one includes the prompt and tool outputs), and a linear probe can miss non-linear information.
