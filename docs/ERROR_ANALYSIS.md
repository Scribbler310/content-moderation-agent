# Error analysis (Phase 3)

> Content warning: this document describes abusive posts by category. Quoted fragments are masked.

## What was analysed

- **Pipeline:** the agent (Qwen3-4B Q4_K_M + `match_terms`, `check_links`, `classifier_score`, prompt `agent_v1`), first full run on eval_v1 (`results/runs/20261219-144328_agent.json`): 467 errors out of 1,907 posts.
- **Sample:** 100 errors, seeded (20261219) and proportional to each cell of the confusion matrix (`scripts/sample_failures.py`). The sample, the gold label, the agent's and classifier's labels, the tools called and the agent's reason are in `results/error_analysis/agent_failures_sample.jsonl`; the coded causes in `results/error_analysis/agent_failures_coded.csv`.
- **Method:** each post was read in a masked, truncated preview (profanity and slurs masked, 150 characters) and coded against POLICY.md with one primary cause. Single coder (the assistant). Coding was done with the agent's answer visible, so a blind check followed (below).

## Causes of the 100 sampled errors

| Cause | Count | What it looks like |
|---|---|---|
| **Gold label disagrees with POLICY.md** | 58 | Direct insults at a named user labelled toxic instead of harassment (the policy says insults at a person are harassment); blunt but civil criticism labelled toxic or harassment ("Flu shots: pointless.", "absolute hogwash"); profanity-free posts labelled harassment. In 27 of the 58 the gold label is toxic and the post insults a specific person. |
| **Agent misjudges the target** | 20 | Slurs, insults or calls for exclusion aimed at a group, other users or a public figure, labelled toxic with the reason "not directed at a specific person or group" (14). Or the reverse: crude remarks about an organisation, practice or idea labelled harassment (6). |
| **Agent over-flags tone** | 14 | One mild swear in a civil post, "Shame on Madonna", "yuuuuuge", stretched words, sharp political criticism, a news quote of a chant: labelled toxic or harassment. |
| Reclaimed or in-group terms | 3 | In-group slang labelled ok by HateXplain annotators, flagged by the agent. |
| Agent missed abuse | 3 | Ethnic slurs inside otherwise odd text, coded ideological slurs. |
| Agent missed self-promotion spam | 2 | "please check my stuff" with a SoundCloud link; "Take a look at this video". |

Process signals over all 1,907 posts (not just the sample):

- **No tool call at all on 367 posts (19%).** On those posts the agent is right 74% of the time, the classifier 88%.
- **The agent's stated confidence carries no information:** every answer is 0.92 to 0.99.
- **When it asked for `classifier_score` and then disagreed with it (125 posts), the classifier was right 69 times, the agent 46.**

## Blind check of the label convention

The 58 "label disagrees with policy" codes were made while seeing the agent's answer, which can bias a coder towards the model. So 50 posts were drawn at random (seed 7) from eval_v1's gold toxic and harassment posts in the main slice, without looking at any prediction, and labelled from the masked text against POLICY.md alone (`results/error_analysis/blind_audit.json`).

- **Agreement with the gold label: 19 of 50 (38%).**
- **Disagreements:**

  | Gold label | Policy reading | Count |
  |---|---|---|
  | toxic | ok | 12 |
  | harassment | ok | 9 |
  | toxic | harassment | 8 |
  | harassment | toxic | 2 |

**Reading it.** The eval labels follow the crowd raters' convention, which is not a literal reading of POLICY.md:

- **How the mapping works:** a Civil Comments post counts when at least half its raters flagged it, and Jigsaw's `insult` flag decides harassment.
- **Blunt criticism:** that convention calls a lot of blunt criticism abusive.
- **Inconsistent targeting:** it does not separate toxic from harassment by target the way POLICY P2 does.

The fine-tuned classifier learned the convention from 121k examples. An LLM that reads the policy applies the policy. This is the largest single reason the LLM pipelines score below the classifier, and it also caps how far any policy-following system can score on eval_v1. One coder's reading is not ground truth, so the eval labels stay as they are, frozen. The finding is a caveat on every number, recorded in DATA.md.

## Fixes for the top two causes (agent_v2)

1. **Label convention (cause 1):** a new tool, `similar_examples` (`mod/retrieval.py`), returns the 6 nearest training posts with their rater labels and similarity (TF-IDF word and character vectors, cosine, train split only). The prompt tells the agent to follow the neighbours' convention when the case is close and they are similar and agree. It also tells the agent to prefer the classifier when the classifier is confident (0.9 or more), since the classifier was trained on the same convention.
2. **Targeting and over-flagging (causes 2 and 3):** an explicit 4-step decision procedure in the prompt (`TARGETING_RULES` in `mod/prompts.py`): spam first, then "is there abuse at all" with the list of things that are not abuse, then "is it aimed at people" with a definition of people that includes groups, users and public figures, then toxic.
3. **Process:** the first round must call at least one tool (`tool_choice: required`), since skipped investigation was where the agent did worst.

To avoid tuning on the test set, agent_v2 was developed on a 400-post stratified sample of **dev** (100 per label) and run on eval_v1 once.

## Before and after

**Dev sample (400 posts, 100 per label), where v2 was developed:** v2 0.803 vs v1 0.748, paired bootstrap difference +0.056 [0.032, 0.082]. The classifier scored 0.818 on the same posts; v2 was not significantly different from it (-0.014 [-0.042, 0.014]).

**eval_v1 (1,907 posts), run once** (`results/runs/20261219-171959_agent_v2.json`):

| | agent v1 | agent v2 | classifier |
|---|---|---|---|
| macro F1 [95% CI] | 0.768 [0.749, 0.785] | **0.791** [0.773, 0.807] | 0.812 [0.795, 0.828] |
| toxic / harassment / spam / ok F1 | 0.60 / 0.70 / 0.97 / 0.80 | 0.64 / 0.71 / 0.97 / 0.84 | 0.67 / 0.75 / 0.97 / 0.85 |
| p50 / p95 latency | 6.64 s / 8.84 s | 7.77 s / 10.41 s | 7.2 ms / 8.5 ms |
| tokens per post (in + out) | 5,382 + 294 | 7,038 + 287 | 0 |
| local energy $/1k (estimate) | 0.0129 | 0.0146 | 0.0001 |
| hosted reference $/1k | 0.68 | 0.85 | 0 |

- **v2 minus v1: +0.023 macro F1 [0.012, 0.034]** (paired bootstrap on the same posts). The fixes help, and the gain is real.
- **Classifier minus v2: +0.021 [0.008, 0.033].** The classifier is still significantly better on eval_v1.
- **Where the gain came from:** toxic posts called ok fell from 61 to 30, harassment called ok from 28 to 8, and toxic recall rose from 0.58 to 0.65. Toxic and harassment are still confused with each other (149 and 116 posts), which is the label convention again: the blind check found the same kind of disagreement with gold.
- **Slices, v2 vs v1:** main 0.79 vs 0.76, obfuscated 0.83 vs 0.80, stealth spam 0.57 vs 0.52, quoted abuse 0.69 vs 0.69, sarcasm 0.89 vs 0.91, reclaimed terms 0.31 vs 0.34, **identity mentions without abuse 0.63 vs 0.74 (worse)**. The "a slur at a group is always aimed at people" rule and neighbours from abusive training posts that mention the same groups push some neutral identity posts towards a flag. This is the regression to watch if v2 ships.
- **Cost:** about 30% more input tokens (the neighbours' snippets and the longer prompt) and 1.1 s more p50 latency.
- **The required-tool rule did not work as designed:** llama-server (b13468) with the Qwen3 chat template accepts `tool_choice: "required"` but does not enforce it (GUIDE T12). The fallback is client-side: when v2 answers round 0 without a tool call, the harness runs every tool and hands the results to the model before it decides (`agent:auto_evidence`, 96 of 1,907 posts).

**As a cascade fallback** (`results/sweep.csv`, offline from the full runs, calibrated confidence): no threshold beats the classifier alone (0.812). v2 degrades more slowly than v1 as more posts escalate (0.795 vs 0.782 at threshold 0.9, 52% escalated), but sending a post to the agent still lowers expected accuracy at every threshold. See GUIDE step 3.3.

