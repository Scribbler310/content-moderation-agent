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

AGENT_V2_RESULTS
