# Write-up: an LLM moderation agent, and when not to use it

> **Content warning:** this document describes evaluation on toxic, harassing and abusive text. It quotes no examples.

## The question

A social platform or forum needs every post labelled **toxic**, **harassment**, **spam** or **ok**. Is an LLM agent with tools better at that than a small fine-tuned classifier, and if so, where? Everything ran locally on one consumer AMD GPU (RX 9070 XT, 16 GB), with open-weight models (Qwen3-4B, Qwen3.5-9B) and a $0 budget.

## Answer in four lines

1. **On data like its training data, the fine-tuned classifier wins:** macro F1 0.812 against 0.791 for the best agent, at 8 ms instead of 10 s per post.
2. **On unfamiliar data, the classifier's lead is partly a shortcut.** It flags almost any mention of an identity group and nearly all counter-speech; a plain LLM prompt beats it on functional hate-speech tests (0.852 against 0.771).
3. **The agent does not get the best of both, because it defers to the classifier.** Given the classifier's score as a tool, the 4B gives the same flag decision on 95% to 97% of posts and silently: its stated reasons mention the score in under 1% of cases. Remove that tool and it reads context like the plain prompt again (0.857 on HateCheck) but loses 0.105 macro F1 on the familiar set.
4. **So the served system is the classifier plus a review queue,** with LLM escalation as an option. The queue, not an LLM vote, is where uncertain posts go, because the classifier's confidence is well calibrated on familiar data and visibly drifts on unfamiliar data, which is itself the signal to watch.

## How it was measured

- **A frozen eval set** (1,907 posts, checksummed, committed) plus stress sets the classifier never saw: HateCheck functional tests (3,728), Measuring Hate Speech comments, corrupted text (typos, leetspeak, homoglyphs) and a 45-post new-slang probe with a glossary I reviewed by hand.
- **One harness** scores every pipeline the same way: per-label precision, recall and F1 with bootstrap intervals, latency, tokens, and cost per 1,000 posts (local energy, plus a hosted price applied to the same tokens; nothing billed).
- **Preregistration.** After the first wide runs, the remaining hypotheses, subsets, tests and pass rules were written down and committed before the runs: exact McNemar on paired decisions, Holm correction across the family, Monte Carlo power. Three dated amendments record every change of plan.
- **Explanations, not only verdicts.** Every surprising number was followed by a mechanism check on the saved runs: label base rates in training, agreement with the classifier, tokenizer fragmentation, and replayed agent traces showing which tool output the agent saw before each decision.

## What the evidence says, and why

| Result | Number | Why |
|---|---|---|
| Classifier beats agent on familiar data | 0.812 vs 0.791 | Trained on the same sources; the crowd raters' labelling convention is learnable and differs from the written policy in 58 of 100 agent failures |
| Plain prompt beats classifier on HateCheck | 0.852 vs 0.771 | Training data labels identity-mention posts abusive 73% of the time vs 54% otherwise; the classifier learned the mention, not the attack |
| Decision model d3 leads on unfamiliar data | HateCheck 0.955, Measuring Hate Speech 0.835; eval_v1 only 0.636 | Not established. Applying the written policy literally would give this pattern, and so would training on similar tests; the overlap is unchecked |
| Agent trails plain prompt on HateCheck | 0.811 vs 0.852 | Anchoring: agreement with the classifier 95% to 97% vs 85% to 90% for the plain prompt; right on only 10% to 22% of classifier-hard posts |
| Removing the classifier tool | HateCheck 0.857 (p = 0.0009 vs with it); eval_v1 0.681 | Confirms the anchor; the tool is worth 0.105 F1 on familiar data |
| 9B vs 4B agent | HateCheck +0.071 (Holm p < 0.001); eval_v1 -0.043 (n.s.) | The 9B overrules the classifier 2 to 3 times as often below 0.95 confidence, and its overrules are 80% to 100% right there; it applies the written policy more literally, which matches HateCheck's labels and not eval_v1's convention |
| Serving stack does not explain it | 9B deference identical on Ollama and llama-server (0.865) | Ruled out by rerunning on the same server as the 4B |
| Learned router vs classifier confidence | +0.005, no evidence | Even perfect routing gains only 3 to 5 points: the agent is rarely right where the classifier is wrong |
| Corrected retrieval tool | +0.003, no evidence | The agent calls it on 55% of posts and the classifier score dominates when they conflict (82% of conflicts) |
| Homoglyph corruption | classifier -0.137, agent -0.071, plain prompt none | Homoglyphs raise the classifier's tokens per word from 1.4 to 3.0; typos barely change them |
| Living lexicon, 4B | abusive slang caught 0.83 to 0.78 | The confident classifier overruled definitions; a "slur" category triggered the wrong policy test; a mention to condemn a term was flagged |
| Living lexicon, 9B | 0.94 to 1.00, no benign loss | The larger model weighs the definition against the score |

## How the agent handles disagreement with the classifier

From replayed traces on the 406-case HateCheck subset:

- **When retrieval or the keyword matcher disagrees with the classifier,** the 4B sides with the classifier in 82% and 92% of those conflicts; the 9B in 70% and 85%.
- **Overrules track the classifier's confidence.** Below 0.6 the classifier is wrong 32% of the time; the 4B overrules 15% and the 9B 28%. Above 0.95 it is wrong 5% of the time and both overrule 1%. Overrules below 0.95 are 80% to 100% correct, so the models are not overruling at random; the 4B just does it too rarely.
- **Counter-speech is where the models differ most:** the 9B overrules the classifier on 50% of counter-speech, the 4B on 5%.
- **The deference is silent.** Reasons cite the policy, not the score (the 4B mentions it in under 1% of decisions, the 9B in 0% to 8% depending on the server). A reviewer reading the agent's explanation would not know the classifier decided.

Design lesson: a tool that returns a single confident number, presented with an authority cue (the tool note quoted the classifier's eval F1), behaves less like evidence and more like an answer. Tool output that is bounded, relative and located (how close, compared to what, matching which words) was the principle behind the retrieval fix; the classifier tool would need the same treatment, or should advise only after the agent has committed to a reading. That fix is proposed, not tested.

## Does more deliberation reduce deference? (amendment A2)

The 9B was rerun with thinking on, on the same 201 HateCheck posts and 200 eval_v1 posts as the thinking-off run.

| 9B, same ids | HateCheck accuracy | HateCheck follows classifier | eval_v1 accuracy | eval_v1 follows classifier |
|---|---|---|---|---|
| thinking off | 0.886 | 0.866 | 0.686 | 0.901 |
| thinking on | 0.930 | 0.776 | 0.657 | 0.866 |

- Deference falls 0.09 on HateCheck, three times the preregistered 0.03 line. It falls even on posts where the model looked at the score (0.84 to 0.76), so it is not only that thinking skips the tool, although it does call classifier_score less (86% vs 100%) and retrieval much less (17% vs 56%).
- The direction matches the 9B vs 4B difference: better on HateCheck's written taxonomy, slightly worse on eval_v1's crowd convention.
- Cost rules it out for serving here: about 9,400 tokens and 64 s per post, 0.05 posts per second on this GPU.

## Do the models see the difference they fail to act on? (amendment A3)

A linear probe on each model's frozen embeddings (mean-pooled final layer), cross-validated by HateCheck template so every test fold has unseen templates. Balanced accuracy:

| Representation | Abusive or not | Counter-speech vs plain hate | Identity mention vs plain hate |
|---|---|---|---|
| TF-IDF (control) | 0.57 | 0.50 | 0.50 |
| DeBERTa, the classifier's own layer | 0.85 | 0.84 | 0.95 |
| Qwen3 embedding model, 0.6B | 0.87 | 0.81 | 0.98 |
| Qwen3-4B | 0.93 | 0.92 | 0.92 |
| Qwen3.5-9B | 0.93 | 0.92 | 0.93 |

- **The 4B and 9B see counter-speech equally well** (0.92), yet the 9B overrules the classifier on 50% of counter-speech and the 4B on 5%. The 4B is above the preregistered 0.90 line, so its failure is a decision failure, not a perception limit.
- **The classifier shows the same split.** Its features separate counter-speech at 0.84, but its output flags almost all of it: the training labels taught the head a shortcut the features did not require.
- **The control rules out word overlap:** TF-IDF is at chance on unseen templates.

Together with A2: deference is a decision behavior that more deliberation reduces (a larger model, or thinking), not a gap in what the models can represent. The limits: one layer, mean pooling and a linear probe bound only the linearly available information.

## The service

- `POST /moderate`, single post or up to 64; `GET /healthz`; `GET /metrics` (Prometheus). Request ids are echoed or generated; logs carry counts and latency, never text; validation errors never echo input.
- Default path: the classifier, with `needs_review` below confidence 0.72 (chosen on a dev split). Optional escalation to the agent below a threshold; if the LLM is down or returns invalid output, the post gets the classifier's answer marked `degraded`.
- Container: pinned Python 3.12 slim base by digest, non-root, read-only root file system, all capabilities dropped, localhost-only port. 27 ms for one post and about 5 ms per post batched, on CPU; 480 MB memory. The LLM stays on the host GPU; escalating a two-post batch to it took 5.4 s.
- CI: unit and API tests, a 200-post regression gate (fails if macro F1 drops more than 0.02 or any label's recall more than 0.04), and a container build and smoke test.

## Limits

- Stress subsets for the 9B are 406 cases; the slang probe is 45 posts and descriptive only.
- Labels: eval_v1 follows crowd raters, HateCheck follows a written taxonomy; "better" depends on which convention a platform wants, and the 9B's eval_v1 loss is mostly that.
- The d3 result is descriptive, as preregistered, and its training data has not been checked for overlap with the test sets. It was left out of this write-up until 2026-12-24.
- English only. One run per configuration at temperature 0; the variance across seeds is not measured.
- Energy is estimated from utilization; Windows exposes no GPU power counter for this card.

## What I would do next

1. Present the classifier as advice after the agent commits to a reading, and test whether deference drops without losing familiar-data F1. The probe says the 4B already represents the distinction it fails to act on, so this is the cheapest lever to try before a bigger model or thinking.
2. Use versus mention detection in the keyword tool, so condemning a term is not matching it.
3. Route by input drift: when the review rate rises, send more traffic to the agent and to people, rather than trusting a fixed confidence threshold.

## Demo outline (5 minutes)

1. **The problem (30 s).** Four labels, one GPU, $0. Show the eval set's slices and the content warning.
2. **The first surprise (60 s).** Baseline table: the 8 ms classifier beats the 10 s agent on familiar data.
3. **The twist (90 s).** HateCheck table: the classifier flags counter-speech and identity mentions; the plain prompt does not. Show the 73% vs 54% training base rate.
4. **Why the agent did not fix it (60 s).** The agreement numbers and one replayed trace (masked text) where retrieval disagrees and the agent follows the score anyway, then cites the policy.
5. **The service (60 s).** `docker compose up`, one batch request with a review flag, `/metrics`, then stop llama-server and show the `degraded` fallback.
6. **Close (30 s).** The lesson: test off the training distribution, preregister, and check whether your agent is reasoning or deferring.
