# content-moderation-agent

[![eval gate](https://github.com/OWNER/content-moderation-agent/actions/workflows/eval-gate.yml/badge.svg)](https://github.com/OWNER/content-moderation-agent/actions/workflows/eval-gate.yml)
<!-- replace OWNER once the repository has a GitHub remote -->

> **Content warning:** this repository contains, and its results quote, short examples of toxic, harassing and abusive text taken from public research datasets. They are there only to evaluate moderation systems.

An LLM agent that labels social media and forum posts as **toxic**, **harassment**, **spam** or **ok**, compared against a fine-tuned small classifier and a plain prompt. The core of the project is the evaluation: a frozen, versioned eval set; one harness that scores every pipeline the same way (per-label precision, recall and F1, latency, tokens and cost per 1,000 posts); a classifier-then-agent cascade; an error analysis; and a CI check that fails a pull request when quality drops. Everything runs locally on a consumer AMD GPU (Radeon RX 9070 XT, 16 GB). No cloud, $0 budget.

**Status:** Phase 3 and its extension (3b) done: wider tests on unfamiliar data, corruptions and new slang; a router; a living lexicon; preregistered statistics. Phase 4 (API and container) next. No paid API is used anywhere. Decisions: [docs/DECISIONS.md](docs/DECISIONS.md).

## Architecture (planned API in Phase 4)

```mermaid
flowchart LR
    post[Post] --> api[FastAPI /moderate]
    api --> clf[Fine-tuned DeBERTa-v3-small<br/>GPU]
    clf -->|default, or confident| out[Label + reason]
    clf -->|optional cascade: uncertain| agent[LLM agent<br/>policy + tools]
    agent --> tools[Keyword / obfuscation matcher<br/>+ living lexicon, human-approved<br/>offline URL checker<br/>classifier score<br/>similar training examples]
    agent -->|JSON schema| llm[llama-server<br/>Qwen3-4B Q4_K_M, GPU]
    agent --> out
    eval[Eval harness<br/>eval_v1, frozen] -.scores.-> clf
    eval -.scores.-> agent
    ci[GitHub Actions gate<br/>classifier + replayed LLM cache] -.-> eval
```

## Results

### Baselines on eval_v1 (1,907 posts, frozen)

| Pipeline | macro F1 [95% CI] | toxic F1 | harassment F1 | spam F1 | ok F1 | p50 latency per post |
|---|---|---|---|---|---|---|
| TF-IDF + logistic regression | 0.755 [0.737, 0.773] | 0.61 | 0.66 | 0.95 | 0.79 | 0.2 ms (CPU, batched) |
| DistilBERT, fine-tuned | 0.792 [0.775, 0.809] | 0.67 | 0.72 | 0.95 | 0.84 | 5.0 ms (GPU) |
| **DeBERTa-v3-small, fine-tuned** | **0.812** [0.795, 0.828] | 0.67 | 0.75 | 0.97 | 0.85 | 7.8 ms (GPU) |

Classifiers were fine-tuned on the RX 9070 XT with AMD's ROCm PyTorch on native Windows, with decision thresholds tuned on dev.

### All pipelines on eval_v1 (Phase 2, first runs)

| Pipeline | macro F1 [95% CI] | p50 / p95 latency | local energy $/1k posts | hosted reference $/1k |
|---|---|---|---|---|
| **DeBERTa-v3-small classifier** | **0.812** [0.795, 0.828] | 7.2 ms / 8.5 ms | 0.0001 | 0 |
| Plain prompt, Qwen3-4B | 0.644 [0.624, 0.664] | 1.81 s / 2.29 s | 0.0035 | 0.21 |
| Agent, Qwen3-4B + 3 tools | 0.768 [0.749, 0.785] | 6.64 s / 8.84 s | 0.0129 | 0.68 |
| Cascade (classifier, agent below 0.9) | 0.789 [0.771, 0.805] | 8.8 ms / 8.35 s | 0.0054 | 0.27 |
| Decision model d3:4b | 0.636 [0.617, 0.654] | 0.57 s / 0.67 s | 0.0030 | 0.08 |
| Decision model tev1:4b | 0.548 [0.530, 0.564] | 0.51 s / 0.54 s | 0.0026 | 0.08 |

Local energy is estimated from GPU utilization, CPU package power and a dated Texas electricity rate (no GPU power counter exists on Windows). The hosted column applies a small hosted model's public price to the same token counts; nothing was billed. The first finding: tools lift the 4B LLM from 0.64 to 0.77, but the fine-tuned classifier still wins, and the uncalibrated cascade sends posts to the agent that it gets wrong more often than the classifier. Full analysis: [GUIDE step 2.5](docs/GUIDE.md#25-first-full-runs).

### Phase 3: what changed the numbers

| Pipeline on eval_v1 | macro F1 [95% CI] | p95 latency | local energy $/1k |
|---|---|---|---|
| **DeBERTa-v3-small classifier** | **0.812** [0.795, 0.828] | 8.5 ms | 0.0001 |
| Agent v2 (targeting rules + similar-examples tool) | 0.791 [0.773, 0.807] | 10.4 s | 0.0146 |
| Agent v1 | 0.768 [0.749, 0.785] | 8.8 s | 0.0129 |
| Cascade, classifier then agent v2 below calibrated 0.5 (9% escalated) | 0.804 | 8.2 s | 0.0014 |

- **Overfitting:** mild, and mostly in calibration rather than labels. Dev loss rises after epoch 2 while dev F1 peaks at epoch 4. Temperature scaling (T = 1.55) cuts the classifier's confidence error (ECE) from 0.077 to 0.020 without changing a label.
- **Error analysis:** of 100 agent failures, 58 were posts whose gold label disagrees with the written policy. The eval labels follow the crowd raters' convention, and a blind audit agreed with them only 38% of the time. Fixing the agent's targeting rules and giving it similar labelled examples gained +0.023 [0.012, 0.034].
- **Cascade:** with calibrated confidence, no threshold beats the classifier alone, so the classifier is the default.
- **CI gate:** every push scores a 200-post subset. The classifier runs for real on CPU and the LLM pipelines replay a committed cache. The gate fails when macro F1 drops more than 0.02 or any label's recall more than 0.04. It was proven on a throwaway branch: a classifier truncation and an unrefreshed prompt edit both failed it.

Details: [docs/ERROR_ANALYSIS.md](docs/ERROR_ANALYSIS.md), [GUIDE Phase 3](docs/GUIDE.md#phase-3-compare-error-analysis-ci-gate), plots in `results/sweep_f1_vs_cost.png` and `results/sweep_f1_vs_p95.png`.

### Phase 3b: does the classifier still win on unfamiliar data?

The classifier was trained on the same sources as eval_v1, so its lead could be familiarity rather than skill. Phase 3b tests posts none of the models saw (functional hate-speech tests, and comments from other platforms), corrupted text, and new slang. The tests and their pass rules were preregistered ([docs/PREREGISTRATION.md](docs/PREREGISTRATION.md)) before the remaining runs.

| Test (flag accuracy unless noted) | Classifier | Plain prompt (4B) | Agent v2 (4B) | Agent v2 (9B) |
|---|---|---|---|---|
| HateCheck, 3,728 functional tests | 0.771 | **0.852** | 0.811 | 0.887 (406-case subset) |
|   counter-speech left alone | 1% | **22%** | 7% | |
|   neutral identity mentions left alone | 22% | **74%** | 63% | |
| Measuring Hate Speech, balanced accuracy | 0.718 | 0.702 | **0.728** | |
| Homoglyphs (strength 1), macro F1 drop from clean | 0.137 | none | 0.071 | |
| New slang (45-post probe): abusive caught / benign left alone | 0.67 / 0.85 | 0.89 / 0.74 | 0.83 / 0.93 | 0.94 / 0.96 |

What it shows:

- **The classifier learned a shortcut.** In its training data, posts mentioning an identity group are labelled abusive 73% of the time against 54% for other posts, and on HateCheck it flags almost any identity mention and nearly all counter-speech. Its calibration does not transfer either: at the confidence where it is 91% right on eval_v1, it is 82% right on HateCheck, with 10% confident wrong answers.
- **LLMs read context better off familiar data,** and resist corrupted text better: homoglyphs triple the classifier's tokens per word (1.4 to 3.0), typos barely change them.
- **The agent defers to the classifier's score.** It gives the same flag decision on 95% to 97% of posts and is right on only 10% to 22% of the posts the classifier gets wrong. That is why it wins on eval_v1 and trails the plain prompt on HateCheck. Without the classifier tool (exploratory) it matches the plain prompt on HateCheck (0.857) but loses 0.105 macro F1 on eval_v1.
- **A larger model defers less.** Qwen3.5 9B is significantly better than the 4B on HateCheck (+0.071, Holm-adjusted p < 0.001) and worse on eval_v1 (-0.043, not significant after correction): it reads the written policy more literally, which matches HateCheck's labels and not eval_v1's crowd convention.
- **A learned router does not beat classifier confidence** (+0.005, no evidence of a difference) and loses to it on unfamiliar data. Even perfect routing gains only 3 to 5 points, because the agent is rarely right where the classifier is wrong.
- **Living lexicon:** new terms are discovered automatically, drafted by the LLM, and approved by a person into a data file; a definition reaches the agent only when its term appears. With the 9B agent it helped (abusive slang caught 0.94 to 1.00, no benign loss). With the 4B it did not: the confident classifier overruled definitions, and mentions of a term to condemn it were flagged. LLM drafts matched the reviewed glossary on abusive versus benign for only 7 of 12 terms, so a human approver stays in the loop.
- **Fixing a tool's output did not help here.** A corrected similar-examples tool (located, relative evidence that withholds its vote when weak) changed 5 labels in 406: the agent calls it on only 55% of posts, and the classifier score, not retrieval, is the anchor.

Statistics: [results/confirmatory.md](results/confirmatory.md). Reasons behind each result: [DECISIONS D3.7 to D3.14](docs/DECISIONS.md), [results/mechanisms.json](results/mechanisms.json). Data sources: [docs/DATA.md](docs/DATA.md#stress-sets-phase-3b-not-frozen-eval-sets).

### Scores on a spectrum (eval_scores_v1, 800 posts with rater fractions)

Every pipeline also returns an abuse score from 0 to 1. On posts where human raters disagreed, the fine-tuned models rank best (Spearman 0.53 on borderline posts) but are overconfident: 66% of borderline posts get a score near 0 or 1. The d3:4b decision model's probability is the best calibrated (ECE 0.11 vs 0.41), while LLM self-reported scores are inflated. Full tables: [results/baselines.md](results/baselines.md).

## Reproduce

Step by step, including commands that failed: [docs/GUIDE.md](docs/GUIDE.md).

```bash
python -m eval.gate     # the CI check (200 posts, about 1 minute on CPU)
python -m eval.full     # all of eval_v1, appends results/history.csv
python -m eval.stress_report && python -m eval.confirm   # Phase 3b tables from the saved runs
```
