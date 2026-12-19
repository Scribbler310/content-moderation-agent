# content-moderation-agent

> **Content warning:** this repository contains, and its results quote, short examples of toxic, harassing and abusive text taken from public research datasets. They are there only to evaluate moderation systems.

An LLM agent that labels social media and forum posts as **toxic**, **harassment**, **spam** or **ok**, compared against a fine-tuned small classifier and a plain prompt. The core of the project is the evaluation: a frozen, versioned eval set; one harness that scores every pipeline the same way (per-label precision, recall and F1, latency, tokens and cost per 1,000 posts); a classifier-then-agent cascade; an error analysis; and a CI check that fails a pull request when quality drops. Everything runs locally on a consumer AMD GPU (Radeon RX 9070 XT, 16 GB). No cloud, $0 budget.

**Status:** Phase 2 done (LLM pipelines, agent with tools, decision models, eval harness with cost and latency). Phase 3 (calibration, cascade sweep, error analysis, CI gate) next. No paid API is used anywhere. Decisions: [docs/DECISIONS.md](docs/DECISIONS.md).

## Architecture (planned API in Phase 4)

```mermaid
flowchart LR
    post[Post] --> api[FastAPI /moderate]
    api --> clf[Fine-tuned DeBERTa-v3-small<br/>GPU]
    clf -->|confident| out[Label + reason]
    clf -->|uncertain| agent[LLM agent<br/>policy + tools]
    agent --> tools[Keyword / obfuscation matcher<br/>offline URL checker<br/>classifier score]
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

### Scores on a spectrum (eval_scores_v1, 800 posts with rater fractions)

Every pipeline also returns an abuse score from 0 to 1. On posts where human raters disagreed, the fine-tuned models rank best (Spearman 0.53 on borderline posts) but are overconfident: 66% of borderline posts get a score near 0 or 1. The d3:4b decision model's probability is the best calibrated (ECE 0.11 vs 0.41), while LLM self-reported scores are inflated. Full tables: [results/baselines.md](results/baselines.md).

## Reproduce

Step by step, including commands that failed: [docs/GUIDE.md](docs/GUIDE.md).
