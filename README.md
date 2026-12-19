# content-moderation-agent

> **Content warning:** this repository contains, and its results quote, short examples of toxic, harassing and abusive text taken from public research datasets. They are there only to evaluate moderation systems.

An LLM agent that labels social media and forum posts as **toxic**, **harassment**, **spam** or **ok**, compared against a fine-tuned small classifier and a plain prompt. The core of the project is the evaluation: a frozen, versioned eval set; one harness that scores every pipeline the same way (per-label precision, recall and F1, latency, tokens and cost per 1,000 posts); a classifier-then-agent cascade; an error analysis; and a CI check that fails a pull request when quality drops. Everything runs locally on a consumer AMD GPU (Radeon RX 9070 XT, 16 GB). No cloud, $0 budget.

**Status:** Phase 1 done (data, policy, frozen eval sets, classifier baselines). Phase 2 (LLM agent and eval harness) next. Decisions: [docs/DECISIONS.md](docs/DECISIONS.md).

## Planned architecture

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

Classifiers were fine-tuned on the RX 9070 XT with AMD's ROCm PyTorch on native Windows, with decision thresholds tuned on dev. The LLM plain prompt, the agent and the cascade come in Phases 2 and 3.

### Scores on a spectrum (eval_scores_v1, 800 posts with rater fractions)

Every pipeline also returns an abuse score from 0 to 1. On posts where human raters disagreed, the fine-tuned models rank well (Spearman 0.53 on borderline posts) but are overconfident: 66% of borderline posts get a score near 0 or 1. Full tables: [results/baselines.md](results/baselines.md).

## Reproduce

Step by step, including commands that failed: [docs/GUIDE.md](docs/GUIDE.md).
