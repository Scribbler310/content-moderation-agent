# content-moderation-agent

> **Content warning:** this repository contains, and its results quote, short examples of toxic, harassing and abusive text taken from public research datasets. They are there only to evaluate moderation systems.

An LLM agent that labels social media and forum posts as **toxic**, **harassment**, **spam** or **ok**, compared against a fine-tuned small classifier and a plain prompt. The core of the project is the evaluation: a frozen, versioned eval set; one harness that scores every pipeline the same way (per-label precision, recall and F1, latency, tokens and cost per 1,000 posts); a classifier-then-agent cascade; an error analysis; and a CI check that fails a pull request when quality drops. Everything runs locally on a consumer AMD GPU (Radeon RX 9070 XT, 16 GB). No cloud, $0 budget.

**Status:** Phase 0 (discovery) done; waiting for approval of the proposals in [docs/DECISIONS.md](docs/DECISIONS.md).

## Planned architecture

```mermaid
flowchart LR
    post[Post] --> api[FastAPI /moderate]
    api --> clf[Fine-tuned small classifier<br/>CPU]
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

Coming in Phases 1 to 3.

## Reproduce

Step by step, including commands that failed: [docs/GUIDE.md](docs/GUIDE.md).
