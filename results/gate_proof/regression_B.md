### Moderation eval gate: FAILED

200-post stratified subset of eval_v1, commit `875fb6c`. Margins: macro F1 0.02, per-label recall 0.04.

| Pipeline | mode | macro F1 (baseline) | toxic recall | harassment recall | spam recall | ok recall |
|---|---|---|---|---|---|---|
| classifier | real (CPU) | 0.827 (0.827) | 0.78 | 0.76 | 0.94 | 0.82 |
| plain | replayed LLM cache | 0.634 (0.634) | 0.64 | 0.48 | 0.98 | 0.44 |
| agent_v2 | error | cache miss: chat response not cached (key a289562ac90b); refresh the cache locally. Run `python -m eval.gate --refresh` locally and commit cache/ci. | | | | |
| decision-d3 | replayed LLM cache | 0.603 (0.603) | 0.42 | 0.28 | 0.94 | 0.84 |

**Failures:**
- agent_v2: cache miss: chat response not cached (key a289562ac90b); refresh the cache locally. Run `python -m eval.gate --refresh` locally and commit cache/ci.

