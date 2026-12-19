### Moderation eval gate: FAILED

200-post stratified subset of eval_v1, commit `bc911d0`. Margins: macro F1 0.02, per-label recall 0.04.

| Pipeline | mode | macro F1 (baseline) | toxic recall | harassment recall | spam recall | ok recall |
|---|---|---|---|---|---|---|
| classifier | real (CPU) | 0.661 (0.827) | 0.50 | 0.48 | 0.82 | 0.82 |
| plain | replayed LLM cache | 0.634 (0.634) | 0.64 | 0.48 | 0.98 | 0.44 |
| agent_v2 | replayed LLM cache | 0.817 (0.817) | 0.78 | 0.80 | 0.94 | 0.74 |
| decision-d3 | replayed LLM cache | 0.603 (0.603) | 0.42 | 0.28 | 0.94 | 0.84 |

**Failures:**
- classifier: macro F1 0.661 < baseline 0.827 - 0.02
- classifier: toxic recall 0.500 < baseline 0.780 - 0.04
- classifier: harassment recall 0.480 < baseline 0.760 - 0.04
- classifier: spam recall 0.820 < baseline 0.940 - 0.04

