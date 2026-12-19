### Moderation eval gate: passed

200-post stratified subset of eval_v1, commit `cc3fc73-dirty`. Margins: macro F1 0.02, per-label recall 0.04.

| Pipeline | mode | macro F1 (baseline) | toxic recall | harassment recall | spam recall | ok recall |
|---|---|---|---|---|---|---|
| classifier | replayed probabilities (classifier weights not available) | 0.827 (0.827) | 0.78 | 0.76 | 0.94 | 0.82 |
| plain | replayed LLM cache | 0.634 (0.634) | 0.64 | 0.48 | 0.98 | 0.44 |
| agent_v2 | replayed LLM cache | 0.817 (0.817) | 0.78 | 0.80 | 0.94 | 0.74 |
| decision-d3 | replayed LLM cache | 0.603 (0.603) | 0.42 | 0.28 | 0.94 | 0.84 |
