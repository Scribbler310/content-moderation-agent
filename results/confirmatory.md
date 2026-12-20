# Confirmatory results (preregistered)

Exact McNemar on per-post correctness, Holm-corrected. Diff = challenger minus reference accuracy.

| Hypothesis | Posts | n | Challenger | Reference | Diff [95% CI] | p | p (Holm) | Power | n for 80% | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| H-R1 | eval_v1 (all) | 1907 | router@20% 0.796 | confidence_rule@20% 0.791 | +0.005 [-0.004, +0.014] | 0.3800 | 0.7600 | 0.14 | 22884 | no evidence of a difference |
| H-M1 | eval_v1_400 | 400 | agent_v2@qwen3.5:9b 0.743 | agent_v2 (qwen3-4b) 0.785 | -0.043 [-0.077, -0.007] | 0.0270 | 0.1080 | 0.61 | 800 | no evidence of a difference |
| H-M2 | hatecheck_406 | 406 | agent_v2@qwen3.5:9b 0.887 | agent_v2 (qwen3-4b) 0.815 | +0.071 [+0.044, +0.101] | 0.0000 | 0.0000 | 1.00 | 406 | difference: challenger better |
| H-T1 (post hoc) | hatecheck_406 | 406 | agent_v2 without similar_examples 0.796 | agent_v2 0.815 | -0.020 [-0.037, -0.005] | 0.0386 | 0.1157 | 0.56 | 812 | no evidence of a difference |
| H-T2 (post hoc) | hatecheck_406 | 406 | agent_v2 with corrected similar_examples 0.818 | agent_v2 0.815 | +0.003 [+0.000, +0.007] | 1.0000 | 1.0000 | 0.00 | 3248 | no evidence of a difference |
