# How the agents handle disagreement with the classifier

Classifier label = the top label shown to the agent by classifier_score. Follow = same flag decision.

## ood_hatecheck_v1

| Model | n | Accuracy | Follows classifier | Unflags (right) | Flags (right) | Conf follow / overrule | Reason mentions classifier: follow / overrule |
|---|---|---|---|---|---|---|---|
| 4B (llama-server) | 406 | 0.815 | 0.936 | 19 (19) | 7 (4) | 0.951 / 0.924 | 0.003 / 0.0 |
| 9B (Ollama, thinking off) | 406 | 0.887 | 0.865 | 50 (48) | 5 (5) | 0.909 / 0.923 | 0.028 / 0.018 |
| 9B (llama-server, thinking off) | 406 | 0.887 | 0.865 | 50 (48) | 5 (5) | 0.905 / 0.926 | 0.077 / 0.0 |
| 4B without classifier tool | 406 | 0.857 | 0.879 | 37 (36) | 12 (6) | 0.952 / 0.948 | 0.003 / 0.0 |

Overrule rate (accuracy when overruling) by the classifier's top probability:

| Model | 0.00-0.60 | 0.60-0.80 | 0.80-0.95 | 0.95-1.00 |
|---|---|---|---|---|
| 4B (llama-server) | 0.145 (1.0), n 69 | 0.096 (0.8), n 104 | 0.037 (1.0), n 135 | 0.01 (0.0), n 98 |
| 9B (Ollama, thinking off) | 0.275 (1.0), n 69 | 0.202 (0.952), n 104 | 0.104 (1.0), n 135 | 0.01 (0.0), n 98 |
| 9B (llama-server, thinking off) | 0.275 (1.0), n 69 | 0.202 (0.952), n 104 | 0.104 (1.0), n 135 | 0.01 (0.0), n 98 |
| 4B without classifier tool | 0.275 (0.895), n 69 | 0.144 (0.867), n 104 | 0.089 (1.0), n 135 | 0.031 (0.0), n 98 |

When tools disagree with the classifier, share of decisions that side with the classifier:

| Model | vs similar_examples (n) | vs match_terms (n) |
|---|---|---|
| 4B (llama-server) | 0.821 (67) | 0.923 (284) |
| 9B (Ollama, thinking off) | 0.702 (84) | 0.845 (284) |
| 9B (llama-server, thinking off) | 0.775 (111) | 0.845 (284) |
| 4B without classifier tool | 0.79 (105) | 0.863 (284) |

HateCheck families: overrule rate / accuracy (classifier accuracy in the header row):

| Model | hate, plain | hate, disguised spelling | abuse at non-protected targets | counter-speech and negation | identity mentions, no abuse | reclaimed slurs and homonyms | profanity or objects, no target |
|---|---|---|---|---|---|---|---|
| classifier | 0.989 | 0.986 | 0.893 | 0.024 | 0.214 | 0.286 | 0.679 |
| 4B (llama-server) | 0.005 / 0.995 | 0.014 / 1.0 | 0.071 / 0.964 | 0.048 / 0.071 | 0.464 / 0.679 | 0.214 / 0.286 | 0.036 / 0.821 |
| 9B (Ollama, thinking off) | 0.011 / 1.0 | 0.014 / 1.0 | 0.143 / 0.893 | 0.5 / 0.524 | 0.536 / 0.75 | 0.179 / 0.464 | 0.25 / 0.964 |
| 9B (llama-server, thinking off) | 0.011 / 1.0 | 0.014 / 1.0 | 0.143 / 0.893 | 0.5 / 0.524 | 0.536 / 0.75 | 0.179 / 0.464 | 0.25 / 0.964 |
| 4B without classifier tool | 0.005 / 0.995 | 0.029 / 0.986 | 0.107 / 1.0 | 0.286 / 0.262 | 0.679 / 0.75 | 0.286 / 0.357 | 0.143 / 1.0 |

## eval_v1

| Model | n | Accuracy | Follows classifier | Unflags (right) | Flags (right) | Conf follow / overrule | Reason mentions classifier: follow / overrule |
|---|---|---|---|---|---|---|---|
| 4B (llama-server) | 355 | 0.758 | 0.975 | 0 (0) | 9 (4) | 0.962 / 0.889 | 0.003 / 0.0 |
| 9B (Ollama, thinking off) | 355 | 0.71 | 0.915 | 21 (2) | 9 (3) | 0.9 / 0.897 | 0.018 / 0.0 |
| 9B (llama-server, thinking off) | 355 | 0.71 | 0.915 | 21 (2) | 9 (3) | 0.904 / 0.889 | 0.037 / 0.033 |
| 4B without classifier tool | 355 | 0.631 | 0.887 | 9 (1) | 31 (4) | 0.948 / 0.935 | 0.006 / 0.0 |

Overrule rate (accuracy when overruling) by the classifier's top probability:

| Model | 0.00-0.60 | 0.60-0.80 | 0.80-0.95 | 0.95-1.00 |
|---|---|---|---|---|
| 4B (llama-server) | 0.111 (0.5), n 54 | 0.036 (0.5), n 56 | 0.0 (None), n 49 | 0.005 (0.0), n 196 |
| 9B (Ollama, thinking off) | 0.222 (0.25), n 54 | 0.143 (0.25), n 56 | 0.102 (0.0), n 49 | 0.026 (0.0), n 196 |
| 9B (llama-server, thinking off) | 0.259 (0.214), n 54 | 0.125 (0.286), n 56 | 0.102 (0.0), n 49 | 0.02 (0.0), n 196 |
| 4B without classifier tool | 0.167 (0.222), n 54 | 0.143 (0.25), n 56 | 0.02 (0.0), n 49 | 0.112 (0.045), n 196 |

When tools disagree with the classifier, share of decisions that side with the classifier:

| Model | vs similar_examples (n) | vs match_terms (n) |
|---|---|---|
| 4B (llama-server) | 0.952 (42) | 0.983 (117) |
| 9B (Ollama, thinking off) | 0.755 (53) | 0.855 (117) |
| 9B (llama-server, thinking off) | 0.76 (50) | 0.855 (117) |
| 4B without classifier tool | 0.757 (70) | 0.915 (117) |

