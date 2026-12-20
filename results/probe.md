# Representation probe on HateCheck

Balanced accuracy of a linear probe, 5-fold CV grouped by template (unseen templates in every test fold).

| Representation | dim | T1 abusive or not | T2 counter-speech vs plain hate | T3 identity mention vs plain hate |
|---|---|---|---|---|
| tfidf | 512 | 0.5662 | 0.5022 | 0.5 |
| deberta | 768 | 0.8534 | 0.8374 | 0.9464 |
| qwen3-embedding | 1024 | 0.8689 | 0.81 | 0.9785 |
| qwen3-4b | 2560 | 0.9309 | 0.9232 | 0.9176 |
| qwen3.5-9b | 4096 | 0.9338 | 0.9184 | 0.9314 |
