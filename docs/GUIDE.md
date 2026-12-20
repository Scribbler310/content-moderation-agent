# GUIDE: Content moderation agent with an eval harness

A lab notebook. Every step lists what was done and why, the exact commands (failed ones included), the files touched, how to verify it, and new concepts. Follow it top to bottom to redo the project by hand.

## Contents

- [Prerequisites](#prerequisites)
- [Phase 0: Discover](#phase-0-discover)
  - [0.1 Create the repo](#01-create-the-repo)
  - [0.2 System, tools and PyTorch on the GPU](#02-system-tools-and-pytorch-on-the-gpu)
  - [0.3 The serving project and local models](#03-the-serving-project-and-local-models)
  - [0.4 Datasets and proposals](#04-datasets-and-proposals)
- [Phase 1: Data, policy, eval set, baselines](#phase-1-data-policy-eval-set-baselines)
  - [1.1 Python environment](#11-python-environment)
  - [1.2 Download the datasets](#12-download-the-datasets)
  - [1.3 Map, clean, dedupe and split](#13-map-clean-dedupe-and-split)
  - [1.4 Policy and the frozen eval set](#14-policy-and-the-frozen-eval-set)
  - [1.5 Baseline 1: TF-IDF and logistic regression](#15-baseline-1-tf-idf-and-logistic-regression)
  - [1.6 PyTorch on the AMD GPU (native Windows)](#16-pytorch-on-the-amd-gpu-native-windows)
  - [1.7 Baseline 2: fine-tuned DeBERTa-v3-small](#17-baseline-2-fine-tuned-deberta-v3-small)
  - [1.8 Scores on a spectrum: eval_scores_v1](#18-scores-on-a-spectrum-eval_scores_v1)
  - [1.9 Baseline table](#19-baseline-table)
- [Phase 2: Agent and eval harness](#phase-2-agent-and-eval-harness)
  - [2.1 Start the local LLM server](#21-start-the-local-llm-server)
  - [2.2 Schema, prompts, tools and pipelines](#22-schema-prompts-tools-and-pipelines)
  - [2.3 Harness, cache and cost](#23-harness-cache-and-cost)
  - [2.4 Tests](#24-tests)
  - [2.5 First full runs](#25-first-full-runs)
- [Phase 3: Compare, error analysis, CI gate](#phase-3-compare-error-analysis-ci-gate)
  - [3.1 Overfitting check and calibration](#31-overfitting-check-and-calibration)
  - [3.2 Error analysis and agent v2](#32-error-analysis-and-agent-v2)
  - [3.3 Cascade sweep](#33-cascade-sweep)
  - [3.4 CI gate](#34-ci-gate)
  - [3.5 Proving the gate on a throwaway branch](#35-proving-the-gate-on-a-throwaway-branch)
- [Phase 3b: Wider tests, router, living lexicon](#phase-3b-wider-tests-router-living-lexicon)
  - [3b.1 Stress sets](#3b1-stress-sets)
  - [3b.2 Living lexicon and term discovery](#3b2-living-lexicon-and-term-discovery)
  - [3b.3 Stress runs](#3b3-stress-runs)
  - [3b.4 Preregistration](#3b4-preregistration)
  - [3b.5 Corrected retrieval tool](#3b5-corrected-retrieval-tool)
  - [3b.6 Abstention, audit and router](#3b6-abstention-audit-and-router)
  - [3b.7 Larger model through Ollama](#3b7-larger-model-through-ollama)
  - [3b.8 Confirmatory results and mechanisms](#3b8-confirmatory-results-and-mechanisms)
- Phase 4: API, container, write-up (not started)
- Troubleshooting (filled in as problems come up)

## Prerequisites

- Windows 11 with an AMD Radeon RX 9070 XT (16 GB) and a current Adrenalin driver. Any GPU that runs llama.cpp works for the LLM parts. The classifier also trains on CPU.
- Python 3.12 (`py -3.12`) and git. Git Bash is used for most commands below, and PowerShell where noted.
- The serving project at `C:\Users\badit\projects\llm-serving-bench`, which provides the `llama-server` binary, its ROCm libraries and the Qwen3-4B GGUF. To redo this without it, follow that project's GUIDE steps 1.1 and 2.1, or download any llama.cpp release and an instruct GGUF.
- About 30 GB of free disk for datasets, venvs and checkpoints.

## Phase 0: Discover

Read-only: look at the machine, the serving project, local models and candidate datasets, then propose choices in DECISIONS.md and stop for approval.

### 0.1 Create the repo

**What and why.** A new, separate git repo, with `.gitignore` written before anything else so datasets, weights and secrets can never be committed by accident.

**Commands** (Git Bash):

```bash
mkdir -p /c/Users/badit/projects/content-moderation-agent && cd /c/Users/badit/projects/content-moderation-agent
git init -b main
git config user.name "Scribbler310"
git config user.email "103482491+Scribbler310@users.noreply.github.com"   # repo-local GitHub noreply address
# write .gitignore (see Files), then:
git add .gitignore && git commit -m "Step 0.1: .gitignore first"
```

**Files.**

- `.gitignore`: ignores `data/raw/`, `data/processed/`, model weights (`*.safetensors`, `*.bin`, `*.gguf`, `checkpoints/`), `results/raw/`, the LLM response cache, venvs, and secrets (`.env`, tokens, keys). Two lines un-ignore what must be committed: `!data/eval/**` (the frozen eval set) and `!cache/ci/**` (the replay cache the CI gate needs).

**Verify.** `git check-ignore -v data/raw/x.parquet models/a.safetensors .env` prints a matching rule for each, and `git check-ignore data/eval/eval_v1.jsonl` prints nothing (not ignored).

**Concepts.**

- **Why the repo sits beside the serving repo, not inside it:** a repo nested inside another shows up as untracked noise in the outer one. Siblings keep both clean (DECISIONS D0.0).

### 0.2 System, tools and PyTorch on the GPU

**What and why.** Find out what the machine can do before choosing where to train and how to serve. The key question is whether PyTorch can train on the AMD GPU under native Windows.

**Commands** (PowerShell, then Git Bash):

```powershell
Get-CimInstance Win32_Processor | Select Name
Get-CimInstance Win32_VideoController | ? Name -like '*AMD*' | Select Name, DriverVersion, DriverDate
Get-PSDrive -PSProvider FileSystem
foreach ($t in 'python','uv','git','docker','podman','gh','wsl','amd-smi','rocm-smi','ollama') { Get-Command $t -ErrorAction SilentlyContinue }
```

```bash
py -0p                                   # installed Pythons
docker info --format '{{.ServerVersion}}'  # FAILED (expected): engine not running, "failed to connect to the docker API"
wsl -l -v                                # "no installed distributions"
# Is there any GPU PyTorch? Only the serving project's CPU build exists:
/c/Users/badit/projects/llm-serving-bench/.venv/Scripts/python.exe -I -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # 2.11.0+cpu False
# What does AMD publish for Windows today? (checked 2026-12-19)
curl -sL https://stable.repo.amd.com/rocm/whl-next/torch/ | grep -o 'torch-2\.15[^"<]*win_amd64\.whl' | sort -u
```

**Result.** See [inventory.md](inventory.md). In short: Windows 11 native, RX 9070 XT on driver 32.0.32029.2010, 593 GB free, Python 3.11 and 3.12, no uv, Docker Desktop installed but not running, no WSL distribution, no GPU PyTorch yet. AMD's Radeon Windows docs (ROCm 7.2.1) say "No ML training support", but AMD's newer wheel index has `torch 2.15.0+rocm10.2.0` for Windows.

**Files.** `docs/inventory.md`.

**Verify.** Re-run the commands above; the values in inventory.md should match.

**Concepts.**

- **Why "supported" is not a yes/no:** AMD's Windows PyTorch exists and is listed for this card, but training is officially unsupported in the documented release, and newer wheels are ahead of the docs. So the plan is a timeboxed try with a numerical sanity check (GPU and CPU should reach the same loss), with documented fallbacks.

### 0.3 The serving project and local models

**What and why.** This project reuses the serving project's llama.cpp build and model as its LLM backend, so it needs to know exactly how that server starts and what it serves, without changing anything there.

**Commands** (Git Bash):

```bash
S=/c/Users/badit/projects/llm-serving-bench
sed -n 1,80p $S/README.md; grep -n "^## \|^### " $S/docs/GUIDE.md $S/docs/DECISIONS.md
curl -s -m 3 http://127.0.0.1:8080/health        # no answer: nothing running
curl -s -m 3 http://127.0.0.1:11434/api/ps       # Ollama up, {"models":[]}
ollama list
ls ~/.cache/huggingface/hub ~/AI-models/gguf
```

**Result.** The serving project runs llama.cpp b13468 (ROCm build) natively on Windows, serves Qwen3-4B-Instruct-2507 at Q4_K_M on `http://127.0.0.1:8080/v1`, and has no gateway, key or rate limit. It is not running now. Local models: 16 Ollama models plus the serving project's GGUFs. Candidates are in inventory.md.

**Files.** `docs/inventory.md` (serving project and model tables).

**Verify.** `curl http://127.0.0.1:8080/health` with no server running prints nothing.

### 0.4 Datasets and proposals

**What and why.** Confirm that every dataset in the plan is public and ungated, then write down the proposed model, label scheme, training location and eval size for approval.

**Commands** (Git Bash):

```bash
for d in google/civil_comments Hate-speech-CNERG/hatexplain google/jigsaw_toxicity_pred \
         thesofakillers/jigsaw-toxic-comment-classification-challenge ucirvine/sms_spam; do
  curl -s "https://huggingface.co/api/datasets/$d" | python -c "import json,sys; j=json.load(sys.stdin); print('$d', j.get('gated'), j.get('sha','')[:10], [t for t in j['tags'] if t.startswith('license:')])"
done
```

**Result.** All are ungated. Google's Jigsaw loader needs the Kaggle files downloaded by hand, so the public mirror is proposed instead. Licenses: CC0 (Civil Comments), CC-BY-4.0 (HateXplain), CC-BY-SA-3.0 (Jigsaw text), and "unknown" on the SMS card (UCI lists CC BY 4.0).

**Files.** `docs/DECISIONS.md` (D0.0 to D0.4), `README.md` (skeleton with the content warning).

**Verify.** Every HF id above returns `gated: False`.

**Concepts.**

- **Single-label with precedence vs multi-label:** single-label forces one answer per post and resolves overlaps with a fixed order (spam > harassment > toxic > ok). Multi-label allows several labels per post and needs a threshold for each. Single-label is simpler to score, route and explain, at the cost of losing secondary labels.

**Phase 0 stop.** DECISIONS D0.1 to D0.4 were approved on 2026-12-19.

## Phase 1: Data, policy, eval set, baselines

### 1.1 Python environment

**What and why.** One venv for data work, baselines and (later) the harness. GPU training gets its own venv (step 1.6) so AMD's PyTorch build cannot break anything here.

**Versions checked on PyPI 2026-12-19:** datasets 5.2.0, pandas 3.1.2, scikit-learn 1.10.0 (needs Python >= 3.12), pyarrow 26.0.1, datasketch 2.0.0, matplotlib 3.11.2, numpy 2.5.5, huggingface-hub 2.8.0 (pulled in by datasets).

**Commands** (Git Bash, repo root):

```bash
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install --upgrade pip
.venv/Scripts/python.exe -m pip install "datasets==5.2.0" "pandas==3.1.2" "scikit-learn==1.10.0" "pyarrow==26.0.1" "datasketch==2.0.0" "matplotlib==3.11.2" "numpy==2.5.5" pytest
.venv/Scripts/python.exe -m pip check        # No broken requirements found.
```

**Files.** `.venv/` (gitignored).

**Verify.** `.venv/Scripts/python.exe -c "import sklearn, datasets; print(sklearn.__version__, datasets.__version__)"` prints `1.10.0 5.2.0`.

### 1.2 Download the datasets

**What and why.** Every source is downloaded at a pinned commit, so anyone can rebuild exactly the same data. Pinning matters because Hub datasets can change under the same name.

**Commands** (Git Bash, repo root):

```bash
# looking for a social-media spam set (better than SMS for forum posts)
curl -s "https://huggingface.co/api/datasets?search=youtube+spam&limit=8&sort=downloads"
# HateXplain on main is only a loading script, which datasets 5.x no longer runs; the Hub keeps an auto-converted parquet branch:
.venv/Scripts/python.exe -I -c "from huggingface_hub import HfApi; print(HfApi().list_repo_files('Hate-speech-CNERG/hatexplain', repo_type='dataset', revision='refs/convert/parquet'))"
.venv/Scripts/python.exe -I scripts/download_data.py
```

Output: Civil Comments 422 MB, HateXplain 2 MB, Jigsaw 134 MB, YouTube 0.4 MB, SMS 0.4 MB. All public, no sign-in.

**Files.**

- `scripts/download_data.py`: the repo id, revision and file patterns for each source. It resolves each revision to a full commit SHA and writes `data/raw/manifest.json` (commit and file sizes).
- `data/raw/` (gitignored).

**Verify.** `cat data/raw/manifest.json` lists 5 sources with 40-character commits matching docs/DATA.md.

### 1.3 Map, clean, dedupe and split

**What and why.** This step turns five differently labelled datasets into one table with four labels, removes duplicates and near-duplicates, and splits it into train, dev and test so that no text (or near-copy of a text) appears in more than one split. Leakage between splits is the most common way eval numbers end up too good.

**Commands** (Git Bash, repo root):

```bash
.venv/Scripts/python.exe -I scripts/build_dataset.py
# FAILED first run: AttributeError: 'DataFrameGroupBy' object has no attribute 'label'
#   pandas 3 drops the grouping columns inside groupby().apply(). Fix: seeded shuffle, then groupby().head(cap).
.venv/Scripts/python.exe -I scripts/build_dataset.py     # about 25 s
.venv/Scripts/python.exe -m pytest -q tests/test_data_splits.py   # 5 passed
```

**Result.** 154,706 rows after mapping, sampling and length filters; 152,290 after dedupe (204 clusters dropped for conflicting labels). Train 121,478 / dev 15,268 / test 15,544. Only 1,246 spam posts in total. Full tables are in [DATA.md](DATA.md).

**Files.**

- `scripts/build_dataset.py`: the label mapping per source (one function each), cleaning, the exact and MinHash near-duplicate clustering, and the hash-based split. Important constants: `CAP_PER_SOURCE_LABEL = 30_000`, `MAX_CHARS = 1_000`, `NEAR_DUP_THRESHOLD = 0.8`, and `TEST_FRAC` (spam 0.30, others 0.10).
- `tests/test_data_splits.py`: no exact overlap between splits, no eval row with a near-duplicate in train or dev, eval ids only in test, and the eval checksum.
- `data/processed/{train,dev,test}.parquet`, `stats.json` (gitignored).

**Verify.** `cat data/processed/stats.json` shows the `final` counts above, and the tests pass.

**Concepts.**

- **Data leakage:** information from the test set reaching training. Here the risk is the same or a nearly identical post (reposts, copy-paste spam, quoted replies) landing in both train and test, so the model is graded on text it has already memorised. Exact dedupe catches copies. Near-dupe detection catches "same post, one word changed".
- **MinHash LSH:** an estimate of Jaccard similarity (shared 3-word phrases over all 3-word phrases) using short signatures. Locality-sensitive hashing makes it a fast lookup instead of comparing every pair (about 150k x 150k).
- **Stratified split:** each split keeps the same label proportions. Here, hashing a stable id per row gives a uniform random number, and per-label cut-offs set each label's test share. It is deterministic without storing any state.

### 1.4 Policy and the frozen eval set

**What and why.** This step writes the moderation policy that defines the labels, then freezes eval_v1: a fixed set of held-out posts that every pipeline is scored on, now and later. Freezing means results from different weeks, models and prompts stay comparable.

**Commands** (Git Bash, repo root):

```bash
.venv/Scripts/python.exe -I scripts/make_eval.py
# hand check: 4 masked previews per slice, cut to 90 characters (see the snippet in GUIDE Troubleshooting T2)
# found: Jigsaw quoting artifact faking "quoted abuse", byte-order marks in YouTube text, and "sarcasm" matches that are sincere
#   -> fixed cleaning in build_dataset.py, tightened quoted_abuse, renamed the slice to sarcasm_markers, rebuilt:
.venv/Scripts/python.exe -I scripts/build_dataset.py && .venv/Scripts/python.exe -I scripts/make_eval.py
.venv/Scripts/python.exe -m pytest -q tests/test_data_splits.py   # 5 passed (18 s)
sha256sum data/eval/eval_v1.jsonl
```

**Result.** eval_v1: 1,907 posts (main 450/450/361/450, plus 196 hard cases), SHA-256 `8f6b09df...afdf`. Composition is in [data/eval/DATASHEET.md](../data/eval/DATASHEET.md).

**Files.**

- `docs/POLICY.md`: label definitions with includes, excludes and edge cases, sections P1 to P5. The agent prompt is built from it and cites these sections.
- `scripts/make_eval.py`: the slice rules (regex and keyword lists), the per-slice and per-label quotas, and the forced YouTube ok. It writes `eval_v1.jsonl`, `VERSION`, `SHA256SUMS` and `eval_v1_stats.json`.
- `data/eval/DATASHEET.md`: composition, how it was built, limits and licenses.
- `docs/DATA.md`: sources, mapping and counts.

**Verify.** `sha256sum data/eval/eval_v1.jsonl` matches `data/eval/SHA256SUMS`, and `wc -l data/eval/eval_v1.jsonl` prints 1907.

**Concepts.**

- **Frozen, versioned eval set:** never edited after release. If a label is wrong, the fix goes into eval_v2 and both are reported for a while. Editing in place would silently change every past result.
- **Hard-cases slice:** small groups of known-difficult posts, scored separately. The overall F1 can hide a model that fails every sarcastic or obfuscated post, because those are a small share of the total.
- **Balanced vs prevalence-matched eval:** a balanced set gives every label enough examples for stable per-label metrics, but it overstates precision compared with a real platform, where most posts are ok.

### 1.5 Baseline 1: TF-IDF and logistic regression

**What and why.** The cheapest reasonable classifier. It is the floor every other pipeline must beat, and it shows how much of the task is surface vocabulary. Building it also created the shared scoring code (`eval/`) that every later pipeline uses.

**Commands** (Git Bash, repo root):

```bash
printf '[tool.pytest.ini_options]\ntestpaths = ["tests"]\npythonpath = ["."]\n' >> pyproject.toml   # (full file in the repo)
.venv/Scripts/python.exe -m pytest -q                       # metric math checked against scikit-learn
.venv/Scripts/python.exe -I -m baselines.tfidf_lr           # FAILED: No module named 'baselines' (-I drops the repo from sys.path)
.venv/Scripts/python.exe -m baselines.tfidf_lr              # tries C = 1, 4, 16 on dev; about 7 minutes
# found: dev-tuned weights LOWERED eval_v1 macro F1 (0.7507 -> 0.7459); spam is 0.9% of dev but 20% of eval_v1.
#   -> tuning now optimises class-balanced dev macro F1 (DECISIONS D1.3); the two runs from the old objective were deleted
.venv/Scripts/python.exe -m baselines.tfidf_lr --C 1.0      # about 2 minutes
```

**Result** (eval_v1, 1,907 posts):

| Run | macro F1 [95% CI] | toxic | harassment | spam | ok |
|---|---|---|---|---|---|
| TF-IDF + LR, argmax | 0.751 [0.732, 0.768] | 0.604 | 0.666 | 0.940 | 0.794 |
| TF-IDF + LR, dev-tuned weights | **0.755** [0.737, 0.773] | 0.608 | 0.663 | 0.955 | 0.793 |

C = 1 was best on dev (0.744, vs 0.743 for C = 4 and 0.732 for C = 16). Tuned weights: toxic 1.0, harassment 1.0, spam 1.78, ok 0.71. Features: 447,962 (word 1-2 grams plus character 2-5 grams). Scoring takes about 0.1 ms per post in a batch on CPU.

**Files.**

- `eval/__init__.py`: `LABELS`, the fixed label order.
- `eval/metrics.py`: per-label precision, recall and F1 by hand, macro F1, accuracy, confusion matrix with an "invalid" column, percentile bootstrap CI, per-slice scores, and `balanced=True` class-balanced scoring.
- `eval/thresholds.py`: per-class probability weights tuned by coordinate search on dev.
- `eval/runs.py`: loads eval_v1 (refuses if the SHA-256 differs) and saves each run as `results/runs/<id>.json` (git commit, model, settings, metrics) plus `results/preds/<id>.jsonl` (per-post prediction and probabilities) and one row in `results/summary.csv`.
- `baselines/tfidf_lr.py`: the baseline. `models/tfidf_lr.joblib` (gitignored) holds the fitted vectorizers, model and weights.
- `tests/test_metrics.py`: our metrics equal scikit-learn's on random data, including class-balanced F1 against `sample_weight`.
- `pyproject.toml`: pytest settings, with `pythonpath = ["."]` so tests can import `eval`.

**Verify.** `tail -2 results/summary.csv` shows both runs, and the tests pass (13).

**Concepts.**

- **Macro vs micro F1:** macro averages the four per-label F1 scores, so the small spam class counts as much as ok. Micro pools every decision; for single-label tasks it equals accuracy. Macro is the headline here because missing a rare harmful label should not be hidden by the easy majority.
- **Precision-recall trade-off and thresholds:** raising a label's weight makes the model predict it more often, gaining recall at the cost of precision. The weights are a dial for that trade-off, set on dev.
- **Prior shift:** when label frequencies differ between tuning data and test data, thresholds tuned on one are wrong for the other. The fix is to tune for the target mix, here a balanced one.
- **Bootstrap confidence interval:** resample the 1,907 posts with replacement 1,000 times, recompute macro F1 each time, and take the middle 95% of the values. About +/-0.018 here, so two pipelines closer than about 0.02 are not clearly different.

### 1.6 PyTorch on the AMD GPU (native Windows)

**What and why.** Fine-tuning an encoder is about 100x faster on the GPU. AMD's Radeon docs for Windows (ROCm 7.2.1) say "No ML training support", but AMD's wheel index has newer builds. So the plan was to try them in an isolated venv and prove the numbers match the CPU before trusting them.

**Commands** (Git Bash, repo root):

```bash
py -3.12 -m venv .venv-train
.venv-train/Scripts/python.exe -m pip install --upgrade pip
# what is on AMD's index (checked 2026-12-19): torch 2.15.0+rocm10.2.0 Windows wheels for cp311-cp314
curl -sL https://stable.repo.amd.com/rocm/whl-next/torch/ | grep -o 'torch-2\.15[^"<]*win_amd64\.whl' | sort -u
# dry run first, to see what the extra pulls in. FAILED once: pip's progress output crashed on cp1252 -> set PYTHONUTF8=1
PYTHONUTF8=1 .venv-train/Scripts/python.exe -m pip install --dry-run --report report.json \
  --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple "torch[device-gfx1201]==2.15.0+rocm10.2.0"
#   -> torch, amd-torch-device-gfx1201, rocm-sdk-core/libraries/device-gfx1201 10.2.0, plus pure-Python deps
PYTHONUTF8=1 .venv-train/Scripts/python.exe -m pip install \
  --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple "torch[device-gfx1201]==2.15.0+rocm10.2.0"
.venv-train/Scripts/python.exe -m pip install "transformers==5.27.1" "accelerate==1.16.0" "numpy==2.5.5" "pandas==3.1.2" "pyarrow==26.0.1" "scikit-learn==1.10.0" sentencepiece protobuf
.venv-train/Scripts/python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# CPU vs GPU training check (40 steps). FAILED first: "DNNL does not support bf16/f16 backward" on the CPU run,
#   because transformers 5 loaded the weights in half precision -> pass dtype=torch.float32 to from_pretrained
PYTHONUTF8=1 .venv-train/Scripts/python.exe -m baselines.finetune --sanity
```

**Result.**

- `2.15.0+rocm10.2.0`, HIP 7.17, `cuda.is_available()` True, "AMD Radeon RX 9070 XT", 15.9 GiB. (PyTorch's ROCm build keeps the `cuda` name for the GPU API.)
- 4096 x 4096 matrix multiply: 25 TFLOPS FP32, 125 FP16, 117 BF16. FP32 result vs FP64: max relative error 3e-6.
- Training check (`results/sanity_deberta-v3-small.json`):

| Run | loss, first 10 steps | loss, last 10 steps | time |
|---|---|---|---|
| CPU FP32 | 1.403 | 1.158 | 793.5 s |
| GPU FP32 | 1.409 | 1.195 | 7.8 s |
| GPU FP16 autocast | 1.399 | 1.198 | 6.2 s |
| GPU BF16 autocast | 1.399 | 1.198 | 6.2 s |

All four learn at the same rate. The CPU vs GPU gap at the end is within dropout noise (the devices use different random-number streams). FP32 was chosen (DECISIONS D1.4).

**Files.** `.venv-train/` (gitignored, 4.5 GB). `baselines/finetune.py` (`--sanity` mode). `results/sanity_deberta-v3-small.json`.

**Verify.** `.venv-train/Scripts/python.exe -c "import torch; print(torch.cuda.is_available())"` prints `True`.

**Concepts.**

- **Mixed precision (autocast):** most maths runs in 16-bit floats for speed while the weights stay FP32. FP16 needs a gradient scaler to avoid underflow; BF16 has FP32's range but less precision. On this card FP32 is fast enough that the risk is not worth it.
- **Why compare against CPU:** a new GPU stack can be silently wrong (a bad kernel gives wrong numbers, not an error). Matching losses on the same data and seed is a cheap test that the maths is right.

### 1.7 Baseline 2: fine-tuned DeBERTa-v3-small

**What and why.** A small pre-trained encoder fine-tuned on our labels. It is the strong, cheap classifier that the cascade will use for confident cases. DistilBERT was trained the same way as a smaller, faster comparison.

**Commands** (Git Bash, repo root):

```bash
PYTHONUTF8=1 .venv-train/Scripts/python.exe -m baselines.finetune --model microsoft/deberta-v3-small --epochs 3 --amp none   # 25 min on the GPU
PYTHONUTF8=1 .venv-train/Scripts/python.exe -m baselines.finetune --model distilbert/distilbert-base-uncased --epochs 3 --lr 5e-5 --amp none   # 19 min
```

**Result.**

| Model | dev balanced macro F1 by epoch | eval_v1 macro F1 (argmax / dev-tuned) | train time | GPU latency p50 |
|---|---|---|---|---|
| DeBERTa-v3-small | 0.774, 0.806, 0.808 | 0.800 / **0.812** | 1,501 s | 7.8 ms |
| DistilBERT | 0.776, 0.798, 0.801 | 0.794 / 0.792 | 1,136 s | 5.0 ms |

Training ran at about 245 posts per second (DeBERTa, FP32, batch 32, length 128). The dev-tuned weights helped DeBERTa (+0.012) and left DistilBERT flat (-0.002, within noise).

**Files.**

- `baselines/finetune.py`: tokenizes in batches with dynamic padding, uses AdamW with linear warmup and decay, gradient clipping, and square-root inverse-frequency class weights in the cross-entropy. It saves a checkpoint per epoch, picks the best on class-balanced dev, tunes the decision weights, and saves the model to `models/clf_<name>/` (gitignored) with `decision_weights.json`, then scores eval_v1 once.
- `results/raw/finetune-*.log` (gitignored): training logs.

**Verify.** `grep eval_v1 results/raw/finetune-deberta-v3-small.log` shows the two lines above. `ls models/clf_deberta-v3-small` shows `model.safetensors` and `decision_weights.json`.

**Concepts.**

- **Fine-tuning an encoder:** start from a model pre-trained on huge amounts of text, add a small classification layer, and train everything for a few epochs at a low learning rate (3e-5). The pre-training supplies the language understanding; the labels teach the task.
- **Class-weighted loss:** spam has 726 training examples against 52,360 ok. Weighting the loss by about sqrt(1/frequency) makes each spam mistake cost more without letting spam dominate.
- **Checkpoint selection on dev:** the epoch is chosen by dev score, so eval_v1 stays untouched until the final measurement.

### 1.8 Scores on a spectrum: eval_scores_v1

**What and why.** Added at the user's request (DECISIONS D1.5). Moderation is not always black and white: raters disagree, and platforms want to set their own thresholds. This step freezes a second eval set that keeps Civil Comments' rater fractions, then measures whether each classifier's abuse score orders posts the way raters do and whether a score of 0.3 means about 30% of raters.

**Commands** (Git Bash, repo root):

```bash
.venv/Scripts/python.exe -I scripts/make_eval_scores.py          # 800 rows, adds a line to data/eval/SHA256SUMS
.venv/Scripts/python.exe -m pytest -q                            # checksums, disjoint from eval_v1, metric math
.venv/Scripts/python.exe -m baselines.score_eval --model tfidf
PYTHONUTF8=1 .venv-train/Scripts/python.exe -m baselines.score_eval --model models/clf_deberta-v3-small
PYTHONUTF8=1 .venv-train/Scripts/python.exe -m baselines.score_eval --model models/clf_distilbert-base-uncased
```

**Result** (abuse score = P(toxic) + P(harassment)):

| Classifier | Spearman all / borderline | anchor AUC | ECE | borderline scored near 0 or 1 |
|---|---|---|---|---|
| TF-IDF | 0.593 / 0.409 | 0.965 | 0.348 | 8% |
| DeBERTa-v3-small | **0.675 / 0.533** | **0.974** | 0.410 | 66% |
| DistilBERT | 0.650 / 0.518 | 0.959 | 0.410 | 70% |

Mean DeBERTa score by group: clear ok 0.13, then borderline bins 0.36, 0.55, 0.75 and 0.90, then clear toxic 0.94.

**Reading it.**

- **Every model ranks posts in the right order:** mean scores rise steadily across the bins. DeBERTa ranks best.
- **None is calibrated:** a post that 20 to 30% of raters found toxic gets an average DeBERTa score of 0.55. The training mix is 57% abusive, and hard labels push fine-tuned models to extremes.
- **The fine-tuned models are overconfident** on exactly the posts where raters disagreed: two thirds get a score near 0 or 1. TF-IDF hedges more (8%) but is shifted upwards.
- **Consequence for the cascade:** it must route on calibrated confidence, so calibration goes in Phase 3 before the confidence-band sweep.

**Files.**

- `scripts/make_eval_scores.py`: picks the 600 borderline and 200 anchor posts with the same cleaning as the main data, skips anything that near-duplicates train, dev, test or eval_v1, and freezes the file and its checksum.
- `data/eval/eval_scores_v1.jsonl` (committed; fields: id, text, group, toxicity, targeted, and the other attribute fractions) and `eval_scores_v1_stats.json`.
- `eval/scoring.py`: tie-aware Spearman, AUC, calibration bins with ECE and MAE, and the borderline confident rate.
- `eval/runs.py`: `frozen_sha256()` now looks up any frozen file by name.
- `baselines/score_eval.py`: scores the set with a saved classifier and writes `results/scores/<run>.json`.

**Verify.** `.venv/Scripts/python.exe -m pytest -q` passes (17), and `cat data/eval/SHA256SUMS` lists both eval files.

**Concepts.**

- **Calibration:** a model is calibrated if, among posts it scores 0.3, about 30% are actually positive (here: about 30% of raters flagged them). ECE (expected calibration error) is the average gap between predicted and observed rates across score bins, weighted by how many posts fall in each bin.
- **Spearman correlation:** the correlation of ranks rather than values. It asks only "is the order right?", so a model can rank perfectly and still be badly calibrated.
- **Soft labels:** the rater fraction itself (for example 0.3) as a target, instead of a hard 0 or 1. Training on soft labels is one fix for overconfidence (Phase 3 option).

### 1.9 Baseline table

**What and why.** This step brings every Phase 1 baseline into one report, and tests whether the differences between models are real.

**Commands** (Git Bash, repo root):

```bash
.venv/Scripts/python.exe -m eval.table tfidf_lr deberta-v3-small distilbert-base-uncased deberta-v3-small_argmax   # -> results/baselines.md (plus the score and latency tables)
# paired bootstrap (now eval.metrics.paired_bootstrap_diff)
# CPU latency of the classifiers (200 posts, batch 1, torch 8 threads)
```

**Result.** Full tables: [results/baselines.md](../results/baselines.md).

| Pipeline | macro F1 [95% CI] | toxic F1 | harassment F1 | spam F1 | ok F1 | p50 latency |
|---|---|---|---|---|---|---|
| TF-IDF + LR | 0.755 [0.737, 0.773] | 0.61 | 0.66 | 0.95 | 0.79 | 0.2 ms (CPU) |
| DistilBERT | 0.792 [0.775, 0.809] | 0.67 | 0.72 | 0.95 | 0.84 | 5.0 ms (GPU), 43 ms (CPU) |
| **DeBERTa-v3-small** | **0.812** [0.795, 0.828] | 0.67 | 0.75 | 0.97 | 0.85 | 7.8 ms (GPU), 188 ms (CPU) |

Paired differences: DeBERTa minus DistilBERT +0.019 [+0.005, +0.033]; DeBERTa minus TF-IDF +0.056 [+0.039, +0.074].

**Reading it.**

- **The hardest boundary is toxic vs harassment:** DeBERTa still mislabels 162 toxic posts as harassment. The sources disagree about "insult", so this is partly label noise (DATA.md), and it is the first suspect in the Phase 3 error analysis.
- **Spam is nearly solved (0.97), except stealth spam** (0.62 accuracy over 21 posts): spam with no link or promo words.
- **Hard slices:** DeBERTa improves on every slice except stealth spam with argmax. Reclaimed terms are the weakest (0.60): the models still react to the word.

**Concepts.**

- **Paired bootstrap:** resample the same posts for both models and look at the distribution of the difference. Each model's score varies with how easy the sample is, and pairing cancels that shared noise. That is why DeBERTa vs DistilBERT is clearly positive here even though their separate CIs overlap.

**Phase 1 stop.** Waiting for the user's "continue".

## Phase 2: Agent and eval harness

No paid API is used in this phase or anywhere else in the project. Every model runs on this PC; the "hosted" cost column is a reference price applied to token counts (DECISIONS D2.3).

### 2.1 Start the local LLM server

**What and why.** The LLM pipelines need an OpenAI-compatible server. The serving project already has a ROCm build of llama-server and the Qwen3-4B Q4_K_M weights; the brief allows starting that binary with those files from a script kept in this repo, without touching the serving repo. Port 8081 avoids the serving project's 8080.

**Commands** (PowerShell, repo root):

```powershell
.\scripts\start-llm.ps1 -Model qwen3-4b          # -Port 8081 -Slots 8 -Ctx 32768 by default; waits for /health
# check structured output and tool calling before writing any pipeline code:
curl.exe -s http://127.0.0.1:8081/v1/chat/completions -H "content-type: application/json" -d "@scratch_schema_test.json"   # returned {"label": ...} matching the schema
curl.exe -s http://127.0.0.1:8081/v1/chat/completions -H "content-type: application/json" -d "@scratch_tool_test.json"     # returned a tool_calls entry for check_links
.\scripts\stop-llm.ps1                            # stops only the PID this repo started
```

**Files.** `scripts/start-llm.ps1` (puts the serving venv's ROCm DLL folders on PATH for this process only, starts `llama-server.exe -dev ROCm0 -ngl 99 -fa on --jinja --metrics`, logs to `results/raw/`, writes a PID file), `scripts/stop-llm.ps1`.

**Verify.** `curl.exe -s http://127.0.0.1:8081/health` returns `{"status":"ok"}`.

**Concepts.**

- **Grammar-constrained decoding:** llama-server converts a JSON schema into a grammar and, at each step, only allows tokens that keep the output valid. Malformed JSON becomes impossible; values can still be wrong, which is why Pydantic still validates.
- **Slots:** `-np 8` splits the 32k context into 8 independent 4k sequences that are decoded together in one batch, so 8 concurrent requests cost far less than 8x one request.

### 2.2 Schema, prompts, tools and pipelines

**What and why.** Every pipeline returns the same `Result` (label, confidence, scores, reason, policy section, tools used, tokens, latency, retries, invalid flag), so the harness can compare them directly.

**Files.**

- `mod/schema.py`: `Verdict` (what the LLM must produce) and its explicit JSON schema; `Result`.
- `mod/prompts.py`: versioned prompts. `plain_v1` = POLICY.md + the 8 hand-picked train examples in `prompts/fewshot_v1.jsonl` (chosen from masked previews after random picks turned up label noise). `agent_v1` = policy + tool descriptions. `decision_v1` = a condensed policy for the short-context decision models. Each pipeline also records a hash of its full prompt.
- `mod/tools.py`: `match_terms` (abusive, threat, slur and spam terms, with de-obfuscation of leetspeak, spaced letters and masked letters), `check_links` (URLs, bare domains and phone numbers, with offline flags for shorteners, IP hosts, suspicious TLDs, well-known sites and promo patterns), `classifier_score`. All offline and deterministic, and none of them echoes the post back.
- `mod/llm.py`: chat client (temperature 0, seed 20261219), Ollama decision client, response cache.
- `mod/pipelines.py`: `Classifier`, `PlainPrompt`, `Agent` (at most 3 tool rounds, then a constrained final verdict), `Decision`, `Cascade` (classifier first; escalate when its top probability is under the threshold).

**Concepts.**

- **Agent loop:** the model gets the post and a list of tools; each round it either calls tools (the code runs them and appends the results) or stops. The final answer is a separate grammar-constrained call, so tool use never breaks the output format.
- **Invalid-output fallback:** one retry with a "reply with only the JSON" nudge, then the prediction is recorded as `invalid` and scored as wrong. Counting it (instead of silently guessing a label) keeps the metric honest.

### 2.3 Harness, cache and cost

**What and why.** One command runs any pipeline on a frozen eval set (or a subset) and saves everything needed to compare runs later.

**Commands** (Git Bash, repo root):

```bash
export PYTHONUTF8=1; P=.venv-train/Scripts/python.exe
$P -m eval.cli run --pipeline plain --limit 12 --workers 4        # smoke test on 12 label-stratified posts
$P -m eval.cli run --pipeline agent --limit 12 --workers 4
# FAILED (silently): the first 40-post classifier smoke run got no power samples, because PowerShell takes
#   1 to 2 s to start and the run took 0.3 s -> the sampler now waits for its first reading (Troubleshooting T8)
# the smoke runs were deleted from results/ afterwards
```

**Files.**

- `eval/cli.py`: `python -m eval.cli run --pipeline {classifier,plain,agent,decision,cascade} [--model] [--eval eval_v1|eval_scores_v1] [--subset ids.txt] [--limit N] [--workers N] [--replay] [--cache-dir]`. Runs posts in a thread pool, then saves `results/runs/<id>.json` (metrics, perf, settings, prompt hash, cost constants, git commit), `results/preds/<id>.jsonl` (one line per post with label, prediction, scores, path, tools, reason, latency) and a row in `results/summary.csv`. On `eval_scores_v1` it writes `results/scores/<id>.json` with the spectrum metrics.
- `eval/cost.py`: `PowerSampler` (a child PowerShell reads the GPU Engine compute utilization and the RAPL CPU package power once a second), local energy cost and hosted reference cost per 1,000 posts.
- `scripts/run_phase2.sh`: the full Phase 2 run list.

**Cost constants** (all in `eval/cost.py`, sources in DECISIONS D2.3): electricity $0.1591/kWh (Texas residential average, August 2026, EIA Electric Power Monthly 5.6.B, checked 2026-12-19); GPU 304 W board power (AMD, checked 2026-12-19) and 15 W idle (assumption); 30 W rest of system (assumption); PSU 90% efficient (80 Plus Gold); hosted reference Claude Haiku 5.5 at $0.10 / $0.50 per million input / output tokens (Anthropic pricing table cached 2026-11-03, checked 2026-12-19). **Blocker recorded:** no GPU power counter exists on native Windows, so GPU power is estimated from utilization.

**Concepts.**

- **Response cache:** the key is a SHA-256 of the full request body. Same prompt, model and settings means the same key, so reruns are free and exact; any change is a miss. CI (Phase 3) will replay committed cache entries instead of running an LLM.
- **Cost per 1,000 posts from wall time:** energy is the average wall power times the whole run's duration, divided by the posts processed. Concurrency therefore lowers cost per post, as it would in production.

### 2.4 Tests

**Commands.**

```bash
PYTHONUTF8=1 .venv-train/Scripts/python.exe -m pytest -q
```

**Files.** `tests/test_agent_parts.py` (18 tests): the Verdict schema accepts valid and rejects out-of-range or unknown values; the JSON schema matches the Pydantic fields and is flat; `match_terms` finds plain and obfuscated terms and stays quiet on clean text; `check_links` flags shorteners, suspicious TLDs, phone numbers and well-known sites; tools never echo the post; the cache hits on an identical request, misses on any change, ignores key order and raises in replay mode; invalid JSON is retried once and then counted as invalid; the cost formulas. HTTP is mocked with `httpx.MockTransport`, so no server is needed.

**Verify.** 35 tests pass (17 from Phase 1, 18 new).

### 2.5 First full runs

**What and why.** Every pipeline on all 1,907 posts of eval_v1 and the LLM pipelines on the 800 posts of eval_scores_v1, with fresh (uncached) calls so latency and energy are real.

**Commands** (Git Bash, repo root):

```bash
bash scripts/run_phase2.sh > results/raw/phase2_runs.log 2>&1     # classifier, plain, agent, cascade, then scores (about 60 min)
# llama-server and Ollama would compete for the GPU, so the decision models ran after stopping llama-server:
powershell -File scripts/stop-llm.ps1
for m in d3:4b tev1:4b; do
  $P -m eval.cli run --pipeline decision --model $m --workers 4
  $P -m eval.cli run --pipeline decision --model $m --eval eval_scores_v1 --workers 4
done
```

**Result on eval_v1** (1,907 posts; latency is per post, client side, with the stated concurrency; cost per 1,000 posts):

| Pipeline | macro F1 [95% CI] | toxic | harassment | spam | ok | invalid | p50 / p95 latency | tokens per post (in + out) | local energy $/1k | hosted reference $/1k |
|---|---|---|---|---|---|---|---|---|---|---|
| Classifier (DeBERTa-v3-small, GPU) | 0.812 [0.795, 0.828] | 0.67 | 0.75 | 0.97 | 0.85 | 0.0% | 7.2 ms / 8.5 ms | 0 | 0.0001 | 0.000 |
| Plain prompt (Qwen3-4B) | 0.644 [0.624, 0.664] | 0.46 | 0.50 | 0.94 | 0.67 | 0.0% | 1.81 s / 2.29 s | 1506 + 110 | 0.0035 | 0.206 |
| Agent (Qwen3-4B + 3 tools) | 0.768 [0.749, 0.785] | 0.60 | 0.70 | 0.97 | 0.80 | 0.0% | 6.64 s / 8.84 s | 5382 + 294 | 0.0129 | 0.685 |
| Cascade: classifier, then agent below 0.9 | 0.789 [0.771, 0.805] | 0.62 | 0.73 | 0.97 | 0.84 | 0.0% | 8.8 ms / 8.35 s | 2146 + 121 | 0.0054 | 0.275 |
| Decision model d3:4b (Ollama) | 0.636 [0.617, 0.654] | 0.43 | 0.43 | 0.97 | 0.71 | 0.0% | 570 ms / 672 ms | 758 + 0 | 0.0030 | 0.076 |
| Decision model tev1:4b (Ollama) | 0.548 [0.530, 0.564] | 0.15 | 0.49 | 0.95 | 0.60 | 0.0% | 508 ms / 538 ms | 836 + 0 | 0.0026 | 0.084 |

Concurrency: classifier 1 worker, Qwen3-4B 8, decision models 4. The cascade's p50 is the classifier's (62% of posts stop there); its p95 is the agent's. Local energy is an estimate (D2.3); the hosted column is a reference price, nothing was billed.

**Spectrum results on eval_scores_v1** (abuse score against the rater fraction):

| Model | Spearman all / borderline | anchor AUC | ECE | borderline scored near 0 or 1 |
|---|---|---|---|---|
| DeBERTa-v3-small (Phase 1) | 0.675 / 0.533 | 0.974 | 0.410 | 66% |
| Plain prompt (self-reported score) | 0.405 / 0.301 | 0.829 | 0.511 | 52% |
| Agent (self-reported score) | 0.482 / 0.377 | 0.885 | 0.411 | 25% |
| d3:4b (probability of 'abusive') | 0.516 / 0.392 | 0.902 | 0.108 | 13% |
| tev1:4b (probability of 'abusive') | 0.447 / 0.340 | 0.869 | 0.200 | 4% |

**Reading it.**

- **The fine-tuned classifier is still the best labeller** and by far the cheapest and fastest. Qwen3-4B with the policy alone (plain) is 0.17 macro F1 behind it; tools close most of that gap (agent 0.768).
- **The toxic vs harassment boundary is where the LLMs lose.** The plain prompt splits those two almost at random (209 toxic posts called harassment, 208 the other way). That boundary comes from how the sources were mapped (DATA.md), which the classifier learned from 120k examples and the LLM only sees through the policy text. This is the first item for the Phase 3 error analysis.
- **Reclaimed terms:** the plain prompt gets 3% right; it reacts to the word. The agent gets 34%, the classifier 60%.
- **Where the agent beats the classifier:** identity mentions without abuse (0.74 vs 0.69), sarcasm markers (0.91 vs 0.86), obfuscated abuse (0.80 vs 0.77).
- **The cascade (threshold 0.9) is worse than the classifier alone.** It escalated 733 posts (38%); on those posts the agent was right 54% of the time and the classifier 60%. The posts the classifier is unsure about are hard (or mislabelled) for everyone, and the classifier's confidence is not calibrated (Phase 1). Phase 3 calibrates first, then sweeps the threshold.
- **Decision models are fast and well calibrated but weak labellers.** d3:4b answers in about 0.6 s (4 concurrent) with no generation at all. Its labels confuse toxic with harassment and ok, but its abuse probability is the best-calibrated score of any model so far (ECE 0.11, against 0.41 for DeBERTa), which makes it a candidate for the score output and for routing. tev1:4b is weaker on both (toxic F1 0.15: it sends most toxic posts to harassment or ok).
- **LLM self-reported scores are inflated:** the plain prompt gives clearly fine posts an average abuse score of 0.42.

**Phase 2 stop.** Waiting for the user's "continue".

## Phase 3: Compare, error analysis, CI gate

Same shell setup as Phase 2: `export PYTHONUTF8=1; P=.venv-train/Scripts/python.exe`, llama-server up (`powershell -File scripts/stop-llm.ps1` / `start-llm.ps1`).

### 3.1 Overfitting check and calibration

**What and why.** The user asked whether the fine-tuning overfits. Answering that needs every epoch scored the same way on train, dev, test and eval_v1. The Phase 1 cascade also showed the classifier's confidence is too high to route on, so the same step fits a temperature.

**Commands:**

```bash
$P -m baselines.overfit_check --ckpt-dir checkpoints                      # FAILED: checkpoints/ held DistilBERT's epochs (T13)
$P -m baselines.overfit_check --base distilbert/distilbert-base-uncased --ckpt-dir checkpoints \
   --out results/overfit_distilbert-base-uncased.json
$P -m baselines.finetune --model microsoft/deberta-v3-small --epochs 6 --ckpt-dir checkpoints_deberta_e6 \
   --experiment > results/raw/finetune-deberta-e6.log 2>&1                # 3,018 s on the RX 9070 XT
$P -m baselines.overfit_check --ckpt-dir checkpoints_deberta_e6 --out results/overfit_deberta-v3-small_e6.json
$P -m eval.calibrate                                                       # writes models/clf_deberta-v3-small/calibration.json
```

**Files:** `baselines/overfit_check.py`, `baselines/finetune.py` (`--ckpt-dir`, `--experiment`), `eval/calibrate.py`, `results/overfit_*.json|png`, `results/calibration_deberta-v3-small.json`, `results/calibration/eval_v1_conf.jsonl`, `mod/pipelines.py` (Classifier applies T to its routing confidence).

**Result (DeBERTa, 6 epochs):**

| epoch | train F1 | dev F1 | dev loss | dev ECE | eval_v1 F1 |
|---|---|---|---|---|---|
| best | 0.95 at 6 | 0.810 at 4 | 0.514 at 2 | 0.03 at 1 | 0.805 at 3 |

The train/dev F1 gap grows from 0.03 to 0.16, and dev loss rises after epoch 2 while dev F1 keeps improving to epoch 4. **Verdict: mild overfitting, mostly in calibration, not in labels** (DECISIONS D3.1). Temperature scaling with T = 1.55 cuts routing-confidence ECE on eval_v1 from 0.077 to 0.020 without changing a label (D3.2).

**Verify:** `python -c "import json; print(json.load(open('models/clf_deberta-v3-small/calibration.json')))"` gives `{'temperature': 1.5539...}`; `pytest tests/test_phase3.py -k temperature`.

**Concepts.**

- **Overfitting shows in loss before it shows in accuracy.** Cross-entropy punishes confident mistakes. When dev loss rises while dev F1 holds, the model is getting more confident, not more correct.
- **Temperature scaling** divides the logits by one number T, fitted on dev by minimising NLL. Because it is monotonic it never changes the argmax, so labels stay the same and only the probabilities move.
- **ECE (expected calibration error):** group predictions by confidence, then take the weighted average gap between confidence and accuracy in each group.

### 3.2 Error analysis and agent v2

**What and why.** Read 100 agent failures, give each one cause, fix the top two, and measure before and after.

**Commands:**

```bash
$P scripts/sample_failures.py --print            # seeded, proportional to the confusion matrix; masked 150-char previews
# coding: results/error_analysis/agent_failures_coded.csv; blind audit: blind_audit.json
$P -c "from mod.retrieval import Retriever; Retriever()"     # builds the kNN index once (53 s, models/knn_train_index.npz, 607 MB, gitignored)
$P -m eval.cli run --pipeline agent --eval dev_sample --workers 8
$P -m eval.cli run --pipeline agent --agent-version v2 --eval dev_sample --workers 8      # iterate here, never on eval_v1
$P -m eval.cli run --pipeline classifier --eval dev_sample --workers 1
$P -m eval.cli run --pipeline agent --agent-version v2 --workers 8 > results/raw/agent_v2_eval_v1.log 2>&1   # eval_v1, once
```

The first v2 runs showed `tool_choice: "required"` had no effect (T12), so a client-side auto-evidence fallback was added.

**Files:** `docs/ERROR_ANALYSIS.md` (causes, blind check, before and after), `mod/retrieval.py`, `mod/prompts.py` (`TARGETING_RULES`, `agent_v2_system`), `mod/pipelines.py` (Agent `version="v2"`), `mod/llm.py` (`tool_choice`, read-through cache), `scripts/sample_failures.py`.

**Result:**

- **Causes:** 58 of the 100 failures are posts where the gold label disagrees with the policy. A blind audit agreed with gold on only 38%. The labels follow the raters' convention (D3.3, DATA.md).
- **Before and after:** agent v2 scores **0.791** on eval_v1 against 0.768 for v1 (+0.023 [0.012, 0.034]). The classifier, at 0.812, is still significantly better.
- **Regression:** identity mentions without abuse went from 0.74 to 0.63.

**Verify:** `$P -m eval.full --only agent_v2` replays the run from cache and prints 0.791.

**Concepts.**

- **Proportional failure sampling:** sample errors in proportion to the confusion-matrix cells, so the cause counts estimate the real mix.
- **Blind audit:** label without seeing the model's answer, to check the coder's bias.
- **Develop on dev, test once:** every prompt iteration on eval_v1 leaks the test set into the design.
- **Paired bootstrap:** resample the same posts for both systems. It is far tighter than comparing two separate confidence intervals.

### 3.3 Cascade sweep

**What and why.** Find the confidence threshold below which the classifier should hand a post to an LLM, now that the confidence is calibrated.

**Commands:**

```bash
.venv/Scripts/python.exe -m eval.sweep --fallback agent decision-d3        # FAILED first: picked the 400-post dev_sample classifier run (T14)
.venv/Scripts/python.exe -m eval.sweep --fallback agent agent_v2 decision-d3
```

**Files:** `eval/sweep.py`, `results/sweep.csv`, `results/sweep_f1_vs_cost.png`, `results/sweep_f1_vs_p95.png`.

**Result** (calibrated confidence, macro F1 on eval_v1; cost is local energy per 1,000 posts):

| threshold | escalated | agent v1 | agent v2 | d3:4b | v2 p95 | v2 $/1k |
|---|---|---|---|---|---|---|
| 0 (classifier only) | 0% | 0.812 | 0.812 | 0.812 | 8.5 ms | 0.00007 |
| 0.5 | 9% | 0.804 | 0.804 | 0.801 | 8.2 s | 0.0014 |
| 0.7 | 29% | 0.793 | 0.803 | 0.763 | 9.6 s | 0.0044 |
| 0.9 | 52% | 0.782 | 0.795 | 0.702 | 9.9 s | 0.0078 |
| 1.01 (LLM only) | 100% | 0.768 | 0.791 | 0.636 | 10.4 s | 0.0147 |

**No threshold beats the classifier alone.** As soon as about 9% of posts escalate, p95 latency goes from milliseconds to seconds. The service defaults to the classifier alone (D3.6).

**Verify:** open the two PNGs. Every curve slopes down to the right.

**Concepts.**

- **Offline sweep:** each cascade answer is either the classifier's or the fallback's recorded answer. Sweeping thresholds over two full runs is therefore exact and costs nothing.
- **p95 and cascades:** a tail percentile jumps as soon as more than 5% of requests take the slow path.

### 3.4 CI gate

**What and why.** Fail a pull request when quality drops, using GitHub's free runners: no GPU and no LLM server.

**Versions checked 2026-12-19:**

- `actions/checkout@v7` (v7.0.1) and `actions/setup-python@v7` (v7.1.0), on their GitHub release pages.
- torch 2.15.0+cpu: the cp312 manylinux wheel is on download.pytorch.org/whl/cpu.

**Commands:**

```bash
$P -m eval.gate --refresh        # needs llama-server; copies the subset's responses from cache/llm into cache/ci, writes the baseline
python -m eval.gate              # FAILED in the plain .venv: No module named 'pydantic' (T16)
$P -m eval.gate                                   # real classifier on CPU: passed
GATE_REPLAY_CLASSIFIER=1 $P -m eval.gate          # what CI does without the release asset: passed
git check-ignore -v cache/ci/classifier_weights.json   # FAILED check: the CI cache was ignored (T15)
$P -m eval.full                  # full eval_v1, appends results/history.csv
```

**Files:**

- `eval/gate.py`, `eval/full.py`, `.github/workflows/eval-gate.yml`, `requirements-ci.txt`
- `data/eval/ci_subset_v1.txt`, `cache/ci/` (5.4 MB, committed), `results/ci_baseline.json`, `results/ci_report.md`, `results/history.csv`

**Result** (200 posts, baseline = current):

| Pipeline | mode | macro F1 |
|---|---|---|
| classifier | real (CPU), or replayed probabilities | 0.827 |
| plain | replayed LLM cache | 0.634 |
| agent_v2 | replayed LLM cache | 0.817 |
| decision-d3 | replayed LLM cache | 0.603 |

`eval.full` reproduces every full-run number from the cache (0.812, 0.644, 0.791, 0.636).

**Verify:** `$P -m eval.gate; echo $?` prints 0. CI runs `pytest -q` (39 tests) and then the gate.

**Concepts.**

- **Replay testing:** record the slow, non-deterministic dependency once and replay it in CI. A miss means the request changed, and that is itself a signal.
- **Why margins:** with deterministic replays, a drop is a real change, not noise. 0.04 recall is two posts per label.

### 3.5 Proving the gate on a throwaway branch

**Commands:**

```bash
git stash && git switch -c throwaway/gate-proof
sed -i 's/max_length=128/max_length=16/' mod/pipelines.py && git commit -am "throwaway: truncate classifier input"
$P -m eval.gate; echo $?          # 1
git revert -q --no-edit HEAD      # FAILED: this git has no -q for revert
git revert --no-edit HEAD
sed -i 's/1. Spam first: a request/1. Spam first. A request/' mod/prompts.py && git commit -am "throwaway: reword prompt"
$P -m eval.gate; echo $?          # 1
git switch main                   # FAILED: the gate had rewritten results/ci_report.md
git restore results/ci_report.md && git switch main && git branch -D throwaway/gate-proof && git stash pop
```

**Result** (`results/gate_proof/`):

| Regression | What the gate reported | Exit code |
|---|---|---|
| A. Classifier "speed-up" (truncate input to 16 tokens) | macro F1 0.661 vs 0.827; toxic, harassment and spam recall all below their margins | 1 |
| B. One-word edit to agent v2's prompt, cache not refreshed | `agent_v2: cache miss ... Run python -m eval.gate --refresh` | 1 |

The branch was deleted and nothing was pushed.

**Phase 3 stop.** Waiting for the user's "continue".

## Phase 3b: Wider tests, router, living lexicon

**What and why:** the Phase 3 winner (the classifier) was only measured on data from its own training sources. This extension tests unfamiliar data, corrupted text and new slang; asks whether the classifier-or-LLM choice can be made per post in advance (router); and builds a lexicon that keeps up with new terms without retraining. Decisions D3.7 to D3.14.

`P=.venv-train/Scripts/python.exe` throughout.

### 3b.1 Stress sets

**Commands:**

```bash
PYTHONUTF8=1 $P -m scripts.make_stress            # downloads HateCheck and Measuring Hate Speech at pinned revisions, builds 3 sets
PYTHONUTF8=1 $P -m scripts.make_stress --check    # exact + MinHash overlap with train/dev/test
PYTHONUTF8=1 $P -m scripts.make_slang             # 45-post slang probe, glossary and examples
for e in ood_hatecheck_v1 ood_mhs_v1 robust_v1 slang_v1; do $P -m eval.cli run --pipeline classifier --eval $e; done
```

**Files:** `scripts/make_stress.py`, `scripts/make_slang.py`, `data/eval/STRESS_SHA256SUMS`, `data/eval/{robust_v1_s1,eval_v1_400,hatecheck_406}.txt` (subsets), `eval/stress_report.py`.

**Verify:** `sha256sum -c data/eval/STRESS_SHA256SUMS` from `data/processed/stress/`; overlap 3 exact and 5 near (HateCheck), 0 and 0 (MHS).

**Concepts:** *functional tests* (HateCheck) target one capability each, so a model's failures point at what it learned. *Shortcut learning* is a model learning a correlate of the label (here, identity words) instead of the label itself; it looks like good accuracy until the correlate and the label come apart.

### 3b.2 Living lexicon and term discovery

**Commands:**

```bash
PYTHONUTF8=1 $P -m scripts.discover_terms --source mhs              # candidates only, masked terms printed
PYTHONUTF8=1 $P -m scripts.discover_terms --source mhs --draft 20   # FAILED: draft() passed response_format= (T19)
PYTHONUTF8=1 $P -m scripts.discover_terms --source mhs --draft 20   # FAILED: a draft was cut off at max_tokens 300 (T20)
PYTHONUTF8=1 $P -m scripts.discover_terms --source mhs --draft 20   # 20 drafts, 0 unparseable
PYTHONUTF8=1 $P -m scripts.draft_slang                              # drafts for the 12 slang terms vs the reviewed glossary
```

**Files:** `mod/lexicon.py`, `mod/tools.py` (match_terms merges lexicon hits and adds a glossary only when one matched), `mod/retrieval.py` (appends lexicon examples), `scripts/discover_terms.py`, `scripts/draft_slang.py`, `data/lexicon_experiments/slang_v1/`.

**Verify:** `pytest tests/test_stress_lexicon.py`: whole-word matching, glossary, and an empty lexicon leaves match_terms output unchanged (cache keys stable).

**Concepts:** *informative-Dirichlet log-odds* (Monroe et al. 2008) ranks words by how much more often they appear in flagged posts, shrunk toward the corpus rate so rare words do not dominate. *Novelty* compares a term's rate with the training data, so the list surfaces what the old data lacks.

### 3b.3 Stress runs

**Commands** (llama-server up, `scripts/start-llm.ps1`):

```bash
powershell -File scripts/start-llm.ps1            # FAILED from Git Bash: execution policy (T17)
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/start-llm.ps1
bash scripts/run_stress.sh  > results/raw/stress_runs.log 2>&1    # plain and agent v2 on the stress sets, match_terms ablation
bash scripts/run_stress2.sh > results/raw/stress_runs2.log 2>&1   # dev_router (router training), slang +/- lexicon, drafts
```

The first `dev_router` build FAILED (T18). `run_stress2.sh` FAILED at its last step (T20) after the other five finished.

**Verify:** every run line ends `invalid 0  errors 0`; `python -m eval.stress_report`.

### 3b.4 Preregistration

**What and why:** hypotheses, tests and verdict wording fixed before the remaining runs existed, so the analysis cannot be fitted to the results. Committed as 389c5f7; the analysis code (`eval/confirm.py`) as 4e238a2 before it was run; amendment A1 before new results were read.

**Files:** `docs/PREREGISTRATION.md`, `eval/confirm.py`, `tests/test_confirm.py`.

**Concepts:** *exact McNemar* compares two classifiers on the same items using only the items where they disagree. *Holm correction* controls the chance of any false claim across several tests. *Power* is the chance a test detects an effect of a given size; a null result with low power means "too small to tell", not "no effect".

### 3b.5 Corrected retrieval tool

**Commands:**

```bash
PYTHONUTF8=1 $P -m scripts.validate_retrieval     # first version: weak 0.55 vs moderate 0.50, not monotone (rejected)
PYTHONUTF8=1 $P -m scripts.validate_retrieval     # re-tuned on dev: 0.48 / 0.57 / 0.76
git tag retrieval-v2-frozen
bash scripts/run_stress4.sh > results/raw/stress_runs4.log 2>&1   # H-T1 and H-T2 runs
```

**Files:** `mod/retrieval.py` (`mode="v2"`), `eval/cli.py` (`--retrieval v2`), `scripts/validate_retrieval.py`, `results/retrieval_v2_validation.json`.

**Verify:** run names end `+ret2`; posts that did not call the tool reproduce the baseline label exactly (182 of 182), so the high cache-hit rate (about 80%) is expected.

### 3b.6 Abstention, audit and router

**Commands:**

```bash
PYTHONUTF8=1 $P -m eval.abstain          # threshold rule fixed in the code before running
PYTHONUTF8=1 $P -m scripts.audit_eval    # mapping, replay integrity, truncation, invalid outputs
PYTHONUTF8=1 $P -m eval.router           # trains on dev_router; also writes per-post decisions for H-R1
```

**Verify:** audit: 0 mapping mismatches, 806 of 806 replayed posts are cache hits with the saved label, no invalid outputs, ablations made 0 calls to the removed tool.

**Concepts:** *selective prediction*: a model may abstain; report coverage, accuracy on decided items, and confident-wrong rate. *Oracle routing* (send exactly the posts where the agent is right and the classifier wrong) is the ceiling any router can reach.

### 3b.7 Larger model through Ollama

**Commands:**

```bash
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/stop-llm.ps1
LLM_BASE_URL=http://127.0.0.1:11434/v1 $P -m eval.cli run --pipeline agent --agent-version v2 --model qwen3.5:9b --eval slang_v1 --limit 3 --workers 1 --cache-dir <scratch>
# FAILED: invalid 3 of 3 (thinking mode, T21); output landed in an NTFS alternate data stream (T22)
curl -s http://127.0.0.1:11434/api/show -d '{"model":"qwen3.5:9b"}'     # thinking: values [false, true], default true
LLM_REASONING_EFFORT=none LLM_BASE_URL=http://127.0.0.1:11434/v1 $P -m eval.cli run ... --limit 4   # invalid 0
bash scripts/run_stress3.sh > results/raw/stress_runs3.log 2>&1   # d3 on the stress sets; 9B agent on subsets
```

**Concepts:** *thinking models* write hidden reasoning before the answer; with a small per-round token budget the answer never arrives. Ollama's OpenAI-compatible endpoint takes `reasoning_effort` ("none" turns thinking off for models whose `/api/show` lists `false`). Docs checked 2026-12-19.

### 3b.8 Confirmatory results and mechanisms

**Commands:**

```bash
PYTHONUTF8=1 $P -m eval.confirm        # results/confirmatory.md
PYTHONUTF8=1 $P -m eval.mechanisms     # results/mechanisms.json
curl -s http://127.0.0.1:11434/api/generate -d '{"model":"qwen3.5:9b","keep_alive":0}'   # free VRAM before restarting llama-server
bash scripts/run_stress5.sh > results/raw/stress_runs5.log 2>&1   # exploratory: agent without classifier_score
```

**Result:** see the README's Phase 3b table and DECISIONS D3.12 to D3.14. Only H-M2 (9B better on HateCheck) is significant. The mechanism behind most results is the agent deferring to the classifier's score (D3.13).

**Phase 3b stop.** Waiting for the user's "continue".

### 3b.9 Why the 9B defers less: server, thinking, probe (amendments A2, A3)

**Commands:**

```bash
bash scripts/run_stress6.sh > results/raw/stress_runs6.log 2>&1    # 9B on llama-server, reasoning off
bash scripts/run_stress7.sh > results/raw/stress_runs7.log 2>&1    # 9B on Ollama, thinking on, half-subsets (about 3.5 hours)
PYTHONUTF8=1 $P -m scripts.trace_agent "agent_v2@qwen3.5:9b+think" ood_hatecheck_v1 data/eval/hatecheck_203.txt --pipeline agent --agent-version v2 --model qwen3.5:9b --round-tokens 2048 --final-tokens 2048 --tag think
PYTHONUTF8=1 $P -m eval.disagreement            # results/disagreement.md, includes the same-ids thinking check
PYTHONUTF8=1 $P -m eval.probe extract tfidf      # also: deberta, qwen3-embedding (Ollama), qwen3-4b and qwen3.5-9b (llama-server -Embeddings)
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/start-llm.ps1 -Model qwen3.5-9b -Embeddings
PYTHONUTF8=1 $P -m eval.probe report             # results/probe.md
```

**Result:** the server does not explain the 9B's lower deference (0.865 on both); thinking lowers it further (-0.09 on the same ids, accuracy 0.886 to 0.930 on HateCheck) at 64 s per post; the 4B and 9B embeddings separate counter-speech from hate equally (0.92), so the difference is in the decision, not perception. DECISIONS D3.15.

## Phase 4: API, container, write-up

Goal: serve the moderation decision behind a small HTTP API that a platform could call, packaged as a container, without logging post text.

### 4.1 FastAPI service

**Installed** into `.venv-train` (PyPI checked 2026-12-20): `fastapi==0.168.3 uvicorn==0.58.0 prometheus-client==0.27.0` (starlette 1.11.2 came with fastapi).

```bash
$P -m pip install fastapi==0.168.3 uvicorn==0.58.0 prometheus-client==0.27.0
PYTHONUTF8=1 $P -m pytest -q tests/test_api.py      # 14 tests: ids, batch order, 422 without echo, escalation, fallback, logs
PYTHONUTF8=1 $P -m uvicorn api.app:app --port 8000   # local run without Docker
```

**Endpoints:** `POST /moderate` takes `{"text": "..."}` or `{"posts": [{"id": "...", "text": "..."}, ...]}` (up to 64 posts of up to 5,000 characters); each result has label, confidence, needs_review, the three head scores, path (`classifier` or `classifier->agent`), reason and policy section when the agent answered, and `degraded`. `GET /healthz` returns 503 until the model is loaded. `GET /metrics` is Prometheus text. Settings are environment variables (`api/app.py` header). Why the classifier is the default and the LLM optional: DECISIONS D4.1.

**Batching:** `Classifier.predict_batch` (32 per forward pass) matches `predict` on 64 of 64 labels with a maximum confidence difference of 1e-7.

### 4.2 Container

**Pulled:** `python:3.12.16-slim-trixie` (Docker Hub tag page checked 2026-12-20), digest `sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14`, 177 MB.

```bash
docker pull python:3.12.16-slim-trixie
docker image inspect python:3.12.16-slim-trixie --format '{{index .RepoDigests 0}}'
docker build -t content-moderation-api:1.0.0 .           # 2.88 GB, mostly CPU torch
docker compose up -d                                     # healthy in about 9 s
curl -s http://127.0.0.1:8000/moderate -H 'Content-Type: application/json' -d '{"text":"see you at the meetup"}'
docker compose exec -T api id                            # uid=10001(app)
MOD_ESCALATE=agent docker compose up -d                  # escalate uncertain posts to llama-server on the host (port 8081)
docker compose down
```

**Measured (CPU, 4 threads):** 27 ms median for one post; 72 ms for 16 posts; 326 ms for 64 posts (about 5 ms per post); 480 MB memory. With no LLM server running and escalation on, the post gets the classifier answer with `degraded: true` and `moderation_llm_fallbacks_total` goes up. With llama-server (Qwen3-4B) running on the host and every post escalated, a two-post batch took 5.4 s, both answers came from the agent with reasons and policy sections, and no fallback was counted. Hardening and contents: DECISIONS D4.3.

### 4.3 CI

`requirements-ci.txt` adds the API packages, so the API tests run in the existing gate. A second job builds the image and smoke-tests it (health, a two-post batch, no post text in logs) when the `classifier-v1` release asset exists; otherwise it writes a skip note to the job summary. It uses the `docker` CLI on the runner, so no extra actions to pin.

### 4.4 Checks before the stop

```bash
PYTHONUTF8=1 $P -m pytest -q    # 60 passed
PYTHONUTF8=1 $P -m eval.gate    # passed; all four pipelines identical to their baselines
```

**Phase 4 stop.** Waiting for the user's review. Nothing has been pushed and no remote exists; the CI workflow is ready for the first push.

## Troubleshooting

| # | Symptom | Cause | Fix | Step |
|---|---|---|---|---|
| T1 | `AttributeError: 'DataFrameGroupBy' object has no attribute 'label'` | pandas 3 excludes the grouping columns inside `groupby().apply()` | Seeded `df.sample(frac=1)` then `groupby(...).head(n)` | 1.3 |
| T2 | Hard-case slice full of false matches | Jigsaw CSV wraps comments in quotes and doubles inner quotes; YouTube text carries `﻿` | Clean both in `build_dataset.py`; always eyeball slices with a masked preview: `python -I -c "import json,re; P=re.compile(r'(f\W?u\W?c\W?k|sh[i1!]t)',re.I); [print(r['label'], P.sub('***', r['text'])[:90]) for r in map(json.loads, open('data/eval/eval_v1.jsonl', encoding='utf-8')) if r['slice']=='quoted_abuse'][:5]"` | 1.4 |
| T4 | eval file checksum would change on another machine | git's Windows line-ending conversion (CRLF) | `.gitattributes`: `data/eval/** -text`, everything else `eol=lf` | 1.4 |
| T5 | `No module named 'baselines'` | `python -I` removes the current folder from `sys.path` | Run repo modules with `python -m` (no `-I`) | 1.5 |
| T6 | pip crashes with `UnicodeEncodeError ... cp1252` | pip's progress output contains a character the console code page cannot print | `PYTHONUTF8=1` | 1.6 |
| T7 | `DNNL does not support bf16/f16 backward` when training on CPU | transformers 5 loads checkpoints in their stored dtype | `from_pretrained(..., dtype=torch.float32)` | 1.6 |
| T3 | `datasets` cannot load HateXplain | datasets 5.x dropped loading scripts | Use the Hub's `refs/convert/parquet` branch | 1.2 |
| T8 | Power sampler returns no samples on short runs | PowerShell takes 1 to 2 s to start | `PowerSampler` waits for the first sample before timing starts | 2.3 |
| T9 | `results/summary.csv` had mixed CRLF and LF lines | Python's csv writer defaults to `\r\n` | `csv.DictWriter(..., lineterminator="\n")`, file normalised | 2.3 |
| T10 | Classifier p50 latency 46 ms in a threaded smoke run (7 ms alone) | 8 threads queue on the one GPU lock | Measure the classifier with `--workers 1` | 2.5 |
| T11 | No GPU power reading on Windows | amd-smi / rocm-smi not shipped for native Windows; no Windows GPU power counter | Estimate from GPU utilization x board power (DECISIONS D2.3) | 2.3 |
| T12 | Agent v2 still answers without calling a tool despite `tool_choice: "required"` | llama-server b13468 with the Qwen3 chat template accepts the field but does not enforce it (responses identical to `"auto"`) | Client-side fallback: run every tool and give the results to the model (`agent:auto_evidence`, DECISIONS D3.4) | 3.2 |
| T13 | `overfit_check` cannot load the DeBERTa checkpoints | The DistilBERT run wrote its epochs into the same `checkpoints/` folder | Retrain DeBERTa with `--ckpt-dir checkpoints_deberta_e6`; one folder per run | 3.1 |
| T14 | Sweep used 400 classifier predictions | `latest()` picked the newest classifier run, a dev_sample run | Only full eval_v1 runs (n = 1,907, no subset) count | 3.3 |
| T15 | `cache/ci` not staged by `git add` | `.gitignore` had `cache/` then `!cache/ci/**`; git cannot re-include files under an excluded directory | `cache/*` then `!cache/ci/` | 3.4 |
| T16 | `No module named 'pydantic'` running the gate | The plain `.venv` only has the Phase 1 data tools | Run pipelines with `.venv-train`; CI installs `requirements-ci.txt` | 3.4 |
| T17 | `start-llm.ps1` blocked: "running scripts is disabled on this system" | PowerShell execution policy, when started from Git Bash | `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/start-llm.ps1` (applies to that process only, no system change) | 3b.3 |
| T18 | `dev_router` sampling failed | pandas 3 rejects `include_groups=True`; dev also has fewer than 500 spam posts | `pd.concat` over label groups with `min(per_label, len(g))` | 3b.3 |
| T19 | `TypeError` (unexpected keyword argument `response_format`) in `discover_terms --draft` | `Client.chat` takes `schema=`, not `response_format=` | `client.chat(msgs, schema=DRAFT_SCHEMA, ...)` | 3b.2 |
| T20 | `JSONDecodeError: Unterminated string` in `discover_terms --draft` | a draft was cut off at `max_tokens=300` | cap 700; an unparseable draft is recorded as a failed draft for the reviewer, not a crash | 3b.2 |
| T21 | qwen3.5:9b agent: invalid 3 of 3, about 1,200 output tokens per post | thinking on by default; reasoning used the 300-token round budget | `LLM_REASONING_EFFORT=none` (sent only when set, so older cache keys are unchanged) | 3b.7 |
| T22 | Result file for `qwen3.5:9b` missing; an empty file named `...@qwen3.5` appears | `:` in a Windows file name creates an NTFS alternate data stream | run ids replace `:` with `-` (`eval/cli.py`, `eval/runs.py`); the pipeline name in the JSON keeps the tag | 3b.7 |
| T23 | API test: an agent answer that succeeded on retry was reported `degraded` and replaced by the classifier | `Agent.predict` keeps the first attempt's error text after a successful retry; the service checked `a.error` | judge the outcome (`invalid` or an unknown label), not the error note; test `test_agent_answer_after_a_retry_is_used` | 4.1 |
| T24 | `grep '^mod_'` on `/metrics` shows nothing | metric names start with `moderation_` | `grep '^moderation_'` | 4.2 |
| T25 | CI draft check `docker logs api \| grep -qv TEXT` would pass even if text leaked | `-v` succeeds when any line lacks the text | `if docker logs api 2>&1 \| grep -q TEXT; then exit 1; fi` | 4.3 |
| T26 | Docker build context would include 10+ GB (data, checkpoints, kNN index with raw text) | default context is the whole folder | allowlist `.dockerignore` (`*` then `!` only the needed paths) | 4.2 |
| T27 | Thinking check on eval_v1 compares 172 posts, not 200 | the reference classifier label comes from the 4B trace, which lacks classifier_score on 28 posts | same rule for every model; documented in D3.15 (HateCheck: 201 of 201) | 3b.9 |
| T28 | Probe prints a `FutureWarning` per fold: `'C' was deprecated in version 1.10` | scikit-learn 1.10 renames `C` to `alpha = 1/C` | warning filtered in `eval/probe.py`; `C` kept so the model matches the preregistered design | 3b.9 |
