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
- Phase 2: Agent and eval harness (not started)
- Phase 3: Compare, error analysis, CI gate (not started)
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
