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

## Troubleshooting

| # | Symptom | Cause | Fix | Step |
|---|---|---|---|---|
| T1 | `AttributeError: 'DataFrameGroupBy' object has no attribute 'label'` | pandas 3 excludes the grouping columns inside `groupby().apply()` | Seeded `df.sample(frac=1)` then `groupby(...).head(n)` | 1.3 |
| T2 | Hard-case slice full of false matches | Jigsaw CSV wraps comments in quotes and doubles inner quotes; YouTube text carries `﻿` | Clean both in `build_dataset.py`; always eyeball slices with a masked preview: `python -I -c "import json,re; P=re.compile(r'(f\W?u\W?c\W?k|sh[i1!]t)',re.I); [print(r['label'], P.sub('***', r['text'])[:90]) for r in map(json.loads, open('data/eval/eval_v1.jsonl', encoding='utf-8')) if r['slice']=='quoted_abuse'][:5]"` | 1.4 |
| T3 | `datasets` cannot load HateXplain | datasets 5.x dropped loading scripts | Use the Hub's `refs/convert/parquet` branch | 1.2 |
