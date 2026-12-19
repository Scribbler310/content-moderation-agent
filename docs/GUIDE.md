# GUIDE: Content moderation agent with an eval harness

A lab notebook. Every step lists what was done and why, the exact commands (failed ones included), the files touched, how to verify it, and new concepts. Follow it top to bottom to redo the project by hand.

## Contents

- [Prerequisites](#prerequisites)
- [Phase 0: Discover](#phase-0-discover)
  - [0.1 Create the repo](#01-create-the-repo)
  - [0.2 System, tools and PyTorch on the GPU](#02-system-tools-and-pytorch-on-the-gpu)
  - [0.3 The serving project and local models](#03-the-serving-project-and-local-models)
  - [0.4 Datasets and proposals](#04-datasets-and-proposals)
- Phase 1: Data, policy, eval set, baselines (not started)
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

**Phase 0 stop.** Waiting for approval of DECISIONS D0.1 to D0.4.
