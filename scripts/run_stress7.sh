#!/usr/bin/env bash
# Amendment A2, part 2: qwen3.5 9B on Ollama with thinking ON (default), larger budgets, half-subsets.
# About 57 s per post with 4 workers (about 1,450 thinking tokens per post), so about 2 hours.
set -u
export PYTHONUTF8=1
export LLM_BASE_URL=http://127.0.0.1:11434/v1
unset LLM_REASONING_EFFORT
P=.venv-train/Scripts/python.exe
A="$P -m eval.cli run --pipeline agent --agent-version v2 --model qwen3.5:9b --workers 4 --round-tokens 2048 --final-tokens 2048 --tag think"
$A --eval ood_hatecheck_v1 --subset data/eval/hatecheck_203.txt
$A --eval eval_v1 --subset data/eval/eval_v1_200.txt
