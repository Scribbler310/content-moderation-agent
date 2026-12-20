#!/usr/bin/env bash
# Amendment A2, part 1: qwen3.5 9B on llama-server (the 4B's server), thinking off. Start with
#   powershell -ExecutionPolicy Bypass -File scripts/start-llm.ps1 -Model qwen3.5-9b -Reasoning off
set -u
export PYTHONUTF8=1
P=.venv-train/Scripts/python.exe
A="$P -m eval.cli run --pipeline agent --agent-version v2 --model qwen3.5-9b --workers 8"
$A --eval ood_hatecheck_v1 --subset data/eval/hatecheck_406.txt
$A --eval eval_v1 --subset data/eval/eval_v1_400.txt
