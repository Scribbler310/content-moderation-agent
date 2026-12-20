#!/usr/bin/env bash
# Phase 3 extension, part 3 (llama-server stopped, Ollama up): decision model d3 on the stress sets, and a larger
# LLM (qwen3.5:9b, same family, about 2x the parameters) as the agent on subsets.
set -u
export PYTHONUTF8=1
P=.venv-train/Scripts/python.exe
D="$P -m eval.cli run --pipeline decision --model d3:4b --workers 4"
$D --eval ood_hatecheck_v1
$D --eval ood_mhs_v1
$D --eval robust_v1 --subset data/eval/robust_v1_s1.txt
$D --eval slang_v1
export LLM_BASE_URL=http://127.0.0.1:11434/v1
export LLM_REASONING_EFFORT=none   # qwen3.5 thinks by default; off for a like-for-like comparison with the 4B (T19)
B="$P -m eval.cli run --pipeline agent --agent-version v2 --model qwen3.5:9b --workers 4"
$B --eval slang_v1
$B --eval slang_v1 --lexicon data/lexicon_experiments/slang_v1
$B --eval ood_hatecheck_v1 --subset data/eval/hatecheck_406.txt
$B --eval eval_v1 --subset data/eval/eval_v1_400.txt
