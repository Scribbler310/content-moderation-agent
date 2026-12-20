#!/usr/bin/env bash
# Phase 3 extension: LLM pipelines on the stress sets (llama-server must be up: scripts/start-llm.ps1).
# Corruption set: strength 1.0 only for the LLMs (data/eval/robust_v1_s1.txt); the classifier runs all strengths.
set -u
export PYTHONUTF8=1
P=.venv-train/Scripts/python.exe
R="$P -m eval.cli run --workers 8"
$R --pipeline plain --eval ood_hatecheck_v1
$R --pipeline plain --eval ood_mhs_v1
$R --pipeline plain --eval robust_v1 --subset data/eval/robust_v1_s1.txt
$R --pipeline agent --agent-version v2 --eval robust_v1 --subset data/eval/robust_v1_s1.txt
$R --pipeline agent --agent-version v2 --exclude-tool match_terms --eval robust_v1 --subset data/eval/robust_v1_s1.txt
$R --pipeline agent --agent-version v2 --eval ood_mhs_v1
$R --pipeline agent --agent-version v2 --eval ood_hatecheck_v1
