#!/usr/bin/env bash
# Phase 3b, exploratory (post hoc): does agent v2 anchor on classifier_score? Same agent, classifier tool removed.
set -u
export PYTHONUTF8=1
P=.venv-train/Scripts/python.exe
A="$P -m eval.cli run --pipeline agent --agent-version v2 --workers 8 --exclude-tool classifier_score"
$A --eval ood_hatecheck_v1 --subset data/eval/hatecheck_406.txt
$A --eval eval_v1 --subset data/eval/eval_v1_400.txt
$A --eval slang_v1
$A --eval slang_v1 --lexicon data/lexicon_experiments/slang_v1
