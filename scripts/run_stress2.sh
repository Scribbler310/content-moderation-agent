#!/usr/bin/env bash
# Phase 3 extension, part 2 (llama-server up): router training data, slang before/after, LLM-drafted lexicon entries.
set -u
export PYTHONUTF8=1
P=.venv-train/Scripts/python.exe
R="$P -m eval.cli run --workers 8"
$R --pipeline agent --agent-version v2 --eval dev_router
$R --pipeline plain --eval slang_v1
$R --pipeline agent --agent-version v2 --eval slang_v1
$R --pipeline agent --agent-version v2 --eval slang_v1 --lexicon data/lexicon_experiments/slang_v1
$P -m scripts.draft_slang
$P -m scripts.discover_terms --source mhs --draft 20
