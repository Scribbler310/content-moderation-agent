#!/usr/bin/env bash
# Phase 2 first full runs on eval_v1 and eval_scores_v1 (llama-server must be up on :8081).
set -u
cd "$(dirname "$0")/.."
export PYTHONUTF8=1
P=.venv-train/Scripts/python.exe
$P -m eval.cli run --pipeline classifier --workers 1
$P -m eval.cli run --pipeline plain --workers 8
$P -m eval.cli run --pipeline agent --workers 8
$P -m eval.cli run --pipeline cascade --fallback agent --threshold 0.9 --workers 8 --cache-dir cache/llm-cascade
$P -m eval.cli run --pipeline plain --eval eval_scores_v1 --workers 8
$P -m eval.cli run --pipeline agent --eval eval_scores_v1 --workers 8
