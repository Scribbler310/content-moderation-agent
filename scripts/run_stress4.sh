#!/usr/bin/env bash
# Phase 3b, tool correction (preregistered H-T1, H-T2), llama-server up. Retrieval v2 frozen at tag retrieval-v2-frozen.
set -u
export PYTHONUTF8=1
P=.venv-train/Scripts/python.exe
A="$P -m eval.cli run --pipeline agent --agent-version v2 --workers 8"
$A --eval ood_hatecheck_v1 --subset data/eval/hatecheck_406.txt --exclude-tool similar_examples
$A --eval ood_hatecheck_v1 --subset data/eval/hatecheck_406.txt --retrieval v2
$A --eval eval_v1 --subset data/eval/eval_v1_400.txt --retrieval v2
$A --eval eval_v1 --subset data/eval/eval_v1_400.txt --exclude-tool similar_examples
