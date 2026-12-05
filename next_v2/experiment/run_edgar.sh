#!/bin/bash
# EDGAR real-letter slice (edgar_prep.py): every offer-letter system at description d1, thresholds frozen earlier.
set -e
cd "$(dirname "$0")"
P=~/.venvs/nlu-regex/bin/python
$P run_engines.py gliner edgar --slots d1
$P run_engines.py typed edgar
$P verify.py trained:models/verifier-small edgar --proposer typed --tag=-small --slots d1
$P gen_baseline.py predict edgar --batch 4
for m in qwen3.5:9b qwen3.5:4b ministral-3:8b gemma4:e4b; do
  $P llm_baseline.py run ollama $m extract edgar --slots d1
  ollama stop $m > /dev/null 2>&1 || true
done
echo "EDGAR DONE"
