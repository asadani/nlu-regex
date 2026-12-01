#!/bin/bash
# P1 local tier: open LLMs <= 9B (Anuj's cap, 2026-11-30) in both roles. Resumable (cached rows skipped).
# Scope matches the Haiku reference: synthetic test with all 7 descriptions; CUAD, FCC and dev with d1 only.
cd "$(dirname "$0")"
P=~/.venvs/nlu-regex/bin/python
for m in qwen3.5:4b qwen3.5:9b ministral-3:8b gemma4:e4b; do
  ollama pull $m > /dev/null 2>&1 || { echo "pull failed $m"; continue; }   # no-op once downloaded
  for role in decide extract; do
    $P llm_baseline.py run ollama $m $role test
  done
  for split in cuad_test fcc_test dev; do
    for role in decide extract; do
      $P llm_baseline.py run ollama $m $role $split --slots d1
    done
  done
  ollama stop $m > /dev/null 2>&1
  $P llm_baseline.py score > outputs/llm_score.log 2>&1
done
echo "QUEUE DONE"
