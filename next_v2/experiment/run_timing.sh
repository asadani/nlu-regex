#!/bin/sh
# Quiet-machine latency: same 40 synthetic test letters, description d1, both roles, one model loaded at a time.
P=~/.venvs/nlu-regex/bin/python
for m in qwen3.5:4b qwen3.5:9b ministral-3:8b gemma4:e4b; do
  ollama run $m "hi" > /dev/null 2>&1   # warm-up load, not timed
  for role in extract decide; do $P llm_baseline.py run ollama $m $role test --slots d1 --limit 40 --tag=-timing; done
  ollama stop $m > /dev/null 2>&1
done
echo "TIMING DONE"
