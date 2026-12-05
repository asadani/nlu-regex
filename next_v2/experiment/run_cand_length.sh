#!/bin/bash
# Candidate-list length experiment: all four local LLMs in sequence (resumable; cached calls are skipped).
# Log: outputs/cand_length.log. Dashboard: ./dashboard.sh (panel "Candidate-list length experiment").
cd "$(dirname "$0")"
for m in qwen3.5:9b ministral-3:8b gemma4:e4b qwen3.5:4b; do
  echo "== $(date '+%F %T') $m"
  caffeinate -i ~/.venvs/nlu-regex/bin/python -u cand_length.py run "$m"
done
~/.venvs/nlu-regex/bin/python cand_length.py score
echo "== $(date '+%F %T') done"
