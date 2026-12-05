#!/bin/bash
# Fine-tuned Qwen3-0.6B baseline: train (1 epoch), then predict calibration, test, dev.
# Log: outputs/gen_baseline.log. Dashboard: ./dashboard.sh (panel "Fine-tuned Qwen3-0.6B baseline").
set -e
cd "$(dirname "$0")"
PY=~/.venvs/nlu-regex/bin/python
echo "== $(date '+%F %T') train"
caffeinate -i $PY -u gen_baseline.py train --epochs 1 --batch 4 --accum 2 --lr 2e-5
for s in calibration test dev; do
  echo "== $(date '+%F %T') predict $s"
  caffeinate -i $PY -u gen_baseline.py predict $s
done
echo "== $(date '+%F %T') done"
