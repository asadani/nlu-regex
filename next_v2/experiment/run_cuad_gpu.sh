#!/bin/bash
# CUAD GPU steps, run after the synthetic verifier queue (run_verify_all.sh) finishes.
cd "$(dirname "$0")"
P=~/.venvs/nlu-regex/bin/python
$P cuad_run.py train models/verifier-cuad > outputs/train_cuad.log 2>&1; tail -1 outputs/train_cuad.log
for sp in cuad_cal cuad_test; do
  $P cuad_run.py verify trained:models/verifier-cuad $sp --tag=-cuad 2>&1 | grep -E "pairs in|Error"
  $P cuad_run.py verify trained:models/verifier-small $sp --tag=-offer 2>&1 | grep -E "pairs in|Error"
  $P cuad_run.py verify nli-base $sp 2>&1 | grep -E "pairs in|Error"
done
