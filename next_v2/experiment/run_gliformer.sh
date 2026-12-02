#!/bin/zsh
# GLiFormer on every split (field label "name : description", chosen on calibration), two parallel
# CPU chains. Calibration: gliformer_run.py synthetic calibration. Logs: outputs/gliformer_*.log
cd "$(dirname "$0")"
P=~/.venvs/gliformer/bin/python
( for sp in test dev; do $P gliformer_run.py synthetic $sp --threads 6; done
  for sp in fcc_cal fcc_test; do $P gliformer_run.py fcc $sp --threads 6; done ) > outputs/gliformer_a.log 2>&1 &
( for sp in cuad_cal cuad_test; do $P gliformer_run.py cuad $sp --threads 6; done ) > outputs/gliformer_b.log 2>&1 &
wait
