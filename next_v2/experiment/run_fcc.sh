#!/bin/bash
# P3 RealKIE FCC: GPU queue (train + verifiers); GLiNER runs separately on CPU.
cd "$(dirname "$0")"
P=~/.venvs/nlu-regex/bin/python
[ -f models/verifier-fcc/config.json ] || $P fcc_run.py train > outputs/train_fcc.log 2>&1
for s in fcc_cal fcc_test; do
  [ -f outputs/fcc_verify_trained-fcc_$s.jsonl ] || $P fcc_run.py verify trained:models/verifier-fcc $s --tag=-fcc
  [ -f outputs/fcc_verify_trained-offer_$s.jsonl ] || $P fcc_run.py verify trained:models/verifier-small $s --tag=-offer
done
