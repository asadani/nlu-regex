#!/bin/bash
# Sequential verifier runs for all splits (run after run_engines.py and train_verifier.py finish).
set -e
cd "$(dirname "$0")"
P=~/.venvs/nlu-regex/bin/python
v() {  # skip when the output already exists
  local name=$1 sp=$2 prop=$4 tag=${5#--tag=}
  case $name in trained:*) name=trained$tag;; esac
  [ -e "outputs/verify_${name}_${prop}_${sp}.jsonl" ] && { echo "== skip $name $prop $sp"; return; }
  echo "== $*"; $P verify.py "$@" 2>&1 | grep -E "pairs in|Error|error" ; }
for sp in calibration test dev; do
  v trained:models/verifier-small $sp --proposer typed --tag=-small
  v trained:models/verifier-small-unpaired $sp --proposer typed --tag=-unpaired
  v trained:models/verifier-small-paired16k $sp --proposer typed --tag=-paired16k
  v trained:models/verifier-small-nodate $sp --proposer typed --tag=-nodate
  v nli-base $sp --proposer typed
  v nli-base $sp --proposer gliner_topk
done
for sp in calibration test dev; do v decide $sp --proposer gliner_topk; done
