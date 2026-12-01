#!/bin/zsh
# P1 OpenRouter tiers. Key from ~/.zshrc (never printed). Runner stops at $4 logged spend.
source ~/.zshrc >/dev/null 2>&1
cd "$(dirname "$0")"
P=~/.venvs/nlu-regex/bin/python
H=anthropic/claude-haiku-5.5
# free probe: 25 letters x d1, both roles
$P llm_baseline.py run openrouter google/gemma-4-31b-it:free decide test --limit 25 --slots d1 --json-mode object --tag=-probe > outputs/or_free.log 2>&1 &
$P llm_baseline.py run openrouter google/gemma-4-31b-it:free extract test --limit 25 --slots d1 --json-mode object --tag=-probe >> outputs/or_free.log 2>&1 &
# cheap reference: synthetic test all slots, both roles in parallel
$P llm_baseline.py run openrouter $H decide test > outputs/or_haiku_decide.log 2>&1 &
$P llm_baseline.py run openrouter $H extract test > outputs/or_haiku_extract.log 2>&1 &
wait
# CUAD + FCC test, d1 only
for split in cuad_test fcc_test; do
  for role in decide extract; do
    $P llm_baseline.py run openrouter $H $role $split --slots d1 >> outputs/or_haiku_real.log 2>&1
  done
done
