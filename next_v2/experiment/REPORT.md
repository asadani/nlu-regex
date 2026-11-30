# Role-aware extraction with abstention: results

Milestones A–C of [PLAN.md](../PLAN.md), plus a public-benchmark check on CUAD. Every number in this report is **measured locally** unless marked otherwise. Machine: Apple M5 Pro, 15 cores, 24 GB, macOS 27.0.1. Software: Python 3.11.18, torch 2.15.0, transformers 5.24.1, gliner2 2.2.0. Run dates: 2026-11-29 and 2026-11-30.

## Short answer

1. **Small extractors used off the shelf do not abstain.** On synthetic offer letters, GLiNER2.5-base answers 66% of queries whose field is absent. CalOn answers 47%, GLiNER2.5-Decide 82%, and a frozen NLI cross-encoder 39–53%. On real CUAD contracts the rates are 76% for GLiNER, 90% for Decide and 67% for NLI. None of them meets the plan's targets: worst-description recall ≥ 0.90 and absent false matches ≤ 10%.
2. **A small cross-encoder trained per schema is the best system found, but only inside its training distribution.** It is nli-deberta-v3-small (142M parameters) fine-tuned for 27 minutes on a laptop GPU (MPS) on synthetic contrast data. It is shown candidates from a description-free type proposer.
   - On held-out synthetic letters from a different generator, it cuts absent false matches from 0.66 (GLiNER) to 0.08 and has the best F1 (0.905).
   - It does **not** transfer to an unseen field pair. With the date pair held out, deadline recall is about 0.2.
   - It loses about half its recall on a third writing style (the dev pilot, 0.46).
   - It fails on contracts (CUAD, 0.33).
3. **Training on paired look-alikes beats unpaired data at an equal budget, modestly.** On test, absent false matches are 0.117 vs 0.190 and both roles are right across a swap 621 vs 593 times out of 896.
4. **Training on real in-domain data is what works on real text.** A verifier trained on CUAD's training contracts reaches 0.71 recall on the CUAD test, against 0.56 for rules and 0.34 for GLiNER. Even so, no system on CUAD keeps absent false matches near 10% at useful recall.
5. **Latency:** no pipeline meets p95 ≤ 250 ms per letter on CPU. GLiNER reaches 928 ms p95, and typed proposer + trained verifier 3.6 s.
6. **Grounding:** GLiNER often finds the right value at the wrong occurrence when a value repeats. The verifier scores each occurrence in context and does not make this error.

**Decision for milestone B:** no configuration meets the release criteria on independent data, so nothing ships as a general "natural-language regex". A per-schema trained verifier is worth keeping for a fixed schema with in-domain training data. For an open-ended description interface, the evidence points to a larger model or per-field training, not a frozen small model.

## Data

| Split | Source | Size | SHA-256 (first 16) |
|---|---|---|---|
| calibration | G1, my hand-written templates | 96 letters (3 variants × 32 families), 7 descriptions | `df9d2b85d0b6db51` |
| train | G1 | 960 letters | `33627219b7d69482` |
| test | G2, Qwen-written templates I reviewed; name pools disjoint from G1 | 96 letters, 120–1,449 words | `1f5448c0e0e1d4f4` |
| dev | earlier pilot, converted | 90 letters | `0be0a05decf3877d` |
| cuad_train / cuad_cal | CUAD v1 official train, split 80/20 by contract (seed 0) | 326 / 82 contracts | `b7b94dc38b3609fa` / `6a3e7460d95e1c27` |
| cuad_test | CUAD v1 official test | 102 contracts | `fafad9dc0393ada9` |

- **Synthetic letters:**
  - 13 fields, including 4 contrast pairs: employer ↔ recruitment_agency, hiring_manager ↔ signatory, acceptance_deadline ↔ document_deadline, joining_bonus ↔ relocation_allowance.
  - Each family has base, swap and absent variants.
  - A manifest crosses absent member × placement × wording × duplicate (32 cells per pair).
  - Seven descriptions per field (d0–d6) from six sources: label, my definition, Codex, Qwen, Claude in candidate voice, Gemini and GPT. The headline metric is recall on the worst of the seven.
  - Field spec: `annotation/fields.json`, hash `c0a38679095977c2`.
- **CUAD:**
  - Hendrycks et al., NeurIPS 2021 Datasets and Benchmarks, CC BY 4.0. `data.zip` SHA-256 `f8161d18…b999a`.
  - Scope is the look-alike date pair Agreement Date ↔ Effective Date. On the test split, Effective Date is absent in 32 of 102 contracts and Agreement Date in 9.
  - Other CUAD categories are clause-length or multi-valued, so a single-span extractor does not fit them.

**Limits that apply to every synthetic number:**
- The blind test is synthetic, not human-written as PLAN A asks, so the synthetic results are a diagnostic.
- I wrote G1 and reviewed G2.
- Train and calibration share generator G1.
- The keyword rules were written by the person who wrote the templates, so they are an optimistic upper bound.

## Protocol

- **Engines:**
  - GLiNER2.5-base `fastino/gliner2.5-base-v1@07d99c0`, keyed by field name with the description. Neutral keys were worse on calibration (F1 0.64 vs 0.82).
  - CalOn 0.6B `calon-ai/calon-0.6b@7b7397e`, run on CPU with the SDPA math kernel.
  - Both run on 300-word paragraph-aligned windows.
- **Candidates:**
  - a typed GLiNER proposer that sees no descriptions; candidate recall on calibration 0.993 at 4.4 candidates per query;
  - GLiNER top-3 values per field; candidate recall 0.943.
  - Every occurrence of a candidate is scored in a ±200-character context with the candidate marked «…».
- **Verifiers:**
  - frozen NLI `cross-encoder/nli-deberta-v3-base@6c749ce`. The hypothesis wording ("«X» is <noun phrase of the description>") was chosen on calibration over two alternatives (0.494 vs 0.453 and 0.413).
  - frozen GLiNER2.5-Decide `fastino/GLiNER2.5-Decide@9d1bfb8`, 486M parameters measured (the model card states 340M). Candidates are GLiNER top-3.
  - trained verifiers fine-tuned from `cross-encoder/nli-deberta-v3-small@fa28048` (142M). Training settings: 2 epochs, lr 3e-5, batch 16, MPS. Training descriptions are disjoint from d0–d6; the closest pair has Jaccard similarity 0.67.
- **Trained verifiers:**

| Model | Training data | Examples | Seconds |
|---|---|---|---|
| verifier-small | paired contrast data | 40,000 | 1,643 |
| verifier-small-paired16k | paired, capped to the control budget | 16,245 | — |
| verifier-small-unpaired | no paired look-alikes (equal-budget control) | 16,245 | — |
| verifier-small-nodate | paired, acceptance/document deadline pair held out | 40,000 | — |
| verifier-cuad | cuad_train | 16,768 | about 2,000 |

- **Selection rule, fixed before test:**
  - On calibration, take the highest threshold whose worst-description strict recall is ≥ 0.90.
  - If no threshold reaches that, take the best worst-description F1.
  - Thresholds are frozen in `outputs/operating_points.json`.
  - **One amendment, made on calibration before any test scoring:** t = 0 (never abstain) was removed from the grid after the rule picked it for two verifiers.
- **Metrics:**
  - exact-span recall, precision and F1;
  - absent false-match rate;
  - worst-description recall;
  - both roles right across the base/swap pair;
  - 95% CIs from a 1,000-draw family bootstrap.
  - CUAD uses an overlap match, because its gold answers are sometimes whole clauses: correct if the prediction overlaps a gold span with at most half its characters outside it. Exact-span recall is reported alongside.

## Results: synthetic test (G2, thresholds frozen on G1 calibration)

| System | Threshold | Recall [95% CI] | Worst description | Absent FP [95% CI] | F1 | Both roles right across swap |
|---|---|---|---|---|---|---|
| keyword rules (optimistic) | 0.9 | 0.889 [0.865, 0.912] | 0.889 | 0.211 [0.125, 0.312] | 0.897 | 595/896 |
| GLiNER2.5-base | 0.71 | 0.867 [0.848, 0.886] | 0.846 | 0.661 [0.592, 0.725] | 0.842 | 434/896 |
| CalOn 0.6B | 0.46 | 0.705 [0.675, 0.732] | 0.615 | 0.465 [0.390, 0.542] | 0.722 | 443/896 |
| hybrid (GLiNER proposes the value; CalOn's score for that value accepts and cites) | 0.05 | 0.816 [0.798, 0.834] | 0.762 | 0.309 [0.257, 0.364] | 0.857 | 389/896 |
| NLI-base + typed | 0.01 | 0.407 | 0.246 | 0.529 | 0.461 | 125/896 |
| NLI-base + GLiNER top-3 | 0.01 | 0.473 | 0.275 | 0.388 | 0.582 | 166/896 |
| Decide + GLiNER top-3 | 0.09 | 0.796 [0.762, 0.826] | 0.751 | 0.816 [0.765, 0.863] | 0.763 | 340/896 |
| **trained verifier (40k) + typed** | 0.97 | 0.862 [0.845, 0.877] | 0.781 | **0.080 [0.054, 0.110]** | **0.905** | 563/896 |
| trained paired 16k + typed | 0.01 | 0.868 [0.854, 0.881] | 0.810 | 0.117 [0.071, 0.170] | 0.901 | 621/896 |
| trained unpaired 16k + typed | 0.01 | 0.868 [0.852, 0.885] | 0.775 | 0.190 [0.133, 0.254] | 0.901 | 593/896 |
| trained, date pair held out | 0.02 | 0.815 [0.794, 0.836] | 0.743 | 0.156 [0.112, 0.205] | 0.864 | 502/896 |

- Only the rules and the 40k verifier met the 0.90 floor on calibration. Neither meets it on test: the verifier's worst description is d3, and the rules miss G2 wordings.
- **Transfer from G1 to G2 for the 40k verifier:**
  - recall 0.952 → 0.862;
  - worst description 0.904 → 0.781;
  - absent FP 0.042 → 0.080.
  - Some template overfitting is real, but the abstention gain holds up.
- **Unseen field pair (calibration, per field):** the held-out deadline pair reaches recall 0.16 and 0.22 with absent FP 0.78 and 0.67, against 1.00 and 0.00 when that pair is trained. The verifier learns the schema it is trained on. It does not read arbitrary descriptions.
- `employer` is the weakest field for every system. On test the trained verifier reaches 0.54 recall on it.

### Grounding (PLAN C)

Calibration, present paired fields, letters where the value appears twice (n = 2,240):

| System | Right value | Right occurrence | Wrong occurrence |
|---|---|---|---|
| GLiNER | 1,710 | 1,456 | 254 |
| trained verifier | 2,140 | 2,140 | 0 |

Test (G2), same subset (n = 2,240). Each cell is the number of right occurrences out of right values:

| System | Native occurrence | Earliest literal occurrence |
|---|---|---|
| GLiNER | 1,621 / 1,867 | 1,569 / 1,867 |
| CalOn | 1,594 / 1,699 | 1,457 / 1,699 |
| trained verifier | **1,854 / 1,854** | 1,568 / 1,854 |

The typed proposer lists every occurrence and the verifier scores each one in context, so a right value is never placed at the wrong occurrence. Re-pointing any system to the earliest occurrence makes grounding worse, because these letters often state a value first in a non-role context. With no duplicate, value and occurrence counts are equal for all systems. Source: `outputs/final_tables.json`.

## Results: dev pilot (90 letters, a third writing style; employer ↔ recruitment_agency only)

The pilot's acceptance deadline is labelled "within seven days" in every letter. That is a relative phrase, not a date, so every system scores 0 on it. It is a labelling-convention mismatch, so it is excluded here.

| System | Recall [95% CI] | Worst description | Absent FP | F1 | Swap both |
|---|---|---|---|---|---|
| keyword rules | 0.640 [0.51, 0.75] | 0.640 | 0.033 | 0.744 | 70/210 |
| GLiNER | 0.389 [0.29, 0.50] | 0.280 | 0.595 | 0.388 | 27/210 |
| CalOn | 0.710 [0.64, 0.77] | 0.640 | 0.567 | 0.740 | 69/210 |
| hybrid | 0.623 | 0.553 | 0.348 | 0.691 | 40/210 |
| trained verifier (40k) | 0.458 [0.37, 0.54] | 0.313 | 0.019 | 0.619 | 22/210 |
| trained paired 16k | 0.523 | 0.340 | 0.114 | 0.648 | 41/210 |
| trained unpaired 16k | 0.457 | 0.320 | 0.067 | 0.605 | 32/210 |
| NLI-base + GLiNER top-3 | 0.490 | 0.127 | 0.367 | 0.540 | 34/210 |

Decide was not run on dev: at 0.15–0.33 s per pair on CPU, the calibration and test runs took 6,188 s and 4,145 s.

On unfamiliar phrasing ("Harbor Loom conducted the search that led to this offer"), the trained verifier stays cautious but misses about half the fields.

## Results: CUAD test (102 real contracts; thresholds frozen on cuad_cal)

Candidates come from a broad date-phrase regex. Its candidate recall on test is 90/93 for Agreement Date and 59/70 for Effective Date; the misses are clause answers with no date. **Leak:** I shaped the regex partly from test misses. Train-split recall is similar (281/299). CalOn was not run, because the CPU estimate on these long contracts was about 8 hours.

| System | Threshold | Overlap recall [95% CI] | Exact recall | Worst description | Absent FP | F1 | Both dates right |
|---|---|---|---|---|---|---|---|
| rules (first date; date after "effective") | — | 0.564 [0.51, 0.63] | 0.497 | 0.564 | 0.293 | 0.615 | 30/195 |
| GLiNER2.5-base | 0.53 | 0.335 [0.27, 0.41] | 0.256 | 0.319 | 0.756 | 0.313 | 13/195 |
| NLI-base + regex candidates | 0.01 | 0.524 [0.46, 0.59] | 0.442 | 0.417 | 0.667 | 0.501 | 52/195 |
| Decide + regex candidates | 0.45 | 0.374 [0.29, 0.46] | 0.317 | 0.350 | 0.902 | 0.340 | 43/195 |
| offer-letter verifier (zero-shot) | 0.10 | 0.333 [0.27, 0.40] | 0.311 | 0.270 | 0.268 | 0.418 | 27/195 |
| **CUAD-trained verifier** | 0.01 | **0.714 [0.64, 0.78]** | 0.638 | 0.712 | 0.691 | **0.684** | **103/195** |

- **Secondary operating point**, also chosen on cuad_cal: the lowest threshold with calibration absent FP ≤ 0.10.

| System | Threshold | Recall | Absent FP | F1 |
|---|---|---|---|---|
| CUAD-trained | 0.45 | 0.593 | 0.228 | 0.688 |
| NLI-base | 0.99 | 0.202 | 0.057 | 0.307 |
| Decide | 0.91 | 0.008 | 0.073 | 0.015 |

  - GLiNER and the offer-letter verifier never reach FP ≤ 0.10 on calibration.
  - The calibration false-match estimate is noisy, because cuad_cal has only 19 absent queries per description.
- No system meets the plan's targets on real contracts.
- In-domain training gives the clearest gain, as on synthetic data.
- The offer-letter verifier does not transfer to a new document type.

## Latency (CPU, 4 threads, batch one, slot d1, test letters, excluding model load)

All 13 fields for one description per letter, 96 test letters (120–1,449 words). Each pipeline ran in its own process on an otherwise idle machine. Raw numbers: `outputs/latency.json`.

| Pipeline | p50 ms | p95 ms | max ms | Cold load s | Peak RSS MB |
|---|---|---|---|---|---|
| GLiNER2.5-base | 285 | 928 | 952 | 3.8 | 2,336 |
| typed proposer + trained verifier | 736 | 3,631 | 3,773 | 3.4 | 4,105 |
| CalOn 0.6B (SDPA math kernel) | 1,675 | 5,987 | 7,424 | 4.3 | 16,384 |
| hybrid (GLiNER + CalOn) | 2,052 | 7,111 | 8,838 | 8.8 | 16,978 |

**No pipeline meets the plan's target of p95 ≤ 250 ms per letter.**
- **Typed + trained:** cost grows with the number of candidate occurrences on long letters. It scores every occurrence of every same-type value for every field, with no batching across letters. A cap on candidates per field, or MPS inference, are the obvious levers, but neither has been measured.
- **CalOn:** its peak memory is probably caused by the CPU math-attention substitution. This is not profiled.

The plan's target is p95 ≤ 250 ms per letter.

## What this means for the plan

- **Milestone A:** done, with a synthetic blind test. Human-written blind letters (PLAN A) are still needed before any transfer claim. The dev and CUAD results show why: every number dropped on text the generators did not produce.
- **Milestone B:** no configuration meets the role and absence criteria on independent data. Per the plan's rule, report the failing stage:
  - candidate generation is not the bottleneck (typed recall 0.99);
  - **verification under distribution shift is**, especially `employer` and unseen wordings.
  - The best candidate for a fixed schema is typed proposer + trained verifier, with paired contrast data.
- **Milestone C:** an occurrence-level verifier solves repeated-value grounding on synthetic data. Packaging is not justified until B passes.
- **Next evidence to collect, proposed:**
  1. about 30 human-written offer-letter families, as the plan specifies;
  2. train the verifier on a mix of generators and real letters, then measure transfer on letters from a held-out author;
  3. a larger-model reference, for example a 4B instruction model, to see whether description-following abstention is reachable at all on this test;
  4. relabel the pilot deadline convention if the pilot stays in use.

## Reproduce

All commands run from `next_v2/experiment/` with `P=~/.venvs/nlu-regex/bin/python`.

```bash
# data
$P gen_letters.py ...            # see data/*_manifest.json for the exact arguments
$P cuad_prep.py
# engines and candidates
for sp in calibration test dev; do for en in gliner typed calon; do $P run_engines.py $en $sp; done; done
# verifiers
$P train_verifier.py --out models/verifier-small
$P train_verifier.py --out models/verifier-small-unpaired --unpaired --max-examples 16245
$P train_verifier.py --out models/verifier-small-paired16k --max-examples 16245
$P train_verifier.py --out models/verifier-small-nodate --holdout-pair date
./run_verify_all.sh
# selection on calibration, then frozen scoring
$P evaluate.py select --systems rules gliner calon hybrid verify:verify_trained-small_typed_calibration ...
$P final_tables.py
# CUAD
$P cuad_run.py gliner cuad_cal; $P cuad_run.py gliner cuad_test; $P cuad_run.py train
$P cuad_run.py verify <scorer> cuad_cal|cuad_test [--tag=...]; $P cuad_run.py eval
# latency
$P bench.py gliner; $P bench.py calon; $P bench.py hybrid; $P bench.py typed+trained
```

Raw predictions, score caches and metadata (including revisions, parameter counts and seconds) are in `outputs/`.
