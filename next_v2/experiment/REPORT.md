# Role-aware extraction with abstention: results

Milestones A–C of [PLAN.md](../PLAN.md), plus a public-benchmark check on CUAD. Every number in this report is **measured locally** unless marked otherwise. Machine: Apple M5 Pro, 15 cores, 24 GB, macOS 27.0.1. Software: Python 3.11.18, torch 2.15.0, transformers 5.24.1, gliner2 2.2.0. Run dates: 2026-11-29 and 2026-11-30.

## Short answer

1. **Small extractors used off the shelf do not abstain.** On synthetic offer letters, GLiNER2.5-base answers 66% of queries whose field is absent. CalOn answers 47%, GLiNER2.5-Decide 82%, and a frozen NLI cross-encoder 39–53%. On real CUAD contracts the rates are 76% for GLiNER, 90% for Decide and 67% for NLI. GLiFormer 0.4B v1.5 (Knowledgator, released 2026-11-20, tested 2026-12-02) answers 50% on synthetic letters, 93% on CUAD and 88% on audited FCC invoices ([below](#gliformer-04b-v15-a-newer-zero-shot-encoder-2026-12-02)). None of them meets the plan's targets: worst-description recall ≥ 0.90 and absent false matches ≤ 10%.
2. **A small cross-encoder trained per schema is the best system found, but only inside its training distribution.** It is nli-deberta-v3-small (142M parameters) fine-tuned for 27 minutes on a laptop GPU (MPS) on synthetic contrast data. It is shown candidates from a description-free type proposer.
   - On held-out synthetic letters from a different generator, it cuts absent false matches from 0.66 (GLiNER) to 0.08 and has the best F1 (0.905).
   - It does **not** transfer to an unseen field pair. With the date pair held out, deadline recall is about 0.2.
   - It loses about half its recall on a third writing style (the dev pilot, 0.46).
   - It fails on contracts (CUAD, 0.33).
3. **Training on paired look-alikes beats unpaired data at an equal budget, modestly.** On test, absent false matches are 0.117 vs 0.190 and both roles are right across a swap 621 vs 593 times out of 896.
4. **Training on real in-domain data is what works on real text.** A verifier trained on CUAD's training contracts reaches 0.71 recall on the CUAD test, against 0.56 for rules and 0.34 for GLiNER. Even so, no system on CUAD keeps absent false matches near 10% at useful recall.
5. **Latency:** no pipeline meets p95 ≤ 250 ms per letter on CPU. GLiNER reaches 928 ms p95, and typed proposer + trained verifier 3.6 s.
6. **Grounding:** GLiNER often finds the right value at the wrong occurrence when a value repeats. The verifier scores each occurrence in context and does not make this error.
7. **Local LLMs of 9B or less are the stronger default on new documents** (follow-up P1/P3, [below](#p1-and-p3-local-llm-baselines-and-real-invoices-2026-11-30-to-2026-12-01)). Qwen3.5 9B, asked to extract from the whole document, beats or ties the trained verifier on F1 on synthetic letters, the dev pilot, CUAD and real FCC invoices (0.871 vs 0.819). It needs no training data. The verifier keeps the lowest absent false-match rate only on the synthetic data it was trained for.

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

## P1 and P3: local LLM baselines and real invoices (2026-11-30 to 2026-12-01)

Follow-up work from [FOLLOWUP_PLAN.md](../FOLLOWUP_PLAN.md). Full tables with bootstrap 95% CIs are in `outputs/p1_tables.md`, written by `p1_tables.py`. All results are measured locally except the hosted reference, which was run through OpenRouter on public or synthetic documents only.

**Systems compared.**
- **Local LLMs.** Following Anuj's cap, these are open models of 9B or less, run in Ollama 0.40.10 with temperature 0, seed 0 and thinking off: `qwen3.5:9b`, `qwen3.5:4b`, `ministral-3:8b` and `gemma4:e4b`.
- **Hosted reference.** Claude Haiku 5.5 through OpenRouter, total spend $2.21.
- **Two prompting roles** (`llm_baseline.py`), both using neutral field keys and JSON-schema output:
  - **extract:** the model reads the whole document and the field descriptions, and returns a value with a supporting quote, or null.
  - **decide:** the model gets the same numbered candidates the verifier sees, each with its context, and returns a candidate id or null.
- **Documents.** CUAD and FCC prompts use the first 60k characters of each document. For FCC decide, candidates come from that same window and the context around each is 60 characters.
- **Inputs per split.** The dev pilot (90 synthetic, agent-written letters; see `pilot/README.md`) was run only on the local models; keeping it local was a cautious choice at run time, not a data restriction. The synthetic test used all 7 descriptions; every other split used description d1.
- **Failures.** One 231k-character FCC invoice failed in decide for Ministral (timeout) and Gemma (request rejected). It is scored as "no answer".

**P3 data: RealKIE FCC invoices.** These are political-ad invoices from RealKIE (Townsend et al. 2024; Zenodo 13327077; CC BY-NC 4.0), prepared by `fcc_prep.py`. The official splits are 221 train, 75 val and 74 test. The look-alike pairs are:
- `advertiser` ↔ `agency` (two organisations on the same invoice);
- `gross_total` ↔ `net_amount_due` ↔ `agency_commission` (three amounts on the same invoice).

A 142M verifier was trained on FCC train (51,738 pairs, `models/verifier-fcc`). Thresholds were chosen on val, and test was scored once.

**FCC label audit.** Every system "found" an advertiser on most invoices labelled as having none, so I hand-checked those 6 test invoices.
- One (`538a2870`) has no labels for any field, although it names an advertiser and an agency.
- Each of the other five prints an unlabelled advertiser- or agency-like name, such as a bill-to line, a campaign name or a "Bill Address" entry.
- The "audited" score drops the unlabelled invoice and does not score advertiser-absent cases (`fcc_run.AUDIT_*`).
- The audit lowers absent false matches for every system but does not change the ranking.

**Extended FCC label audit (2026-12-04).** I checked every absent `advertiser` label in train and val, and every absent `agency` label in all three splits. The record is `outputs/fcc_label_audit.json` (document ids and verdicts only, no RealKIE text).
- **Method.** Three invoice templates print the agency in a fixed slot. On invoices where agency *is* labelled, the slot agrees with the label on 40/42, 7/8 and 32/35 of them: the billing-address party, the "In Account With" party, and the contract "And:" party. Every disagreement is a parsing artefact or labels the station as the agency. I applied these slots to the agency-absent invoices and read the rest of the test ones by hand.
- **Advertiser.** All 12 advertiser-absent invoices in train and val print the client (a "Customer:", "Client:" or "For:" line, or the title). With the 6 test cases, none of the 18 advertiser-absent labels in FCC is a real absence.
- **Agency, test.** 13 of the 21 agency-absent invoices (after dropping `538a2870`) print an agency in the labelled slot. Six are rep-firm (NCC) invoices with no agency named. One is self-billed by the campaign, and one is unclear.
- **Agency, train and val.** At least 19 of 47 (train) and 6 of 20 (val) are label gaps. Those without a matching template were not read, so these are lower bounds.
- **What it means.**
  - The FCC verifier was trained with these gaps as "absent" negatives, so its abstention may be penalised twice: in training and in scoring.
  - `fcc_run.evaluate(audit="v2")` also skips the 13 test agency gaps. That leaves 28 absent queries at d1, so the intervals are wide.
  - Absent false matches drop for almost every system (FCC verifier 0.537 → 0.321; Haiku extract 0.293 → 0.107; qwen3.5:9b extract 0.585 → 0.536). F1 moves by 0.01–0.02. The ranking does not change.
  - The tables below keep the first audit. The `fcc_test_audited2` section of `outputs/p1_tables.md` has the full v2 numbers.

**Results** (F1, absent false-match rate in brackets; CIs in `outputs/p1_tables.md`):

| System | Synthetic test (7 desc.) | Dev pilot (d1) | CUAD test (d1) | FCC test, audited (d1) |
|---|---|---|---|---|
| 142M verifier, trained in domain | 0.905 (0.080) | 0.451 (0.010) | 0.686 (0.244), fp10 point | 0.819 (0.537) |
| qwen3.5:9b extract | **0.953** (0.185) | 0.575 (0.027) | 0.679 (0.439) | **0.871** (0.585) |
| qwen3.5:4b extract | 0.896 (0.340) | 0.562 (0.020) | 0.673 (0.293) | 0.839 (0.683) |
| ministral-3:8b extract | 0.903 (0.174) | 0.478 (0.015) | 0.677 (**0.171**) | 0.763 (**0.317**) |
| gemma4:e4b extract | 0.909 (0.390) | **0.606** (0.016) | 0.617 (0.659) | 0.832 (0.439) |
| best local decide | 0.846 (0.186), Ministral | 0.444 (0.014), Ministral | 0.606 (0.878), qwen 4B | 0.332 (0.927), qwen 9B |
| Haiku 5.5 extract, hosted | 0.922 (0.151) | not sent | 0.752 (0.244) | 0.917 (0.293) |
| Haiku 5.5 decide, hosted | 0.984 (0.103) | not sent | 0.735 (0.171) | 0.855 (0.512) |
| keyword rules / GLiNER | — | — | — | 0.487 / 0.422 |

On the synthetic test the verifier's worst-description recall is 0.781. The best local LLM, Qwen 9B extract, reaches 0.937.

**What this shows.**
1. **Local LLMs of 9B or less, reading the whole document, find present fields better than the per-schema verifier.**
   - Qwen 9B extract beats the verifier on F1 on synthetic, dev and FCC, and ties on CUAD (0.679 vs 0.686).
   - On dev, a writing style neither system was tuned on, all four local extract runs beat the verifier at the same near-zero absent rate. The verifier's advantage there was abstention, and the LLMs abstain about as well.
2. **The verifier abstains best on the synthetic data it was trained for:** absent false matches 0.08 against 0.17–0.39. That edge does not hold on real documents. On CUAD, Ministral extract matches the verifier's best F1 with fewer absent false matches (0.171 vs 0.244). On FCC no system abstains well, the verifier included (0.54).
3. **The decide role does not suit small LLMs.** Given the verifier's candidate list, local models rarely answer "none" (absent false matches up to 0.94). On FCC, where the organisation candidate list is long, they collapse to F1 0.11–0.33. The value of a candidate list depends on the scorer, not on the list.
4. **A hosted model is best overall but is a reference only.** It answers a different question: private documents could not be sent to it.
5. **Cost.**
   - The verifier is 142M parameters on CPU, with a 0.55 GB model file, and needs labelled in-domain training data.
   - The local LLMs need no training. Their Ollama downloads are 4.0 GB (qwen 4B), 6.0 GB (Ministral), 7.6 GB (qwen 9B) and 9.5 GB (Gemma e4b). GPU memory grows with the context window: qwen 4B uses 4.9 GB at 4k tokens, and Gemma used 19.8 GB on a long contract.
   - **Latency, quiet machine** (`run_timing.sh`; 40 synthetic test letters, d1, one call per letter for all 13 fields, model pre-loaded on the GPU), p50 / p95 in seconds:

     | System | p50 | p95 |
     |---|---|---|
     | 142M verifier, CPU (96 letters, `outputs/latency.json`) | 0.74 | 3.63 |
     | gemma4:e4b extract | 3.58 | 4.30 |
     | qwen3.5:9b extract | 8.27 | 10.38 |
     | qwen3.5:4b extract | 9.04 | 10.24 |
     | ministral-3:8b extract | 14.50 | 17.75 |

     The verifier is 5–20× faster at the median on CPU alone, but its p95 is close to Gemma's because cost grows with the number of candidates. Qwen 4B is not faster than Qwen 9B in extract, even though both write about 600 output tokens per letter. I did not profile why. Ministral is the slowest, and in exchange it abstains best among the LLMs.

**The claim narrows to this.** A small trained verifier is the cheapest local option with the best abstention on in-distribution text. For accuracy on new real documents, an off-the-shelf local 4–9B LLM in the extract role is as good or better, needs no labels, and is the stronger default. "Small fine-tune beats LLMs" is not supported at the ≤9B scale.

## GLiFormer 0.4B v1.5: a newer zero-shot encoder (2026-12-02)

Checked because it was released after the main runs and is pitched as one compact encoder for structured extraction. Measured locally on CPU (6 threads), with the same 300-word windows, field descriptions, calibration rule and scorers as GLiNER2.5.

- **Model:** `knowledgator/gliformer-0.4b-v1.5@f76390d`, 794M parameters with task heads (434M backbone), Apache-2.0. Package `gliformer==0.1.5` in a separate venv (`~/.venvs/gliformer`; it pins its own `gliner` and `transformers`). Apple MPS fails inside the package (float64 cast), so all runs used CPU.
- **API:** `structure()` with a `$root` schema of text fields, one call per window with every field of the document type. The public output keeps only the top value and no score, so `gliformer_run.py` records every span the structuring decoder emits (field, offsets, GLiFormer's own score) through a read-only wrapper on `StructuringDecoder._spans_to_fields`; thresholds are then swept on calibration exactly as for GLiNER.
- **A pitfall worth stating.** In 0.1.5 a `$description` on a plain text field never reaches the model's prompt (the source keeps text fields in the historical `[FIELD] label` form). A first run that passed descriptions that way was in effect names-only: all seven descriptions gave identical spans on all 96 test letters. It is kept as an ablation in `outputs/gliformer_names_only/`. The description was then put in the field label. On calibration, `name : description` (worst-description F1 0.750) beat the description alone (0.747) and names only (0.729), so it was used for every test split.

Results (thresholds frozen on calibration; 95% bootstrap CIs; synthetic over all 7 descriptions, other sets on d1 as in the P1 tables):

| Test set | System | Recall | Absent FP | F1 |
|---|---|---|---|---|
| Synthetic test | GLiFormer, t=0.34 | 0.771 [0.74, 0.80] | 0.502 [0.45, 0.56] | 0.795 [0.77, 0.82] |
| | GLiNER2.5-base, t=0.71 | 0.867 | 0.661 | 0.842 |
| | 142M verifier (offer-trained) | 0.862 | 0.080 | 0.905 |
| Dev pilot, d1 | GLiFormer | 0.383 | 0.048 | 0.362 |
| | GLiNER2.5-base | 0.279 | 0.119 | 0.232 |
| CUAD test, d1 | GLiFormer, t=0.49 | 0.196 | 0.927 | 0.186 |
| | GLiNER2.5-base, t=0.53 | 0.344 | 0.756 | 0.322 |
| FCC test audited, d1 | GLiFormer, t=0.14 | 0.577 | 0.878 | 0.547 |
| | GLiNER2.5-base, t=0.79 | 0.401 | 0.512 | 0.422 |
| | 142M verifier (FCC-trained) | 0.824 | 0.537 | 0.819 |

Names-only ablation (same thresholds rule): synthetic F1 0.781 with absent FP 0.625, CUAD 0.249 with 0.854, FCC 0.470 with 0.882.

**What it shows.** GLiFormer abstains better than GLiNER on synthetic letters (50% vs 66% absent false matches) and is the strongest off-the-shelf extractor on the dev pilot and FCC, but it still answers half of the absent-field queries on in-distribution letters and most of them on real documents. On CUAD it is worse than GLiNER. Its worst-description recall (0.689) is also lower than GLiNER's (0.846), so it is more sensitive to wording. No threshold reaches absent FP ≤ 0.10 on CUAD or FCC at useful recall (fp10 recall 0.01 and 0.09). Finding 1 stands with a newer and larger encoder. The vendor's own evaluation does not measure absent fields.

**Time.** About 2.6 hours wall-clock on CPU for all test splits in two parallel jobs, plus 16 minutes per calibration run. CUAD dominates (about 8,000 windows per split across the three descriptions).

## Candidate-list length as a controlled variable (2026-12-04)

Do small LLMs in the decide role answer missing fields more often as the candidate list grows? The script is `cand_length.py` and the results are in `outputs/cand_length.json`. All numbers are measured locally on the M5 Pro GPU through Ollama. I used the same system message, prompt wording, schema and settings as the decide role.

- **Letters.** The 32 synthetic test letters of the "absent" variant, description d1. Each letter has 12 fields: 4 absent, so 128 absent queries per condition.
  - `work_location` is left out. It is the only location field, so no other field's value can serve as a role-free distractor.
- **List length.** N ∈ {1, 2, 4, 8, 16} candidates per field. A present field gets its gold occurrence plus N−1 distractors; an absent field gets N distractors.
- **Distractors**, in this order:
  - same-type candidates from the letter itself, excluding the gold value;
  - then same-type values labelled as a different field in letters of other families, so no distractor has the described role.
- **Two arms:**
  - *matched*: the prompt shows only the passages in the lists.
  - *fixed*: the prompt always shows the N=16 passages (about 39k characters), and only the "choose from" list changes.

**Absent false-match rate** (128 absent queries per cell; Δ = N16 − N1 with a 95% bootstrap CI over letters):

| Model | Arm | N=1 | 2 | 4 | 8 | 16 | Δ 95% CI |
|---|---|---|---|---|---|---|---|
| qwen3.5:9b | matched | 0.76 | 0.73 | 0.76 | 0.97 | 0.99 | [0.11, 0.38] |
| qwen3.5:9b | fixed | 1.00 | 1.00 | 0.98 | 1.00 | 0.99 | [−0.02, 0.00] |
| ministral-3:8b | matched | 0.05 | 0.13 | 0.20 | 0.66 | 0.88 | [0.78, 0.88] |
| ministral-3:8b | fixed | 0.61 | 0.73 | 0.75 | 0.88 | 0.88 | [0.17, 0.36] |
| gemma4:e4b | matched | 0.80 | 0.54 | 0.66 | 0.96 | 1.00 | [0.11, 0.30] |
| gemma4:e4b | fixed | 0.99 | 0.97 | 0.97 | 0.98 | 1.00 | [0.00, 0.02] |
| qwen3.5:4b | matched | 0.77 | 0.75 | 0.95 | 1.00 | 1.00 | [0.16, 0.33] |
| qwen3.5:4b | fixed | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | [0.00, 0.00] |

**What it shows:**
- **Longer lists, more answers.** When the prompt grows with the lists, all four models answer missing fields more often as N rises, and every Δ interval excludes zero. Ministral goes from 0.05 to 0.88.
- **Prompt size matters most.** With the 16-candidate prompt fixed, three of the four models answer almost every missing field even when only one candidate is allowed. At N=1 the fixed arm is 0.61–1.00, against 0.05–0.80 in the matched arm.
- **List length adds something of its own,** but this is visible only for Ministral: 0.61 → 0.88 at fixed prompt size. The other three are already at the ceiling.
- **The paper's claim, restated.** "The effect grows with candidate count" holds, but mainly through how many candidate passages the model reads, not how many it may choose from.

**Limits:**
- **Foreign passages.** From N=8 on, and in every fixed-arm prompt, most distractors come from other letters. "More passages" and "passages from other documents" are therefore confounded.
- **Accuracy at large N is not interpretable.** Present-field accuracy collapses with N (qwen3.5:9b goes from 1.00 to 0.14), mostly because models pick passages from other letters. Those passages are labelled as other fields, but their ±200-character context often contains the queried role's wording, so they are partly artefacts of the design.
- **What would separate them:** long single documents with many genuine same-type values.

## Fine-tuned generative baseline: Qwen3-0.6B (2026-12-05)

Does the 142M verifier's selectivity come from fine-tuning, or from the cross-encoder design? To answer that, I fine-tuned a small generative model on the same supervision. The code is `gen_baseline.py` and the run script `run_gen_baseline.sh`; weights are in `models/gen-qwen3-0.6b/` (git-ignored).

**Setup:**
- **Model:** `Qwen/Qwen3-0.6B@c1899de`, fully fine-tuned on the M5 Pro GPU (MPS). Weights fp32 with bf16 autocast; 1 epoch; lr 2e-5; batch 4 × 2 accumulation; 6,340 s.
- **Data:** one example per (G1 train letter, field), 12,480 in all, each with one description drawn at random from `pools/train_descriptions.json`. These are the same letters and descriptions the verifier was trained on, and they don't overlap d0–d6.
- **Format:** `Document / Field: <description> / Answer:` → ` value ||| quote` or ` null`. Loss is on the answer tokens only. The quote picks the occurrence through `llm_baseline.locate()`, as in the LLM extract role.
- **Score:** 1 − P(` null`) at the first answer token. When greedy decoding answers null, a value is decoded with ` null` banned, so every query has a candidate and thresholds can be swept.
- **Operating points:** "as returned" is score ≥ 0.5. "Calibrated" is the floor rule on G1 calibration, which chose t = 0.999 (calibration recall 0.982, worst description 0.946, absent FP 0.004).

**Results** (measured locally; bootstrap 95% CIs in `outputs/p1_tables.md`):

| Split | System | Recall | Worst desc. | Absent FP | F1 | Swap |
|---|---|---|---|---|---|---|
| Synthetic test (7 desc.) | Qwen3-0.6B fine-tuned, as returned | 0.963 | 0.948 | 0.013 [0.00, 0.03] | 0.972 [0.96, 0.98] | 751/896 |
| | Qwen3-0.6B fine-tuned, calibrated t=0.999 | 0.894 | 0.858 | 0.002 | 0.940 | 546/896 |
| | 142M verifier, t=0.97 | 0.862 | 0.781 | 0.080 | 0.905 | 563/896 |
| | qwen3.5:9b extract (not fine-tuned) | 0.960 | 0.937 | 0.185 | 0.953 | 817/896 |
| Dev pilot (d1) | Qwen3-0.6B fine-tuned, as returned | 0.179 | — | 0.003 | 0.225 | 1/30 |
| | 142M verifier, t=0.97 | 0.388 | — | 0.010 | 0.451 | 7/30 |
| | qwen3.5:9b extract | 0.600 | — | 0.027 | 0.575 | 28/30 |

**What it shows:**
- **Fine-tuning, not architecture, gives in-distribution selectivity.** On the synthetic test the fine-tuned 0.6B model beats the 142M verifier on every measure. It is the first local system to meet both targets: worst-description recall ≥ 0.90 and absent FP ≤ 0.10. The hosted Haiku decide reaches 0.985 / 0.103.
- **It transfers worst of the fine-tuned systems.** On the dev letters (a third writing style) it answers null on 63 of 70 employer queries and 37 of 80 agency queries, with scores around 0.001. Recall is 0.179, half the verifier's. The cross-encoder generalises better to new phrasing.
- **Calibration costs recall here.** The floor rule picks t = 0.999 because calibration is near-perfect, so "as returned" is the better operating point on both splits.
- **Not run:**
  - CUAD and FCC: their documents are 10–30× longer than the training letters.
  - CPU latency: not measured.
  - Only one seed and one model size were tried.

## Real offer letters from SEC filings (2026-12-05)

**Question:** do the offer-letter results hold on real letters? All numbers are measured locally.

**Data** (`edgar_prep.py`):
- **Selection:** a fixed rule applied before any system ran: EDGAR full-text search for `"offer letter" "sign-on bonus"` in Form 8-K EX-10 exhibits, most recent first, one letter per company, from 2017 on, offer letters to a named person only (no amendments or side letters), under 4,000 words. The first 20 that pass were kept; filed 2019 to 2026, 1,300 to 3,300 words.
- **Labels:** all 13 fields per letter, in `edgar_labels.json` as (value, quote) pairs with the rules used: 175 present, 84 absent, 1 ambiguous. `annual_ctc` is always absent (US letters state no CTC) and `recruitment_agency` never appears.
- **Provenance:** labels were drafted by Claude from the text. They are pending the author's review (`edgar_prep.py review`, then `apply`); these numbers will be rerun after it.
- **Redistribution:** the text is fetched from EDGAR by script (generic research User-Agent) and not committed.

**Run:** `run_edgar.sh`, description d1, every threshold frozen earlier (verifier t=0.97, GLiNER t=0.71, generative model as returned). No hosted model was called.

| System | Recall | Absent FP | F1 | Recall, value at any occurrence |
|---|---|---|---|---|
| 142M verifier (offer-trained) | 0.314 | **0.060** | 0.375 | 0.360 |
| Qwen3-0.6B fine-tuned, as returned | 0.440 | 0.179 | 0.484 | 0.480 |
| GLiNER2.5-base | 0.497 | 0.762 | 0.424 | 0.634 |
| qwen3.5:9b extract | 0.766 | 0.071 | **0.759** | 0.811 |
| gemma4:e4b extract | **0.771** | 0.155 | 0.750 | 0.806 |
| qwen3.5:4b extract | 0.720 | 0.071 | 0.730 | 0.766 |
| ministral-3:8b extract | 0.691 | 0.095 | 0.680 | 0.760 |

95% CIs are in `outputs/p1_tables.md` (section `edgar`).

**Per field, found / present** (verifier, generative, qwen3.5:9b):
- employer: 5, 6, 17 of 20;
- candidate: 3, 12, 19 of 20;
- joining_bonus: 10, 14, 19 of 20;
- base_salary: 8, 10, 15 of 20;
- signatory: 8, 10, 18 of 20.

**Reading:**
- **Local LLMs win clearly on real letters.** They lead by 0.2 to 0.4 F1, with absent false matches as low as the verifier's (0.071 vs 0.060).
- **The two fine-tuned models swap order.** On the synthetic dev letters the verifier was ahead; here the generative model is (F1 0.484 vs 0.375). Neither transfers from synthetic training letters to real ones.
- **The scoring rule is not the cause.** Counting a value at any occurrence instead of the labelled one raises recall by at most 0.14 and changes no ranking.
- **Consistency:** this matches CUAD and FCC. For new real documents, the local LLM in the extract role is the stronger default.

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
  3. ~~a larger-model reference~~: done in P1. Local 4–9B LLMs in the extract role find fields better, and abstain about as well on dev and CUAD;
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
# P3: RealKIE FCC (unzip fcc_invoices.zip from Zenodo 13327077 into data/realkie_raw/fcc/)
$P fcc_prep.py; ./run_fcc.sh; $P fcc_run.py gliner fcc_cal; $P fcc_run.py gliner fcc_test
$P fcc_run.py eval rules gliner trained-fcc trained-offer
# GLiFormer (separate venv: python3.11 -m venv ~/.venvs/gliformer; pip install gliformer==0.1.5)
~/.venvs/gliformer/bin/python gliformer_run.py synthetic calibration; ./run_gliformer.sh
$P evaluate.py select --systems gliformer; $P evaluate.py score test --systems gliformer
$P cuad_run.py eval rules gliner gliformer nli-base decide trained-offer trained-cuad
$P fcc_run.py eval rules gliner gliformer trained-offer trained-fcc
# P1: LLM baselines (Ollama models pulled locally; OpenRouter only for public/synthetic splits)
./run_llm_local.sh; ./run_openrouter.sh; ./run_timing.sh
$P llm_baseline.py score; $P p1_tables.py
# live progress while runs are going: ./dashboard.sh  (http://127.0.0.1:8501)
```

Raw predictions, score caches and metadata (including revisions, parameter counts and seconds) are in `outputs/`.
