# 00 · A benchmark for role, occurrence, and owner

A payroll register lists the same ₹18,000 amount twice. Asking for Rina’s net pay can produce three outcomes: the wrong amount, the right amount highlighted on the other employee’s row, or the right amount and evidence attached to the wrong record. Give each outcome its own score. This shared annotation also lets the team evaluate the first three ideas without building three datasets.

## Pilot design

Use three document kinds, for example offer letters, payroll registers, and invoices. An illustrative evaluation budget is 30 separately drafted synthetic base cases per kind. Produce a role swap and an absent-field version of each base: **90 bases, 90 swaps, 90 absent variants, 270 documents**. A pair is the base and its swap. There are 30 pairs per kind. Add separate training and development material. Keep all siblings, issuer layouts, and paraphrases of a template on one side of the split. Count the independent human-written holdout separately from the 270 synthetic documents. Reserve human-written evaluation cases with wording and layouts unseen in training. Contrast sets are an established evaluation technique. [Contrast sets](https://aclanthology.org/2020.findings-emnlp.117/)

Annotate the field definition, owner, permissible values, accepted character intervals, and ordered fragments or page boxes where relevant. Record whether aliases count as accepted evidence for that field. Distinguish present, absent, and ambiguous in gold labels. Have two reviewers independently label a stratified sample, report pre-adjudication agreement on presence, role, and span, and retain disputed cases for a separate ambiguity report.

With roughly 25% discordant paired outcomes, a two-sided 5% test and 80% power, the normal approximation gives a detectable difference of about 15 percentage points across 90 pairs or 25 points across 30. These are planning estimates sensitive to discordance and clustering. Treat each kind’s pilot scores as descriptive. Report parameters beside every model score.

## Scoring and fair comparisons

- Compare methods on identical text or identical PDFs. Publish the score for each input condition. Use exact-span macro F1, both-members-correct rate on swaps, and false positives per absent query. Report by field and document kind.
- For a prediction withheld for review, record coverage and precision among accepted predictions. Give the accepted count. A low score or a candidate-level null cannot certify document-level absence. Calibrate each engine on separate development data, lock its thresholds, and measure issuer shift on held-out documents.
- For paired differences, resample independent base cases with all variants together. Where templates are reused, respect template clusters and show per-template results. Three document kinds give little evidence about generalisation to an unseen industry. Choose practical win margins on development data before opening the test labels.
- Keep role, occurrence, owner, boundary, missing candidate, and OCR errors individually countable. Mark the first failing stage as well as downstream consequences. Keep computed values outside the exact-span denominator and report their own coverage.

CPU scoring and cached model outputs suffice. Run the public benchmark scorer only for tasks with matching inputs and outputs. Keep external scores alongside the bespoke diagnostic results. [Earlier evaluation review](../next/00_shared_evaluation_set.analysis.md) · [ExtractBench Pro protocol](https://github.com/run-llama/ExtractBench/blob/main/docs/extractbench-pro.md)
