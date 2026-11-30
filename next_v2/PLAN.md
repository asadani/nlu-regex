# Plan for a local, role-aware document extractor

**First release.** A developer passes English text and a field description such as “the organisation that will employ the applicant.” The library returns the organisation and highlights the passage establishing that role. If the letter names only the recruiter, the employer query should return no match. The research question is whether a deployed system under one billion parameters can do this more accurately than an existing local extractor at a useful latency on the 24 GB M5 Pro.

The release must work for fields described in the caller's own words, not only for organisations. Within offer letters it covers at least four entity types with natural look-alikes: organisations (employer, recruiter, parent company), people (candidate, signatory, hiring manager), dates (offer date, start date, acceptance deadline) and amounts (base salary, joining bonus, annual CTC). Every field is evaluated with several independently written descriptions, and the operating point is chosen on the weakest description, not the best one. [Plan review](plan_review.md)

**Status 2026-11-30.** Milestones A–C have been run with a synthetic blind test, plus a CUAD check on real contracts. Results: [experiment/REPORT.md](experiment/REPORT.md). No configuration meets the B criteria on independent data. A per-schema trained verifier is the best candidate inside its training distribution, and it does not transfer to unseen fields, unseen writing styles or contracts. Human-written blind letters (A) are still needed.

The five research priorities are approved. The milestones and operating targets below are proposals. The first usable release depends on role selection and text grounding. Owner binding, document arithmetic, and Indian invoices each earn their place through a separate experiment. [Approved ranking](README.md) · [Review](review.md)

## Starting point

The completed pilot contains 30 synthetic offer-letter families, each with a base, a role swap, and an absent-role variant. Both checkpoints have frozen predictions, scores, and run metadata. The following counts are local CPU measurements.

| Engine | Both roles right across swap | False matches on absent queries | Correct citation on 79 shared correct duplicate values | Median time per letter |
|---|---:|---:|---:|---:|
| GLiNER2.5-base, 194M | 24/30 | 29/30 | 42/79 | 40 ms |
| CalOn, 601M | 12/30 | 14/30 | 79/79 | 115 ms |

GLiNER assigned at least 0.90 confidence to 25 of its 29 absent-field false matches. CalOn’s 14 false matches all occurred on the 20 missing-employer queries. Which role was absent varied with copy-line placement, and all duplicate distractors were distribution lines. The pilot is now development evidence. Use it to diagnose errors and replay changes. Independently written letters must decide whether the improvement transfers. [Pilot report, corpus, and caches](pilot/README.md)

**Frozen scores do not separate present from absent roles.** A threshold sweep and an agreement rule on the cached predictions (development data, 150 present and 30 absent queries, measured locally):

| Rule | Present correct | Absent false matches | Both roles right across swap |
|---|---:|---:|---:|
| GLiNER, released threshold | 136/150 | 29/30 | 24/30 |
| GLiNER ≥ 0.99 | 113/150 | 16/30 | 15/30 |
| CalOn, released threshold | 114/150 | 14/30 | 12/30 |
| CalOn ≥ 0.8 | 70/150 | 2/30 | 0/30 |
| Accept only if both engines agree | 104/150 | 11/30 | 10/30 |

No frozen operating point combines high present-field recall with few absent false matches, and the engines share the same absent-field mistakes. Both find an organisation that could hold the role rather than the one the clause assigns. A verifier that reads the clause, or a trained scorer, is therefore the expected path, not a fallback. The pilot is synthetic, short (at most 45 words) and single-template, so these counts guide design only.

## What the first release returns

Start with a Python library and a JSON-lines command-line interface that call the same implementation. One query supplies a field name, a natural-language definition, cardinality, and an optional owner. Input text is immutable. Return half-open Unicode character offsets into that exact input. Require `text[start:end] == value` for every verbatim single-span match. Preserve separate evidence intervals if the role is established elsewhere.

| Outcome | Example from an offer letter | Caller receives |
|---|---|---|
| Match | “Cedar will employ you.” | Cedar, its exact location, and the supporting clause |
| No match | The letter explicitly names a recruiting agency and leaves the hiring company unnamed | Empty matches and a status indicating that the engine found no supported match |
| Review | Two inconsistent clauses each identify a different legal employer | The competing candidates, their evidence, and a reason for review |

A no-match status describes the engine’s decision. Only annotation establishes ground-truth absence. Track review separately so a system cannot improve precision merely by withholding most answers. Extend the result with owner IDs, word boxes, or arithmetic operands only in milestones that produce those data.

## Execution order and decision points

| Milestone | Work and dependency | Deliverable and decision |
|---|---|---|
| A · Independent evaluation | Use the pilot’s failure modes to write annotation instructions. Prepare fresh cases before comparing verifiers. | Versioned development, calibration, and blind-test manifests, reviewed labels, and a fixed scoring protocol. |
| B · Role selection and abstention | Compare released extractors, cheap rules, and frozen clause verifiers on A. Prepare the training path in parallel, since the pilot suggests frozen scores will not suffice. | Select the simplest system meeting the role and absence criteria below. Otherwise report which field or stage failed. |
| C · Grounding and first release | Use B’s cached values on repeated-name cases. The grounder can be developed alongside B once predictions exist. | Package a local text extractor when it passes role, grounding, and interface checks. |
| D · Owner binding | Add payroll registers and multi-party prose to the shared schema. Start with gold spans, then pass B/C predictions. | Add owner binding if it improves complete records on unseen document families. |
| E · Rule-conditioned rows | Use a separate table corpus and evaluation harness. Start with clean rows and the relevant clause. | Establish a row-selection result before investing in PDF parsing or claiming a commercial comparison. |
| F · Indian invoices | Inspect public data early. Model evaluation needs fluent review, independent layouts, and text or OCR aligned with gold. | Report a language-specific result only where sample size and annotation support it. |

### A. Build the dataset that decides the first release

Use distinct issuers or authoring templates for development, calibration, and blind testing. Keep every original and its revisions together. The inspected 30 families can supply development examples. For blind testing, begin with 32 fresh human-written or appropriately redacted offer-letter families, counted separately from the synthetic pilot. Thirty-two families let every combination of absent role, distractor placement, wording and duplicate appear exactly once per contrast pair. Calibration families may be synthetic, from templates not used in development. Field set, rules and tooling: [annotation guide](annotation/GUIDE.md). Counterbalance copy-line position, signature blocks, unrelated vendors, explicit role labels, and implicit hiring language independently of which role is absent. Include examples with several valid evidence locations and separately labeled ambiguous cases.

Make the blind letters look like real ones. Specify a length distribution from short notes to 1,500-word letters, so that some exceed CalOn's 1,024-token limit. Include letterheads, signature blocks, CC lines, HR contacts and legal entity suffixes. Label all fields in the release field set, not only employer and recruiter, and choose role pairs from confusions observed in real letters. Write three to five descriptions per field from different authors, terse ("employer") to verbose, and keep them fixed with the split. Consider a real-text slice from public employment agreements (for example SEC EDGAR exhibit 10 filings; check terms and suitability first), and use privately held letters only locally and redacted.

Name the people before authoring starts. Rough effort: 15–20 hours to write 30 realistic base letters, about 5 hours for variants, about 5 hours of double labelling on a stratified sample, and the same again for a 30-family confirmation set reserved for after the first design change.

Two reviewers independently label a stratified sample before adjudication. Record accepted values, offsets, evidence, presence, ambiguity, and family ID. Check source slicing, gold swaps, missing-role balance, and split overlap. Publish pre-adjudication agreement and denominators. Reserve additional fresh families for confirmation if the initial result is close. Thirty pairs per kind are descriptive. Under the review’s planning assumptions they can detect only about a 25-point paired difference; 90 pooled pairs across kinds give roughly 15 points. Resample independent families with their variants intact. [Evaluation protocol](00_evaluation_protocol.md)

### B. Decide whether the clause supports the role

1. Run keyword/proximity rules, GLiNER2.5-base, and CalOn separately on identical paragraph-aligned windows. Measure candidate recall first. A verifier cannot recover a company its proposer missed.
2. Cache the candidates. Score the same marked occurrences five ways: an engine-specific confidence threshold, a clause rule, frozen GLiNER2.5-Decide using the field definition and local evidence, a frozen entailment cross-encoder that tests a hypothesis such as "this clause states that X will employ the candidate", and a hybrid that takes candidates from GLiNER (higher recall: 136/150 in the pilot) and evidence from CalOn (79/79 role-bearing citations). Let the verifier reject all candidates. Inspect type confusions, correct names found in neutral clauses, and missing names separately.
3. Select the architecture and field-specific operating points on development and calibration data. Freeze descriptions, thresholds, candidate caps, tie-breaking, checkpoint revisions, and windowing before scoring blind letters. Use the 1,024-input-token and 32-span-token CalOn limits in the comparison. Report over-limit examples and any cross-window retrieval.
4. Budget the training path from the start. Build a generator for independently written role flips, absences, same-name distractors and description paraphrases while steps 1–3 run. If candidates are available but the frozen verifiers still confuse roles, train a compact scorer on that data. Compare at equal training budget with an unpaired-data control. A new training run needs the fresh confirmation set once the previous blind set has informed a design change.

**Proposed selection rule.** Choose a minimum useful present-field recall on development data before seeing the blind outcomes. Compare absent-field false matches at that recall, then check that both-members-correct swap accuracy, review rate, and per-role coverage remain acceptable. Report counts, family-level uncertainty, and the latency cost. Keep the simplest configuration whose improvement survives the independent set. If no approach improves on thresholding at a comparable recall, keep the baseline and document its operating limits. [Role-selection brief](01_role_aware_span_selection.md)

**Provisional targets** (proposals; confirm on development data before opening blind labels):

| Item | Starting value |
|---|---|
| Baseline to beat | GLiNER2.5-base with a threshold tuned on development data |
| Present-field recall floor | At least 90%, on the weakest description of each field |
| Absent-field false matches | At most 10% of absent queries (3/30 on a 30-family set) |
| Both roles right across swap | Not below the baseline |
| Latency | p95 at most 250 ms per letter, CPU, batch one, excluding model load |

### C. Ground the result and package the text extractor

Hold the upstream value and document fixed. Compare earliest literal occurrence, the best match using heading and neighbouring words, the extractor’s native citation, and a learned reranker only where heuristics leave enough mistakes. Test duplicate names in signature blocks, references, prior employers, and genuine role-bearing clauses. Count accepted evidence alternatives. Report citations gained and lost on matched queries, candidate recall at five, and end-to-end correct value **and** evidence on all queries. A small, perfectly scored subset is insufficient for a release decision. [Grounding brief](02_grounding_repeated_values.md)

Ship the selected configuration with pinned weights and dependencies, an offline replay command, a small example for each outcome, and tests for Unicode offsets, empty inputs, absent fields, multiple valid mentions, and repeated names. Verify the library and CLI return equivalent records. Publish a scorecard with parameters, batch-one CPU timing, p50/p95 latency, peak memory, and cold model load separately. Compare MPS only after a real checkpoint run. Test ordinary inference without a network connection once weights are cached. Document CalOn’s CPU attention substitution if it is part of the selected pipeline.

### D. Attach values to the correct owner

Evaluate same-row and scoped-alias rules before learning an owner–value scorer. Include continued tables, references through defined terms, shared addresses, and split fragments. First supply correct spans and owners to isolate association errors. Then use predicted spans to measure the full record. Supply identical windows and the same scoped dictionary to every engine. Report link F1, complete-record accuracy, and wrong-owner assignments separately within and across windows. Adopt a learned linker only if the advantage survives on representative documents. [Owner-binding brief](03_owner_bound_records.md)

### E. Extend extraction to rule-conditioned arithmetic

Label the governing clause, eligible row IDs, group key, operand cell, unit, operation, and rounding instruction. Implement deterministic filter → group → count/sum/average → decimal rounding. Test zero eligible rows, repeated subtotals, mixed units, and schema-defined half-up rounding. Compare keyword filtering, frozen Decide, and a trained clause–row selector with one executor. Score clean rows plus gold rule, retrieved rule plus transcription, then complete PDF input. This isolates reading, retrieval, selection, and arithmetic errors.

For a market comparison, freeze the whole system before running the official ExtractBench Pro conditional-aggregation group. Report all 12 document scores, perfect-document counts, Value F1, total parameters including OCR, and cost or latency. The published first target is LlamaExtract Agentic’s 70.4 Value F1 under that protocol. A clean-table win earns a narrower claim. [Row-selection brief and published comparisons](04_rule_conditioned_row_selection.md)

### F. Test buyer and supplier roles on Indian invoices

Use the four-layout public GST set for a layout-rule baseline and generated role swaps. Keep derivatives of each invoice together. Its 40 regional examples need fluent review; collect independent issuers and genuine code-mixed examples for the transfer test. Compare same-block rules with multilingual GLiNER on reviewed transcriptions, then OCR. Score buyer/supplier swaps, missing-ID false matches, exact records, and per-language denominators. Offset or box claims require annotations beyond the supplied values. Adapt a multilingual model only when role errors persist on clean, independently written text. [Indian invoice brief](05_indian_invoice_roles.md)

## Resources, deliverables, and stopping decisions

- **Local compute.** Load experimental checkpoints sequentially. Count all distinct neural components required by a shipped configuration, including OCR, against the sub-1B budget. A research baseline can run separately without becoming a deployment dependency.
- **Sequencing.** For a single builder, D–F wait until C ships. Passive data inspection for E and F may continue.
- **Environment.** Done 2026-11-29: the pinned environment lives at `~/.venvs/nlu-regex` (Python 3.11), the GLiNER2.5-base, CalOn and Qwen3-0.6B weights are in the default Hugging Face cache (`~/.cache/huggingface/hub`), the project is a git repository, and `nlu-regex` is in the project registry. Still to download: GLiNER2.5-Decide, an entailment cross-encoder, and MiniLM.
- **Human work.** Independent authors and reviewers are needed for the blind letters; fluent reviewers are needed for the language track. If they are unavailable, synthetic diagnostics can continue with their provenance recorded. Transfer claims stay open.
- **Run record.** Preserve dataset hash, split, schema version, revisions, parameter count, hardware, runtime options, raw predictions, and a deterministic scorer. Each milestone ends with a written choice to adopt a method, retain the simpler baseline, or collect more evidence.
- **First implementation unit after planning.** Write the offer-letter annotation guide and split manifest, including the release field set, the description-paraphrase protocol, the length and layout specification, and a matrix crossing absent role with distractor placement. Review that design before authoring the blind letters or tuning a verifier. The immediate deliverable is a test capable of distinguishing reliable rejection from a position shortcut.
