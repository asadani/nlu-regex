# Which extraction ideas are worth pursuing?

**29 November 2026. Start with role-sensitive extraction.** The first decision is whether an existing sub-1B model already selects the right person, amount, or organisation when the field definition changes. Test the released models and a simple candidate scorer on the same documents before investing in training. The ranking below weighs fit to that question, strength of the comparison, and cost of finding out. Anuj approved this ranking on 29 November. The first frozen-checkpoint comparison is complete for 90 synthetic offer letters. [Pilot results and cached predictions](pilot/README.md) · [Review](review.md)

| Priority | Experiment | Why it earns its place |
|---|---|---|
| First dependency | [00 · Shared evaluation protocol](00_evaluation_protocol.md) | One test separates wrong role, wrong occurrence, wrong owner, and genuinely absent fields. |
| 1 | [Role-aware span selection](01_role_aware_span_selection.md) | Direct test of the original idea against two released extraction models and a strong typed-candidate baseline. |
| 2 | [Grounding repeated values](02_grounding_repeated_values.md) | A cheap, independent product improvement if correct values routinely cite the wrong occurrence. |
| 3 | [Binding fields to owners](03_owner_bound_records.md) | A result can contain every correct string and still give someone another person’s pay. |
| 4 | [Rule-conditioned row selection](04_rule_conditioned_row_selection.md) | Strongest route to a named commercial comparison. PDF perception makes it a more expensive end-to-end test. |
| 5 | [Indian invoice role benchmark](05_indian_invoice_roles.md) | Public synthetic data makes a pilot possible. Real code-mixed examples and fluent review determine whether adaptation is worthwhile. |

Ranks 1–3 can share documents, offsets, and owner annotations. Rank 2 can start as soon as one system’s outputs are cached. Rank 4 has its own end-to-end benchmark. Rank 5 can begin data inspection immediately. An English-model win is unnecessary for testing a multilingual baseline.

The [complete project plan](PLAN.md) defines the first release, the evaluation design, and the decision for each research track.

## What happened to each earlier brief

| Earlier analysis | Decision in this revision |
|---|---|
| [00 · Evaluation](../next/00_shared_evaluation_set.analysis.md) | Keep as infrastructure. Correct the sample arithmetic and preserve paired observations in inference. |
| [01 · Conditional aggregation](../next/01_conditional_aggregation.analysis.md) | Reframe as rank 4. Prove row selection, then test the entire PDF and arithmetic pipeline. |
| [02 · Grounding](../next/02_evidence_grounding.analysis.md) | Keep at rank 2. A post-hoc grounder receives the value, so success alone cannot establish semantic extraction accuracy. |
| [03 · Diagram joins](../next/03_diagram_to_table_extraction.analysis.md) | Drop. An ownership-chart pilot cannot establish a result across the heterogeneous diagram group. Reopen with representative charts and evidence that edge recovery works. |
| [04 · Role spans](../next/04_role_aware_span_extraction.analysis.md) | Promote to rank 1. The newly verified CalOn baseline raises the bar for training. |
| [05 · Abstention](../next/05_calibrated_abstention.analysis.md) | Merge into 00 and 01. Compare precision at matched coverage and measure absence separately. |
| [06 · Candidate reranking](../next/06_candidate_generation_and_reranking.analysis.md) | Merge into 01 as a competing engine. The experiment can select it for typed fields even if direct spans win for names. |
| [07 · Party binding](../next/07_multi_party_record_binding.analysis.md) | Keep at rank 3 with a separate test for ownership given correct spans. |
| [08 · Defined terms](../next/08_defined_terms_and_aliases.analysis.md) | Merge scoped alias lookup into 03. Train a resolver only if explicit definitions leave consequential errors. |
| [09 · Canonical linking](../next/09_canonical_entity_linking.analysis.md) | Drop. A usable catalogue and independently labeled real descriptors would justify reopening the downstream identity problem. |
| [10 · Split spans](../next/10_discontinuous_span_extraction.analysis.md) | Merge into 02 and 03 as an ordered-fragment test. Measure frequency and harm before training a dedicated linker. |
| [11 · Indic documents](../next/11_indic_code_mixed_extraction.analysis.md) | Narrow to rank 5. Start with supplier and buyer roles on invoices. |
| [12 · Long context](../next/12_long_document_extraction.analysis.md) | Drop standalone training. Rank 3 compares retrieval and scoped definitions by evidence distance first. |
| [13 · Semantic regex language](../next/13_composable_semantic_regex.analysis.md) | Drop the parser project. Keep a small field-query and match interface in 01. Revisit syntax when real usage requires composition that callers repeat. |

## Findings that changed the ranking

- **CalOn exists.** The authors release a 0.6B encoder that scores spans and span pairs against requested types and a null class. This strengthens the baseline for extraction, relations, and calibration. GLiNER2.5-Decide is a separate classification checkpoint suitable for scoring supplied candidates. [CalOn paper](https://arxiv.org/abs/2610.17113) · [CalOn weights and interface](https://huggingface.co/calon-ai/calon-0.6b) · [Decide model card](https://huggingface.co/fastino/GLiNER2.5-Decide)
- **The grounding scores have different denominators.** ExtractBench Pro evaluates Value F1 on 100 documents and grounding on the 81 with verified evidence. Subtracting the two aggregate scores cannot estimate how many failures a duplicate resolver could fix. Rank 2 measures that opportunity directly. [Official evaluation protocol](https://raw.githubusercontent.com/run-llama/ExtractBench/main/docs/extractbench-pro.md)
- **The pilot size was overstated.** Thirty base documents per kind yield thirty base/swap pairs per kind. Three kinds yield ninety pairs overall. The smallest detectable effect depends on how often the competing systems disagree and how related the documents are. [Original calculation](../next/00_shared_evaluation_set.analysis.md) · [Revised protocol](00_evaluation_protocol.md)
- **Public Indian invoice material exists.** A CC BY 4.0 synthetic GST invoice dataset exposes buyer and supplier fields. That makes it a useful external test source. Real issuer diversity and naturally code-mixed language still need independent evidence. [Dataset card and examples](https://huggingface.co/datasets/Divya52/indian-gst-invoices)

## Local feasibility

The prior local check verified a small PyTorch forward and backward pass on the M5 Pro GPU with 24 GB unified memory. Actual checkpoint compatibility, peak memory, and document throughput are open measurements. Run candidate models separately. For any deployed pipeline, count every distinct required neural component, including OCR, against the sub-1B budget. Record checkpoint revisions, input representation, hardware, latency, and peak memory with each accuracy result. [Original local check](../next/01_conditional_aggregation.md)
