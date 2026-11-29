# Validation summary for the `next/` briefs

Date: 2026-11-29. Each brief has a matching `*.analysis.md` file next to it. This page collects the verdicts, a revised order, and issues that affect several briefs.

Status labels follow [AGENTS.md](../AGENTS.md): **published**, **vendor-reported**, **practitioner-reported**, **verified this session** (I checked it directly), **from memory** (not re-checked), **proposed**.

## Verdicts

| Brief | Value | Novelty | Fit with original goal | Verdict | Revised rank |
|---|---|---|---|---|---|
| [00 Shared evaluation set](00_shared_evaluation_set.analysis.md) | High | Medium | Very high | Do first; add agreement checks and a human-written family | 00 |
| [01 Conditional aggregation](01_conditional_aggregation.analysis.md) | Medium–high | Medium (≈ TAT-QA's TAGOP design) | Partial | Keep, demote; 11 of 12 benchmark PDFs are scans, so the 70.4 comparison needs OCR | 07 |
| [02 Evidence grounding](02_evidence_grounding.analysis.md) | High | Medium | High | Promote; cheapest clear experiment | 01 |
| [03 Diagram-to-table](03_diagram_to_table_extraction.analysis.md) | Medium, narrow | Medium | Low | Defer | 12 |
| [04 Role-aware spans](04_role_aware_span_extraction.analysis.md) | High | Medium | Very high | Promote; the core model | 02 |
| [05 Calibrated abstention](05_calibrated_abstention.analysis.md) | High | Low–medium | High | Keep as a layer on 02/04/06 | 05 |
| [06 Candidate reranking](06_candidate_generation_and_reranking.analysis.md) | High | Low (Majumder et al. 2020) | High | Keep as baseline engine; drop novelty claims | 03 |
| [07 Multi-party binding](07_multi_party_record_binding.analysis.md) | High | Medium | High | Keep; cite VRDU | 04 |
| [08 Defined terms](08_defined_terms_and_aliases.analysis.md) | Medium–high (contracts) | Low–medium | Medium–high | Keep as a cheap component | 06 |
| [09 Canonical linking](09_canonical_entity_linking.analysis.md) | High commercially | Low–medium | Low–medium | Defer until real data exists | 11 |
| [10 Discontinuous spans](10_discontinuous_span_extraction.analysis.md) | Medium | Medium–low | Medium | Fold into 02 and 07 as a `split` test tag | 10 (merged) |
| [11 Indic code-mixed](11_indic_code_mixed_extraction.analysis.md) | High, under-served | Medium–high (data) | High | Dataset track after 04 works in English | 08 |
| [12 Long documents](12_long_document_extraction.analysis.md) | Medium (diagnostic) | Low | Medium | Low priority; run 08 first | 09 |
| [13 Semantic regex language](13_composable_semantic_regex.analysis.md) | High | Medium | Very high | Full language last; thin prototype early | 13 (prototype alongside 02) |

## Why the order changed

The briefs rank 01–03 by the chance of beating a published commercial number on ExtractBench Pro. That's a reasonable goal, but it pulls the project towards scanned PDFs, arithmetic and diagrams, away from the original problem: finding a value by meaning when look-alikes sit next to it. The revised order puts briefs that serve that problem and that can be measured cheaply first:

1. **00 → 02 → 04 + 06** give a measured answer to the core question within a few weeks: does a small model pick the right role, and can it cite the right occurrence?
2. **07, 05, 08** add the multi-party, precision and alias layers.
3. **01, 11, 12** are worthwhile second-wave tracks.
4. **09, 10, 03** wait for data, frequency counts or a change in scope.

If beating a commercial baseline on a public leaderboard is the actual goal, put 01 back to first place, but plan for an OCR stack inside the parameter budget.

## Cross-cutting issues found

1. **GLiNER2.5-Decide is a classifier, not an extractor.** Its model card describes a 340M English classification model for intent, routing, sentiment and similar decisions (vendor card, verified this session). `idea.txt` describes it as extracting spans and relations and enforcing rules. Brief 01 uses it as a baseline for record selection; it can only score rows as a classifier there.
2. **CalOn exists (corrected 2026-11-29).** An earlier version of this page said CalOn could not be found. That was wrong: my Hugging Face search was too narrow and my arXiv query returned nothing. Verified since: paper arXiv 2610.17113 ("Calibrated Typed Decisions for Entity, Relation, and Event Extraction", 12 Oct 2026), weights `calon-ai/calon-0.6b` (Apache-2.0, 601,123,072 FP32 parameters, built on a bidirectional Qwen3-0.6B), code `extraordinarylab/calon`. Its card lists limits that matter here: English only, inputs at most 1,024 tokens, spans at most 32 tokens, relations only within one input, and much of the training data annotated by language models.
3. **ExtractBench Pro is public, small, synthetic and vendor-run.** The briefs quote its numbers correctly (Tables 2–4, read this session). The dataset is Apache-2.0 and ungated on Hugging Face, and the scorer is in the ExtractBench repo (verified this session). Caveats: 100 documents, synthetic, no dev split, built by LlamaIndex, whose product is evaluated. No sub-1B system appears on it, which is both the opportunity and the reason to also report on independent held-out sets.
4. **Prior art is missing from several briefs.** Majumder et al. 2020 (06), TAT-QA/TAGOP (01), VRDU (00, 07), DEFT (08), LMDX (02), SystemT/AQL and LOTUS (13), and zero-shot event argument extraction (04). The analyses cite them; none kills an idea, but several shift the contribution from "method" to "data plus evaluation".
5. **Hardware claim.** `sysctl` confirms an Apple M5 Pro with 24 GiB unified memory and a 16-core GPU (verified this session). I did not re-run the PyTorch MPS check the briefs describe.
6. **Linked resources resolve.** All models, datasets and repos linked in the briefs resolved this session (GLiNER2.5 small/base/multi, GLiNER2.5-Decide, ModernBERT-base, MiniLM-L6, IndicNER, Naamapadam, ExtractBench, FlowExtract, GLiNER2, LangExtract, DocILE, Kleister-NDA, CORD, FinQA, libpostal, BLINK, Smore). `guille-gil/FlowExtract` redirects to the linked `aixpert-rug/FlowExtract`.

## Limits of this validation

- Novelty judgements rest on targeted web searches, not a systematic literature review.
- Items marked "from memory" (contrast sets, SystemT/AQL, Schwartz–Hearst, discontinuous NER datasets, small document VLMs) were not re-checked this session.
- No experiments were run. Every feasibility and accuracy statement remains an estimate until measured.
