# A shared evaluation set for look-alike fields

**00 · Shared prerequisite.** This directory contains thirteen proposed experiments. Files 01–03 retain the shortlist ranking. Files 04–13 give the earlier proposals an editorial order based on proximity to the core extraction problem, experimental cost, and dependencies. The numbers express research priorities. They do not describe measured model performance. The evaluation set gives those experiments a common starting point.

## Design and contribution

Build a document where a recruiter signs on behalf of an employer. Ask for both organizations, then edit one clause so their roles reverse. Finally remove the employer and ask again. This single family tests role sensitivity, evidence offsets, and abstention. Repeat the design with multiple employees, competing addresses, and dates serving different purposes. Field-type recognition alone can score well while failing this test. [Original evaluation proposal, section 4](../ideas.md#4-the-shared-evaluation-set-look-alike-documents)

## Data and implementation needs

Record document and family IDs, text or PDF, field description, acceptable answers, source spans, owner IDs, and whether the field is absent. Add boxes, fragment lists, or arithmetic traces only for tasks that need them. For a pilot, use three document families and hand-check every contrast pair. The original target of 500–1,000 documents is a later expansion. Split by issuer and generator family before producing variants. Reserve independently authored documents and audit ambiguous cases.

## First experiment and decision

Run regex plus keyword and off-the-shelf GLiNER2.5 against the same inputs. Report per-field F1, both-members-correct accuracy, wrong-owner rate, and false positives on absent fields. Store model revision, data split, scorer version, command, and CPU or MPS latency. Compute uncertainty over documents or families, since fields and synthetic siblings are correlated. Keep custom results separate from official benchmark scores. [GLiNER2.5](https://huggingface.co/fastino/gliner2.5-base-v1) · [External PDF benchmark and scorer](https://github.com/run-llama/ExtractBench)

## Running on this Mac

Dataset generation, annotation checks, scoring, and resampling run on CPU. Store text, geometry, and labels once, and render PDF variations on demand. Cache upstream OCR and model outputs when comparing downstream methods. For deployed systems, count all distinct neural components toward the sub-1B budget, including OCR, detection, and reranking. Human review of realistic examples is the main cost.

The M5 Pro MacBook Pro has 24 GB of unified memory and a 16-core GPU. A synthetic PyTorch 2.14.1 transformer passed a forward and backward check on Metal (MPS). Model-specific memory, throughput, and accuracy are estimates until measured.

## Browse the proposals

| Rank | Experiment | Deciding measurement |
|---|---|---|
| 01 | [Conditional aggregation](01_conditional_aggregation.md) | Exact total after changing a rule |
| 02 | [Evidence grounding](02_evidence_grounding.md) | Correct box for a repeated value |
| 03 | [Diagram-to-table extraction](03_diagram_to_table_extraction.md) | Correct path and destination cell |
| 04 | [Role-aware spans](04_role_aware_span_extraction.md) | Both role-swap examples correct |
| 05 | [Calibrated abstention](05_calibrated_abstention.md) | Coverage at a specified precision |
| 06 | [Candidate reranking](06_candidate_generation_and_reranking.md) | End-to-end F1 and candidate recall |
| 07 | [Multi-party records](07_multi_party_record_binding.md) | Entire record assigned correctly |
| 08 | [Defined terms and aliases](08_defined_terms_and_aliases.md) | Correct party after reference resolution |
| 09 | [Canonical linking](09_canonical_entity_linking.md) | Correct catalogue ID or unknown |
| 10 | [Discontinuous spans](10_discontinuous_span_extraction.md) | All fragments correct and in order |
| 11 | [Indic code-mixed extraction](11_indic_code_mixed_extraction.md) | Role F1 by language and issuer |
| 12 | [Long documents](12_long_document_extraction.md) | F1 by evidence distance |
| 13 | [Semantic regex language](13_composable_semantic_regex.md) | Correct bound spans on unseen templates |
