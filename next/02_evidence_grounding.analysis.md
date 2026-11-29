# Analysis: evidence grounding for repeated values

Brief: [02_evidence_grounding.md](02_evidence_grounding.md) · Summary: [analysis_summary.md](analysis_summary.md)

| Dimension | Assessment |
|---|---|
| Value | **High.** Reviewers need to land on the right occurrence; auditors need it more. |
| Novelty | **Medium.** Grounding exists (LMDX, LangExtract, Docling). Resolving *identical* values by record context is under-addressed. |
| Feasibility on this Mac | **High.** CPU plus a 22.7M embedding model. |
| Fit with the original goal | **High.** A semantic regex must return offsets. |
| Recommendation | **Promote to rank 01.** Cheapest experiment with a clear, measurable outcome. |

## What the brief claims

Given extractor JSON, return page and word boxes for each value. Index OCR words, enumerate exact and fuzzy occurrences, rerank with MiniLM plus heading, owner, row/column labels and sibling values, with an "unsupported" option. Reference point: LlamaExtract Agentic Plus Max Effort scores **92.7 Value F1 but 66.2 Grounding F1** on ExtractBench Pro.

## Checks performed

| Claim | Status | Evidence |
|---|---|---|
| 92.7 Value F1, 66.2 Grounding F1 | **Published; numbers match** | Table 3 of [1], read this session. |
| How grounding is scored | **Verified this session** | Pro docs: "Grounding F1 (box level) and page-level grounding F1 are computed on the 81 documents with verified ground-truth evidence" [2]. The leaderboard reports word-level and page-level grounding separately [3]. The IoU threshold was seen only in a summary of a table caption (IoU ≥ 0.5), not verified verbatim. |
| MiniLM-L6 is 22.7M | **Verified this session** (model resolves; size matches the model card) | [4] |
| LangExtract does text alignment | **Verified (repo exists)** | [5] |
| Duplicate values are a real problem | **Practitioner-reported** | Ironclad describes "ACME Corp" in the preamble, signature block and notice clause, with only one correct citation [6]. |

## Value

A top commercial system scores much lower on grounding than on values, and grounding is what makes extraction auditable. (Corrected 2026-11-29: the two scores use different denominators, Value F1 on 100 documents and grounding on 81, so subtracting them does not measure recoverable errors. Measure the opportunity on a matched subset instead.) A post-hoc grounder works with *any* extractor, including a frontier LLM, so it has value even if the project's own extractor never wins. It also directly supports `semantic_findall` returning offsets.

## Prior work the brief does not cite

- **LMDX** (Google, 2023): LLM-based document extraction *with localisation*; the model outputs line references that are mapped to boxes [7]. It is the main published precedent for grounding as part of extraction.
- **Docling provenance**: maps each extracted node to page, chunk and optional character span, built from pipeline bookkeeping [8]. A free baseline when Docling does the parsing.

## Gaps and risks in the brief

1. **Where the value/grounding gap comes from is unknown.** Part of it is probably values with no printed occurrence (computed totals, coarse evidence). In the conditional-aggregation group I inspected, computed values carry `"coarse": true` with no box. A grounder can't fix those. Before claiming headroom, split the gap into printed vs computed values using the dataset's `field_rules`.
2. **Upstream outputs are needed.** Comparing on "identical predictions" requires cached outputs from some extractor. Running a commercial API on 2,622 pages costs money; using an open extractor changes which values exist. State which extractor, and cache once.
3. **The learned reranker may be unnecessary.** Heading, row, owner and sibling features may solve duplicates without MiniLM. The brief's ablation (heuristic vs learned) handles this; keep it, and accept a heuristic win as a valid outcome.
4. **OCR quality sets the ceiling.** If the correct word isn't in the OCR output, no reranker helps. Report candidate recall@5 first, as planned.
5. **Scope of claims.** A gain on ExtractBench Pro's box-level metric needs the official scorer; a gain on your own duplicate-value set is a separate claim. The brief already says this.

## Fit with the original goal

Strong. Grounding with record context is the "evidence" layer the research notes recommend for every extraction ("the span must exist in the source"). It is reusable by briefs 04, 06, 07 and 13.

## What would change the verdict

- If most of the gap is computed values, narrow the claim to printed duplicates and keep it as an engineering component rather than research.
- If heuristics alone close most of the gap, ship the heuristic and move on.

## Sources

1. ExtractBench Pro paper: https://arxiv.org/html/2611.33791v1
2. ExtractBench Pro docs: https://github.com/run-llama/ExtractBench/blob/main/docs/extractbench-pro.md
3. ExtractBench README (grounding columns): https://github.com/run-llama/ExtractBench
4. all-MiniLM-L6-v2: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
5. LangExtract: https://github.com/google/langextract
6. Ironclad, grounding systems: https://ironcladapp.com/resources/articles/grounding-systems
7. LMDX: https://arxiv.org/pdf/2309.10952
8. Docling-graph provenance: https://docling-project.github.io/docling-graph/fundamentals/graph-management/provenance/
