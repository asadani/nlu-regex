# Analysis: conditional aggregation under document-specific rules

Brief: [01_conditional_aggregation.md](01_conditional_aggregation.md) · Summary: [analysis_summary.md](analysis_summary.md)

| Dimension | Assessment |
|---|---|
| Value | **Medium–high** in practice (expense policies, payroll adjustments, claims). |
| Novelty | **Medium.** The architecture (encoder selects cells, predicts an operator, code executes) is established. Rules that live inside the document and flip the answer are the new part. |
| Feasibility on this Mac | **Medium.** The encoder part is easy. The published comparison needs OCR on scanned PDFs. |
| Fit with the original goal | **Partial.** This is aggregation, not finding a value by meaning. |
| Recommendation | **Keep, but demote from rank 01.** Run the transcribed-table pilot. Treat beating 70.4 as a stretch goal. |

## What the brief claims

A 149M ModernBERT encoder retrieves the governing clause, scores rows, points to operand cells and predicts an operation that code executes. The first milestone is beating LlamaExtract Agentic's **70.4 Value F1** on the 12 ExtractBench Pro conditional-aggregation documents.

## Checks performed

| Claim | Status | Evidence |
|---|---|---|
| Group has 12 documents; Value F1 70.4 / 86.0 / 89.3 for LlamaExtract Agentic / Datalab Accurate / Codex GPT-6 Astra | **Published; numbers match the paper** | Table 4 of [1], read this session. |
| Data and official scorer are available | **Verified this session** | Dataset is public, Apache-2.0, ungated [2]. Scorer installs from the ExtractBench repo [3]. |
| The task can start from transcribed rows | **True for a pilot, but the comparison can't** | I inspected `conditional_aggregation.jsonl`: **11 of 12 PDFs are scans** (8 `perception:scan`, 3 `perception:heavy_scan`, 1 digital). Any comparison with 70.4 includes OCR. |
| 409 expected values | **Verified this session** | 28–38 values per document; 270 of 409 sit in repeated per-row arrays (per-term counts, per-claim amounts), most of which are themselves conditional sums or counts. |
| GLiNER2.5-Decide as a baseline | **Mismatch** | Its model card describes a 340M **classification** model (intent, routing, sentiment) [4]. It can score row relevance given a label, but it does not extract or enforce rules. `idea.txt` describes it wrongly as span, relation and rule enforcement. |
| FinQA as precedent | **Correct**, and TAT-QA is closer (below) | |

## Value

Real. "Total reimbursable under this policy" and "headcount meeting this condition" are common, and rules change between organisations. A small model that selects the right records and leaves arithmetic to code would be cheap and auditable. Commercial APIs fall well behind coding agents on this group (70.4 vs 89.3), which suggests the gap is reasoning about rules, not reading.

## Prior work the brief understates

- **TAT-QA's TAGOP** [5]: an encoder tags table cells and text, classifies one of ten aggregation operators, and executes it. This is architecturally the brief's design. The contribution must therefore be the training signal (rule-flipped pairs) and the rule-in-document setting, not the architecture.
- **Small-model table QA**: MATATA reports strong FinQA and TAT-QA results with open small language models (sizes not confirmed in my search) [6]. A small generative baseline is worth adding.

## Gaps and risks in the brief

1. **The headline comparison is a full-system comparison.** Value F1 on this group is measured from the PDF. A sub-1B system must include OCR, layout, row segmentation and schema mapping for all 35 or so fields per document. Beating 70.4 says as much about OCR as about the encoder.
2. **Twelve documents is a very small test set.** Values cluster within documents: one misread rule can wipe out 30 values. The effective sample is closer to 12 than 409. A difference of a few points is noise. The brief's "perfect-document counts" helps; add a per-document table.
3. **Vendor-run benchmark.** ExtractBench Pro is built by LlamaIndex, whose product is evaluated [1]. The data is synthetic (one generator per document). Report results on your own held-out families as well, which the brief already plans.
4. **Overfitting risk.** With public test documents and no dev split ("Pro has no `--test` subset" [3]), any tuning on these 12 documents invalidates the claim. Freeze the system before running on them, and run once.
5. **Rule retrieval is the hard part.** Rules can live pages away from the table. The 512-token row context in the brief won't see them; the clause retriever must be evaluated on its own (rule recall@k).
6. **Mixed currencies and rounding.** The schema descriptions specify rounding ("halves up"). The executor must read and apply such instructions; treat them as part of the field definition.

## Fit with the original goal

The original goal is extracting a value by meaning. This brief adds arithmetic and rule application on top. A version that fits better: **rule-conditioned record selection**, i.e. a semantic `WHERE` clause ("rows that are settled advances"), which is exactly a semantic-regex primitive and reusable by brief 13.

## What would change the verdict

- Upgrade to rank 01 if the transcribed-row pilot shows the encoder beating keyword filters by a wide margin on held-out families *and* an open OCR stack under the parameter budget reads the scans well.
- Drop if most errors come from OCR or rule retrieval rather than row selection.

## Sources

1. ExtractBench Pro: The Long Tail of Document Extraction (LlamaIndex, 25 Nov 2026): https://arxiv.org/html/2611.33791v1
2. ExtractBench Pro dataset: https://huggingface.co/datasets/llamaindex/ExtractBenchPro
3. ExtractBench repository and Pro docs: https://github.com/run-llama/ExtractBench/blob/main/docs/extractbench-pro.md
4. GLiNER2.5-Decide model card: https://huggingface.co/fastino/GLiNER2.5-Decide
5. TAT-QA (TAGOP): https://arxiv.org/pdf/2105.07624
6. MATATA: https://arxiv.org/abs/2411.18915v5
