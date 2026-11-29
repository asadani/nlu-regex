# 02 · Cite the right occurrence of a repeated value

**Question.** An extractor already returned ₹18,000 for Rina. Which occurrence supports that field? A grounder can improve the reviewer’s click-through experience without changing the extracted JSON. This is the quickest standalone product experiment. Ranking it second recognises that the upstream system has already supplied the answer.

## Measure the opportunity first

Reuse the frozen outputs from brief 01. Audit each engine separately on its own cached values and offsets. The offer-letter pilot measures text occurrence grounding. PDF word-box claims require a separate annotated PDF run. Preserve field paths, owner and sibling fields, and any original evidence. On reviewed documents, count (a) incorrect upstream values, (b) correct values with a single printed occurrence, (c) correct values with several occurrences, and (d) derived or page-level evidence. Among the printed duplicates, count wrong citations and cases with an accepted box in the top five candidates. This last intersection measures the mistakes a reranker has a chance to repair. Accept multiple equally valid sources where the annotation warrants it.

ExtractBench Pro reports 92.7 Value F1 and 66.2 Grounding F1 for LlamaExtract Agentic Plus Max Effort. The two metrics cover different document populations. Compute a matched-subset baseline on the same fields and upstream predictions before estimating recoverable errors. [Published results](https://arxiv.org/html/2611.33791v1#S5) · [Official denominators](https://github.com/run-llama/ExtractBench/blob/main/docs/extractbench-pro.md)

## Smallest useful implementation

Index native PDF words or OCR with original boxes and offsets. Compare first exact match, normalized matching, and a deterministic score using owner, row, heading, and adjacent labels. For remaining ambiguous cases, train a MiniLM-scale reranker on identical values with different owners. Strip owner features in one ablation. Record ordered fragments and page transitions for split values. On derived fields preserve operand or page evidence where the evaluation supports it. LangExtract provides an alignment comparator and LMDX provides prior work on joint extraction and localisation. [LangExtract](https://github.com/google/langextract) · [LMDX](https://arxiv.org/abs/2309.10952)

## Decision and hardware

Show candidate recall, duplicate-occurrence accuracy, and correct citations newly gained **and lost** on identical predictions. Report the official grounding score separately when running the official protocol. Retain the heuristic if its errors account for little of the review workload. If accepted boxes rarely enter the candidate set, prioritize OCR or reading order. A gain on duplicate-only documents supports a claim about that subset.

The local pilot needs PDF word boxes, adjudicated evidence, and cached outputs. CPU indexing and heuristic scoring come first. A 22.7M MiniLM model is a plausible local reranker if the audit reveals enough fixable errors. Include index construction in cold-start timing. [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) · [Grounding review](../next/02_evidence_grounding.analysis.md)
