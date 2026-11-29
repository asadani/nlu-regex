# 01 · Select a span by its role

**Question.** In “Atlas hired Rina to work at Cedar,” can a short field description select Atlas for employer, Cedar for client, and no match for former employer? A useful system should still work when the document changes which company did the hiring. This ranks first because it answers the original product question with a direct comparison against available sub-1B extractors.

## Three competing engines

1. Generate typed candidates with existing amount, date, and ID patterns. Keep each occurrence’s offsets and score the marked candidate against the field definition, nearby heading, and owner. Use a listwise choice plus no-match for single-valued fields. Allow multiple selections for list fields. Start with nearest-keyword scoring, then try frozen GLiNER2.5-Decide on marked candidates before training a MiniLM-scale scorer. Field-specific candidate generation and neural scoring already have published precedent. [Majumder et al.](https://aclanthology.org/2020.acl-main.580/)
2. Run GLiNER2.5-base and CalOn 0.6B separately with identical documents, field descriptions, and accepted answers. Preserve the released configurations as frozen baselines. CalOn already handles competing types, candidate nulls, and span probabilities. A harder test is whether it distinguishes employer and client when both occur in a new template. [GLiNER2.5](https://huggingface.co/fastino/gliner2.5-base-v1) · [CalOn checkpoint](https://huggingface.co/calon-ai/calon-0.6b)
3. Adapt the smaller span model on paired role reversals, absent fields, and hard negatives from the same document. First use its supported span loss. Compare label-only versus full descriptions on the **same training documents**. Separately compare paired training versus an equal-sized unpaired sample. Add a ranking loss only after identifying errors that the simpler training leaves behind. [Prior work on definitions](https://arxiv.org/abs/2407.01272)

Use the same paragraph-aligned windows and character offsets for all engines. Cap each window to fit every model after its schema tokens and implementation limits, including CalOn’s 1,024-token input and GLiNER’s word cap. CalOn is English-only and spans at most 32 tokens. Report over-limit addresses separately, including them in the overall end-to-end score. Put parameter count beside every score. [CalOn card](https://huggingface.co/calon-ai/calon-0.6b)

## Refinement from the reviews

Expose a small query record with field definition, value type, optional owner, and cardinality. A match carries its raw value, half-open character interval, owner when available, and decision status. This is enough to exercise a semantic-regex interface. A new parser would add little to the comparison. Compare per-engine thresholding and the margin to the next candidate. Route ambiguous or low-confidence cases to review and separately measure missed present fields. [Shared protocol](00_evaluation_protocol.md)

## Decision and hardware

Score paired role accuracy, exact-span F1, accepted coverage at matched precision, and absent-field false positives on human-written held-out cases. Report proposer recall and latency separately for typed and free-form fields. A candidate scorer cannot recover a name it never proposed. Prefer the cheaper engine for a field family if it meets the predeclared accuracy margin. Keep the released model if adaptation fails to transfer across issuers. Decide any routing rule on development data.

On the 24 GB M5 Pro, start with CPU candidate generation, batch-one short-context inference, and sequential checkpoint loading. Profile each checkpoint before attempting adapter training. Record tokenizer overhead, peak memory, and cold and warm latency. [Span review](../next/04_role_aware_span_extraction.analysis.md) · [Candidate review](../next/06_candidate_generation_and_reranking.analysis.md) · [Abstention review](../next/05_calibrated_abstention.analysis.md)
