# Analysis: long-document extraction with distant evidence

Brief: [12_long_document_extraction.md](12_long_document_extraction.md) · Summary: [analysis_summary.md](analysis_summary.md)

| Dimension | Assessment |
|---|---|
| Value | **Medium** as a diagnostic study. |
| Novelty | **Low.** Retrieval vs long context is well studied; the evidence-distance variable is the useful twist. |
| Feasibility on this Mac | **Medium.** 8k-token training on 24 GB is uncertain. |
| Fit with the original goal | **Medium.** |
| Recommendation | **Keep at low priority.** The brief's stop rule is sound; run brief 08 first. |

## What the brief claims

Compare overlapping windows, passage retrieval, a scoped alias index and a ModernBERT-base span head (up to 8,192 tokens); vary evidence distance independently of length; stop full-context training if retrieval plus aliases match it.

## Checks performed

| Claim | Status | Evidence |
|---|---|---|
| ModernBERT-base exists and supports 8,192 tokens | **Model verified this session**; context length from the model card (not re-read) | `answerdotai/ModernBERT-base` resolves [1]. |
| Kleister-NDA for a public check | **Verified (repo exists)** | [2] |
| Evidence distance is the right variable | **Agreed** | Page count alone confounds length with difficulty. |

## Value

The study answers a design question: is a long-context encoder worth the cost, or do retrieval and an alias index suffice? That answer is worth having before investing in long-context training. But the likely answer, given the stop rule, is "retrieval plus aliases is enough", which makes this a short study rather than a project.

## Gaps and risks in the brief

1. **Memory on Metal.** 8k-token training at batch size one may not fit with full attention on 24 GB, as the brief notes. Start with frozen encoders or inference-only comparisons.
2. **Superseded values.** "The amended notice address" requires knowing which clause wins, which is a rule-reasoning problem (closer to brief 01) rather than a context-length problem.
3. **Prior studies.** Retrieval vs long-context comparisons exist for LLMs (from memory, not re-checked); citing them sets expectations.

## Fit with the original goal

Medium. Long documents are common in contracts, but the alias index (brief 08) solves much of the same problem more cheaply.

## What would change the verdict

Promote if brief 08 plus retrieval leaves a large error share on cases where evidence is spread over many windows with no explicit definition.

## Sources

1. ModernBERT-base: https://huggingface.co/answerdotai/ModernBERT-base
2. Kleister-NDA: https://github.com/applicaai/kleister-nda
