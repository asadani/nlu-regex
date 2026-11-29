# Analysis: role extraction in Indian and code-mixed documents

Brief: [11_indic_code_mixed_extraction.md](11_indic_code_mixed_extraction.md) · Summary: [analysis_summary.md](analysis_summary.md)

| Dimension | Assessment |
|---|---|
| Value | **High** for an under-served market; there is visible demand. |
| Novelty | **Medium–high** as a dataset contribution; the method is brief 04 applied to new data. |
| Feasibility on this Mac | **High** for the model; **medium–low** for data and language reviewers. |
| Fit with the original goal | **High** (the original example was ₹ and lakh). |
| Recommendation | **Keep as a dataset track that starts after brief 04 works in English.** |

## What the brief claims

Adapt GLiNER2.5-multi (287M) with paired documents across scripts, mixed-language field definitions and same-type distractors; parse currency deterministically; compare with IndicNER and field dictionaries; report per-language role F1.

## Checks performed

| Claim | Status | Evidence |
|---|---|---|
| GLiNER2.5-multi, IndicNER and Naamapadam exist | **Verified this session** | `fastino/gliner2.5-multi-v1`, `ai4bharat/IndicNER` and the `ai4bharat/naamapadam` dataset all resolve on Hugging Face. |
| 287M FP32 ≈ 1.15 GB | **Correct arithmetic** | 287M × 4 bytes. |
| Public Indian invoice or payslip extraction data exists | **Not found** | My search found a Hugging Face forum request for exactly this (11 Indian languages, invoices, receipts, utility bills) [1], AgamiAI's Apache-2.0 synthetic Indian financial documents with romanised Hindi (income tax returns; GST documents listed as "coming soon") [2], and commercial schemas (UiPath Invoices India includes GSTIN fields). |
| Multilingual NER drops on Indic scripts | **Practitioner-reported** | The survey cites a blogger's PII benchmark (GLiNER-PII 64.9 English vs 35.8–47.2 on Tamil, Telugu, Chinese, Japanese) [3]. One source; treat as a hypothesis to measure. |

## Value

High. Indian documents mix English headers with transliterated names, lakh/crore notation, landmark addresses, GSTIN/PAN and UPI merchants. Public data is missing and people are asking for it [1]. A clean, licensed test set would be useful to many teams even without a new model.

## Gaps and risks in the brief

1. **Language reviewers are the bottleneck.** The brief says to start with two language combinations that have fluent reviewers; that is the right constraint. Pick Hinglish (romanised Hindi plus English) first: it's the most common code-mixed form in business text and the easiest to review.
2. **Synthetic transliteration is not real code-mixing.** People mix languages at phrase level with their own spellings. The brief asks for genuine phrasing; keep a human-written slice.
3. **Identifier synthesis.** Synthetic GSTIN and PAN values must pass format checks (GSTIN has a checksum) and must not collide with real ones.
4. **OCR on Indic scripts** may dominate errors for scanned documents. The brief plans to attribute drops by script; good.
5. **Dependency.** Without brief 04's English result, a gain here can't be attributed to language adaptation vs role training.

## Fit with the original goal

High. The original example in `idea.txt` mentions different currencies and keywords like "take away"; Indian formats are a natural target.

## What would change the verdict

Promote earlier if Indian documents are the actual product target. Then build the evaluation set (brief 00) in Hinglish from the start rather than adding it later.

## Sources

1. Hugging Face forum, request for Indic document dataset: https://discuss.huggingface.co/t/seeking-indic-document-dataset-india-invoices-receipts-utility-bills-payment-advices-packing-lists-commercial-invoices-credit-notes/177055
2. AgamiAI synthetic Indian ITR dataset: https://huggingface.co/datasets/AgamiAI/Indian-Income-Tax-Returns
3. Kavach PII blog (practitioner benchmark): https://inboxpraveen.github.io/blogs/blog-6.html
4. GLiNER2.5-multi: https://huggingface.co/fastino/gliner2.5-multi-v1 · IndicNER: https://huggingface.co/ai4bharat/IndicNER · Naamapadam: https://huggingface.co/datasets/ai4bharat/naamapadam
