# Analysis: role-aware span extraction with same-type distractors

Brief: [04_role_aware_span_extraction.md](04_role_aware_span_extraction.md) · Summary: [analysis_summary.md](analysis_summary.md)

| Dimension | Assessment |
|---|---|
| Value | **High.** This is the core of the original problem, for any entity type. |
| Novelty | **Medium.** Description-conditioned extraction and zero-shot role extraction exist. Training on paired role swaps in business documents does not appear in my searches. |
| Feasibility on this Mac | **High.** A 194M model; fine-tuning on MPS is plausible. |
| Fit with the original goal | **Very high.** |
| Recommendation | **Promote to rank 02**, right after the evaluation set and alongside brief 06. |

## What the brief claims

Fine-tune GLiNER2.5-base (194M) on field descriptions with inclusions and exclusions, plus a ranking loss against same-type spans, using counterfactual pairs that swap relationships while keeping names. Compare the released checkpoint, a label-only fine-tune, and the role-description fine-tune.

## Checks performed

| Claim | Status | Evidence |
|---|---|---|
| GLiNER2.5-base is 194M | **Verified this session** | 193,581,591 FP32 parameters in its safetensors metadata (`fastino/gliner2.5-base-v1`). |
| Definitions help zero-shot NER | **Published** | SLIMER [1]; "Just Pass Twice" (ACL 2026) also uses rich type definitions [2]. |
| Training with same-document look-alikes is new | **Not found in searches** | Searches for hard-negative, contrastive and exclusion-definition training with GLiNER returned adjacent work only (definitions, contrastive retrieval), not this. Not a systematic review. |
| RAMS as an external check | **Reasonable** | Event argument extraction assigns roles to spans; see below. |

## Value

High. Off-the-shelf schema models can tell an organisation from a person; the original complaint is that they can't reliably tell the employer from the client when both are organisations. If paired training measurably improves "both members correct" on held-out families without raising false positives on absent fields, that is the central result the project needs.

## Prior work the brief understates

- **Zero-shot event argument extraction** is the closest research line: roles are expressed as questions, templates or entailment hypotheses [3][4][5]. Notably, a 2024 study found small Flan-T5 question-answering models can beat GPT-3.5 and GPT-4 zero-shot on cross-domain argument extraction given a suitable source ontology [3]. That supports the claim that small models can do role assignment. A 2026 preprint reports that document-level zero-shot argument extraction still lags supervised models well behind [6].
- **Contrast sets and counterfactual augmentation** (Gardner et al. 2020; counterfactual NER augmentation; from memory, not re-checked) cover the paired-training idea in general NLP. The novelty here is the business-role domain and the absent-field condition.

## Gaps and risks in the brief

1. **Training-code support.** The brief assumes a custom ranking loss can be added to GLiNER2's trainer. Check the training code first; if it isn't easily extensible, a plain span loss with paired data is the fallback.
2. **Shortcut learning.** If swapped pairs always differ by the same verb ("employs" vs "is a client of"), the model learns the verb. Vary the cue words and include cases where the role comes from document structure (headers, signature blocks), not one sentence.
3. **Label-only baseline fairness.** The label-only fine-tune should see the same paired documents; otherwise the comparison mixes data and description effects. The brief says "keep training examples comparable"; make it explicit that the documents are identical.
4. **Ambiguity.** Annotators will disagree on some roles (staffing agency vs client). Use the multiple-acceptable-answers field and report agreement.
5. **Context length.** Roles often depend on context outside a 512-token window (a definition on page 1). Pair with brief 08 rather than pushing longer context.

## Fit with the original goal

This *is* the original goal: describe a field in words and get the right span, even when other spans of the same type sit next to it.

## What would change the verdict

- If brief 06 (candidate reranking) matches it on the evaluation set at lower cost, prefer 06 for numbers, IDs and dates, and use 04 only for free-form entities (names, organisations, addresses) where proposers miss.
- If gains vanish on the human-written test family, the model learned the generator.

## Sources

1. SLIMER: https://arxiv.org/pdf/2407.01272
2. Just Pass Twice (ACL 2026): https://arxiv.org/pdf/2604.05158
3. Small Models Are (Still) Effective Cross-Domain Argument Extractors: https://arxiv.org/html/2404.08579v1
4. Zero-shot Label-Aware Event Trigger and Argument Classification: https://arxiv.org/pdf/2012.15243v2
5. Textual Entailment for Event Argument Extraction: https://arxiv.org/pdf/2205.01376
6. Zero-shot document-level argument extraction (2026 preprint): https://arxiv.org/pdf/2603.02909
7. GLiNER2.5-base: https://huggingface.co/fastino/gliner2.5-base-v1
