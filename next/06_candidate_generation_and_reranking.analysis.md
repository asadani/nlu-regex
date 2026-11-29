# Analysis: candidate generation and role reranking

Brief: [06_candidate_generation_and_reranking.md](06_candidate_generation_and_reranking.md) · Summary: [analysis_summary.md](analysis_summary.md)

| Dimension | Assessment |
|---|---|
| Value | **High** as the practical baseline and likely the first deployable system. |
| Novelty | **Low.** Candidate generation by field type plus neural scoring was published by Google in 2020. |
| Feasibility on this Mac | **Very high.** |
| Fit with the original goal | **High** for typed values (amounts, dates, IDs, emails); weaker for free-form entities. |
| Recommendation | **Keep at high priority as the baseline engine**, but drop novelty claims and cite the prior work. |

## What the brief claims

Deterministic proposers (money, dates, IDs) plus an optional entity tagger; a compact cross-encoder scores each candidate against the field definition with a no-match option. Measure proposer recall, accuracy given the gold candidate, end-to-end F1 and latency.

## Checks performed

| Claim | Status | Evidence |
|---|---|---|
| The design differs from end-to-end span prediction | **True** | |
| The design is new | **No** | Majumder et al., ACL 2020 (Google): candidates are generated per field using knowledge of the field's type, and each candidate is scored by a neural network over its neighbouring words; works on unseen templates [1]. This is the brief's design. |
| GLiNER2.5-Decide as an "open decision-model baseline" | **Usable** | Its card describes a 340M classifier that takes labels at call time, including labels with descriptions and questions about a passage [2]. It can score a marked candidate zero-shot. |
| CORD for receipts | **Verified (repo exists)** | [3] |

## Value

High. It keeps an existing regex inventory, every output is a real span by construction, and failures can be attributed to the proposer or the scorer. For a team that maintains regexes today, this is the least disruptive way to add meaning. It is also the right baseline for brief 04.

## Gaps and risks in the brief

1. **Missing citation of Majumder et al. 2020.** Frame the contribution as a modern, open, field-description-conditioned version with a no-match class and stage-wise error reporting, measured on look-alike documents. That is useful but not a new method.
2. **Proposer recall for free-form entities.** For names, organisations, merchants and addresses, proposers miss spans or get boundaries wrong, and the ceiling falls. The brief starts with amounts and dates, which is sensible; state that free-form entities are expected to favour brief 04.
3. **Candidate marking matters.** How the candidate is marked (special tokens vs brackets) and how much context is included change results. Treat context width as a tuned hyperparameter on the dev split.
4. **Listwise vs pointwise.** Scoring each candidate independently can select two candidates for a single-valued field. Add a listwise softmax over a field's candidates plus no-match, or a post-hoc constraint.
5. **Duplicates.** Identical numbers at different offsets are a stated test case; the scorer needs position-aware context to tell them apart, which ties into brief 02.

## Fit with the original goal

Strong for the values in `idea.txt` (salary, income, take-home). It is the most direct form of "keep the regex, add meaning".

## What would change the verdict

If it matches brief 04 on typed fields at lower latency, ship it as the default for those fields. If proposer recall is below about 95% on the evaluation set, invest in proposers before the scorer, as the brief says.

## Sources

1. Representation Learning for Information Extraction from Form-like Documents (ACL 2020): https://aclanthology.org/2020.acl-main.580/
2. GLiNER2.5-Decide model card: https://huggingface.co/fastino/GLiNER2.5-Decide
3. CORD: https://github.com/clovaai/cord
