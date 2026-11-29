# Analysis: calibrated abstention by field

Brief: [05_calibrated_abstention.md](05_calibrated_abstention.md) · Summary: [analysis_summary.md](analysis_summary.md)

| Dimension | Assessment |
|---|---|
| Value | **High** operationally. A wrong employer is worse than a review flag. |
| Novelty | **Low–medium.** Conformal risk control and selective prediction are established. Applying them per field to span extraction is thinly covered. |
| Feasibility on this Mac | **Very high.** No training. |
| Fit with the original goal | **High.** Regex replacement needs "no match" behaviour. |
| Recommendation | **Keep as a layer on 04 and 06**, not a standalone research project. |

## What the brief claims

Wrap a frozen extractor; compare raw confidence, top-two margin and a calibration model; pick thresholds per field for a stated error measure; separate "low confidence" from "confirmed absent"; measure coverage at matched precision and repeat on an unseen source.

## Checks performed

| Claim | Status | Evidence |
|---|---|---|
| Conformal risk control applies | **Published (method)** | Conformal risk control [1]. A 2026 paper discusses when CRC can certify structured outputs, including NER-style losses, and when abstention is forced [2]. |
| Prior selective-prediction work for NER | **Published** | Financial NER under domain shift reports selective precision at fixed coverage, without a conformal guarantee [3]. |
| A span-level conformal method for extraction exists | **Not found** | Searches found QA, LLM-output and NER selective prediction, not per-field span extraction with a guarantee. |
| ExtractBench reports confidence metrics | **Verified this session** | Its leaderboards include AUGRC, and the repo ships `confidence-curves.csv` and `confidence-thresholds.csv` [4]. |

## Value

High, and quick to realise. Every extractor benefits, including off-the-shelf GLiNER. The brief's framing (coverage at a target precision, with absent fields separated) is the right operational metric.

## Gaps and risks in the brief

1. **Sample size per field.** Guarantees need enough accepted predictions per field. At 200 accepted predictions and 95% precision, a 95% binomial interval is roughly ±3 points; at 50 it is roughly ±6. Rare fields will need pooling or will get loose bounds. The brief mentions sparse fields; give a minimum count.
2. **Exchangeability fails under issuer shift.** Conformal guarantees assume calibration and test data come from the same distribution. A new issuer breaks that. The brief plans a drift test; state clearly that the guarantee is only for the calibration distribution.
3. **"Confirmed absent" needs its own model.** Distinguishing "low confidence" from "the field really isn't there" needs a document-level presence classifier or a null class. Off-the-shelf span models don't output that. Name the mechanism.
4. **Confidence from different extractors isn't comparable.** If brief 06's reranker and brief 04's span model are both calibrated, calibrate each separately.
5. **Novelty is thin alone.** As a paper it would need a new guarantee or a new benchmark; as a component it is valuable now.

## Fit with the original goal

The research notes stress precision over recall ("silently attaching the wrong amount is worse than no match"). This brief is how that gets enforced.

## What would change the verdict

Promote to a research contribution if per-field guarantees hold across issuers with an adaptive method (for example group-conditional calibration by document family), measured on the shared evaluation set.

## Sources

1. Conformal Risk Control: https://arxiv.org/abs/2208.02814
2. When Can Conformal Risk Control Certify LLM Outputs?: https://arxiv.org/pdf/2606.29054
3. Reliable Financial NER Under Domain Shift: https://arxiv.org/pdf/2608.19558
4. ExtractBench repository: https://github.com/run-llama/ExtractBench
5. Unifying Conformal Language Tasks with In-Context Ensembles: https://arxiv.org/pdf/2609.03005
