# Analysis: canonical linking for noisy names and addresses

Brief: [09_canonical_entity_linking.md](09_canonical_entity_linking.md) · Summary: [analysis_summary.md](analysis_summary.md)

| Dimension | Assessment |
|---|---|
| Value | **High commercially** (spend analytics, reconciliation, KYC). |
| Novelty | **Low–medium academically.** Two-stage entity linking is standard; the open, payment-noise setting is under-served because data is private. |
| Feasibility on this Mac | **High** for the model; **low** for data. |
| Fit with the original goal | **Low–medium.** This is entity resolution after extraction, not extraction by meaning. |
| Recommendation | **Defer until a data source exists.** Run as a separate track if it does. |

## What the brief claims

Start with merchant descriptors: n-gram and alias retrieval, a MiniLM bi-encoder, reranking with context, and an unknown option. Compare with BLINK; use libpostal for address components. Requires a versioned catalogue and labelled descriptor–merchant pairs.

## Checks performed

| Claim | Status | Evidence |
|---|---|---|
| BLINK and libpostal are baselines | **Verified (repos exist)** | [1][2] |
| An open descriptor→merchant dataset exists | **Not found** | My search found patents, a Plaid engineering post, a vendor blog and a tutorial, but no public labelled dataset [3][4]. |
| Rules break when banks change formats | **Practitioner-reported** | Plaid notes rule-based approaches break when a bank changes its descriptor format [3]. |
| 1M 384-dim float32 vectors ≈ 1.54 GB | **Correct arithmetic** | 1,000,000 × 384 × 4 bytes = 1.536 GB. |

## Value

High for anyone processing transactions or vendor records. Commercial providers (Plaid and others) solve it with private data, which also means an open alternative would be welcome.

## Gaps and risks in the brief

1. **Data is the blocker, not the model.** The brief is honest about this ("Obtain a versioned, reusable catalogue"). Without a real descriptor source, results on synthetic corruptions mostly measure the corruption generator, as the brief warns.
2. **Catalogue licensing.** A merchant catalogue built from scraped sources may not be redistributable. Check before building.
3. **Indian descriptors differ.** UPI descriptors (VPA handles, "UPI/…/merchant") behave differently from card descriptors. If the target is India, design for UPI first (ties to brief 11).
4. **Scope.** Organisations, people and addresses each need separate evaluation, as the brief says. Treat address parsing (components) and address linking (a location ID) as different tasks.

## Fit with the original goal

It solves the step after extraction (L5 in the ladder in [ideas.md](../ideas.md)). Useful, but not the core research question.

## What would change the verdict

Promote if you have, or can get, a real transaction feed (your own bank statements, redacted) and a usable catalogue. Then the first experiment is cheap and the result is directly useful.

## Sources

1. BLINK: https://github.com/facebookresearch/BLINK
2. libpostal: https://github.com/openvenues/libpostal
3. Plaid, Making sense of messy data: https://plaid.com/blog/making-sense-of-messy-data/
4. MongoDB, merchant identity gap (vendor blog): https://mongodb.com/company/blog/innovation/merchant-identity-gap-hidden-payment-data-problem
