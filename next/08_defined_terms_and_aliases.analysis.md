# Analysis: resolving defined terms and aliases

Brief: [08_defined_terms_and_aliases.md](08_defined_terms_and_aliases.md) · Summary: [analysis_summary.md](analysis_summary.md)

| Dimension | Assessment |
|---|---|
| Value | **Medium–high** for contracts, leases and legal letters; low for receipts and payslips. |
| Novelty | **Low–medium.** Definition extraction and abbreviation resolution are established; joining them to field extraction is the useful step. |
| Feasibility on this Mac | **Very high.** Mostly rules plus a small classifier. |
| Fit with the original goal | **Medium–high.** It makes windowed extraction work on long documents. |
| Recommendation | **Keep as a cheap component.** Run it before brief 12, which it may make unnecessary. |

## What the brief claims

A document-local index of explicit definitions (name, alias, scope, offsets); resolve exact references first; a small mention-pair classifier for shortened names and competing definitions; pronouns only if errors justify it. Baseline: a dictionary from "hereinafter", "trading as" and similar.

## Checks performed

| Claim | Status | Evidence |
|---|---|---|
| Definitions can be detected | **Published** | DEFT corpus, including about 2,400 sentences from SEC contract filings; SemEval-2020 Task 6 built on it [1]. |
| Definitions are often not one-sentence | **Published** | DEFT's authors report roughly half of term–definition pairs cross sentence boundaries or have complex structure [1]. |
| Kleister-NDA lacks mention links | **Plausible** | It labels party-level fields (repo verified [2]); mention-to-mention links would need new labels, as the brief says. |

## Value

Contracts introduce a party once and use the role label for dozens of pages. A small, deterministic index lets a short-window extractor attach "the Landlord's notice address" to Oak Properties Ltd. That is high value for legal documents and cheap to build.

## Prior work the brief does not cite

- **DEFT / SemEval-2020 Task 6** [1]: definition detection, term–definition linking, and qualifiers (conditions, dates, places where a definition applies). The qualifier label maps to the brief's "scope".
- **Abbreviation definition algorithms** (Schwartz and Hearst, 2003; from memory, not re-checked): a strong rule baseline for "Long Name (Short)" patterns.

## Gaps and risks in the brief

1. **Research novelty is low.** As a paper it would be thin; as a component it is valuable. Frame it as an enabler for briefs 04, 07 and 12.
2. **Scope and amendments.** Annexes, quoted older agreements and amendments reuse labels. The brief lists these; they are where rules break and where the classifier earns its place.
3. **Pronouns.** "It" and "they" for companies are frequent in contracts. Deferring them is fine, but measure how many field errors they cause before deciding.
4. **Evaluation data.** No public set links definitions to later field mentions. Template-generated agreements are the practical route, but rules will look perfect on templates; include real redacted contracts.

## Fit with the original goal

Medium–high. It addresses the "alias" step in the difficulty ladder in [ideas.md](../ideas.md).

## What would change the verdict

If the target documents are mostly short (receipts, payslips, statements), deprioritise. If contracts dominate, move up next to brief 07.

## Sources

1. DEFT: A corpus for definition extraction in free- and semi-structured text: https://aclanthology.org/W19-4015/
2. Kleister-NDA: https://github.com/applicaai/kleister-nda
