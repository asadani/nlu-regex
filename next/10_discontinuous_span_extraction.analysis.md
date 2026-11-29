# Analysis: recovering values split across lines and cells

Brief: [10_discontinuous_span_extraction.md](10_discontinuous_span_extraction.md) · Summary: [analysis_summary.md](analysis_summary.md)

| Dimension | Assessment |
|---|---|
| Value | **Medium.** Split addresses are common, but most splits are solved by reading order. |
| Novelty | **Medium–low.** Discontinuous NER exists for clinical text; reading-order models exist for documents. |
| Feasibility on this Mac | **High.** |
| Fit with the original goal | **Medium.** It fixes boundaries, not meaning. |
| Recommendation | **Fold into briefs 02 and 07** as a test tag (`split`) rather than a standalone project. |

## What the brief claims

Generate fragments from OCR lines, cells or short spans; learn edges using header, role, geometry, reading order and text; decode an ordered path with a stop option. Compare contiguous extraction, adjacency rules and learned linking; re-run with gold fragments.

## Checks performed

| Claim | Status | Evidence |
|---|---|---|
| Simple wrapping is solved by reading order | **Agreed** | The brief states this itself. |
| DocILE supplies infrastructure | **Verified (repo exists)** | [1] |
| Discontinuous extraction has prior work | **Yes, outside business documents** | Discontinuous NER datasets (CADEC, ShARe) and models (from memory, not re-checked). |

## Value

Real but narrow. The hard cases (interleaved columns, a shipping block continuing next to a billing block, page breaks) do occur, and addresses are often requested. But the brief's own analysis says the simple cases are a reading-order problem, and the hard cases are a small share of documents.

## Gaps and risks in the brief

1. **Upstream fixes may dominate.** Better OCR segmentation or a reading-order model can remove most errors without a learned linker. The brief's gold-fragment control is the right test.
2. **Frequency is unknown.** Measure how often values are actually discontinuous in the target documents before building. If it's under a few percent of fields, a rule plus review is enough.
3. **Overlap with other briefs.** The edge-scoring machinery is the same as brief 07's pair scorer and brief 02's evidence boxes. Share the code.

## Fit with the original goal

Medium. It affects whether the right value is returned completely, but not whether the right value is chosen.

## What would change the verdict

Promote if a frequency count on real documents shows a large share of address or name fields split across non-adjacent regions.

## Sources

1. DocILE: https://github.com/rossumai/docile
