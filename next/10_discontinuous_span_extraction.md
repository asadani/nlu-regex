# Recovering values split across lines and cells

**Rank 10 · Repair incomplete extracted values.** A delivery address starts at the bottom of a page and resumes above a neighboring billing address on the next page. Return an ordered list of source fragments and a normalized display string. Keeping the fragments makes it possible to highlight exactly where each piece came from.

## Design and contribution

Generate candidate fragments from OCR lines, cells, or short spans. Learn edges between fragments using header, role, page geometry, reading order, and text. Decode an ordered path for each field. Include a stop option so an address can finish before the adjacent phone number. Simple line wrapping can often be solved by retaining whitespace and reading order. The interesting cases contain interleaved columns, interruptions, or genuine page discontinuities.

## Data and implementation needs

Label fragment lists, source boxes, normalized values, and owner IDs. Generate examples where a shipping block continues beside a similar billing block. Include complete single-line addresses so the model learns when to stop. DocILE provides document localization and line-item evaluation infrastructure. Add fragment-level gold labels for this specific task and report the custom evaluation separately. [DocILE](https://github.com/rossumai/docile)

## First experiment and decision

Compare contiguous span extraction, same-column adjacency rules, and learned linking with identical fragment proposals. Report exact fragment-set match, correct order, normalized-value exact match, and over-merges with another owner. Re-run with gold fragments. If the gain appears only with gold proposals, fix OCR segmentation or the candidate generator. A mere improvement in whitespace normalization does not establish better linking.

## Running on this Mac

A compact classifier on text embeddings and coordinates is a practical local prototype. Cache OCR words, boxes, and embeddings, then train the link head on CPU or MPS. Restrict candidate neighbors by page and column, with explicit cross-page candidates. Measure missed gold links caused by this pruning before increasing model size.

The M5 Pro MacBook Pro has 24 GB of unified memory and a 16-core GPU. A synthetic PyTorch 2.14.1 transformer passed a forward and backward check on Metal (MPS). Model-specific memory, throughput, and accuracy are estimates until measured.

Origin: [original idea 6](../ideas.md) · [evidence grounding](02_evidence_grounding.md).
