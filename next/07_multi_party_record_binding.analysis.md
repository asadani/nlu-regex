# Analysis: binding extracted fields to the right party

Brief: [07_multi_party_record_binding.md](07_multi_party_record_binding.md) · Summary: [analysis_summary.md](analysis_summary.md)

| Dimension | Assessment |
|---|---|
| Value | **High.** Correct spans assigned to the wrong person are a silent, costly error. |
| Novelty | **Medium.** Relation extraction and form linking exist; business-schema ownership with legal sharing rules is less studied. |
| Feasibility on this Mac | **High.** Pair scoring on cached embeddings. |
| Fit with the original goal | **High.** It is the "multiple users" problem raised in the second round. |
| Recommendation | **Keep, and move above 05.** Cite VRDU. |

## What the brief claims

Score owner–value pairs with a shared encoder plus position, page, column, header and role features; add constrained assignment only for single-owner fields; allow legal sharing (a shared registered office). Start with gold spans, then predicted spans; permute row order.

## Checks performed

| Claim | Status | Evidence |
|---|---|---|
| Repeated groups are hard for current models | **Published** | VRDU: models score far lower on Ad-buy forms (micro-F1 about 45%) than Registration forms (about 90%), attributed to hierarchical and repeated entities [1]. |
| FUNSD and DocILE cover related skills | **Verified (repos/sites exist)** | [2][3] |
| GLiNER2 has relations and records | **Verified (repo exists)** | [4]; quality of zero-shot relations is reported as weaker than entities in the survey PDF (practitioner-reported, Neo4j). |

## Value

High. Payroll registers, multi-tenant leases, invoices with supplier and buyer blocks, and group insurance forms all have parallel fields. VRDU's results show this is where current models lose the most accuracy.

## Prior work the brief does not cite

- **VRDU** [1]: the closest public benchmark for repeated and hierarchical groups, with a type-aware matching evaluation and a heuristic grouping baseline. Use it as an external check alongside FUNSD and DocILE.
- **Form relation extraction** in layout models (for example LayoutXLM relation extraction on XFUND; from memory, not re-checked): key–value linking with geometry.

## Gaps and risks in the brief

1. **Layout carries most of the signal for tables.** In a payroll table, same-row heuristics are likely near perfect. The brief already says to inspect prose and continuation pages before justifying a neural linker; make those cases a large share of the test set.
2. **Owner identity across pages.** A continuation page may repeat only an employee ID, not a name. Owner IDs should be entities with aliases (ties into brief 08).
3. **Pair explosion.** Owners × values grows fast on long registers. The brief plans retrieval and recall measurement; good.
4. **Metric.** Record-level exact match is strict and right for users; also report per-link F1 so progress is visible.

## Fit with the original goal

High. A semantic regex like `<money role="net pay" owner=employee>` needs binding to be meaningful when a document has more than one employee.

## What would change the verdict

If heuristics reach near-perfect record accuracy on tables *and* prose cases are rare in target documents, keep this as rules and don't train a linker.

## Sources

1. VRDU: https://arxiv.org/abs/2211.15421
2. FUNSD: https://guillaumejaume.github.io/FUNSD/
3. DocILE: https://github.com/rossumai/docile
4. GLiNER2: https://github.com/fastino-ai/GLiNER2
