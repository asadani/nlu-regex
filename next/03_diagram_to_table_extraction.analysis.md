# Analysis: linking diagram relationships to table values

Brief: [03_diagram_to_table_extraction.md](03_diagram_to_table_extraction.md) · Summary: [analysis_summary.md](analysis_summary.md)

| Dimension | Assessment |
|---|---|
| Value | **Medium, narrow.** Ownership charts and similar diagrams matter in finance and compliance, but few users have them. |
| Novelty | **Medium.** Diagram parsing exists (FlowExtract). Joining diagram paths to table rows for a schema query is the new step. |
| Feasibility on this Mac | **Low–medium.** The vision front end is the uncertainty. |
| Fit with the original goal | **Low.** This is a vision and graph problem, not meaning-based text matching. |
| Recommendation | **Defer.** Revisit only if the project moves to visual documents. |

## What the brief claims

Recover nodes, connectors and edge labels; score paths with MiniLM plus a shallow graph transformer; link endpoints to table rows; traverse in code. Reference: ExtractBench Pro relational-diagram group, 20 documents, **65.9** (LlamaExtract Agentic Plus) vs **96.0** (Max Effort) Value F1.

## Checks performed

| Claim | Status | Evidence |
|---|---|---|
| 20 documents; 65.9 / 96.0 | **Published; numbers match** | Table 4 of [1]. The group has 352 pages and 2,349 expected values [2]. |
| FlowExtract exists with open code | **Verified this session** | arXiv 2604.06770 [3]; repo `aixpert-rug/FlowExtract` resolves (the `guille-gil/FlowExtract` URL redirects to it). |
| FlowExtract's method | **Published** | YOLOv8 node detection, EasyOCR text, a custom edge detector based on arrowhead orientation; reports node F1 98.8%, arrowheads the weakest class (73.1%), and that VLM baselines do much worse on edges [3]. Evaluated on ISO 5807 maintenance flowcharts, not ownership charts. |

## Value

The published gap between 65.9 and 96.0 shows that diagrams are hard for cheap configurations. But the top configuration already reaches 96.0, so headroom exists only at the low-cost end. A sub-1B system that reaches, say, 85 at a fraction of the cost would be a real result, but only for users with diagram-heavy documents.

## Gaps and risks in the brief

1. **The group is broader than ownership charts.** "All or part of the value depends on a line in a diagram" [2] covers many diagram types. An ownership-only pilot can't be compared with the group score, as the brief admits.
2. **Edge detection is the bottleneck, and FlowExtract shows it.** Arrowheads are its weakest class at 73.1%. Errors compound along multi-hop paths: three edges at 90% each give about 73% path accuracy.
3. **Small VLM baselines are missing.** Sub-1B document VLMs exist (for example Florence-2, SmolDocling, Granite-Docling; from memory, not re-checked this session). They should be the first baseline before building a detector-plus-graph stack.
4. **The parameter budget is hard to meet.** YOLO, OCR, text encoder and graph head all count. The brief notes this; it needs an explicit table.
5. **Synthetic-to-real gap.** Rendered graphs differ from real charts (hand layouts, legends, footnotes). The brief's "held-out set drawn in a different style" is necessary but still synthetic.

## Fit with the original goal

Low. The original problem is text whose meaning depends on context. This brief is about reading pictures. It belongs to a later "visual documents" track.

## What would change the verdict

Promote if the target users actually hold diagram-heavy documents (fund structures, org charts, process maps) and a small VLM baseline already reads edges acceptably, leaving only the linking step to build.

## Sources

1. ExtractBench Pro paper: https://arxiv.org/html/2611.33791v1
2. ExtractBench Pro docs: https://github.com/run-llama/ExtractBench/blob/main/docs/extractbench-pro.md
3. FlowExtract: Procedural Knowledge Extraction from Maintenance Flowcharts: https://arxiv.org/abs/2604.06770 · code: https://github.com/aixpert-rug/FlowExtract
