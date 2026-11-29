# Linking diagram relationships to table values

**Rank 03 · Highest architectural risk.** Given a fund-ownership chart and a table of positions, return the exposure attributable to the requested fund, along with the ownership path and source cells. The two pages can contain every necessary name and number even when their reading order gives no clue which percentage applies.

## Design and contribution

Recover nodes, connectors, directions, and edge labels. Encode short node and row descriptions with MiniLM. A shallow graph transformer scores candidate paths and links their endpoints to rows using text, geometry, and edge direction. Traverse the chosen path in code and apply any explicitly specified weights. FlowExtract provides open detection and connection code for industrial maintenance flowcharts. Reusing its graph output for a cross-page schema query is the proposed extension. [FlowExtract](https://github.com/aixpert-rug/FlowExtract) · [Original evaluation](https://link.springer.com/chapter/10.1007/978-3-032-38594-9_24)

## Data and implementation needs

Begin with one relationship family, such as direct and indirect ownership. Render labeled graphs and accompanying tables from independent generators. Include crossing lines, repeated company names, multiple parents, reversed arrows, and rotated pages. Save gold edges, endpoint rows, path, percentage, and final value. Hand-label a held-out set drawn in a different style. Define how to handle missing edges and ambiguous paths before scoring.

## First experiment and decision

Run OCR plus nearest-name matching, then the graph joiner with annotated edges, then the same joiner with detected edges. Measure edge F1, exact path, row-link accuracy, and final field accuracy. A gain only with annotated edges makes connector detection the next investment. The published ExtractBench Pro relational-diagram group spans **20 documents**. LlamaExtract Agentic Plus scored **65.9 Value F1**, and Max Effort scored **96.0**. An ownership-only pilot earns a narrow claim. Comparison with either commercial number needs the full group and official scorer. [Published results](https://arxiv.org/html/2611.33791v1#S5)

## Running on this Mac

Graph training on cached nodes and edges is a plausible local workload. The image front end is the main uncertainty. Process one page or tile at a time, store global coordinates, and inspect connectors cut by tile boundaries. Freeze the detector and OCR for the first pilot. Count their parameters alongside the text encoder and graph head before claiming a sub-1B end-to-end system. Full-resolution joint training needs a separate memory trial.

The M5 Pro MacBook Pro has 24 GB of unified memory and a 16-core GPU. A synthetic PyTorch 2.14.1 transformer passed a forward and backward check on Metal (MPS). Model-specific memory, throughput, and accuracy are estimates until measured.

Related proposal: [multi-party record binding](07_multi_party_record_binding.md).
