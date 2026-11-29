# Evidence grounding for repeated values

**Rank 02 · Lowest-cost experiment.** Given a PDF, a field path, and an extractor’s existing JSON, return the page and word boxes supporting each value. If two employees both earned ₹18,000, a reviewer opening the citation for employee B should land on B’s payslip. This can add value even when both extracted amounts are correct.

## Design and contribution

Index normalized OCR words with their original positions. Enumerate exact and fuzzy occurrences, and use a 22.7M MiniLM sentence transformer to retrieve field-relevant passages when formatting differs. Score each candidate with its heading, owner, row and column labels, and sibling values from the same JSON record. Include an unsupported option. LangExtract supplies an open text-alignment baseline. The proposed improvement is to resolve identical mentions using record context and to return page geometry. [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) · [LangExtract resolver](https://github.com/google/langextract/blob/main/langextract/resolver.py)

## Data and implementation needs

Create labeled pairs of field paths and accepted source boxes. Duplicate a date, name, or amount across two records, then swap the owners. Mark all genuinely valid evidence occurrences. Keep printed values, normalized dates, and computed totals in separate evaluation groups. A computed total can require several operand boxes and may have no printed occurrence. Freeze extractor outputs before comparing methods.

## First experiment and decision

Compare first exact match, a heading-and-row heuristic, and the learned reranker on identical predictions. Measure candidate recall at five, official Grounding F1, duplicate-value accuracy, and unsupported citations. Repeat with the owner and sibling fields removed. On ExtractBench Pro overall, the authors report **92.7 Value F1 and 66.2 Grounding F1** for LlamaExtract Agentic Plus Max Effort. That gap includes many failure modes. Claim a grounding gain only for improvements over the same upstream outputs and evaluated fields. If the correct box seldom enters the candidate list, prioritize OCR and candidate generation. [Benchmark and metric definitions](https://arxiv.org/html/2611.33791v1#S4.SS2)

## Running on this Mac

Strong fit for a local pilot. Extract native PDF word boxes on CPU and cache them. Embed unique passages once and start with cosine similarity on CPU. Try MPS for larger batches. The main storage cost is the page index. Measure end-to-end latency with a cold index and with an existing index separately. An external upstream extractor must be identified when reporting total system size or cost.

The M5 Pro MacBook Pro has 24 GB of unified memory and a 16-core GPU. A synthetic PyTorch 2.14.1 transformer passed a forward and backward check on Metal (MPS). Model-specific memory, throughput, and accuracy are estimates until measured.

Related proposal: [multi-party record binding](07_multi_party_record_binding.md).
