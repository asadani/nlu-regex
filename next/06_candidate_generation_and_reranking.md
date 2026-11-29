# Candidate generation and role reranking

**Rank 06 · Fastest baseline for the original natural-language regex task.** An invoice contains a subtotal, tax, and grand total. Existing amount patterns find all three. A contributor can keep those patterns and add a field description such as “amount payable after tax” to select the right occurrence.

## Design and contribution

Use deterministic proposers for money, dates, and identifiers, and optionally a small entity tagger for names and organizations. Deduplicate spans while preserving offsets and proposer provenance. Mark each candidate inside its sentence and pass it with the field definition and neighboring labels to a compact cross-encoder. Train the candidates for a field together with a no-match option. Unlike end-to-end span prediction, this design exposes which stage missed the answer and can reuse a production regex inventory. [Open schema extractor](https://github.com/fastino-ai/GLiNER2) · [Open decision-model baseline](https://huggingface.co/fastino/GLiNER2.5-Decide)

## Data and implementation needs

Begin with amounts and dates. Build a gold span table for field, document, start, end, and normalized value. Include identical numbers with different offsets, foreign currency, range endpoints, and fields with no candidate. CORD is useful for receipt parsing, provided its field taxonomy and OCR input are fixed. Use a separate annotated sample for free-form requests. [CORD](https://github.com/clovaai/cord)

## First experiment and decision

Compare nearest keyword, off-the-shelf candidate classification, and a fine-tuned scorer on the same candidate lists. Compare the winner with direct span extraction on identical documents. Publish proposer recall by field, accuracy conditional on the gold candidate being present, end-to-end exact-span F1, and latency as candidate count grows. If misses come primarily from proposal, expand the proposer before training a larger reranker.

## Running on this Mac

CPU rules plus a MiniLM-scale scorer are a good fit for local inference and small training batches. Cache candidate contexts and batch their scoring on MPS. A neural proposer is optional for the first pilot. For crowded pages, benchmark increasing candidate caps against gold-span recall before choosing a runtime limit.

The M5 Pro MacBook Pro has 24 GB of unified memory and a 16-core GPU. A synthetic PyTorch 2.14.1 transformer passed a forward and backward check on Metal (MPS). Model-specific memory, throughput, and accuracy are estimates until measured.

Origin: [original idea 2](../ideas.md) · [direct span alternative](04_role_aware_span_extraction.md).
