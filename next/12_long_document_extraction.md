# Long-document extraction with distant evidence

**Rank 12 · Test the value of a larger context window.** A contract defines a party near the beginning, lists several addresses midway, and amends the notice address at the end. The extractor should return the operative address, with references to the party definition and amendment. Page count alone says little about this task. The distance between the supporting facts is the useful variable.

## Design and contribution

Compare overlapping short windows, retrieval of supporting passages, a scoped alias index, and a span head on ModernBERT-base. Its encoder supports up to 8,192 tokens. For longer inputs, retrieve or traverse windows and map answers back to global offsets. Add a second pointer to the supporting definition or amendment. The research question is whether longer joint attention helps once retrieval and alias handling are strong. [ModernBERT model card](https://huggingface.co/answerdotai/ModernBERT-base)

## Data and implementation needs

Create paired documents where the same supporting clause is near the value, several windows away, or present only in an annex. Vary distance independently from total document length. Include intervening distractors, superseded values, and cases with missing evidence. Hold out issuer and template families. Use Kleister-NDA for a public document-level check and annotate evidence distances separately. [Kleister-NDA](https://github.com/applicaai/kleister-nda)

## First experiment and decision

Use the same field descriptions and underlying text for all methods. Score span F1 by evidence distance, supporting-passage recall, document latency, and peak memory. Compare retrieved passages against gold passages to isolate retriever errors. Test short examples as a control. If retrieval plus the alias index matches the long-context system on distant cases at lower latency, prioritize retrieval and stop the full-context training experiment.

## Running on this Mac

Local inference at shorter lengths is plausible. Start at 512 tokens and increase to 2,048, 4,096, and 8,192 only after measuring peak unified memory and checking output offsets. For training, begin with a frozen encoder or adapters and batch size one. Attention implementation can dominate memory on Metal. Full-length training on 24 GB remains an empirical question. Cached passages provide a lower-memory comparison.

The M5 Pro MacBook Pro has 24 GB of unified memory and a 16-core GPU. A synthetic PyTorch 2.14.1 transformer passed a forward and backward check on Metal (MPS). Model-specific memory, throughput, and accuracy are estimates until measured.

Origin: [original idea 10](../ideas.md) · [scoped alias baseline](08_defined_terms_and_aliases.md).
