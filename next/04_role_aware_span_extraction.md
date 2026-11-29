# Role-aware span extraction with same-type distractors

**Rank 04 · Core extraction model.** Return the exact span answering a field description. In “Atlas employs Rina at its client Cedar,” both Atlas and Cedar are organizations. The employer field should select Atlas, the client field Cedar, and the former employer field nothing. Getting these three questions right on the same text tests the central premise of semantic regex.

## Design and contribution

Start from GLiNER2.5-base (194M). Encode a field description, inclusions, and exclusions with the document. Train a span loss on the answer and a ranking loss against plausible spans of the same type. Reuse each passage with several field queries. Description-conditioned extraction already exists. The proposed contribution is a training distribution and objective that make role changes observable even when the surrounding words and available candidates stay fixed. [GLiNER2.5 model card](https://huggingface.co/fastino/gliner2.5-base-v1) · [Definitions in zero-shot NER](https://arxiv.org/abs/2407.01272)

## Data and implementation needs

Store original text, character offsets, field description, acceptable spans, and same-type negatives. Create counterfactual pairs by swapping the relationship while preserving names. Include documents that mention only the client. Have annotators resolve genuine ambiguity and preserve multiple acceptable answers. Hold out both paraphrase families and templates. RAMS supplies an external role-linking check when its event and argument conventions are preserved. [RAMS](https://www.cs.jhu.edu/~paxia/rams/)

## First experiment and decision

Compare the released checkpoint, a label-only fine-tune, and the same fine-tune with role descriptions and paired negatives. Keep training examples, steps, and candidate spans comparable. Report macro field F1, false positives on absent fields, and both-members-correct accuracy after a role swap. Continue if the paired training improves held-out role accuracy without sacrificing precision on absent fields. Inspect a random sample of false positives for errors in the field definition.

## Running on this Mac

Inference and short adapter or upper-layer fine-tuning runs are plausible on this Mac. Start with single-document batches, short text, and a cap on candidate span width. Profile the number of candidates before increasing sequence length. Native span implementation and tokenizer offset agreement need a checkpoint-specific smoke test.

The M5 Pro MacBook Pro has 24 GB of unified memory and a 16-core GPU. A synthetic PyTorch 2.14.1 transformer passed a forward and backward check on Metal (MPS). Model-specific memory, throughput, and accuracy are estimates until measured.

Origin: [original idea 1 and evaluation design](../ideas.md).
