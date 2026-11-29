# Canonical linking for noisy names and addresses

**Rank 09 · Resolve extracted text to a usable identity.** A bank descriptor can contain a processor, merchant, branch, and terminal suffix. The target is a merchant catalogue ID, the source substring supporting it, and an unknown option when the catalogue lacks that merchant. The same pattern can later cover organizations and personal-name variants. For an address, first specify whether the target is parsed components or a canonical location ID.

## Design and contribution

Start with merchant descriptors. Use character n-grams and normalized aliases to retrieve candidates, then learn a MiniLM bi-encoder over descriptor and catalogue entry. Rerank the shortlist with context such as city or merchant category when available at inference. Compare with BLINK’s two-stage entity-linking approach. The proposed contribution lies in payment noise, competing parties, and open-catalogue evaluation. For addresses, libpostal is a useful component-level baseline. [BLINK](https://github.com/facebookresearch/BLINK) · [libpostal](https://github.com/openvenues/libpostal)

## Data and implementation needs

Obtain a versioned, reusable catalogue with stable IDs and independently labeled descriptor–merchant pairs. Train with plausible processor prefixes, confusable brand names, variant spellings, and unseen merchants. Separate true unknowns from catalogue defects and duplicates. Hold out descriptor formats and a real or redacted transaction source. Synthetic corruptions alone can reward memorization of the generator.

## First experiment and decision

Compare fuzzy lookup, character n-grams, dense retrieval, and reranking on the same catalogue snapshot. Report recall at ten, top-one accuracy on known merchants, false links for unknowns, and results by seen versus unseen alias. A catalogue repair can outperform another training run. Audit retrieval failures and ambiguous labels before scaling. Treat organization, person, and address linking as separate evaluations.

## Running on this Mac

An embedding pilot fits this Mac. For scale, one million 384-dimensional vectors in float32 require about 1.54 GB for vector data alone. The search index, metadata, model, and OS require additional memory. Build the index in batches, cache it, and rerank only a shortlist. Measure cold-load time as well as per-query latency.

The M5 Pro MacBook Pro has 24 GB of unified memory and a 16-core GPU. A synthetic PyTorch 2.14.1 transformer passed a forward and backward check on Metal (MPS). Model-specific memory, throughput, and accuracy are estimates until measured.

Origin: [original idea 5](../ideas.md) · [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).
