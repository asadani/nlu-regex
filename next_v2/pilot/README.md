# Offer-letter pilot results

**29 November 2026.** This pilot tests the first feature of a local natural-language extractor. Given a letter and a description of a role, return the matching organisation, its supporting character span, or an empty result. The two frozen engines made different errors. GLiNER selected both names across more role swaps. CalOn was more selective on absent fields and pointed to the role-bearing clause more reliably when the value was correct.

## Locally measured on an M5 Pro

| Engine | Parameters | Correct value, present fields | Both roles correct across base and swap | False positives, absent fields | Exact-span macro F1 | Median CPU time / letter |
|---|---:|---:|---:|---:|---:|---:|
| GLiNER2.5-base | 193,581,591 | 136/150 | 24/30 | 29/30 | 57.5% | 40 ms |
| CalOn 0.6B | 601,123,074 | 114/150 | 12/30 | 14/30 | 61.8% | 115 ms |

Each pair requires four correct top-ranked names for a full success. Broken down by role, GLiNER (194M) succeeded on 26/30 employer pairs and 26/30 recruiter pairs. CalOn (601M) succeeded on 26/30 employer pairs and 14/30 recruiter pairs. Both used their released thresholds. Single-valued scoring picks the highest-confidence returned occurrence per field, breaking ties by earliest offset. Exact-span F1 uses **all** returned spans. An empty return on a present field is a miss. Any return on an absent query is a false positive.

## Grounding with upstream values held fixed

A duplicated name appears once in a neutral distribution line and once in the clause that establishes the role. Among the 100 present queries with repeated names, the following counts use only cases where the engine selected the correct name.

| Engine | Parameters | Correct name on duplicates | Native citation correct | First literal occurrence correct | Native gains / losses vs first |
|---|---:|---:|---:|---:|---:|
| GLiNER2.5-base | 193,581,591 | 98/100 | 47/98 | 49/98 | 22 / 24 |
| CalOn 0.6B | 601,123,074 | 81/100 | 81/81 | 41/81 | 40 / 0 |

On the **same 79 duplicate queries** where both models selected the correct name, GLiNER (194M) cited the role-bearing occurrence in **42/79**, CalOn (601M) in **79/79**. On OL01-base, for example, both selected Juniper Works as employer. GLiNER gave the distribution copy its highest confidence. CalOn preferred the later clause explicitly offering employment. This is a text-offset audit. PDF box accuracy and transfer to other duplicate contexts require separate measurements.

## Corpus and limits

The [corpus](offer_letters.jsonl) contains 30 agent-authored English offer-letter excerpts with distinct pairs of fictional organisations and distinct role clauses. Each base has a swap and an absent variant. Names retain their positions as the clauses assigning the roles change. In the absent variant one organisation has an unrelated function. Twenty variants omit the employer role and ten omit the recruiter. All 90 documents fit in one short window (maximum 45 whitespace-delimited words). Gold offsets identify the explicit role-bearing evidence. All occurrences in neutral copy lines are excluded from gold.

This is a synthetic diagnostic with machine-validated offsets. Human annotation agreement and results on independently authored letters remain open. The variants share structure, absence type covaries with distribution-line placement, and the only duplicate context is a copy line. The informative unit for swaps is 30 base cases. Reuse these caches to diagnose errors. Reserve new issuers and independently authored text for judging later changes.

## Reproduce

[Raw GLiNER predictions](outputs/gliner.jsonl) · [Raw CalOn predictions](outputs/calon.jsonl) · [Machine-readable scores](outputs/scores.json) · [GLiNER metadata](outputs/gliner.meta.json) · [CalOn metadata](outputs/calon.meta.json)

From the repository root, reproduce the scores from the caches with standard Python:

```sh
python next_v2/pilot/score.py
```

For fresh inference, the recorded run used Python 3.11, PyTorch 2.15.0, Transformers 5.24.1, four CPU threads, and batch size one. In an isolated environment install the pinned inference packages and run each engine:

```sh
python -m pip install gliner2==2.2.0 torch==2.15.0 transformers==5.24.1 huggingface-hub==2.5.0 'git+https://github.com/extraordinarylab/calon@0e4e6587b14c179c034568a8ece7877ce6c70673'
hf download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca
python next_v2/pilot/run.py gliner
python next_v2/pilot/run.py calon
```

The runner pins the two extraction checkpoint revisions and records the encoder revision resolved by CalOn. Use the recorded Qwen revision for replication. It consumes only document text and the same two role descriptions. Both checkpoints ran pretrained and frozen. CalOn's released mixer forces an efficient CUDA attention kernel that fails on this Mac. The runner selects PyTorch's math implementation for that operation on CPU. CUDA numerical parity was not measured. Latency covers per-document inference in this run and excludes model loading, OCR, and file I/O.
