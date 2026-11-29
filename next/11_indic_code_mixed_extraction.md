# Role extraction in Indian and code-mixed documents

**Rank 11 · Specialize by language and document family.** A payslip can use English headers, a Hindi employee name in Latin letters, and lakh notation. The task is to recover the exact employee and net-pay spans, bind them to the same record, and normalize the amount while preserving the source spelling.

## Design and contribution

Adapt the 287M GLiNER2.5 multilingual checkpoint with paired documents in different scripts, mixed-language field definitions, and same-type distractors. Preserve native text and offsets when creating transliterated training views. Use deterministic currency parsing after extraction. IndicNER supplies a general named-entity comparator. The proposed task adds business roles, same-document distractors, and normalized values. [GLiNER2.5 multilingual](https://huggingface.co/fastino/gliner2.5-multi-v1) · [IndicNER](https://huggingface.co/ai4bharat/IndicNER)

## Data and implementation needs

Start with one document family and two language combinations for which fluent reviewers are available. Include initials, landmark addresses, crossed-out amounts, blank fields, and merchant versus payment-processor names. Use synthetic identifiers and redacted examples. Collect genuine code-mixed phrasing alongside transliterations. Split by issuer and template, keeping all translations of one document in the same split. Naamapadam is useful as an ancillary general-NER test. [Naamapadam](https://huggingface.co/datasets/ai4bharat/naamapadam)

## First experiment and decision

Compare the unchanged multilingual model, simple field dictionaries plus regex, and the adapted model on identical transcriptions. Report per-language role F1, amount normalization accuracy, and false positives on clean and absent-field examples. Repeat on OCR output and attribute the drop by script. Advance only if the gain survives unseen issuers and human-written examples. Keep each language’s sample size visible so a majority language cannot hide a regression.

## Running on this Mac

Local inference and adapter training on short text are plausible. At 287M parameters, FP32 weights alone occupy roughly 1.15 GB. Optimizer states, gradients, activations, and OCR consume additional unified memory. Start with one short document per step and run OCR separately. Language annotation and OCR quality may constrain the pilot sooner than model memory.

The M5 Pro MacBook Pro has 24 GB of unified memory and a 16-core GPU. A synthetic PyTorch 2.14.1 transformer passed a forward and backward check on Metal (MPS). Model-specific memory, throughput, and accuracy are estimates until measured.

Origin: [original idea 9](../ideas.md) · [role-aware span extraction](04_role_aware_span_extraction.md).
