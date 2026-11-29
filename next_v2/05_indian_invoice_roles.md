# 05 · Buyer and supplier roles on Indian invoices

**Question.** Given two GSTINs, two names, and two addresses, can a local system fill the buyer and supplier records when labels, scripts, and ordering change? This narrows the original multilingual idea to a single document family with an identifiable downstream error. It is ranked fifth because representative labels and fluent reviewers determine whether a result will transfer to real issuers.

## A new data lead changes the first step

A public CC BY 4.0 synthetic GST invoice dataset lists English, Hindi, and Kannada and exposes structured buyer and supplier records. The review counted 2,000 synthetic rows, 24 altered rows and 40 regional rows. Only the regional rows use Hindi or Kannada, and the translations lack native-speaker checking. The labels contain buyer and supplier addresses as well as names and GSTINs. The four layouts can reward fixed-header lookup. Swap or reorder role blocks, remove or paraphrase headers, and test whether state-code shortcuts explain performance. These are images with value labels. Use OCR for text models, count it in the pipeline budget, and independently annotate offsets or boxes for grounding. Keep English-only CalOn outside the multilingual comparison. [Dataset audit](review.md) Inspect the clean originals and annotations first. Use the source invoice ID to keep all renderings and derivatives together. A language tag does not establish that field labels or role-bearing phrases actually switch languages. Audit that property on examples before reporting a code-mixing result. [Dataset card and sample records](https://huggingface.co/datasets/Divya52/indian-gst-invoices)

Build an independent human-written or appropriately redacted set from different layouts. Have fluent reviewers mark original text spans, party roles, script, and genuine phrase-level switching. Record transcription and image performance separately. Treat value-only source labels as supervision for record accuracy. A span or evidence claim needs verified offsets or boxes. Keep identifiers masked in newly shared examples when full identifiers add nothing to the role test.

## Comparisons that distinguish language from layout

Start with same-block rules plus GSTIN pattern matching and the frozen multilingual GLiNER2.5 model. Compare three training conditions on a fixed mixed-language holdout: no adaptation, English role supervision, and equal-budget supervision including genuine code-mixed cases. Use IndicNER and Naamapadam for a secondary type-recognition check. Their entity labels answer a different question from buyer-versus-supplier ownership. The English track can supply controls; collecting and evaluating multilingual examples can start independently. [Multilingual checkpoint](https://huggingface.co/fastino/gliner2.5-multi-v1) · [Naamapadam](https://huggingface.co/datasets/ai4bharat/naamapadam)

## Decision and hardware

Report buyer/supplier swap rate, exact record accuracy, absent-ID false positives, and per-language denominators. Compare performance on native text, reviewed transcriptions, and OCR output. Proceed to model adaptation if errors persist on clean text and independently written documents. If only scans deteriorate, report that finding and assess OCR separately. If fluent review or real examples are unavailable, publish the synthetic diagnostic as such and defer the transfer claim.

The 287M multilingual checkpoint alone occupies roughly 1.15 GB in FP32 weights. Activations, training states, and OCR add to that figure. Run short sequences and sequential stages on the 24 GB M5 Pro, measuring a real training step before committing to a dataset-scale run. [Earlier Indic review](../next/11_indic_code_mixed_extraction.analysis.md)
