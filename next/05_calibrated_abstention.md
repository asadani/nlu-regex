# Calibrated abstention by field

**Rank 05 · Reliability layer for existing extractors.** A staffing letter names a recruiter but leaves the legal employer unspecified. A system that assigns the recruiter to `employer` creates a plausible, costly error. Return an accepted span or a review flag with a reason, and track how many documents can be processed at the requested error tolerance.

## Design and contribution

Wrap a frozen extractor. Compare its raw confidence, the margin between the best two candidates, and a calibration model using those scores plus evidence quality. Distinguish a low-confidence prediction from a confirmed absent field in the output. Choose thresholds on a calibration set for a stated error measure, such as the fraction of accepted employer predictions that are wrong. A threshold per field can reflect the different error costs of an ID and a mailing address. Formal conformal guarantees depend on the chosen loss, procedure, and sampling assumptions. [Conformal risk control](https://arxiv.org/abs/2208.02814)

## Data and implementation needs

Collect representative labeled predictions, including blank fields, credible look-alikes, OCR corruption, and documents from new issuers. Partition by issuer or template into fitting, calibration, and untouched test groups. Preserve realistic prevalence for the headline result. Use a separate stress set for rare failures. For sparse fields, publish the accepted count and uncertainty, and pool thresholds only when the grouping has a defensible interpretation.

## First experiment and decision

At a proposed 95% accepted-prediction precision target, compare global thresholding, per-field thresholds, and margin-aware calibration. Report achieved precision with a document-level interval, accepted fraction, recall of present fields, and false positives on absent fields. Measure coverage at matched precision. A method that rejects everything has zero operational value. Repeat on a later or unseen source to quantify drift before promising users a precision target.

## Running on this Mac

Excellent CPU fit. A scored calibration table and bootstrap evaluation need no new transformer training. Cache upstream predictions, then sweep thresholds locally. Obtaining enough reviewed examples for each rare field is the likely bottleneck. When measuring deployment cost, include the frozen extractor that generated the scores.

The M5 Pro MacBook Pro has 24 GB of unified memory and a 16-core GPU. A synthetic PyTorch 2.14.1 transformer passed a forward and backward check on Metal (MPS). Model-specific memory, throughput, and accuracy are estimates until measured.

Origin: [original idea 7](../ideas.md) · [candidate scorer](06_candidate_generation_and_reranking.md).
