# Resolving defined terms and aliases

**Rank 08 · Recover evidence across contract sections.** A lease introduces “Oak Properties Ltd. (the Landlord)” on page one, then assigns a notice address to “the Landlord” on page twelve. Return the legal name, address, defining mention, and later reference so a reviewer can follow the attachment.

## Design and contribution

Build a document-local index of explicit definitions with name, alias, scope, and offsets. Resolve exact later references first. Train a compact mention-pair classifier for shortened names and competing definitions. Add pronoun resolution only if held-out errors justify it. This gives a windowed extractor access to an earlier definition and makes scope visible when an annex reuses a label. A baseline is a dictionary built from phrases such as “hereinafter” and “trading as.”

## Data and implementation needs

Annotate definition, reference, canonical mention within the document, and section scope in agreements. Add two parties with similar names, quoted clauses from an older agreement, amendments that replace a party, and ambiguous pronouns. Kleister-NDA supplies party-level extraction examples. Its field labels alone cannot supervise mention-to-mention links, so hand-label those or generate them from known templates. [Kleister-NDA](https://github.com/applicaai/kleister-nda)

## First experiment and decision

Measure definition detection, antecedent accuracy, and final party–field exact match against independent windows and a scoped dictionary. Run an oracle test with manually supplied definitions to separate missed definitions from incorrect later links. Hold out agreement templates. Advance the classifier only if it improves downstream field assignments and keeps spurious merges low. Preserve ambiguity where two definitions remain plausible.

## Running on this Mac

Dictionary indexing, mention lookup, and scoring cached pairs are straightforward CPU tasks. A short-context MiniLM-class pair classifier is a plausible MPS fine-tune. Fetch only relevant preceding definitions for each reference. Long contracts then increase index size without forcing the entire contract through the encoder in a single batch.

The M5 Pro MacBook Pro has 24 GB of unified memory and a 16-core GPU. A synthetic PyTorch 2.14.1 transformer passed a forward and backward check on Metal (MPS). Model-specific memory, throughput, and accuracy are estimates until measured.

Origin: [original idea 4](../ideas.md) · [comparison with long-context extraction](12_long_document_extraction.md).
