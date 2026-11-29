# Binding extracted fields to the right party

**Rank 07 · Prevent cross-party record errors.** A payroll register may yield the right two names and two salaries with every span exactly correct, yet assign each salary to the wrong employee. The output should contain one record per party and an evidence link for each owner–field assignment.

## Design and contribution

Use a shared text encoder to represent owner and value spans, then score each pair with relative position, page, column, headers, and field role. Start with independent pair scores. Add constrained assignment only for fields explicitly defined as single-owner. A shared registered office may legitimately belong to multiple parties. The difference from generic relation extraction is the business schema, which specifies required links, optional fields, and when sharing is legal. [GLiNER2 relations and records](https://github.com/fastino-ai/GLiNER2)

## Data and implementation needs

Label owner IDs as well as offsets in synthetic payroll registers and redacted agreements. Include swapped row order, missing fields, repeated names, and shared addresses. Split by document family. FUNSD supplies form key–value links and DocILE supplies line-item grouping. These test related skills. A payroll ownership claim needs a separate party-labeled set. [FUNSD](https://guillaumejaume.github.io/FUNSD/) · [DocILE](https://github.com/rossumai/docile)

## First experiment and decision

Start with gold spans and compare nearest owner, same-row heuristics, a learned pair scorer, and constrained assignment. Repeat with predicted spans. Report owner–field link F1, fraction of completely correct records, and wrong-party assignments per 100 records. Permute row order in a paired test. If proximity is already strong on rows, inspect prose and continuation-page cases before justifying a neural linker.

## Running on this Mac

A small pair-scoring head on cached embeddings should run comfortably on CPU. Fine-tune the shared encoder on short record contexts via MPS if needed. Pair counts grow with owners times candidate values. Retrieve the top candidate owners and measure recall before pruning. Include embedding computation in end-to-end timings.

The M5 Pro MacBook Pro has 24 GB of unified memory and a 16-core GPU. A synthetic PyTorch 2.14.1 transformer passed a forward and backward check on Metal (MPS). Model-specific memory, throughput, and accuracy are estimates until measured.

Origin: [original idea 3](../ideas.md) · [linking defined terms](08_defined_terms_and_aliases.md).
