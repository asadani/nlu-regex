# A composable semantic regex language

**Rank 13 · Package the strongest extraction primitives.** Let a developer write a reusable pattern for “the employee’s net monthly amount within the compensation section” and inspect why a match succeeded. A match should carry source offsets, the bound employee, and the role predicate that admitted the amount.

## Design and contribution

Build a small parser and evaluator with literal regex, typed semantic predicates, section scope, and named bindings. Define what distance counts, how captures overlap, and how multiple valid matches are returned. Cache neural decisions on spans during one document query. Smore established the combination of regular expressions and semantic predicates, including pattern synthesis. The proposed deliverable is a small local runtime with business-role descriptions, record bindings, and traceable matches. [Smore paper](https://arxiv.org/abs/2305.10401)

## Data and implementation needs

Start with a hand-authored pattern such as `within(section("Compensation"), money(role="net monthly pay", owner=employee))`. This is proposed syntax. Fix the semantics on hand-labeled documents before adding automatic pattern synthesis. Reuse the role-aware model or candidate scorer selected by earlier experiments. Curate paired examples where the same clause is outside the section, belongs to another employee, or lacks a value. Document expected spans and bindings.

## First experiment and decision

Compare handwritten regex, the role model alone, and the composed pattern over identical candidates. Score exact matches, incorrect owner bindings, and runtime per document. Test invariants such as section boundaries and preservation of source offsets. Reuse compatible Smore tasks with the same examples and scoring protocol. Report any adapted tasks separately. Pursue a broader language only if composition improves results on unseen templates or materially reduces rule maintenance in a measured editing exercise.

## Running on this Mac

The parser and positional operators fit a normal CPU workflow. Inference cost comes from the chosen role model and the number of candidate spans. Batch and cache predicate calls, then benchmark cold and warm runs. Bound repeated or nested evaluations to avoid a combinatorial explosion of candidate bindings. No model training is required to prototype the language.

The M5 Pro MacBook Pro has 24 GB of unified memory and a 16-core GPU. A synthetic PyTorch 2.14.1 transformer passed a forward and backward check on Metal (MPS). Model-specific memory, throughput, and accuracy are estimates until measured.

Origin: [original idea 8](../ideas.md) · [candidate scoring backend](06_candidate_generation_and_reranking.md).
