# Analysis: a composable semantic regex language

Brief: [13_composable_semantic_regex.md](13_composable_semantic_regex.md) · Summary: [analysis_summary.md](analysis_summary.md)

| Dimension | Assessment |
|---|---|
| Value | **High.** This is the original vision in `idea.txt` and the packaging for every other brief. |
| Novelty | **Medium.** Declarative span-extraction languages and semantic predicates both exist; combining small local neural predicates, bindings and offsets is new. |
| Feasibility on this Mac | **Very high** for a prototype (no training). |
| Fit with the original goal | **Very high.** |
| Recommendation | **Keep last for the full language, but build a thin prototype early**, since it clarifies what the predicates must support. |

## What the brief claims

A small parser and evaluator with literal regex, typed semantic predicates, section scope and named bindings; cache neural decisions; fix semantics on hand-labelled documents before adding pattern synthesis; reuse Smore tasks.

## Checks performed

| Claim | Status | Evidence |
|---|---|---|
| Smore combined regex with semantic predicates | **Published; repo verified this session** | [1]; `utopia-group/Smore` resolves. |
| No small-model follow-up to Smore | **Not found in searches** | A search for 2025–2026 follow-ups replacing Smore's LLM oracle found only the original paper. |
| Semantic operators exist elsewhere | **Published** | LOTUS: semantic filter, join, map and extract operators over tables with natural-language arguments; `sem_extract` returns snippets from text [2]. |

## Value

High. A pattern language is what lets developers reuse, audit and test meaning-based extraction like they do regex today. The research report names exactly this as the open gap.

## Prior work the brief does not cite

- **IBM SystemT / AQL** (from memory, not re-checked this session): a production declarative information-extraction language with span algebra (extract, select, consolidate, follows/contains predicates). The formal "document spanners" framework grew out of it. The brief's open questions (what distance counts, overlapping captures, multiple matches) were answered there for syntactic predicates. Reuse those semantics rather than inventing new ones.
- **LOTUS semantic operators** [2]: a declarative layer over LLM calls for tables. Its predicates are LLM calls, not local span scorers, and it does not return span algebra, but it is the closest current "semantic query language".
- **Rule-based matchers** such as spaCy's Matcher and Odin (from memory): token-pattern languages with syntax predicates.

## Gaps and risks in the brief

1. **Language design churn.** Designing syntax before the predicates are stable wastes effort. The brief's order (fix semantics, then synthesis) is right; add "borrow AQL semantics" to it.
2. **Predicate quality decides everything.** The language is only as good as the role model (brief 04 or 06). A prototype over off-the-shelf GLiNER2.5 is still useful for designing the API.
3. **Combinatorial cost.** Nested patterns over many candidate spans can explode; the brief plans bounds and caching.
4. **Adoption test.** "Materially reduces rule maintenance in a measured editing exercise" is the right success criterion and the hardest to run. Define the exercise now (for example, five schema changes made by two developers, timed, with regex vs patterns).

## Fit with the original goal

This is the original goal: a regex whose atoms mean something.

## What would change the verdict

Promote the prototype earlier if a week of building it shows API questions that change what briefs 04 and 06 must output (for example, needing per-span calibrated scores, or owner bindings).

## Sources

1. Data Extraction via Semantic Regular Expression Synthesis (Smore): https://arxiv.org/abs/2305.10401 · code: https://github.com/utopia-group/Smore
2. Semantic Operators / LOTUS: https://arxiv.org/abs/2407.11418
