# 03 · Bind fields to owners across rows and clauses

**Question.** Can a system assemble one correct record per person when names, amounts, and addresses recur on another page? A swap can preserve every extracted span and corrupt both employee records. This earns a separate experiment because neither span F1 nor accuracy of the cited box measures the assignment.

## Combine three earlier ideas

Represent an owner by an in-document ID and its known mentions. Start with row and section boundaries, recurring employee IDs, and a scoped dictionary for explicit definitions such as “Oak Properties Ltd. (the Landlord).” Record where each definition applies. Test annexes that redefine an alias, shared registered offices, interrupted addresses, and continuation pages. Add an ordered fragment list when a field crosses cells. This brings defined terms, distance, and discontinuities into one downstream ownership test. [DEFT](https://aclanthology.org/W19-4015/) · [Earlier alias review](../next/08_defined_terms_and_aliases.analysis.md)

Compare nearest owner and same-row assignment with GLiNER2.5 structured records, CalOn typed relations, and a small learned owner–value pair scorer. Use schema cardinality to permit legitimate sharing. Score a baseline with manually supplied spans and identities, then repeat end to end with extracted spans. On distant cases, compare retrieved definitions with gold definitions. A large gap points to retrieval as the next fix.

CalOn relations are restricted to one input. Give all engines the same windows and the same scoped alias dictionary, preserving document offsets. Apply a shared cross-window linking stage. Report within-window and cross-window results separately, and distinguish native relation scores from complete pipeline scores. [CalOn card](https://huggingface.co/calon-ai/calon-0.6b)

## Data and decision

Annotate field roles, owner IDs, aliases, and permissible ownership links. Separate ordinary tables, continued tables, and prose. Permute rows while retaining their values, and include examples in which swapping two equal salaries changes evidence while leaving displayed values identical. Report owner-link F1, complete-record accuracy, wrong-owner assignments, and accuracy versus evidence distance. VRDU is a useful external check on repeated groups. Its aggregate difficulty across different form types cannot isolate ownership as the cause of a specific error. [VRDU](https://arxiv.org/abs/2211.15421) · [CalOn relations](https://arxiv.org/abs/2610.17113)

Keep the rules if they already handle representative documents. Train a linker only when the gold-span comparison shows a meaningful residual ownership error. Count the prevalence of cross-page and split cases before generalising from a stress set.

The M5 Pro can build the dictionary and score cached owner pairs on CPU. Cap candidate owners per value and report recall after pruning. Try longer-window inference only when the missing evidence is demonstrably outside the retrieved text. [Binding review](../next/07_multi_party_record_binding.analysis.md) · [Long-context review](../next/12_long_document_extraction.analysis.md)
