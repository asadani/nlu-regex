# Analysis: shared evaluation set for look-alike fields

Brief: [00_shared_evaluation_set.md](00_shared_evaluation_set.md) · Summary of all analyses: [analysis_summary.md](analysis_summary.md)

| Dimension | Assessment |
|---|---|
| Value | **High.** Every other brief depends on it. |
| Novelty | **Medium.** The minimal-pair idea is established (contrast sets). Applying it to business roles, owners and absent fields is not covered by a public benchmark I could find. |
| Feasibility on this Mac | **High.** CPU work. Human review is the cost. |
| Main risk | Synthetic documents teach and test the same generator artefacts. |
| Recommendation | **Do first.** Keep the three-family pilot, and add the checks below. |

## What the brief claims

A role-swap family (recruiter signs for an employer, then the roles reverse, then the employer is removed) tests role sensitivity, offsets and abstention in one design. Pilot with three document families, hand-check every contrast pair, then scale to 500–1,000 documents.

## Checks performed

| Claim or assumption | Status | Evidence |
|---|---|---|
| No public benchmark tests same-type, different-role look-alikes plus absent fields | **Plausible, not disproven.** Closest public sets cover parts of it | VRDU tests repeated and hierarchical entities (published) [1]. ExtractBench Pro tests interpretation rules, terminology, aggregation, diagrams (published) [2]. Kleister and CUAD test parties in contracts (from memory, not re-checked). None pairs role swaps with abstention. |
| ExtractBench is a usable external scorer | **Verified this session.** | Repo, scorer and both datasets are public, Apache-2.0, ungated [3][4]. |
| GLiNER2.5-base exists as a baseline | **Verified this session.** | `fastino/gliner2.5-base-v1` resolves; 193,581,591 FP32 parameters per its safetensors metadata. |
| Hardware | **Verified this session** (chip, memory, GPU cores) | `sysctl`: Apple M5 Pro, 24 GiB, 16-core GPU. The PyTorch MPS forward/backward check in the brief was not re-run. |

## Value

This is the only artefact in `next/` that is useful whatever the later experiments show. A good contrast set turns "the model seems better" into a measured claim about role sensitivity. It would also be publishable alone if it is clean, because current benchmarks reward type recognition and do not separate it from role recognition.

## Prior work the brief does not cite

- **Contrast sets** (Gardner et al., 2020) and counterfactual evaluation in NLP: the same "edit one clause, the answer must change" design. Citing it frames the contribution correctly: the novelty is the domain and the field taxonomy, not minimal pairs. (From memory, not re-checked this session.)
- **VRDU** [1]: its Ad-buy set scores far lower than its Registration set (reported micro-F1 about 45% vs about 90%), which the authors attribute to repeated and hierarchical entities. That is direct published evidence that the `multi_party` tag is where models fail.

## Gaps and risks in the brief

1. **Generator leakage.** If the same LLM writes training and test documents, a fine-tuned model can learn the generator's phrasing. The brief says "split by issuer and generator family". Make that concrete: at least one test family written by a person or a different model family, and never paraphrased from a training template.
2. **Annotation agreement is missing.** Role labels are sometimes genuinely ambiguous (is a staffing agency the employer?). Double-annotate a sample and report agreement. Without it, a false positive can't be told apart from a disputed label.
3. **Acceptable answers under aliases.** If "the Company" and "Acme Technologies Pvt. Ltd." both refer to the employer, which spans count? Decide this before scoring, or results for brief 08 will be noisy.
4. **Statistical unit.** The brief correctly says to resample by document or family. With three families, family-level intervals will be very wide; report document-level intervals and state that family-level generalisation is untested.
5. **Pilot size is unstated.** A useful minimum: about 30 contrast families per document kind, each with base, swapped and absent variants (about 270 documents for three kinds). That gives 30 role-swap pairs per kind and 90 in total. (Corrected 2026-11-29: an earlier version said 90 per kind.) As a rough paired-test estimate at 80% power, assuming about a quarter of pairs get different results from the two systems: 90 pooled pairs can detect a difference of about 15 points in "both members correct"; 30 pairs in one kind can detect only about 25 points.

## Does it serve the original goal?

Yes, directly. The original problem in `idea.txt` is "the same kind of value, different meaning". This set measures exactly that, for any entity type.

## Suggested changes

- Add `inter_annotator_agreement` and `acceptable_spans` fields to the record format.
- Add a human-written test family.
- Pin the pilot size (above).
- Cite contrast sets and VRDU as prior work.

## Sources

1. VRDU: A Benchmark for Visually-rich Document Understanding, KDD 2023: https://arxiv.org/abs/2211.15421
2. ExtractBench Pro paper: https://arxiv.org/html/2611.33791v1
3. ExtractBench repository: https://github.com/run-llama/ExtractBench
4. ExtractBench Pro dataset: https://huggingface.co/datasets/llamaindex/ExtractBenchPro
