# Review of PLAN.md

Date: 2026-11-29. Reviews [PLAN.md](PLAN.md) and the [pilot](pilot/README.md). Questions asked: are there gaps, are we building the right thing, does the plan need to change, and do we have everything we need?

## Verdict

**The direction is right; change five things before milestone A.** Making role selection with reliable abstention the first release, built around a blind evaluation set, is the correct core. The pilot is reproducible and already points at the real problem. But as written, the first release would be validated on one entity type (organisations), two roles and one document kind, using one wording per field. That's too narrow for the claim "a developer passes a field description", and it skips the thing users will actually do: write their own descriptions.

## What I checked

| Check | Result |
|---|---|
| Re-ran `python3 next_v2/pilot/score.py` | **Reproduces** `outputs/scores.json` exactly from the caches (stdlib only, dataset hash matches). |
| Read the corpus | 90 letters, all one template shape: header, distribution-copy line, two role clauses, closing. At most 45 words. Organisations only. |
| Inference environment | **Not durable.** The Python 3.11 env is at `/private/tmp/nlu-offer-pilot`, the 4.4 GB of weights at `/private/tmp/nlu-pilot-hf`. Both disappear on reboot, and neither follows the `~/.venvs/<name>` convention. |
| Project infrastructure | No git repository; no `project-registry` entry for `nlu-regex`. |
| New analysis on the cached outputs | See next section. |

## New pilot finding: frozen scores don't separate "present" from "absent"

I swept confidence thresholds and tried an agreement rule (accept only when GLiNER and CalOn pick the same name) on the cached predictions. Development data, 150 present and 30 absent queries:

| Rule | Present correct | Absent false matches | Both roles right across swap |
|---|---:|---:|---:|
| GLiNER, released threshold | 136/150 | 29/30 | 24/30 |
| GLiNER ≥ 0.99 | 113/150 | 16/30 | 15/30 |
| GLiNER ≥ 0.995 | 93/150 | 12/30 | 9/30 |
| CalOn, released threshold | 114/150 | 14/30 | 12/30 |
| CalOn ≥ 0.7 | 83/150 | 7/30 | 4/30 |
| CalOn ≥ 0.8 | 70/150 | 2/30 | 0/30 |
| Both must agree | 104/150 | 11/30 | 10/30 |

No frozen operating point gets both high present-field recall and low absent false matches. The agreement rule still makes 11 false matches, so both models share the same mistake: they find "an organisation that could be the employer", not "the organisation this clause says is the employer". Measured locally on synthetic development data; small denominators.

**Implication.** Plan step B.4 (train a compact scorer) treats training as a fallback. On this evidence it is the likely path, unless a frozen verifier that reads the clause (Decide or an entailment model, below) works. Budget for it now: generator, training data, and a fresh confirmation set.

## Are we building the right thing?

**Yes on the question, too narrow on the test.**

1. **Users write their own field descriptions.** The pilot used one wording per role, written by the experimenter. A natural-language extractor is only useful if accuracy survives different wordings. This is the most important missing test.
2. **Organisations are one entity type.** The original goal covers people, amounts, dates, addresses and multiple parties. You don't need new document kinds to widen this: offer letters already contain natural look-alikes.

   | Type | Look-alike roles inside one offer letter |
   |---|---|
   | Person | candidate vs signatory vs hiring manager vs recruiter contact |
   | Date | offer date vs start date vs acceptance deadline |
   | Amount | base salary vs joining bonus vs annual CTC vs variable pay |
   | Location | work location vs registered office vs recruiter's office |
   | Organisation | employer vs recruiter vs parent company vs client site |

   Adding three or four of these to milestone A costs little and turns the release from "finds the employer" into "finds a described field".
3. **Pick roles from real documents.** Employer vs recruiter is plausible, but the role pairs should come from confusions that occur in real letters, not from what is easy to synthesise.

## Gaps in the plan

1. **No description-robustness test** (above). Add 3–5 independently written descriptions per field, including terse ("employer") and verbose ones. Report the spread, and choose the operating point on the worst-case paraphrase.
2. **Verifier options are thin.** Step B.2 lists a threshold, a clause rule and frozen Decide. Add:
   - a **frozen entailment cross-encoder** ("This clause states that X will employ the candidate", scored by a small NLI model, e.g. a DeBERTa-v3 NLI cross-encoder; from memory, check sizes and licences). Entailment-based role extraction is established prior work and needs no training;
   - **a hybrid using GLiNER for recall and CalOn for evidence**: GLiNER found the right name more often (136 vs 114), CalOn cited the right clause more often (79/79 vs 42/79).
3. **Targets are undefined.** "Useful latency" and "more accurately than an existing local extractor" need numbers before blind testing. Proposed starting points, to be fixed on development data:
   - Baseline: GLiNER2.5-base with a threshold tuned on development data.
   - Target: absent-field false matches at most 3/30 while present-field recall stays at 90% or above, and both-roles-correct not below the baseline.
   - Latency: p95 at most 250 ms per letter on CPU, batch one, excluding model load.
4. **The blind letters don't yet look like real letters.** Real offer letters run 300–1,500 words, with letterheads, signature blocks, CC lines, HR contacts and legal entity suffixes ("Pvt. Ltd."). Some exceed CalOn's 1,024-token limit. Specify a length distribution and these elements in the annotation guide.
5. **A free source of real text isn't used.** Public employment agreements filed with the SEC (EDGAR, exhibit 10) are real documents naming employer, employee and sometimes parent companies (from memory, check before relying). They could provide a real-text slice of the blind set without writing everything by hand. Real letters you hold yourself can be used locally if redacted, but not shared.
6. **The human work has no owner or estimate.** Rough guide: writing 30 realistic base letters takes about 15–20 hours, variants about 5 hours, and double-labelling a stratified sample about 5 hours. Plus a second set of 30 for confirmation, since the first blind set is spent after one design change (the plan notes this). Name who does it.
7. **Parallel tracks D–F dilute effort.** The plan allows E and F to start independently. For one builder, gate D–F behind milestone C, except for passive data inspection.
8. **Grounding may collapse into selection.** CalOn cited the role clause 79/79. If B selects CalOn or a clause-reading verifier, milestone C becomes mainly tests plus packaging. Keep C, but expect it to shrink.

## Do we have everything?

| Item | Status | Needed by |
|---|---|---|
| Pilot corpus, caches, scorer | **Have**; reproducible | A, B (development) |
| GLiNER2.5-base, CalOn, Qwen3-0.6B weights | **Have, but in `/private/tmp`** (4.4 GB). Lost on reboot. | B |
| Python env with pinned packages | **Have, but in `/private/tmp/nlu-offer-pilot`.** Move to `~/.venvs/nlu-regex`. | B |
| GLiNER2.5-Decide, NLI cross-encoder, MiniLM | **Not downloaded** | B.2 |
| Annotation guide and split manifest | **Missing.** The plan's stated first unit. | A |
| Blind human-written letters (30) + confirmation set (30) | **Missing.** Needs authors. | A, B.4 |
| Second annotator | **Missing** | A |
| Role-flip data generator for training | **Missing** | B.4 |
| Library and CLI skeleton | **Missing** (only `run.py` and `score.py`) | C |
| Version control | **Missing.** No git, so dataset hashes and manifests have nothing to version against. | A |
| Fluent Hindi/Kannada reviewers | **Missing** | F |
| Table corpus for row selection | **Missing**; ExtractBench Pro is public for the final comparison | E |
| Hardware | **Have**: M5 Pro, 24 GB | all |

## Suggested edits to PLAN.md

1. **First release:** state the field set explicitly (organisations plus at least people, dates and amounts within offer letters) and add description paraphrases to the evaluation.
2. **Starting point:** add the threshold and agreement table above and its implication.
3. **Milestone B:** add the entailment cross-encoder and the GLiNER-recall/CalOn-evidence hybrid to step 2, and make step 4 a budgeted path with its own confirmation set.
4. **Proposed selection rule:** write down the provisional numbers (baseline, absent-field false-match ceiling, recall floor, p95 latency).
5. **Milestone A:** specify realistic length and layout elements and a real-text slice; name the authors and reviewers.
6. **Resources:** add "move env and weights out of `/private/tmp`", "initialise git", and a gate holding D–F until C ships.

## Before milestone A starts

1. `git init` the project and add it to the project registry.
2. Recreate the env as `~/.venvs/nlu-regex` from the pinned versions in the pilot README, and move the weights to a durable Hugging Face cache.
3. Write the annotation guide with the wider field set and the paraphrase protocol, then review it before any letters are authored.
