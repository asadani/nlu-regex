# Follow-up plan: real documents, LLM baselines, and a releasable benchmark

Status: **proposed** (2026-11-30). This follows [experiment/REPORT.md](experiment/REPORT.md). Nothing below is decided.

## Questions this plan answers

1. **Is the evaluation design new?** It is publishable only if the combination is new and others can use it.
2. **Can we claim "for one stable task, fine-tune a small model and call it as a tool, instead of using a large LLM"?** Today we cannot. No large-LLM baseline was run on our tests.
3. **Does the recipe hold on real documents?** That means a use case where real, licensed, annotated documents exist.

## 1. Related work found (search on 2026-11-30, not exhaustive)

| Our ingredient | Prior work | Overlap |
|---|---|---|
| Absent fields scored separately (null vs hallucination) | ExtractBench (arXiv 2602.12247; 2607.29677), ExStrucTiny (2602.12203), LLMStructBench (2602.14743) | **Covered.** Null scoring is established. |
| Role of an entity, not only its type | RealKIE (2403.20101); invoice buyer/seller work (2208.04011) | **Partly covered.** These recognise roles, but have no controlled role swaps. |
| Paraphrased schema descriptions | SGD-X (dialogue schemas, 2022), Description Boosting (Picco et al. 2024), RUIE-Bench (2025) | **Covered in other tasks.** Xing USP (2610.34343) notes controlled description sensitivity is still open for IE. |
| Contrast sets | Gardner et al. 2020 (general); CROWN-QA (presence contrast) | **Method exists.** |
| Our combination | — | **Not found.** Same-type role pairs in documents, with base/swap/absent variants, a factorial manifest (absent member × placement × wording × duplicate) to rule out position shortcuts, scoring on the worst of 7 descriptions, and occurrence-level grounding on repeated values. |

- **Claim we can make:** a new controlled evaluation of role-aware extraction with abstention that combines known ingredients.
- **Claim we cannot make:** that the ingredients themselves are new.
- **Before writing anything up:** read RealKIE, ExtractBench (2602.12247), RUIE-Bench and Picco et al. 2024 in full.

## 2. The "small fine-tune as a tool" claim

**What the current results support:**
- Inside a stable distribution, a 142M cross-encoder fine-tuned for 27 minutes:
  - cut absent false matches from 0.66 (GLiNER) to 0.08;
  - got grounding right on every repeated value.
- It breaks when the input changes: new fields, new writing style, new document type.

So the condition "the input rarely changes" is supported, and in fact required.

**What is missing:** a large-model comparison on the same tests. Without it, "instead of a big LLM" is unproven.

**Third-party evidence:**
- Vendor reports say fine-tuned small models beat GPT-4-class models on narrow extraction at 5–20× lower cost. Examples are TensorZero's NER benchmark and Ertas AI's invoice post.
- These are vendor-reported and not peer-reviewed, so we should measure this ourselves.

**Phase P1 (proposed, about 1–2 days): LLM baselines on the existing tests.**

LLMs are tested in two roles. Both use one call per document per description slot, with JSON output. Returned values are located by string match, so the existing scorer applies unchanged.

| Role | Input | Compared against |
|---|---|---|
| **End-to-end extractor** | the letter, all field descriptions, "return null if the field is not stated" | GLiNER, CalOn |
| **Decision model** (the LLM replaces our cross-encoder) | the letter, plus for each field the typed proposer's candidate occurrences with a short context, and "pick one candidate or none" | trained 142M verifier, frozen NLI, Decide |

The decision-model role is the direct test of the claim "fine-tune a small verifier instead of asking a big model". The candidates are identical, so any difference comes from the decision step.

### Model ladder and budget (Anuj's rule: free first, cheap only if needed; OpenRouter cap $5)

| Tier | Models | Use | Cost |
|---|---|---|---|
| 1. Local | `qwen3.5:4b` (installed in Ollama). Optionally pull a ~9B model, about 6–7 GB at 4-bit, which fits in 24 GB next to nothing else | **All bulk runs**: every split, slot and role | free |
| 2. OpenRouter free | `:free` models listed on 2026-11-30, e.g. `google/gemma-4-31b-it:free`, `google/gemma-4-26b-a4b-it:free`, `nvidia/nemotron-3-ultra-550b-a55b:free` | Small stratified probes only. The free tier allows 20 requests/min and **50 requests/day** below $10 of lifetime credit, so a full synthetic test (672 calls) would take about two weeks | free |
| 3. OpenRouter cheap | One stronger reference model, e.g. `anthropic/claude-haiku-5.5` ($0.10/M in, $0.50/M out) or `deepseek/deepseek-v4-flash` ($0.09/M in, $0.18/M out). `:batch` variants are cheaper when latency doesn't matter | The "big model" reference on the synthetic test and CUAD test | see below |

**Estimated tier-3 cost** at Haiku rates, both roles. Token counts come from the actual text: synthetic test 52.7k words, CUAD test 727k words.

| Run | Input tokens | Output tokens | Cost |
|---|---|---|---|
| Synthetic test, 96 letters × 7 slots, one role | about 0.85M | about 0.2M | about $0.19 |
| CUAD test, 102 contracts × 3 slots, one role | about 2.9M | about 0.05M | about $0.32 |
| Both test sets × 2 roles | about 7.5M | about 0.5M | **about $1.0** |
| Calibration runs for threshold-free comparison | skipped; the LLM outputs are used as returned | — | $0 |

**Budget guard (built into the runner):**
- Read the key's spend from OpenRouter's `/api/v1/key` endpoint before each batch.
- Log `usage` (tokens and cost) from every response to `outputs/openrouter_spend.jsonl`.
- Hard stop at $4.00 cumulative, keeping $1 in reserve.
- Run a 10-document dry run first and extrapolate before each full run.

**Rules for the key and the data:**
- **The key:** Anuj puts it in `OPENROUTER_API_KEY`, in his shell profile or an untracked `.env`. It is never written into the repo, logs or prompts.
- **What goes to OpenRouter:** only synthetic letters and public documents (CUAD, EDGAR). Free-tier providers may log prompts. No private or customer document goes to any API; those stay on local models.

| Baseline | How | Cost |
|---|---|---|
| Local Qwen3.5-4B (and optionally ~9B), both roles | all splits | free |
| OpenRouter free model | about 50-call probe: d1, stratified over pairs and absences | free |
| OpenRouter cheap reference, both roles | synthetic test + CUAD test | about $1 of the $5 |

- **Metrics:** the same scorer as before:
  - recall, worst description, absent false matches, swap, grounding;
  - p50/p95 latency and cost per 1,000 documents.
- **The claim holds if** the fine-tuned verifier matches or beats the LLMs on F1 and absent false matches in distribution, at ≥ 10× lower latency and cost. Report where the LLM wins, especially under distribution shift.

## 3. Real documents

### P2. Real offer letters from SEC EDGAR (the original use case)

- **Source:** employment offer letters filed as Exhibit 10 in SEC filings. These are public records, and many are written as letters ("Dear …, we are pleased to offer you …").
- **Collect:**
  - 60–100 letters from at least 40 different issuers;
  - stratified by year and length;
  - split by issuer.
- **Annotate:** the 13 fields from `annotation/GUIDE.md`.
  - An LLM pre-labels the spans.
  - **Anuj, or another person, reviews them.** I wrote the templates, so I am not an independent reviewer.
  - Use double review on a 20% sample to report agreement.
- **Use:**
  - real held-out test letters measure transfer;
  - optionally fine-tune on a real training slice (synthetic + real) and test on held-out issuers.
- **Limit:** Exhibit 10 offer letters are mostly for executives, so they are not typical of ordinary offers.
- **Effort:** about 1 day collecting, 1–2 days pre-labelling and review, then the same harness.

### P3. A use case with real annotated documents already available ("pick where data exists")

| Candidate | Look-alike roles | Absent fields | Annotation | Check first |
|---|---|---|---|---|
| **RealKIE** (5 enterprise sets: SEC S-1, NDAs, charity reports, FCC political-ad invoices, resource contracts) | FCC invoices: advertiser vs agency; NDAs: disclosing vs receiving party | yes | spans, enterprise fields | license and download terms |
| **DocILE** (6.7k annotated business documents, invoice-like) | vendor vs customer; issue vs due date; net vs gross vs tax amounts | yes (many invoices lack a due date) | fields on OCR words | license (believed to be research-only; verify) |
| **CUAD** (already used) | agreement vs effective date (done); more pairs possible | yes | spans | CC BY 4.0 ✓ |
| Kleister-NDA | party, effective date, term, jurisdiction | some | document-level values, no spans | weaker fit |

- **Recommended:** RealKIE FCC invoices or DocILE, whichever license allows research use. Both have natural same-type role pairs and real absences.
- **Protocol:** the same as CUAD:
  - train on the official train split;
  - select thresholds on a calibration slice of train;
  - score once on the official test;
  - compare GLiNER, the local 4B LLM, a frontier LLM (on a subset), and the fine-tuned verifier;
  - report latency and cost.
- **Success:** the fine-tuned small verifier beats GLiNER and the 4B LLM on F1 and absent false matches, and matches the frontier LLM within the CI, at a fraction of the latency.

### P4. Make the evaluation releasable

**Started 2026-11-30:** the private repo [asadani/role-contrast-bench](https://github.com/asadani/role-contrast-bench) holds the generator, validator, scorer, spec and synthetic splits. It is standard library only, and `regenerate.sh` rebuilds the splits byte-for-byte.

- **Release:**
  - the contrast-set generator;
  - the scorer and manifest checks;
  - the 7-description protocol;
  - the real EDGAR slice, if its license and redaction allow.
- **Write-up:**
  - the claim from section 1;
  - the small-vs-LLM result from P1/P3;
  - the honest transfer limits.
- **Venue:** a workshop paper (for example a document-AI or efficient-NLP workshop) or a technical blog post.

## Order and decisions needed from Anuj

1. **P1, local tier** needs nothing from Anuj and is the fastest test of the claim.
2. **P1, OpenRouter tiers:** Anuj has a key capped at $5 (decided 2026-11-30: free first, cheap only if needed). He sets `OPENROUTER_API_KEY`, and the runner enforces the $4 stop.
3. **P3 dataset:** check the RealKIE and DocILE licenses and download the one that allows use.
4. **P2:** Anuj confirms he can review real letters (the human reviewer step) before collection starts.
5. **P4:** only after P1–P3 give a result worth releasing.

## Sources

- ExtractBench: https://arxiv.org/abs/2602.12247 and https://arxiv.org/abs/2607.29677
- ExStrucTiny: https://arxiv.org/abs/2602.12203
- LLMStructBench: https://arxiv.org/abs/2602.14743
- RealKIE: https://arxiv.org/abs/2403.20101
- Invoice buyer/seller: https://arxiv.org/abs/2208.04011
- Xing USP (cites SGD-X, Description Boosting, RUIE-Bench): https://arxiv.org/abs/2610.34343
- CUAD: https://arxiv.org/abs/2103.06268
- DocILE: https://arxiv.org/abs/2301.12394
- ACORD: https://arxiv.org/abs/2501.06582
- TensorZero distillation (vendor): https://www.tensorzero.com/blog/distillation-programmatic-data-curation-smarter-llms-5-30x-cheaper-inference/
- Ertas AI (vendor): https://www.ertas.ai/blog/fine-tuned-slm-vs-gpt4-enterprise
- EDGAR offer-letter example: https://www.sec.gov/Archives/edgar/data/800240/000119312512083271/d268330dex1035.htm

## Amendment 2026-11-30: model-size cap for the comparison

- **Anuj's decision:** the LLMs that the 142M verifier is compared against must run locally and be **at most 9B parameters**. Haiku was the wrong opponent for the claim, which is about local, private extraction on a laptop.
- **Local candidates (Ollama):**
  - `qwen3.5:9b`;
  - `qwen3.5:4b`;
  - `ministral-3:8b`;
  - `gemma4:e4b` (Gemma 4 "effective 4B"; replaced `granite4:7b-a1b` at Anuj's request).
- **Haiku 5.5:** its results (already paid, $2.22) are kept as a labelled hosted reference, not as the comparison.
- **Scope per model:** the synthetic test with all 7 descriptions; CUAD, FCC and dev with d1 only.

## Outcome 2026-12-01: P1 and P3 done (measured locally; details in experiment/REPORT.md)

- **The missing large-model comparison from section 2 is now measured.**
  - In the extract role, local LLMs of 9B or less beat or tie the per-schema 142M verifier on F1 on every split. Qwen3.5 9B: synthetic 0.953 vs 0.905, dev 0.575 vs 0.451, CUAD 0.679 vs 0.686, FCC 0.871 vs 0.819.
  - The verifier keeps the lowest absent false-match rate only on synthetic text (0.08). On CUAD, Ministral 8B matches its F1 with fewer absent false matches.
- **The decision-model role answers the direct claim.**
  - With identical candidates, small LLMs decide worse than the trained verifier, because they rarely answer "none".
  - So "fine-tune a small verifier instead of a small LLM picking candidates" holds.
  - "Instead of an LLM" in general does not: the same LLMs reading the whole document win.
- **Revised claim for section 2:** a fine-tuned 142M verifier is the cheapest local option and abstains best on stable, in-distribution input, but it needs labels. A local 4–9B LLM in the extract role is the better default for new documents. The vendor "small fine-tune beats LLMs" claims are not reproduced at the ≤9B scale.
- **P3:** RealKIE FCC is used (CC BY-NC 4.0, non-commercial). A hand audit found label gaps for `advertiser`-absent invoices, and an audited score is reported next to the raw score.
- **Still open:**
  - P2 waits for Anuj to confirm human review of real letters.
  - P4 (release), my recommendation: present the benchmark, not the verifier, as the contribution.
