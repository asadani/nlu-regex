# Ideas: meaning-based extraction with small models (<1B)

Date: 2026-11-28
Builds on: `idea.txt`, `deep-research-report.md`, `Natural Language Extraction Models Survey.pdf`

## 1. The gap in the existing research notes

The three source documents mostly use one running example: the salary amount (gross vs net, monthly vs annual, multiple currencies). That makes the problem look like "pick the right number". The real problem is wider. The same failure happens with every entity type:

| Entity kind | Same type, different meaning (look-alikes in one document) |
|---|---|
| Person | employee vs manager vs HR signatory vs referee vs nominee |
| Organisation | employer vs client vs previous employer vs bank vs auditor |
| Merchant | the store vs the payment processor vs the platform ("Swiggy" vs the restaurant vs "Razorpay") |
| Address | billing vs shipping vs registered office vs branch vs permanent vs current |
| Date | issue vs due vs start vs end vs date of birth vs date of joining |
| Identifier | invoice no. vs PO no. vs order no.; supplier GSTIN vs buyer GSTIN; PAN of employee vs employer |
| Phone / email | customer vs support line vs sender vs CC'd person |
| Amount / quantity | total vs subtotal vs tax vs discount; salary vs bonus vs allowance |
| Product / item | purchased item vs recommended item vs returned item |
| Location | place of work vs place of signing vs jurisdiction |

So the hard part is usually **not the entity type** (NER solved most of that) but the **role** the entity plays. On top of the role there are four more problems the notes barely touch:

1. **Role**: which of the three organisations is the employer?
2. **Binding (multiple parties)**: the document mentions two employees, three addresses and two salaries. Which address and salary belong to which person?
3. **Aliases and defined terms**: "Acme Technologies Pvt. Ltd. (hereinafter 'the Company')", later "the Company", "Acme", "we". "Mr. Rahul Sharma", later "the Employee", "he".
4. **Boundaries**: addresses run across lines, names sit in table cells, parts of one value are split up ("Flat 4B, ... , Pune — 411001").
5. **Normalisation and linking**: "AMZN Mktp IN*2X3K" is Amazon; "Bengaluru" is "Bangalore"; "Acme Tech" is "Acme Technologies Pvt. Ltd.".
6. **Abstention**: "no employer is named here" should return nothing, not the nearest organisation.

Older research lines have studied this, but under other names:
- **Event argument extraction** (ACE05, RAMS, WikiEvents): find the span *and its role* ("buyer", "seller", "place"). This is the closest academic analogue of "employer vs client".
- **Document-level relation extraction** (DocRED / Re-DocRED): binding entities to each other across a whole document.
- **Key-value linking in forms** (FUNSD) and **multi-field document extraction** (SROIE, CORD, Kleister-NDA, Kleister-Charity): company name, address, party, date fields together.
- **Coreference resolution**: aliases and pronouns.
- **Entity linking** (AIDA-CoNLL, zero-shot ZESHEL): normalising a mention to a canonical entry.

Each line solves one piece. None gives a single runtime where you write `"the employer's registered office address"` and get the right span, bound to the right party, with a confidence.

## 2. A ladder of difficulty

Use this ladder to decide what each idea targets and to structure the evaluation set.

| Level | Question | Example | Solved by today |
|---|---|---|---|
| L0 Syntax | Is it an email / PIN code / amount? | `411001` | regex |
| L1 Type | Is it a person / org / address? | "Acme Technologies" is an ORG | NER, GLiNER |
| L2 Role | Which role does it play? | Acme is the *employer* | partly: GLiNER2.5 / CalOn with descriptions; weak on look-alikes |
| L3 Binding | Which party does it belong to? | this address is *Rahul's* current address | relation extraction; weak zero-shot (survey: GLiNER2.5 relations lag entities) |
| L4 Alias | Same entity, different mention? | "the Company" = Acme | coreference models; rarely joined to extraction |
| L5 Canonical | What is it in the real world? | "AMZN Mktp" = Amazon | entity linking, merchant DBs (commercial) |
| L6 Abstain | Is it absent? | no employer named | almost nobody measures this |

Most benchmarks stop at L1 or L2 on easy cases. The ideas below target L2 to L6.

---

## 3. Ideas

Each idea has: what it is, the gap, value, model, benchmark, effort. Ideas 1, 2, 7, 8, 9 and 10 are carried over from the first round and widened beyond numbers. Ideas 3 to 6 are new.

### Idea 1: Role-aware span extraction, trained on look-alikes (core)

**What.** Fine-tune a GLiNER-style span model (GLiNER2.5-base 194M, or a ModernBERT/Ettin backbone) where each field is a *role contract*, not a label:

```text
field: employer
type: organisation
definition: the organisation that employs the person this document is about
include: hiring company, "the Company" when defined as the employer
exclude: client companies, previous employers, banks, recruiters, parent group named only as context
```

Every training document deliberately contains **several entities of the same type with different roles**: three organisations, two people, three addresses, four dates. The model must learn the role from context, not the type from surface form.

**Gap.** SLIMER and "Just Pass Twice" (ACL 2026) show definitions beat bare label names. My search found no work training on same-type, same-document look-alikes with explicit exclusions. ExtractBench and ExStrucTiny (from the notes) both name vague and shifting field definitions as the remaining hard part.

**Value.** Directly targets L2 for every entity type. Fields change by editing text, not by retraining or rewriting regex.

**Data.** An LLM generates synthetic documents from templates of real document kinds (offer letters, invoices, rental agreements, NDAs, bank statements, KYC forms, emails, medical bills) with planted look-alikes, and labels them. Hand-check a sample. Also recast event argument extraction data (ACE05 / RAMS / WikiEvents roles) as role contracts.

**Benchmark.** The look-alike set (section 4); event argument extraction (RAMS, WikiEvents) recast zero-shot; CrossNER and Few-NERD to confirm general NER doesn't drop.

**Effort.** Medium. Fine-tuning a 200M model is feasible on Apple-silicon MPS.

### Idea 2: Propose, then decide

**What.** Two stages.
1. **Proposers** produce candidate spans per entity kind, tuned for recall: regex for emails, phones, PIN codes, IDs (PAN, GSTIN, IBAN); Duckling / Recognizers-Text for dates, amounts, durations; an address detector (libpostal-based or a small tagger); a general NER or GLiNER at a low threshold for people, organisations, merchants, products; noun chunks as a fallback.
2. **Decider**: a small cross-encoder (ModernBERT-base about 150M, or MiniLM about 33M) scores `[role contract] [SEP] [context with the candidate marked]` and has a "none" class.

**Gap.** My search found reranker distillation for passage retrieval but not a role decider over typed candidate spans for extraction. The VAREX finding in the notes (structured output from models under about 4B collapses) supports a discriminative design over a small generator.

**Value.** Outputs are always real spans from the source. It plugs into existing regex pipelines: the regex stays for what it's good at (finding *candidates*), the model takes over the part regex can't do (deciding the *role*).

**Watch out.** For names, organisations and merchants, proposer recall becomes the ceiling. Report "proposer recall" separately so you know whether a miss came from stage 1 or stage 2.

**Benchmark.** SROIE (company, address, date, total), CORD text-only, Kleister-NDA (parties, jurisdiction, dates), Kleister-Charity (name, address, dates, income), plus the look-alike set. Compare with idea 1 on the same data.

**Effort.** Low to medium. Cheapest idea to get to a number.

### Idea 3 (new): Binding values to the right party

**What.** After spans are found, group them into **one record per party**: for each employee, their name, ID, address, salary, start date; for each party in a contract, their name, address, signatory. Model options, all under 1B:
- a span-pair scorer ("does span A belong to span B?") on the same encoder, as CalOn does for relations;
- a set-prediction head that assigns each span to one of K party slots;
- rules from layout and proximity as a baseline.

Include a **defined-term and alias step**: resolve "hereinafter 'the Company'", "the Employee", "he/she/they" to the party before binding (idea 4).

**Gap.** The survey says GLiNER2.5's zero-shot relations lag its entities and silently drop past `max_words`. DocRED-style relation extraction is rarely tested on business documents with repeated parties (a payslip register, a multi-tenant lease, an invoice with supplier and buyer blocks).

**Value.** This is the "multiple users" problem. Without it, a correct span set is still wrong when the second employee's salary is attached to the first.

**Benchmark.** Re-DocRED (document-level relations), FUNSD (key-value linking), Kleister-NDA (multiple parties), and the look-alike set's multi-party subset. Metric: record-level exact match, not span F1.

**Effort.** Medium to high.

### Idea 4 (new): Defined terms and aliases as part of extraction

**What.** A light module that finds definitions ("(the 'Landlord')", "hereinafter referred to as", "a/k/a", "trading as", "d/b/a") and links every later mention to the defining span. Pronoun coreference uses a small coreference model (e.g. a distilled LingMess or Maverick-class model; check sizes) only where needed.

**Gap.** Contracts and legal letters name a party once and then refer to the role for 20 pages. Extractors that read windows independently see "the Landlord" with no name. Coreference and extraction are usually separate systems.

**Value.** Fixes long documents without needing a long-context model. Small, testable and reusable by ideas 1 to 3.

**Benchmark.** CUAD (contract party fields), Kleister-NDA, LitBank / OntoNotes coreference for the coreference part, plus the look-alike set's alias subset.

**Effort.** Low to medium. Much of it can be deterministic plus a small classifier.

### Idea 5 (new): Normalising and linking non-numeric values

**What.** Map extracted strings to canonical forms:
- **Merchants:** bank and card descriptors ("AMZN Mktp IN*2X3K", "UPI/SWIGGY/...", "POS 4021 DMART") to a merchant entry. Sentence-transformer bi-encoder over a merchant list, with a cross-encoder reranker.
- **Organisations:** "Acme Tech" / "ACME TECHNOLOGIES PVT LTD" / "Acme Technologies Private Limited" to one entity.
- **Addresses:** parse into components (house, street, locality, landmark, city, state, PIN) with libpostal as baseline and a small tagger for Indian addresses (landmark-based, "near X", "opp. Y").
- **People:** name variants, initials, titles, honorifics.

**Gap.** Merchant cleaning is mostly commercial (bank and fintech APIs). Open zero-shot entity linking (BLINK, ZESHEL line) targets Wikipedia entities, not merchants or companies.

**Value.** Same mention in 50 forms collapses to one. That's what a downstream user (accounting, KYC, spend analytics) actually needs.

**Benchmark.** ZESHEL (zero-shot entity linking) for the method; a synthetic merchant-descriptor set built from public merchant names plus realistic descriptor noise; an Indian address parsing test set built from public PIN code data.

**Effort.** Medium. The bi-encoder part is quick with sentence-transformers; the data is the work.

### Idea 6 (new): Multi-line and split spans

**What.** Span models assume one contiguous span. Addresses span lines, names sit split across table cells, and values get interrupted ("Flat 4B, Tower 2 [page break] Kharadi, Pune 411014"). Options: a discontinuous-span head (fragment linking), or a "merge adjacent fragments" classifier on top of any span model.

**Gap.** Discontinuous NER exists for clinical text (CADEC, ShARe), but business-document extractors mostly ignore it.

**Value.** Addresses are among the most requested fields and among the most broken outputs.

**Benchmark.** CADEC (discontinuous NER), SROIE and Kleister-Charity address fields scored by exact match after normalisation.

**Effort.** Medium.

### Idea 7: Calibrated abstention for every field

**What.** Per field, calibrate the score threshold on held-out data with conformal risk control so that `semantic_findall(text, field, precision=0.95)` meets its precision target or returns nothing. No training; sits on any model above.

**Wider than before.** Abstention matters most for non-numeric roles: "employer" when only a recruiter is named, "shipping address" when only billing exists, "nominee" on a form left blank.

**Gap.** Selective prediction exists for financial NER, and conformal methods exist for QA and LLM outputs. I found no conformal method for span-level, role-level extraction.

**Benchmark.** Risk-coverage curves, calibration error, observed vs target false-discovery rate, and false positives on the "absent" subset of the look-alike set.

**Effort.** Low.

### Idea 8: Smore-Lite, a semantic regex language

**What.** A small pattern language where plain regex parts run as regex and meaning-based parts call ideas 1 or 2:

```text
<org role="employer">                                  # who employs
NEAR/40 <person role="employee">                       # the employee nearby
WITHIN section("Compensation") <money role="net monthly salary" bind=employee>
```

**Gap.** The report's main conclusion: Smore (2023) proved the idea with GPT-3 as the meaning test; my search found no follow-up replacing it with a small model, nor one that covers roles and binding.

**Value.** The packaging that turns ideas 1 to 7 into a library people can use like `re`. Auditable, composable, testable.

**Benchmark.** Smore's 50 tasks and its Stack Overflow set (it solved 57%); F1, latency, cost per document vs Smore.

**Effort.** High. Do it last.

### Idea 9: Indian documents and code-mixed text (wider)

**What.** Fine-tune GLiNER2.5-multi (287M) or idea 1's model on synthetic Indian documents: Indian names (initials, patronymics, regional scripts), landmark-based addresses with PIN codes, GSTIN / PAN / Aadhaar-masked IDs, lakh/crore amounts, UPI merchant descriptors, Hinglish and transliterated text.

**Gap.** The survey reports GLiNER-PII falling from 64.9 in English to 35.8–47.2 on Tamil, Telugu and others, with a 78% false-positive rate on clean text.

**Benchmark.** Naamapadam / IndicNER, plus a self-built Indian look-alike subset.

**Effort.** Medium. Under-served, so a modest result is still useful.

### Idea 10: Long documents (lower novelty)

GLiNER drops relations past `max_words`; CalOn accepts at most 1,024 tokens. A span head on an 8k-context ModernBERT or Ettin encoder would help. Idea 4 (defined terms) recovers much of the benefit more cheaply, so try that first.

---

## 4. The shared evaluation set: "look-alike" documents

Every idea needs it, and no public benchmark tests same-type, different-role look-alikes across many entity types. Build it first.

**Document kinds (about 10).** Offer letter, payslip, payslip register (many employees), invoice / receipt, bank statement, rental agreement, NDA / service contract, KYC or onboarding form, email thread, medical bill.

**Fields per kind.** 8 to 15 role contracts, mixing persons, organisations, merchants, addresses, dates, IDs, contacts and amounts.

**Planted difficulty, tagged per example.**

| Tag | Meaning |
|---|---|
| `lookalike` | 2+ same-type entities with different roles |
| `multi_party` | 2+ parties with parallel fields (two employees, supplier and buyer) |
| `alias` | value reachable only through a defined term or pronoun |
| `split` | value spans lines, cells or page breaks |
| `absent` | the field is legitimately missing |
| `noisy` | OCR noise, descriptor noise, code-mixing |

**Size.** 500 to 1,000 documents. LLM-generated with templates and labelled, then a human checks a stratified sample (aim for at least 100 fully checked). Keep a real-document slice (your own redacted documents) for a reality check.

**Metrics.**
- Span-level P / R / F1 per field and per difficulty tag
- Record-level exact match (for `multi_party`)
- False-positive rate on `absent`
- Calibration error and risk-coverage (idea 7)
- Normalisation accuracy (idea 5)
- Latency on CPU per document

**Baselines.** Plain regex + keyword rules; GLiNER2.5-base off the shelf; CalOn; GLiFormer; LangExtract with a 7B local model; a frontier LLM as the ceiling.

---

## 5. Summary table

| # | Idea | Ladder level | Model | Effort | Novelty (from searches) |
|---|---|---|---|---|---|
| 1 | Role-aware span model trained on look-alikes | L2 | GLiNER2.5-base / ModernBERT, ~200M | Medium | No prior training on same-document look-alikes found |
| 2 | Propose, then decide | L2 | Proposers + ModernBERT/MiniLM cross-encoder | Low–Med | Not found for extraction |
| 3 | Binding values to parties | L3 | Span-pair or slot head, same encoder | Med–High | Weak in current zero-shot tools |
| 4 | Defined terms and aliases | L4 | Rules + small classifier / coref | Low–Med | Usually separate from extraction |
| 5 | Normalise and link merchants, orgs, addresses | L5 | Sentence-transformer bi-encoder + reranker | Medium | Mostly commercial today |
| 6 | Multi-line and split spans | L1–L2 | Fragment-linking head | Medium | Studied only in clinical NER |
| 7 | Calibrated abstention | L6 | No training | Low | No span-level conformal method found |
| 8 | Smore-Lite semantic regex language | all | Uses 1–7 | High | No small-model follow-up to Smore found |
| 9 | Indian documents and code-mixing | L1–L5 | GLiNER2.5-multi, 287M | Medium | Big reported drop on Indic scripts |
| 10 | Long documents | L3–L4 | 8k encoder | Medium | Partly covered by existing work |

## 6. Suggested order

1. **Look-alike evaluation set** (section 4). Required by everything.
2. **Idea 2 vs idea 1** on that set, with **idea 7** calibration on both. Decide which engine wins at L2.
3. **Idea 4** (defined terms), then **idea 3** (binding). That's where multi-party documents will fail next.
4. **Idea 5** if the downstream use needs canonical merchants, organisations or addresses.
5. **Idea 8** packages the winners into a library.
6. **Idea 9** as a dataset and fine-tune track alongside, if Indian documents are the target.

All models are 33M to 300M parameters and can train on Apple-silicon MPS or CPU; no GPU needed.

## 7. Open questions

- Which document kinds matter most? That decides the first 3 to 4 kinds in the evaluation set.
- Text-only, or do layout and scans matter? If scans matter, add NuExtract3 or a layout-aware encoder (GLiFormer) as a baseline.
- Is the end goal a paper (benchmark + method), a library (idea 8), or an internal tool? The order above favours getting measurable numbers early for any of the three.

## 8. Caveats

The 2026 numbers quoted here (GLiNER2.5, CalOn, GLiFormer, VAREX, ExtractBench, the GLiNER-PII Indic drop, the 0.63 vs 0.97 CORD figure) come from the source notes and vendor posts and have not been verified. The "novelty" column reflects a handful of web searches, not a systematic literature review; check each idea with a focused search before committing.

## Sources

From the follow-up searches:
- [Just Pass Twice (ACL 2026)](https://arxiv.org/pdf/2604.05158)
- [SLIMER: definitions and guidelines for zero-shot NER](https://arxiv.org/pdf/2407.01272)
- [GLiNER bi-encoder (arXiv 2602.18487)](https://arxiv.org/html/2602.18487)
- [NER Retriever](https://arxiv.org/html/2509.04011v1)
- [Multi-stage fine-tuning for cross-encoder rerankers](https://arxiv.org/pdf/2503.22672)
- [Mask-based parallel inference for KIE](https://arxiv.org/html/2601.19613)
- [arXiv 2410.01609](https://arxiv.org/html/2410.01609v2)
- [Reliable financial NER: selective prediction](https://arxiv.org/pdf/2608.19558)
- [Unifying conformal language tasks](https://arxiv.org/pdf/2609.03005)
- [SAFER: risk-constrained sample-then-filter](https://arxiv.org/html/2510.10193v2)
- [Conformal risk control for structured generation](https://arxiv.org/pdf/2606.29054)
- [Smore (arXiv 2305.10401)](https://arxiv.org/abs/2305.10401) · [PDF](https://www.cs.utexas.edu/~isil/SemRegex.pdf)

Datasets named here (well-known, not re-checked in this session): ACE05, RAMS, WikiEvents, DocRED / Re-DocRED, FUNSD, SROIE, CORD, Kleister-NDA, Kleister-Charity, CUAD, CrossNER, Few-NERD, CADEC, ShARe, AIDA-CoNLL, ZESHEL, LitBank, OntoNotes, Naamapadam.

Other sources are in `deep-research-report.md` and the survey PDF.
