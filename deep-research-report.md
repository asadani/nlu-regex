# Natural-language “semantic regex” for document extraction: what exists, what is closest, and what is still missing

## Executive finding

A system very close to what you describe **does now exist**, but it has not converged into one universally accepted “semantic regex” API.

The closest practical abstraction in late 2026 is not ordinary NER and not NL-to-regex generation. It is **schema- or description-conditioned span extraction**: at inference time you provide a natural-language description such as *“the employee’s net monthly take-home pay, excluding gross salary, bonuses and employer costs”*, and a model scores spans in the source against that criterion. The strongest current systems can return exact source offsets, multiple matches, confidence scores and relations/attributes, and some can run locally in the 74M–600M parameter range. citeturn192523view0turn884883search3turn560417academia9

There is also one research line that explicitly calls itself **semantic regular expressions** in almost exactly your sense: Chen et al.’s *Data Extraction via Semantic Regular Expression Synthesis* introduced a regex-like language where ordinary regex operators are combined with semantic type predicates whose membership tests are delegated to an LLM. Their implementation, **Smore**, synthesises these expressions from positive and negative examples. It is the clearest conceptual match to “regex plus meaning”, although the 2023 implementation used `text-davinci-003`, is research-oriented, and has not become a mainstream maintained extraction library. citeturn988231view0

A second 2025/2026 work titled *Semantic Regexes* should **not** be confused with this. The Apple/MIT work defines a structured language for describing *LLM feature activations* for interpretability; it is not a document extraction engine for matching arbitrary source spans. citeturn639266academia33turn988231view1

The most useful practical options today are therefore **GLiNER2.5, CalOn, GLiFormer and LangExtract**, with GoLLIE/UniversalNER/SLIMER as important research predecessors. The first three are particularly interesting because they move semantic matching into compact, discriminative/span-scoring models rather than asking a large autoregressive LLM to emit an answer. citeturn192523view0turn560417academia9turn884883search0

## The closest things to a genuine semantic-regex abstraction

### Smore: the literal semantic-regex research system

Chen et al.’s OOPSLA 2023 paper starts from almost exactly the failure mode you described: classical regex works for syntax but fails when a match depends on semantic class membership or predicates over meaning. Their semantic regex adds constructs that accept a substring when it belongs to a semantic type and satisfies a predicate; ordinary concatenation, disjunction and repetition remain available around those semantic components. citeturn988231view0

The paper gives examples such as matching a string that denotes a `City` while additionally constraining it to be in the United States or California. Under the hood, the original implementation uses an LLM to decide semantic type membership and a separate typed synthesis procedure to compose the whole expression. citeturn988231view0

This is fundamentally different from asking an LLM to generate a conventional regex. The semantic predicate remains part of the **runtime matching operation**. That is the key distinction for your use case.

Its reported evaluation covered 50 extraction tasks. Smore solved 48/50 under the experimental time limit and achieved precision 0.94, recall 0.84 and F1 0.87 in the comparison against direct ChatGPT-based semantic-regex synthesis; the corresponding direct ChatGPT synthesiser solved only 6/50 and had F1 0.71. In a user study, manually written semantic regexes averaged F1 0.78 versus 0.54 for classical regexes. citeturn988231view0

The limitations are important. Smore's semantic matching depended on `text-davinci-003`, so it inherited API latency, model drift and cost; the interface was based on types/predicates and examples rather than a polished `semantic_findall(text, "net monthly salary")` library; and its benchmarks were relatively small, structured extraction tasks rather than modern long-document financial or legal corpora. citeturn988231view0

Conceptually, however, **Smore is the nearest published answer to “regex whose atoms can mean things rather than merely spell things”.**

### GLiNER2.5: probably the strongest practical local approximation

GLiNER2 evolved GLiNER’s open-label NER approach into a schema-conditioned information-extraction system. The 2025 EMNLP system paper describes one compact encoder handling NER, classification and hierarchical structured extraction; the current GLiNER2.5 implementation extends this with boundary-based extraction, relations, record/event decoding and span-level attributes. citeturn192523view1turn192523view0

The important property for your use case is that **the labels/schema are provided at inference time**. You can supply human-readable entity descriptions, not merely fixed BIO tags baked into training. The model returns source spans and can expose start/end character positions. citeturn192523view0turn667160search13

Current public checkpoints are unusually small: GLiNER2.5 Small is 74M parameters, Base 194M and multilingual 287M. The project is Apache-2.0 and explicitly targets CPU/local inference. citeturn192523view0turn776945view1

It is also genuinely active rather than a dormant paper artefact. GLiNER2 2.2.0 was released on 20 November 2026, eight days before the date of this report, with extraction, relation-memory and training fixes; 2.1.0 had shipped in October and GLiNER2.5 itself in August 2026. citeturn667160search0

This is arguably the best match if your desired API is something like:

`extract(text, ["employee net monthly salary", "employee gross annual salary", "currency"])`

rather than defining a fixed ontology in training.

The caveat is that GLiNER2 remains fundamentally a learned span/schema matcher, not a compositional regular-expression algebra. You cannot naturally express arbitrary constructs equivalent to look-around, repetition, ordered semantic clauses and arithmetic constraints in one formal expression. Its “semantic regex” resemblance is at the **matching primitive** level rather than the full regex-language level. citeturn192523view0

### CalOn: a very recent and especially relevant 2026 development

CalOn, posted on 12 October 2026, is a 0.6B-parameter encoder designed for **zero-shot entity, relation and event extraction from user-supplied type definitions**. It jointly encodes the source and requested types, scores candidate spans and span pairs, and includes a null class. Every predicted mention is anchored to input text rather than generated as free text. citeturn560417academia9

That null class matters for the “semantic regex” abstraction because it gives you a natural route to **abstention** rather than forcing a value. Its authors also explicitly calibrate probabilities; the paper reports that a correction for probability bias improves confidence estimates for entities, relations and event arguments with little effect on F1. citeturn560417academia9

The released checkpoint is 601M parameters, Apache-2.0, approximately 2.4 GB on disk, and returns character spans, requested types and probabilities. It is English-only, accepts at most 1,024 input tokens, limits entity spans to 32 tokens, and extracts relations within one input window. citeturn888058search0turn888058search2

The paper evaluates across 40 benchmarks and reports leading results on all evaluated relation-extraction benchmarks and the best average F1 for several event-extraction settings. Because it is an October 2026 arXiv preprint rather than a mature production framework, those results should still be treated as author-reported until independently reproduced. citeturn560417academia9

Architecturally, CalOn is very close to what a reusable semantic matching primitive ought to be: a description-conditioned **decision model over spans**, including `none`, rather than a generator that fabricates strings.

### GLiFormer: semantic matching plus nested records and document layout

GLiFormer, released in September 2026, extends the same family of ideas further towards full document extraction. It supplies labels and extraction schemas at inference time and supports entity spans, relations, classification, nested structured records and embeddings from a shared encoder. citeturn884883search0turn776945view2

The released Base and Large checkpoints are 264.2M and 575.6M parameters. Both are Apache-2.0; their schema-conditioned interfaces return character offsets and confidence scores, and the architecture includes document-layout support in addition to plain text. citeturn192523view2turn776945view2

The project reports mean strict entity F1 of about 50.5 across 26 NER datasets, roughly 65 mean F1 on the five CrossNER domains, and 87.2/91.1 F1 for Base/Large on a 500-example multi-level structuring benchmark. Those numbers are not directly comparable to CalOn or GLiNER2 because evaluation sets and scoring differ. citeturn192523view2

GLiFormer is particularly attractive if your eventual problem is not just “find a semantically matching scalar” but “find this value **and attach it to the correct employee, pay period, currency, gross/net qualifier and document section**”.

## Natural-language extraction frameworks rather than specialised semantic matchers

### LangExtract

Google’s LangExtract is probably the most convenient production-style library if you want to describe an extraction task in natural language and receive grounded values today. It was introduced on 30 July 2025 and remains actively maintained; version 1.7.2 was released on 7 November 2026. citeturn661992search3turn667160search1

You provide instructions and usually few-shot examples. The underlying LLM proposes extractions, after which LangExtract aligns each output back to the source. Its data model stores an inclusive start and exclusive end character interval, and distinguishes exact, partial and fuzzy alignments; ungrounded model outputs can be returned with no character interval and filtered out. citeturn661992search1turn661992search2

It supports multiple passes and chunking for long documents, and can use cloud models or local models through Ollama. The library itself is Apache-2.0. citeturn192523view3turn776945view0

This is very useful, but semantically it is different from GLiNER2/CalOn. The model **generates a candidate string first**, and the library then grounds it. Therefore hallucination is mitigated rather than made impossible by construction. Exact offsets depend partly on alignment. citeturn661992search2turn192523view3

For many business extraction applications, that is entirely acceptable. For something intended to behave like regex—with strict source fidelity, repeatability and `findall` semantics—a discriminative span scorer is conceptually cleaner.

### GoLLIE, UniversalNER, SLIMER and instruction-based NER

UniversalNER, accepted at ICLR 2024, showed that open-ended entity recognition could be distilled into a smaller model that accepts arbitrary entity types. Its authors evaluated across 43 datasets and tens of thousands of types and reported average gains of 7–9 F1 over ChatGPT. The released model is 7B and research-oriented; its checkpoint/data license is CC BY-NC 4.0. It also processes one requested entity type at a time in its standard interface. citeturn347210search5turn593587search0

GoLLIE, also ICLR 2024, goes further by conditioning extraction on detailed annotation guidelines rather than merely type names. Its released 7B model represents entity/relation/event definitions as Python classes with natural-language docstrings. That is highly relevant to distinctions such as *“take-home amount after taxes and deductions; do not include gross salary”*. citeturn661992search5turn593587search5

SLIMER’s 2024 contribution similarly found that entity **definitions and annotation guidelines** materially improve zero-shot behaviour on previously unseen entity labels, especially compared with relying on a label string alone. citeturn455005academia58turn455005search16

These models are important because they demonstrate that your abstraction should probably be richer than:

`semantic_match("salary")`

and closer to:

`semantic_match("net_monthly_salary", definition=..., include=..., exclude=...)`.

That is, the prompt should function as an **annotation contract**, not merely an entity name. citeturn661992search5turn455005academia58

### Extractive QA and MRC-NER are a foundational antecedent

The idea of asking a natural-language question and returning a source span is older than current open-NER systems. The 2020 *Unified MRC Framework for NER* explicitly reformulated NER as machine reading comprehension: for each entity type, a natural-language question is supplied and the model predicts start/end positions of matching spans. It supported both flat and nested NER. citeturn330309search0turn330309search36

That formulation is surprisingly close to your desired semantics. A query can be *“What is the employee’s net monthly take-home pay?”* instead of a fixed `MONEY` type.

Its limitation is that ordinary extractive QA tends to answer **one question with one best answer**, whereas regex-like extraction wants arbitrary cardinality: zero, one or many matches. Multi-span QA exists, but mainstream QA APIs do not naturally behave like `findall`. Modern span-based schema-conditioned IE models solve this more naturally by scoring many candidate spans simultaneously. citeturn330309search33turn192523view0

## What is not the same thing: NL-to-regex generation

There is a long line of work translating English into a conventional regular expression: the 2016 neural regex generator, SemRegex in 2018, REGEL and sketch-based multimodal synthesis in 2020, TRANSREGEX in 2021, InfeRE in 2023 and Query4Regex in 2026. citeturn639266search14turn639266search13turn639266search32turn639266search11turn639266academia41turn639266search26

These systems solve a different problem. The natural language is used at **compile time** to produce a classical regex; once generated, runtime matching is still purely character/syntax based. Consequently, a generated regex can express “a currency symbol followed by digits” but it cannot reliably express “the amount which means the employee’s take-home pay rather than tax withheld or annual gross salary” unless that distinction happens to have a stable syntactic cue. citeturn639266search12turn639266search32

REGEL’s PLDI 2020 system is a good illustration. It combines natural language with positive and negative examples, reaching 80% synthesis accuracy on its benchmark versus 43% for an NLP-only baseline, but the output is still an ordinary regular expression. citeturn639266search32

The distinction is therefore:

| Approach | Natural language used when? | Runtime matcher understands meaning? | Suitable for “net salary, not other amounts”? |
|---|---:|---:|---:|
| NL → classical regex | Before execution | No | Only if wording is syntactically predictable |
| NER with fixed labels | Training/inference | Limited to trained ontology | Sometimes |
| Open/instruction NER | Inference | Yes, at span/type level | Yes |
| Extractive QA | Inference | Yes | Yes, but usually one/few answers |
| LLM structured extraction | Inference | Yes | Yes, flexible but slower/generative |
| Smore-style semantic regex | Both synthesis and runtime | **Yes** | **Direct conceptual fit** |
| GLiNER2/CalOn/GLiFormer | Inference | **Yes, span scoring against schema** | **Best modern practical fit** |

## A concrete salary example

Consider this text:

> “Annual base salary is USD 96,000. After tax and pension deductions, the employee takes home £4,850 per month. A £1,200 relocation allowance is also payable.”

A classical money regex correctly finds all three monetary spans but cannot infer which one is the desired value.

A useful semantic-pattern specification would instead be roughly:

```text
entity: net_monthly_salary

definition:
  The recurring amount actually received by the employee after tax,
  pension and other payroll deductions.

include:
  take-home pay, net pay, amount received after deductions

exclude:
  gross salary, base salary, annual salary, bonuses, allowances,
  employer cost, tax amount, deductions themselves

constraints:
  return exact source span
  return all valid matches
  return no result if evidence is insufficient

attributes:
  currency
  period: monthly | weekly | annual | other
  gross_or_net: net
```

GLiNER2.5 or CalOn can operationalise the central part of this as description-conditioned span classification; GLiFormer can additionally represent structured attributes or related spans; GoLLIE-style guidelines offer a useful way to make inclusions and exclusions explicit; LangExtract can implement essentially the entire schema through an instruction plus examples but does so using a generative LLM. citeturn192523view0turn560417academia9turn884883search3turn593587search5turn192523view3

For the example above, the desired exact match is `£4,850`; its role as **net monthly salary** derives from contextual semantics rather than from the money syntax itself.

A robust production result should keep at least two layers:

```json
{
  "source_span": {
    "text": "£4,850",
    "start": 96,
    "end": 102
  },
  "semantic_type": "net_salary",
  "period": "month",
  "currency": "GBP",
  "normalised_amount": 4850.0,
  "confidence": 0.94
}
```

The first layer should be **immutable source evidence**. Currency conversion, annualisation and other normalisation should occur afterwards so that extraction errors are not conflated with transformation errors.

## Practical comparison for your use case

| System | Natural-language / schema driven | Exact source spans | Multiple matches | Abstention / confidence | Relations / attributes | Size / locality | Licence | Practical assessment |
|---|---|---|---|---|---|---|---|---|
| **GLiNER2.5** | Yes; runtime labels/descriptions/schema | Yes | Yes | Confidence supported | Records, relations, span attributes | 74M / 194M / 287M; CPU-friendly local | Apache-2.0 | **Best first experiment** for fast semantic `findall` |
| **CalOn** | Yes; type definitions | Yes by construction | Yes | Explicit null class + calibrated probabilities | Entity, relation, event | 601M local | Apache-2.0 | **Most promising 2026 research model** for principled semantic matching |
| **GLiFormer** | Yes; inference-time schema | Yes | Yes | Confidence | Nested records, relations, layout | 264M / 576M local | Apache-2.0 | Strong where structure/layout matters |
| **LangExtract** | Yes; instructions + examples | Yes after alignment | Yes | Ungrounded outputs detectable; model confidence less intrinsic | Arbitrary attributes/schema | Depends on chosen LLM; local or cloud | Apache-2.0 library | Best developer ergonomics; higher generative cost |
| **GoLLIE** | Yes; detailed guidelines | Source mentions generated as structured output | Yes | Not natively calibrated like CalOn | Entities, relations, events | 7B+ | Llama 2 model licence | Excellent research baseline for nuanced annotation policies |
| **UniversalNER** | Yes; arbitrary type | Generated mention strings | Yes per type | Limited | Mostly NER | 7B | CC BY-NC 4.0 | Foundational, but largely superseded for new deployments |
| **SLIMER** | Yes; definition + guidelines | Generative NER | Yes | Limited | Primarily NER | Llama-3-derived | Model-dependent | Good evidence for guideline-rich prompts |
| **Smore** | **Yes, actual semantic-regex DSL** | Matching substrings | Yes | Depends on semantic predicate/model | Typed predicates | Old GPT-3 dependency | Research artefact | **Closest conceptual design**, not best current deployment stack |

The model and licence details for GLiNER2.5, CalOn, GLiFormer, UniversalNER and GoLLIE are verified from their current repositories/model cards. citeturn192523view0turn888058search0turn192523view2turn593587search0turn593587search5

On maintenance, GLiNER2 and LangExtract are currently the clearest actively maintained libraries: GLiNER2 had a 20 November 2026 release, while LangExtract shipped v1.7.2 on 7 November 2026. GLiFormer was released in September 2026 and its repository shows active 2026 development. citeturn667160search0turn667160search1turn884883search6

## Recommended implementation architecture and evaluation

For your specific problem, I would **not** begin with generic NER and I would not begin by asking an LLM to keep producing regexes. The most robust design is a hybrid semantic-spanner pipeline.

Use a cheap syntactic detector only to create plausible candidate spans where that is useful—currency amounts, dates, percentages, identifiers—and let a description-conditioned model classify each candidate using its wider context. For arbitrary non-syntactic entities, allow the span model itself to propose boundaries. This preserves regex’s deterministic strength where it is genuinely useful without forcing semantic decisions into regex syntax.

For a first implementation, GLiNER2.5 Base is the most sensible default because it is small, Apache-2.0, local, actively maintained and supports exact spans plus richer schema operations. CalOn should be tested alongside it because its explicit null class and probability calibration are unusually well aligned with a reusable “semantic matcher” abstraction. LangExtract is a strong high-accuracy reference system using a capable LLM, and can serve as a teacher or comparison baseline rather than necessarily as the final runtime. citeturn192523view0turn560417academia9turn192523view3

The core API I would expose is not `ner(text, labels)` but something closer to:

```python
matches = semantic_findall(
    text,
    description="employee's recurring net take-home salary",
    include=[
        "amount actually received after payroll deductions",
        "net pay", "take-home pay"
    ],
    exclude=[
        "gross salary", "annual base salary",
        "bonus", "allowance", "tax withheld", "employer cost"
    ],
    expected_value_type="money",
    attributes={
        "currency": ["GBP", "USD", "EUR", "INR", "other"],
        "period": ["hourly", "weekly", "monthly", "annual", "other"]
    },
    min_confidence=0.85,
    return_offsets=True,
    return_all=True
)
```

That API could use GLiNER2.5 or CalOn underneath today, while leaving room later for a true semantic-regex DSL.

Evaluation should deliberately contain **hard negatives in the same context**, not just easy entity/non-entity distinctions. A salary benchmark should include gross salary beside net salary, tax beside take-home amount, monthly beside annual figures, multiple employees, historical versus current salary, offers versus accepted salary, ranges, converted currencies, bonuses and allowances. This follows the broader finding from GoLLIE and SLIMER that detailed annotation guidance and negative distinctions matter substantially for zero-shot extraction. citeturn661992search5turn455005academia58

The important metrics are exact-span precision/recall/F1, type/attribute accuracy, false-positive rate on “none” documents, calibration error, normalisation accuracy, entity-linking accuracy between value and owner/context, and latency per document. For regex replacement specifically, **precision and abstention are often more important than aggregate F1**: silently attaching the wrong money amount to “salary” is usually worse than returning no match.

For long documents, also evaluate recall as document length grows. GLiNER2.5 still processes bounded encoder windows, CalOn is explicitly limited to 1,024 tokens, while LangExtract uses chunking and repeated passes to handle long text. citeturn888058search0turn192523view3

## Where the research gap still is

The surprising conclusion is that the ingredients now exist, but the **clean abstraction still does not**.

Smore demonstrated a formal semantic-regex language in 2023, but it coupled semantic predicates to an old LLM and did not become a widely adopted regex-like runtime. citeturn988231view0

Modern systems such as GLiNER2.5, CalOn and GLiFormer provide much better semantic atoms—fast, local, source-grounded, open-schema span classifiers—but expose them through IE schemas rather than a compositional regular-language algebra. citeturn192523view0turn560417academia9turn884883search3

LangExtract gives developers a convenient natural-language extraction interface, but it is fundamentally an orchestration layer around generative LLMs plus source alignment, not a deterministic semantic-pattern engine. citeturn192523view3turn661992search2

The missing reusable abstraction would combine four properties that are currently split across systems: **semantic span predicates**, **classical compositional operators**, **formal source-span semantics**, and **calibrated zero/many-match behaviour**.

In other words, something like this still does not exist as a mature standard library:

```text
(?semantic
   <money:
      "employee's net recurring salary"
      exclude="gross salary|bonus|allowance"
      attributes=[currency,period]>
   NEAR/12
   <person:"employee to whom this salary applies">
)
```

with regex-like guarantees that it will enumerate source spans, preserve ordering, compose with syntactic subpatterns, support negation/containment/proximity/repetition, expose confidence and abstention, and behave consistently across model upgrades.

The closest research precedent is Smore; the best modern execution engines for building such a system are now GLiNER2.5 or CalOn. That combination suggests a meaningful research direction: **replace Smore’s LLM membership oracle with a calibrated schema-conditioned span model, then put a formal document-spanner algebra around it**. Classical document-spanner work already provides a rigorous framework for relations over source spans and multiple span matches, while 2025 work extends regex spanners to multispans and efficient extract-transform pipelines. citeturn267436search6

That would be materially different from “just prompt an LLM”, and it would also be more general than NER. It could cover salaries, contractual obligations, eligibility conditions, dates qualified by event semantics, product attributes, medical findings, legal clauses, incident causes, relation tuples and event arguments using one compositional extraction language.

So the short answer is: **yes, your idea has direct research precedents and now has several strong practical building blocks, but a mature, reusable, model-backed equivalent of `re.findall()` whose pattern is expressed semantically in natural language still appears to be an open systems/research opportunity as of 28 November 2026.** citeturn988231view0turn192523view0turn560417academia9