# nlu-regex

Research notebook for one question: **can a small local model act as a "natural-language regex"?** Given a document and a field described in plain words ("the organisation that will employ the candidate"), return the span with that role, not a look-alike of the same type, and return nothing when the field is absent.

The answer so far, measured locally on an Apple M5 Pro laptop:

- **Off-the-shelf small extractors do not abstain.** GLiNER2.5, CalOn and NLI cross-encoders answer 39–90% of queries whose field is absent.
- **A 142M cross-encoder fine-tuned per schema abstains best, but only on in-distribution text.**
  - Absent false matches on synthetic letters: 0.08.
  - It loses recall on new writing styles and needs in-domain labels for real documents (CUAD contracts, RealKIE FCC invoices).
- **Local LLMs of 9B or less, given the whole document, are the stronger default.** Qwen3.5 9B beats or ties the fine-tuned verifier on F1 on synthetic letters, the dev pilot, CUAD and FCC, with no training.
  - The same LLMs are poor at *choosing* among the verifier's candidates, because they rarely answer "none".

Full results, protocol and caveats: [next_v2/experiment/REPORT.md](next_v2/experiment/REPORT.md). Tables with bootstrap CIs: [next_v2/experiment/outputs/p1_tables.md](next_v2/experiment/outputs/p1_tables.md). Follow-up plan: [next_v2/FOLLOWUP_PLAN.md](next_v2/FOLLOWUP_PLAN.md).

The controlled benchmark built for this work is released separately as [role-contrast-bench](https://github.com/asadani/role-contrast-bench).

**On Hugging Face:**
- [anujs/role-contrast-offer-letters](https://huggingface.co/datasets/anujs/role-contrast-offer-letters): the benchmark data;
- [anujs/role-verifier-offer-small](https://huggingface.co/anujs/role-verifier-offer-small): the offer-letter verifier, Apache-2.0;
- [anujs/role-verifier-cuad-dates](https://huggingface.co/anujs/role-verifier-cuad-dates): the CUAD date verifier, CC BY 4.0.
- [anujs/role-verifier-fcc-invoices](https://huggingface.co/anujs/role-verifier-fcc-invoices): the FCC invoice verifier, **CC BY-NC 4.0** (non-commercial, because it is trained on RealKIE).

## Layout

```text
idea.txt, ideas.md, deep-research-report.md   original question and literature survey
Natural Language Extraction Models Survey.pdf survey notes (exported research document)
next/                                         first round of research briefs and their reviews
next_v2/                                      ranked plan, protocol, pilot, annotation guide
next_v2/experiment/                           code, data recipes, outputs and REPORT.md
```

## Reproduce

Python 3.11 in a venv (`torch`, `transformers`, `gliner2`; `streamlit`, `altair` and `pandas` for the optional dashboard). Commands are in the "Reproduce" section of [REPORT.md](next_v2/experiment/REPORT.md). Model weights, raw datasets and per-call prediction files are not in git; the scripts regenerate them. LLM baselines use [Ollama](https://ollama.com) locally. The hosted reference uses OpenRouter with your own key in `OPENROUTER_API_KEY`, and was only ever sent synthetic or public documents.

## Licence

- **Code:** Apache-2.0 ([LICENSE](LICENSE)).
- **Reports, notes and documentation:** CC BY 4.0.
- **Third-party data** is not redistributed here; the scripts download and prepare it:
  - [CUAD](https://www.atticusprojectai.org/cuad) (Hendrycks et al. 2021), CC BY 4.0;
  - [RealKIE](https://arxiv.org/abs/2403.20101) FCC invoices (Townsend et al. 2024, Zenodo 13327077), **CC BY-NC 4.0**. Anything derived from it, including the FCC-trained verifier, is non-commercial only.
