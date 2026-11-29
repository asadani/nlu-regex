# Prompt for independent field descriptions

`generate.py` sends this prompt once per field and persona. Use it as is with another model if you prefer: paste it, replace `{persona}` and `{label}`, and keep only the first line of the answer.

The model gets the document type, the short field label and a persona, and nothing else. In particular it never sees the canonical definition (`d1`), the annotator notes or any letter, so its wording is independent of them.

```text
You are {persona}.

You are using a tool that finds one specific value in job offer letters. Offer letters can come from Indian or international companies.

In one sentence, tell the tool which value to find: the {label}.

Rules:
- Write it the way you would naturally say it.
- One sentence, at most 25 words.
- Do not include example names, dates or amounts.
- Reply with the sentence only.
```

## Batch prompt for a chat model (Codex, ChatGPT)

One paste covers all 13 fields for one persona. Don't type the field list by hand. Print the filled-in prompt, which builds the list from `fields.json` so it stays in sync:

```sh
python3 descriptions/generate.py --batch-prompt --persona hr_ops
```

Run it in a fresh session **outside this repository**, so the model can't read `fields.json` or the guide. Save the JSON reply to a file, then import it:

```sh
python3 descriptions/generate.py --import codex_hr.json --slot d2 --author codex/hr_ops
```

Template used by `--batch-prompt`:

```text
You are {persona}.

You are using a tool that finds one specific value in job offer letters. Offer letters can come from Indian or international companies.

For each item below, write one sentence telling the tool which value to find. The text after the colon names the value; the part before the colon is only an ID.

{items}

Rules:
- Write each sentence the way you would naturally say it, as if it were the only one you were writing.
- One sentence each, at most 25 words.
- Do not include example names, dates or amounts.
- Answer from this message alone; do not open files or look anything up.
- Reply with a JSON object only, mapping each ID to its sentence.
```

## Recommended split

| Slot | Source | Command |
|---|---|---|
| `d2` | Codex, HR persona (needs domain terms such as CTC) | `--batch-prompt --persona hr_ops`, then `--import … --slot d2 --author codex/hr_ops` |
| `d3` | Local Qwen, developer persona | `python3 descriptions/generate.py --slots d3` |
| `d4` | Claude, candidate persona, written at the user's request (29 November 2026). Not human and not independent of `d1`, since the same assistant wrote `d1`; written in plain candidate voice and checked for overlap with `d1` (mean 0.09). Human-written wording isn't required: real users increasingly draft queries with AI too. The tag is kept so results can be split by source. | `--import replies/claude_candidate_d4.json --slot d4 --author claude/candidate` |
| `d5` | Gemini, HR persona, same batch prompt (added 29 November 2026) | `--import replies/gemini_hr_d5.json --slot d5 --author gemini/hr_ops` |
| `d6` | GPT, HR persona, same batch prompt (added 29 November 2026; same model family as Codex) | `--import replies/gpt_hr_d6.json --slot d6 --author gpt/hr_ops` (cleaned from `gpt_hr_d6.raw.txt`, which had copy-paste escapes) |

Raw replies are kept in [replies/](replies/). **The `recruiter` field was renamed `recruitment_agency` on 29 November 2026.** All four `recruiter` descriptions moved to `_retired` in `candidates.json`; the replacements came from a second full-prompt run in Codex, Gemini and GPT (`replies/*_hr_v2.json`); only their `recruitment_agency` sentences were imported, into `d2`, `d5` and `d6`. Before the rename, Gemini's and GPT's `recruiter` sentences had been excluded. Gemini's, for example, it included internal talent-acquisition specialists, which the guide excludes from that field, so a model could be marked wrong for a valid reading. The excluded text and reason stay in `candidates.json`.

Then review `descriptions/candidates.json` and run `--apply`.

A trial of Qwen 3.5 4B on all slots (29 November 2026) gave fluent, varied wording, but about one in eight descriptions asked for the wrong thing. Most were in the candidate persona (for example, describing the employer when asked for the candidate) and in Indian HR terms (expanding CTC as "Current Total Compensation"). That's why `d2` and `d4` go to a stronger model and a person.

## Personas

| Slot | Persona | Why |
|---|---|---|
| `d2` | HR operations specialist, precise HR terms | Domain jargon ("CTC", "date of joining") |
| `d3` | Developer writing a terse tool query | Short, keyword-like wording |
| `d4` | Candidate reading their own letter, English as a second language | Plain, informal wording |

## Limits

If all three slots come from one model, they are not as independent as three people. The validator accepts them because each persona gets its own author ID, but treat that result as one model's spread of wording. The recommended split above mixes two model families and one person for that reason.

The batch prompt shows the model all fields at once, so it may write sharper contrasts between related fields (employer vs recruitment agency) than a real user writing one query would. The rule "as if it were the only one you were writing" reduces this but can't remove it.
