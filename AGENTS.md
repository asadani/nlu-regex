# Repository Guidelines

## Project Structure

This workspace explores natural-language extraction from documents, with an emphasis on small models and fields whose meaning depends on context. The research files live in the root:

- [ideas.md](ideas.md) develops proposed approaches and a shared evaluation set.
- [deep-research-report.md](deep-research-report.md) surveys methods, models, and baselines.
- [idea.txt](idea.txt) records the original problem and early exploration.
- [Natural Language Extraction Models Survey.pdf](<Natural Language Extraction Models Survey.pdf>) is a reference survey.

## Development and Style

The workspace currently contains research documents. There are no build, lint, or test commands. Use `rg -n 'look-alike|abstention' ideas.md` to find the evaluation design and related proposals. Preview edited Markdown and check relative links before sharing changes.

Use descriptive Markdown headings, fenced code blocks with language tags, and backticks for field names and commands. Use lowercase snake case for new field names and evaluation tags, following examples such as `multi_party`. Cite primary sources for model and benchmark claims. Mark each result as published, vendor-reported, or measured locally, and label proposed work explicitly.

## Evaluation Guidelines

Use the proposed evaluation design in [ideas.md](ideas.md#4-the-shared-evaluation-set-look-alike-documents) when adding experiments. Include same-type values with different roles, such as gross pay beside net pay, and examples where the requested field is absent. Use synthetic or redacted documents for shared fixtures. Record the dataset, model version, run command, and hardware. Report exact-span precision, recall, and F1 along with false positives on absent fields.

## Commit and Review Guidelines

This checkout has no Git history to establish a commit convention. Use a short, imperative subject when committing changes, such as `Add net pay evaluation cases`. In a pull request, summarize the research question or change, link relevant issues and sources, and include reproducible commands and results for any experiment.
