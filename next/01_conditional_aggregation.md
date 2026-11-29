# Conditional aggregation under document-specific rules

**Rank 01 · Best first accuracy experiment.** Given a document and a field such as `total_reimbursable_travel`, return the amount, the governing clause, and the contributing rows. A table lists a ₹900 fare and a ₹400 unsettled advance. Under “include advances only after settlement,” the answer is ₹900. Changing the clause to include all advances should change the answer to ₹1,300.

## Design and contribution

Fine-tune a shared 149M ModernBERT encoder to retrieve the governing clause, score each row against it, and point to the operand cell. Predict a small operation such as sum or count. Execute it in code using decimal arithmetic, explicit units, and stable row identifiers. FinQA provides precedent for executing learned programs. The research question here is whether paired changes to a document’s own rules teach a small encoder to select the correct records across unfamiliar templates. [ModernBERT](https://huggingface.co/answerdotai/ModernBERT-base) · [FinQA](https://github.com/czyssrs/FinQA)

## Data and implementation needs

Start with three independently written document families, such as expense claims, payroll adjustments, and inventory returns. Generate table cells, row membership, rule spans, operation, and exact answer from the same underlying record. Include reversals, repeated subtotals, absent fields, and mixed currencies. Reserve an entire family for development transfer and keep the public benchmark for final evaluation. Add page extraction and OCR only after testing on transcribed rows.

## First experiment and decision

Compare keyword filters, GLiNER2.5-Decide, and the proposed encoder with the same rows, clause, and executor. Record row F1, exact total, and the fraction of matched document pairs where both answers are right. Then test the entire PDF-to-schema system using the official scorer. On the 12 ExtractBench Pro conditional-aggregation documents the authors report Value F1 of **70.4** for LlamaExtract Agentic, **86.0** for Datalab Accurate, and **89.3** for Codex GPT-6 Astra. The first commercial milestone is above 70.4 on the same inputs, accompanied by perfect-document counts and an independent held-out evaluation. [Published results, Tables 2–4](https://arxiv.org/html/2611.33791v1#S5) · [Official scorer](https://github.com/run-llama/ExtractBench)

## Running on this Mac

Local inference and a short fine-tune are plausible. Start with a single 256–512-token row context per step, cached table text, and a frozen encoder. Unfreeze the upper layers if the classifier misses rule changes. Stream long tables in batches and track peak memory and seconds per complete document, including parsing. Budget OCR weights separately when counting deployed parameters.

The M5 Pro MacBook Pro has 24 GB of unified memory and a 16-core GPU. A synthetic PyTorch 2.14.1 transformer passed a forward and backward check on Metal (MPS). Model-specific memory, throughput, and accuracy are estimates until measured.

Related work in this workspace: [original extraction proposals](../ideas.md) · [role-aware candidate scoring](06_candidate_generation_and_reranking.md).
