# ADR 0002: Compare fine-tuning with retrieval instead of choosing one

- Status: accepted (T13, T14)
- Date: 2026-12-18

## Context

There are two ways to make a small model write better SQL for a given schema. Fine-tuning changes
the weights. Retrieval and repair change what the model sees and give it a second chance; this is
what Quarry's agent does (schema retrieval, a JSON protocol, a validator and up to 3 repairs).
Choosing one up front would answer the project's question by assumption. The two also combine:
a fine-tuned model can run inside the agent.

## Decision

Measure five configurations on the same 113 Quarry items (docs/REPORT.md, section 1): base
zero-shot, base few-shot, base + Quarry agent, fine-tuned zero-shot, fine-tuned + Quarry agent.
Quarry's agent variants (no repair, no retrieval, few-shot) isolate what each part adds. Both
models are served identically in Quarry (same Modelfile, greedy, Q4_K_M), so only the weights
differ. Rows are compared with paired bootstrap CIs, and only within the same harness.

## Consequences

- The answer can be "fine-tuning", "retrieval", "both" or "no significant difference", and the
  generated tables decide which. No outcome is written before the files exist.
- Two harnesses (Whetstone's and Quarry's) means two prompt formats. Their rows are never tested
  against each other, which limits how directly some pairs can be compared.
- The fine-tuned model is trained on Whetstone's prompt format but called with Quarry's longer
  prompts inside the agent. That mismatch is part of what the comparison measures.
- More runs to do and report, in exchange for a result that does not depend on an assumption.
