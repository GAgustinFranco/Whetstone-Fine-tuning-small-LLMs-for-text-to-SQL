# ADR 0005: Cloud-only inference, as in Quarry and Assay

- Status: accepted (T19)
- Date: 2026-12-18

## Context

The maintainer's machine must not run models (heat, no GPU). Quarry and Assay follow the same
rule: they call free-tier hosted APIs (Groq, Gemini) and Quarry's published runs use a
deterministic hash embedder instead of a local embedding model. Whetstone cannot simply switch
to those APIs: they serve their own models, not our fine-tuned 0.5B adapter. Training and
evaluation already ran on Colab/Kaggle, but the Quarry runs (RUNBOOK 3.6) used Ollama and
`nomic-embed-text` on the local machine, and the demo could load the model locally.

## Decision

- Every model call runs on a free cloud GPU: Colab/Kaggle VMs for training, evaluation and the
  Quarry runs (Ollama, PostgreSQL 17 + pgvector from apt, Quarry cloned on the VM), Hugging Face
  ZeroGPU for the demo's live tab. The local machine only converts files and computes statistics.
- Quarry runs use Quarry's hash embedder (`fake-hash-v1`), exactly like its published runs.
- Quarry's own Groq and Gemini runs are copied unchanged into `results/quarry/` as reference rows
  (provenance in `results/quarry/REFERENCE.md`), paired with the fine-tuned model in the report.

## Consequences

- Zero local inference and zero spend; one more GPU session for the Quarry grid.
- Retrieval is BM25 only for every model, which may understate the agent configurations. The
  limitation is the same for all rows and documented.
- The fine-tuned model can be compared, on the same agent and items, with a 120B hosted model.
  The reference runs come from an earlier Quarry commit, and their latency is API latency, so
  only EX is compared with them.
- Latency of our models is measured on a cloud GPU, not on the laptop CPU the GGUF targets.
