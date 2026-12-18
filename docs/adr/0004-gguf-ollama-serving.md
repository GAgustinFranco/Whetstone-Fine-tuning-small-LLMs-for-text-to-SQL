# ADR 0004: Serve the model as GGUF through Ollama

- Status: accepted (T12)
- Date: 2026-12-18

## Context

The fine-tuned model is meant to run where Quarry runs: a laptop or small server, possibly
without a GPU. Quarry already talks to Ollama (`LLM_PROVIDER=ollama`). Serving a PEFT adapter with
transformers needs PyTorch and ~1 GB of fp16 weights, and is slow on CPU. vLLM needs a GPU.

## Decision

Merge the adapter into the base model, convert it with llama.cpp (pinned tag) to GGUF, quantize
to Q8_0 and Q4_K_M, and generate an Ollama Modelfile with the Qwen chat template, the training
system prompt, temperature 0 and stop tokens (`whetstone.export`, `ollama/Modelfile`). A parity
check compares the merged Hugging Face model (greedy) with the GGUF in Ollama on the same seeded
sample of 100 Spider dev prompts. It runs in two modes: `raw` (the same rendered prompt, so it
tests conversion and quantization only) and `chat` (through the Modelfile template, as Quarry
calls it).

## Consequences

- Quarry uses the model by changing two environment variables, with no code change.
- Quantization can change outputs. The parity files (`results/export/<run>/parity_*.json`) report
  how often, and the Q8_0 file is the fallback if Q4_K_M drifts too far.
- The base GGUF used in the comparison is quantized by Qwen, while the fine-tuned one is quantized
  by our llama.cpp pin. This is a known confound, documented in the report.
- The GGUF contains the base weights, so the Hub repo also carries the base model's Apache-2.0
  license next to the CC BY-SA 4.0 adapter license.
