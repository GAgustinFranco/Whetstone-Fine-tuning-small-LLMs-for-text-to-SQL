# Presentation: 60-second video script and resume bullets

Numbers come only from the generated tables (2026-12-18: RUNBOOK 3.1 and 3.2). Refill them only from the generated tables
in README.md / docs/REPORT.md (`uv run python -m whetstone.report`), with their CIs. If a
difference is not significant, say so instead of quoting it as a gain.

## 60-second video script

| Time | On screen | Voice-over |
|---|---|---|
| 0:00-0:08 | README title, pipeline diagram | "Text-to-SQL agents usually call a big hosted model. Can a 0.5-billion-parameter model that runs on a laptop do the job instead?" |
| 0:08-0:18 | `configs/lora.yaml`, Colab T4 cell | "Whetstone fine-tunes Qwen2.5-Coder 0.5B with LoRA on free GPUs, on Spider plus domain data for a real e-commerce schema. The split is by database, and every eval set is checked for leakage." |
| 0:18-0:32 | Main comparison table and `comparison.png` | "Then it compares five setups on the same 113 questions: zero-shot, few-shot, Quarry's retrieval and repair agent, the fine-tuned model, and the fine-tuned model inside the agent. Fine-tuning gives 33.6% execution accuracy, 95% bootstrap interval 24.8 to 43.4, against 15.0% zero-shot: a paired gain of 18.6 points, interval 11.5 to 27.4. Inside the agent it fails: it was trained to answer with bare SQL, and it rejects all 113 questions at the triage step." |
| 0:32-0:44 | Space demo, base vs fine-tuned on one question | "Here's the same question on both models: [describe what this Space example actually shows, e.g. which one invents a column]." |
| 0:44-0:52 | `ollama run whetstone-sql`, Quarry `.env` | "The model is exported to GGUF and runs in Ollama, so Quarry can load it by changing two settings. That is how I found the triage failure. A parity check shows what quantization changes." |
| 0:52-0:60 | "Part of a portfolio" section | "Assay measures, Quarry is the agent, Whetstone fine-tunes the model. Code, runbook and model card are linked below." |

## Resume bullets

- Fine-tuned Qwen2.5-Coder-0.5B with LoRA/QLoRA (PyTorch, transformers, PEFT, TRL) for
  PostgreSQL text-to-SQL on free T4 GPUs, with resumable checkpoints and Pydantic-validated
  configs; reached 33.6% execution accuracy vs 15.0% zero-shot on 113 Quarry items (paired gain
  +18.6 pp, 95% bootstrap CI [+11.5, +27.4]).
- Built a leakage-safe evaluation harness: split by database, exact/fuzzy contamination checks,
  execution-based scoring compatible with a production agent, and paired bootstrap tests that
  report non-significant differences as such.
- Compared fine-tuning, few-shot prompting and a retrieval + repair agent (and their
  combination) on the same 113-item eval set, exported to Assay's format for case-by-case
  regression analysis.
- Shipped the model as GGUF (llama.cpp, Q4_K_M/Q8_0) served by Ollama, with a parity check
  against the Hugging Face model, a generated Hub model card and a Gradio demo on HF Spaces
  (ZeroGPU).
- Explored DPO with execution-feedback preference pairs on top of the SFT adapter, compared
  with SFT on paired items.
