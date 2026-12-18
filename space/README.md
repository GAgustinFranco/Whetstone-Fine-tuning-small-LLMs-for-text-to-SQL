---
title: Whetstone text-to-SQL demo
emoji: 🪨
colorFrom: gray
colorTo: blue
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
license: cc-by-sa-4.0
models:
  - Qwen/Qwen2.5-Coder-0.5B-Instruct
short_description: Base vs LoRA fine-tuned Qwen2.5-Coder-0.5B for PostgreSQL text-to-SQL
---

# Whetstone: base vs fine-tuned text-to-SQL

Side-by-side demo of `Qwen/Qwen2.5-Coder-0.5B-Instruct` zero-shot and the same model with
Whetstone's LoRA adapter (see the model card for method, data, licenses and full results).

- **Precomputed examples**: predictions and metrics copied from the project's evaluation files
  (`examples.json`), so this tab works even when live generation is slow or out of quota.
- **Live**: both models answer your question (one copy of the weights; the adapter is switched
  off for the base model). Runs on ZeroGPU, with a small daily GPU quota per visitor.

Licenses: base model Apache-2.0; adapter CC BY-SA 4.0 (trained on Spider, CC BY-SA 4.0);
examples come from Quarry's evaluation set (maintainer's own project; its adapted items are
CC BY-SA 4.0); Gradio Apache-2.0. This Space is released under CC BY-SA 4.0.
