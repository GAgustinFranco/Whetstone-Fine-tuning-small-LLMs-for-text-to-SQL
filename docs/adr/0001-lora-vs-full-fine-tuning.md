# ADR 0001: LoRA (and QLoRA) instead of full fine-tuning

- Status: accepted (T08)
- Date: 2026-12-18

## Context

Training runs on free GPUs only: one 16 GB T4-class GPU, fp16 (no bf16), session limits of a few
hours (docs/RUNBOOK.md, "Free-tier limits"). Full fine-tuning of even a 0.5B model needs fp32
master weights, gradients and two Adam moments for every parameter. That leaves little room for
1024-token sequences, and every checkpoint is a full model copy (~1 GB). The published artifact
must be small, resumable and legally publishable under the base model's and Spider's licenses.

## Decision

Train LoRA adapters (rank 16, alpha 32, dropout 0.05, on all attention and MLP projections,
`configs/lora.yaml`) on a frozen fp16 base. QLoRA (`configs/qlora.yaml`, 4-bit NF4 base,
gradient checkpointing) is a second run with the same data and schedule, so its memory/accuracy
trade-off is measured, not assumed. Rank and learning rate are swept (T10, `configs/sweep.yaml`).

## Consequences

- Only the adapter weights get optimizer state: training fits a T4 with room to spare, and
  checkpoints are tens of MB, so resuming after a disconnect is cheap.
- The adapter is published alone on the Hub (CC BY-SA 4.0) and loaded on top of the Apache-2.0
  base. For serving it is merged into the base (ADR 0004).
- LoRA can underfit compared with full fine-tuning. That ceiling is not measured here, because a
  full fine-tune does not fit the budget; this is a stated limitation.
- QLoRA saves memory at the cost of speed and a quantized base during training. Whether that
  costs accuracy is read from the generated LoRA vs QLoRA table, not claimed in advance.
