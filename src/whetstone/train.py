"""LoRA / QLoRA supervised fine-tuning with PEFT + TRL's ``SFTTrainer`` (T08).

Usage (GPU; see docs/RUNBOOK.md for the exact Colab/Kaggle cells)::

    uv run python -m whetstone.train --config configs/lora.yaml

Re-running the same command resumes from the latest ``checkpoint-<step>`` in
``<output_dir>/checkpoints`` (``--no-resume`` starts over). Outputs:

- ``<output_dir>/checkpoints/checkpoint-<step>/``: adapter, optimizer, scheduler, scaler and RNG
  state (what a resumed run needs; never committed).
- ``<output_dir>/adapter/``: the final LoRA adapter plus tokenizer files. ``whetstone.predict
  --model <output_dir>/adapter`` evaluates it (transformers loads the base model named in its
  ``adapter_config.json`` and attaches the adapter).
- ``<output_dir>/train_log.jsonl``: one line per logging event (loss, grad norm, LR, eval loss).
- ``<output_dir>/train_metrics.json``: settings, data sizes, trainable parameters, the full log
  history, runtime and peak GPU memory, with run metadata (``whetstone.metadata``).

What ``whetstone.train_loop`` (T07) writes by hand, ``SFTTrainer`` does here: completion-only
loss on prompt/completion chat records, token-weighted gradient accumulation, fp16 autocast with
a grad scaler, warmup + cosine schedule, clipping and resumable checkpoints.
"""

import argparse
import json
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, model_validator

from whetstone.config import ModelConfig, RunConfig, StrictModel, load_config
from whetstone.metadata import collect_metadata, write_result
from whetstone.repro import set_seed

Method = Literal["lora", "qlora"]
Precision = Literal["no", "fp16", "bf16"]

ADAPTER_DIR = "adapter"
CHECKPOINT_DIR = "checkpoints"


class LoraSettings(StrictModel):
    r: int = Field(default=16, gt=0)
    alpha: int = Field(default=32, gt=0)
    dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    # Every linear projection of a Qwen2 / Llama-style block (attention and MLP).
    target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )


class TrainSettings(StrictModel):
    """Training hyperparameters and data for one LoRA/QLoRA run."""

    method: Method = "lora"
    lora: LoraSettings = LoraSettings()
    # T03/T04 chat-format JSONL (keys ``prompt`` and ``completion``). Never evaluation files.
    train_files: tuple[Path, ...] = (
        Path("data/processed/spider/train.jsonl"),
        Path("data/processed/quarry/quarry_domain.jsonl"),
    )
    # Held-out databases of the training sources, for the eval-loss curve (overfitting check).
    val_files: tuple[Path, ...] = (Path("data/processed/spider/val.jsonl"),)
    # Dataset-size experiments (T10): train on at most this many records, a random subset of the
    # pooled train files drawn with ``subset_seed`` (the same subset for every training seed).
    max_train_records: int | None = Field(default=None, gt=0)
    subset_seed: int = Field(default=0, ge=0)
    learning_rate: float = Field(default=2e-4, gt=0.0)
    weight_decay: float = Field(default=0.0, ge=0.0)
    batch_size: int = Field(default=8, gt=0, description="examples per device micro-batch")
    grad_accum_steps: int = Field(default=2, gt=0)
    num_epochs: float = Field(default=1.0, gt=0.0)
    max_steps: int | None = Field(default=None, gt=0, description="overrides num_epochs")
    warmup_ratio: float = Field(default=0.03, ge=0.0, lt=1.0)
    max_grad_norm: float = Field(default=1.0, gt=0.0)
    # T4 GPUs: fp16 (no bf16). "no" = fp32, for CPU tests.
    precision: Precision = "fp16"
    gradient_checkpointing: bool = False
    logging_steps: int = Field(default=10, gt=0)
    eval_steps: int = Field(default=100, gt=0)
    save_steps: int = Field(default=100, gt=0)
    save_total_limit: int = Field(default=2, gt=0)

    @model_validator(mode="after")
    def _qlora_needs_gpu_precision(self) -> "TrainSettings":
        if self.method == "qlora" and self.precision == "no":
            raise ValueError("qlora needs fp16 or bf16 compute (bitsandbytes 4-bit runs on CUDA)")
        return self


class TrainRunConfig(RunConfig):
    """A ``RunConfig`` with a ``train`` section (configs/lora.yaml, configs/qlora.yaml)."""

    train: TrainSettings = TrainSettings()


def load_chat_records(paths: Sequence[Path]) -> list[dict[str, Any]]:
    """Only the ``prompt``/``completion`` messages of T03/T04 records (what SFTTrainer reads)."""
    out: list[dict[str, Any]] = []
    for path in paths:
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    record = json.loads(line)
                    out.append({"prompt": record["prompt"], "completion": record["completion"]})
    if not out:
        raise ValueError(f"no training records in {[p.as_posix() for p in paths]}")
    return out


def subsample(records: list[dict[str, Any]], limit: int | None, seed: int) -> list[dict[str, Any]]:
    """At most ``limit`` records, a seeded random subset (all of them when the pool is smaller)."""
    if limit is None or limit >= len(records):
        return records
    return random.Random(seed).sample(records, limit)


def load_base_model(model_cfg: ModelConfig, settings: TrainSettings) -> Any:
    """Base model: 4-bit NF4 for QLoRA, fp16 weights for fp16 LoRA, else fp32.

    LoRA adapter weights stay in fp32 either way (PEFT upcasts them), so the fp16 grad scaler can
    unscale their gradients; only the frozen base weights are half precision.
    """
    import torch
    from transformers import AutoModelForCausalLM

    if settings.method == "lora":
        dtype = {"no": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
        return AutoModelForCausalLM.from_pretrained(model_cfg.name, dtype=dtype[settings.precision])

    from peft import prepare_model_for_kbit_training as prepare_kbit
    from transformers import BitsAndBytesConfig

    compute_dtype = torch.float16 if settings.precision == "fp16" else torch.bfloat16
    quantization = BitsAndBytesConfig(  # type: ignore[no-untyped-call]
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_cfg.name, quantization_config=quantization, dtype=compute_dtype, device_map={"": 0}
    )
    prepare: Any = prepare_kbit  # untyped in peft
    return prepare(model, use_gradient_checkpointing=settings.gradient_checkpointing)


def sft_config(config: TrainRunConfig, output_dir: Path, *, has_eval: bool) -> Any:
    from trl.trainer.sft_config import SFTConfig

    s = config.train
    return SFTConfig(
        output_dir=str(output_dir / CHECKPOINT_DIR),
        seed=config.seed,
        data_seed=config.seed,
        max_length=config.model.max_seq_length,
        completion_only_loss=True,
        learning_rate=s.learning_rate,
        weight_decay=s.weight_decay,
        per_device_train_batch_size=s.batch_size,
        per_device_eval_batch_size=s.batch_size,
        gradient_accumulation_steps=s.grad_accum_steps,
        num_train_epochs=s.num_epochs,
        max_steps=s.max_steps or -1,
        warmup_steps=s.warmup_ratio,  # a float in [0, 1) is a ratio of total steps
        lr_scheduler_type="cosine",
        max_grad_norm=s.max_grad_norm,
        fp16=s.precision == "fp16",
        bf16=s.precision == "bf16",
        activation_checkpointing=s.gradient_checkpointing,
        logging_steps=s.logging_steps,
        eval_strategy="steps" if has_eval else "no",
        eval_steps=s.eval_steps,
        save_strategy="steps",
        save_steps=s.save_steps,
        save_total_limit=s.save_total_limit,
        report_to="none",
        dataloader_num_workers=0,
    )


def _callbacks(log_path: Path, stop_after: int | None) -> list[Any]:
    from transformers import TrainerCallback

    class JsonlLogger(TrainerCallback):
        """Append every logging event (train and eval) to ``train_log.jsonl``."""

        def on_log(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            logs = kwargs.get("logs") or {}
            if state.is_world_process_zero:
                with log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"step": state.global_step, **logs}) + "\n")

    class StopAfter(TrainerCallback):
        """End training at ``stop_after`` steps (simulates a preempted session in tests)."""

        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            if stop_after is not None and state.global_step >= stop_after:
                control.should_training_stop = True
            return control

    return [JsonlLogger(), StopAfter()]


def train(
    config: TrainRunConfig,
    *,
    resume: bool = True,
    tokenizer: Any = None,
    stop_after: int | None = None,
) -> Path | None:
    """Train one adapter; return the ``adapter`` directory (None if ``stop_after`` cut it short).

    ``tokenizer`` defaults to ``AutoTokenizer`` for ``config.model.name`` (tests pass their own).
    """
    from datasets import Dataset  # type: ignore[import-untyped]
    from peft import LoraConfig
    from transformers import AutoTokenizer
    from transformers.trainer_utils import get_last_checkpoint as last_checkpoint
    from trl.trainer.sft_trainer import SFTTrainer

    set_seed(config.seed)
    s = config.train
    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = output_dir / CHECKPOINT_DIR

    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(config.model.name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    train_records = subsample(load_chat_records(s.train_files), s.max_train_records, s.subset_seed)
    val_paths = [p for p in s.val_files if p.is_file()]
    val_records = load_chat_records(val_paths) if val_paths else []

    model = load_base_model(config.model, s)
    peft_config = LoraConfig(
        r=s.lora.r,
        lora_alpha=s.lora.alpha,
        lora_dropout=s.lora.dropout,
        target_modules=list(s.lora.target_modules),
        bias="none",
        task_type="CAUSAL_LM",
    )
    trainer = SFTTrainer(
        model=model,
        args=sft_config(config, output_dir, has_eval=bool(val_records)),
        train_dataset=Dataset.from_list(train_records),
        eval_dataset=Dataset.from_list(val_records) if val_records else None,
        processing_class=tokenizer,
        peft_config=peft_config,
        callbacks=_callbacks(output_dir / "train_log.jsonl", stop_after),
    )
    peft_model: Any = trainer.model
    trainable, total = peft_model.get_nb_trainable_parameters()

    find_last: Any = last_checkpoint  # untyped in transformers
    last = find_last(str(checkpoint_dir)) if resume and checkpoint_dir.is_dir() else None
    if last is not None:
        print(f"resuming from {last}")
    result = trainer.train(resume_from_checkpoint=last)
    state = trainer.state
    if stop_after is not None and state.global_step < state.max_steps:
        return None

    adapter_dir = output_dir / ADAPTER_DIR
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    import torch

    peak_gb = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None
    summary = {
        "settings": config.model_dump(mode="json"),
        "n_train_records": len(train_records),
        "n_val_records": len(val_records),
        "trainable_params": trainable,
        "total_params": total,
        "resumed_from": None if last is None else Path(last).name,
        "global_step": state.global_step,
        "train_runtime_seconds": result.metrics.get("train_runtime"),
        "peak_gpu_memory_gb": None if peak_gb is None else round(peak_gb, 2),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "log_history": state.log_history,
    }
    write_result(output_dir / "train_metrics.json", summary, collect_metadata(config, config.seed))
    print(f"wrote {adapter_dir} and {output_dir / 'train_metrics.json'}")
    return adapter_dir


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--config", type=Path, default=Path("configs/lora.yaml"))
    parser.add_argument("--no-resume", action="store_true", help="ignore existing checkpoints")
    args = parser.parse_args(argv)
    train(load_config(args.config, TrainRunConfig), resume=not args.no_resume)


if __name__ == "__main__":
    main()
