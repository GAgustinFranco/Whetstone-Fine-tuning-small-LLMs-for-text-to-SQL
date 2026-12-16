"""A hand-written PyTorch training loop for supervised fine-tuning (T07, learning task).

T08 trains with TRL's ``SFTTrainer``; this module spells out what such a trainer does, on a model
small enough for CPU tests:

1. ``encode_example``: render the chat-format record (T03/T04) with the tokenizer's chat template
   and mask the prompt tokens with ``IGNORE_INDEX`` so only the completion is learned.
2. ``ChatSFTDataset`` + ``collate``: a map-style ``Dataset`` and right padding into tensors.
3. ``micro_batch_stream``: seeded shuffling, reproducible per epoch, so a resumed run sees exactly
   the micro-batches it would have seen without the interruption.
4. ``train_step``: one optimizer step over ``grad_accum_steps``
   micro-batches, with mixed precision, gradient clipping and an LR scheduler step.
5. ``save_checkpoint`` / ``load_checkpoint``: model, optimizer, scheduler, grad scaler, RNG state
   and step counter, so training survives a preempted free GPU session.
"""

import json
import math
from collections.abc import Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn.functional as F
from pydantic import Field
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset

from whetstone.config import StrictModel
from whetstone.prompt import Message
from whetstone.repro import set_seed

# Label value ignored by ``F.cross_entropy``: prompt and padding positions carry no loss.
IGNORE_INDEX = -100
CHECKPOINT_PREFIX = "checkpoint-"

Precision = Literal["no", "fp16", "bf16"]
Batch = dict[str, torch.Tensor]  # input_ids, attention_mask, labels: (batch, seq_len)


class TrainLoopConfig(StrictModel):
    """Hyperparameters of the hand-written loop (T08 has its own config for PEFT + TRL)."""

    learning_rate: float = Field(default=2e-4, gt=0.0)
    weight_decay: float = Field(default=0.0, ge=0.0)
    batch_size: int = Field(default=4, gt=0, description="examples per micro-batch")
    grad_accum_steps: int = Field(default=1, gt=0, description="micro-batches per optimizer step")
    max_steps: int = Field(default=100, gt=0, description="optimizer steps in the whole run")
    warmup_steps: int = Field(default=0, ge=0)
    max_grad_norm: float = Field(default=1.0, gt=0.0)
    max_length: int = Field(default=1024, gt=0)
    # fp16 needs a GradScaler (T4 GPUs); bf16 does not, but only Ampere+ GPUs support it.
    precision: Precision = "no"
    checkpoint_every: int = Field(default=50, gt=0)
    seed: int = Field(default=42, ge=0)


# --- 1. Tokenization and completion-only label masking --------------------------------------


def encode_example(
    tokenizer: Any,
    prompt: Sequence[Message],
    completion: Sequence[Message],
    max_length: int,
) -> dict[str, list[int]]:
    """Token ids and labels for one chat example; prompt positions are labeled ``IGNORE_INDEX``.

    The prompt is rendered with ``add_generation_prompt=True`` (it ends with the assistant header)
    and the full conversation without it; the completion text is what the full rendering adds
    after the prompt, end-of-turn marker included, so the model also learns to stop. Prompt and
    completion text are tokenized separately so the boundary is exact even for BPE tokenizers.
    Sequences longer than ``max_length`` are cut on the right.
    """
    prompt_text: str = tokenizer.apply_chat_template(
        list(prompt), tokenize=False, add_generation_prompt=True
    )
    full_text: str = tokenizer.apply_chat_template([*prompt, *completion], tokenize=False)
    if not full_text.startswith(prompt_text):
        raise ValueError("chat template does not render the prompt as a prefix of the full chat")
    prompt_ids: list[int] = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    completion_ids: list[int] = tokenizer(full_text[len(prompt_text) :], add_special_tokens=False)[
        "input_ids"
    ]
    input_ids = [*prompt_ids, *completion_ids][:max_length]
    labels = [*([IGNORE_INDEX] * len(prompt_ids)), *completion_ids][:max_length]
    return {"input_ids": input_ids, "labels": labels}


class ChatSFTDataset(Dataset[dict[str, list[int]]]):
    """Map-style dataset over chat-format records (keys ``prompt`` and ``completion``).

    Records are tokenized once up front. A record with no supervised token left after truncation
    is dropped (its loss would be 0/0) and counted in ``skipped``.
    """

    def __init__(
        self, records: Sequence[Mapping[str, Any]], tokenizer: Any, max_length: int
    ) -> None:
        self.examples: list[dict[str, list[int]]] = []
        self.skipped = 0
        for record in records:
            example = encode_example(tokenizer, record["prompt"], record["completion"], max_length)
            if any(label != IGNORE_INDEX for label in example["labels"]):
                self.examples.append(example)
            else:
                self.skipped += 1

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        return self.examples[index]


def load_records(path: str | Path) -> list[dict[str, Any]]:
    """Records of a T03/T04 chat-format JSONL file."""
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# --- 2. Batching ------------------------------------------------------------------------------


def collate(examples: Sequence[dict[str, list[int]]], pad_token_id: int) -> Batch:
    """Right-pad a list of examples into tensors; padding gets mask 0 and label ``IGNORE_INDEX``.

    Right padding is fine for training (unlike batched generation, see ``whetstone.generate``):
    with a causal mask, pads after a sequence cannot change the logits of its real tokens.
    """
    width = max(len(e["input_ids"]) for e in examples)
    input_ids = torch.full((len(examples), width), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((len(examples), width), dtype=torch.long)
    labels = torch.full((len(examples), width), IGNORE_INDEX, dtype=torch.long)
    for row, example in enumerate(examples):
        n = len(example["input_ids"])
        input_ids[row, :n] = torch.tensor(example["input_ids"])
        attention_mask[row, :n] = 1
        labels[row, :n] = torch.tensor(example["labels"])
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def epoch_batches(n_examples: int, batch_size: int, seed: int, epoch: int) -> list[list[int]]:
    """Shuffled micro-batches of example indices for one epoch (last one may be smaller).

    The permutation depends only on ``seed`` and ``epoch``, never on global RNG state.
    """
    generator = torch.Generator().manual_seed(seed + epoch)
    order = torch.randperm(n_examples, generator=generator).tolist()
    return [order[i : i + batch_size] for i in range(0, n_examples, batch_size)]


def micro_batch_stream(
    n_examples: int, batch_size: int, seed: int, start: int = 0
) -> Iterator[list[int]]:
    """Endless stream of micro-batches over successive epochs, skipping the first ``start``.

    Resuming at optimizer step ``s`` means ``start = s * grad_accum_steps``: the run continues
    with exactly the micro-batches it would have seen without the interruption.
    """
    if n_examples == 0:
        raise ValueError("cannot train on an empty dataset")
    per_epoch = math.ceil(n_examples / batch_size)
    epoch, offset = divmod(start, per_epoch)
    while True:
        yield from epoch_batches(n_examples, batch_size, seed, epoch)[offset:]
        epoch, offset = epoch + 1, 0


# --- 3. Loss, precision, schedule -------------------------------------------------------------


def completion_loss_sum(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Summed next-token cross-entropy over supervised positions (a 0-dim float32 tensor).

    Position ``t`` predicts token ``t + 1``, so logits drop their last position and labels their
    first. The loss is computed in float32 even under autocast. Divide by
    ``count_target_tokens`` (over the whole accumulation window) to get the mean token loss.
    """
    shifted_logits = logits[:, :-1, :].float()
    shifted_labels = labels[:, 1:]
    return F.cross_entropy(
        shifted_logits.reshape(-1, shifted_logits.size(-1)),
        shifted_labels.reshape(-1),
        ignore_index=IGNORE_INDEX,
        reduction="sum",
    )


def count_target_tokens(labels: torch.Tensor) -> int:
    """Number of positions ``completion_loss_sum`` adds up (supervised labels after the shift)."""
    return int((labels[:, 1:] != IGNORE_INDEX).sum().item())


def autocast(precision: Precision, device_type: str) -> AbstractContextManager[Any]:
    """Context for the forward pass: fp16/bf16 autocast, or a no-op for full precision."""
    if precision == "no":
        return nullcontext()
    dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    return torch.autocast(device_type=device_type, dtype=dtype)


def make_scaler(precision: Precision, device_type: str) -> torch.amp.GradScaler:
    """Loss scaler; enabled only for fp16, where small gradients would underflow to zero.

    A disabled scaler is a pass-through (``scale`` returns the loss unchanged, ``step`` calls
    ``optimizer.step()``), so the training step is written once for every precision.
    """
    return torch.amp.GradScaler(device_type, enabled=precision == "fp16")


def lr_lambda(step: int, warmup_steps: int, max_steps: int) -> float:
    """LR multiplier: linear warmup from 0 to 1, then cosine decay to 0 at ``max_steps``."""
    if step < warmup_steps:
        return (step + 1) / (warmup_steps + 1)
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def make_scheduler(optimizer: torch.optim.Optimizer, cfg: TrainLoopConfig) -> LambdaLR:
    return LambdaLR(
        optimizer, partial(lr_lambda, warmup_steps=cfg.warmup_steps, max_steps=cfg.max_steps)
    )


# --- 4. The training step ---------------------------------------------------------------------


@dataclass(frozen=True)
class StepResult:
    loss: float  # mean token loss over the whole accumulation window
    grad_norm: float  # global L2 norm of the (unscaled) gradients, before clipping
    lr: float  # learning rate used by this optimizer step


def train_step(
    model: Any,
    micro_batches: Sequence[Batch],
    optimizer: torch.optim.Optimizer,
    scheduler: LambdaLR,
    scaler: torch.amp.GradScaler,
    cfg: TrainLoopConfig,
) -> StepResult:
    """One optimizer step over an accumulation window of micro-batches.

    Inputs: ``micro_batches`` holds ``cfg.grad_accum_steps`` batches from ``collate``, already on
    the model's device; ``model`` is a Hugging Face causal LM in train mode (call it with
    ``input_ids`` and ``attention_mask``; its output has ``.logits`` of shape
    (batch, seq_len, vocab)). Gradients are zero (or None) when the function is called.

    Contract (checked by ``tests/test_train_loop.py``):
    1. Loss: the mean next-token loss over ALL supervised tokens of the window. Accumulating k
       micro-batches must give the same gradients as one batch holding all their examples, even
       when micro-batches have different numbers of target tokens. Build it from
       ``completion_loss_sum`` and ``count_target_tokens``; do not average per-micro-batch means.
    2. Memory: run forward + backward one micro-batch at a time (never keep k graphs alive).
    3. Mixed precision: forward pass inside ``autocast(cfg.precision, device_type)``; backward
       through ``scaler`` so fp16 gradients do not underflow.
    4. Clipping: unscale the gradients first, then clip their global norm to
       ``cfg.max_grad_norm``; report the norm measured before clipping.
    5. Update: exactly one optimizer step (through ``scaler``, which skips it on inf/NaN
       gradients and adapts its scale) and one ``scheduler.step()`` per call.
    6. Leave gradients zeroed (``optimizer.zero_grad(set_to_none=True)``) for the next call.
    7. Return ``StepResult(loss, grad_norm, lr)`` as Python floats, ``lr`` being the learning
       rate this step used (read it before stepping the scheduler).
    """
    device_type = next(model.parameters()).device.type
    # 1. Normalize by the target tokens of the whole window, not of each micro-batch.
    n_tokens = sum(count_target_tokens(mb["labels"]) for mb in micro_batches)
    total_loss = 0.0
    for mb in micro_batches:
        # 2-3. One forward + backward at a time; gradients add up in ``.grad``.
        with autocast(cfg.precision, device_type):
            logits = model(input_ids=mb["input_ids"], attention_mask=mb["attention_mask"]).logits
        loss = completion_loss_sum(logits, mb["labels"]) / n_tokens
        torch.autograd.backward(scaler.scale(loss))  # Tensor.backward is untyped in the stubs
        total_loss += loss.item()

    # 4. Clip the true (unscaled) gradients.
    scaler.unscale_(optimizer)
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)

    # 5-6. One update, one schedule step, gradients cleared.
    lr = scheduler.get_last_lr()[0]
    scaler.step(optimizer)
    scaler.update()
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    return StepResult(loss=total_loss, grad_norm=float(grad_norm), lr=float(lr))


# --- 5. Checkpointing -------------------------------------------------------------------------


def save_checkpoint(
    output_dir: Path,
    step: int,
    model: Any,
    optimizer: torch.optim.Optimizer,
    scheduler: LambdaLR,
    scaler: torch.amp.GradScaler,
) -> Path:
    """Write ``output_dir/checkpoint-<step>/state.pt`` atomically (temp file, then rename).

    It holds everything a resumed run needs: weights, AdamW moments, scheduler position, the fp16
    loss scale, the torch RNG state and the step counter (which also locates the data stream).
    """
    path = output_dir / f"{CHECKPOINT_PREFIX}{step}" / "state.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "step": step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)
    return path


def latest_checkpoint(output_dir: Path) -> Path | None:
    """The ``state.pt`` of the highest-step checkpoint in ``output_dir``, if any."""
    found = [
        (int(d.name.removeprefix(CHECKPOINT_PREFIX)), d / "state.pt")
        for d in output_dir.glob(f"{CHECKPOINT_PREFIX}*")
        if d.name.removeprefix(CHECKPOINT_PREFIX).isdigit() and (d / "state.pt").exists()
    ]
    return max(found)[1] if found else None


def load_checkpoint(
    path: Path,
    model: Any,
    optimizer: torch.optim.Optimizer,
    scheduler: LambdaLR,
    scaler: torch.amp.GradScaler,
) -> int:
    """Restore every object saved by ``save_checkpoint`` in place; return the step reached."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    scaler.load_state_dict(state["scaler"])
    torch.set_rng_state(state["rng"])
    if state["cuda_rng"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    return int(state["step"])


# --- 6. The loop ------------------------------------------------------------------------------


def train(
    model: Any,
    dataset: ChatSFTDataset,
    cfg: TrainLoopConfig,
    output_dir: Path,
    *,
    pad_token_id: int,
    stop_after: int | None = None,
) -> list[dict[str, float]]:
    """Train ``model`` in place for ``cfg.max_steps`` optimizer steps, resuming if possible.

    If ``output_dir`` holds a checkpoint, training continues from it. Every step is appended to
    ``output_dir/train_log.jsonl``. ``stop_after`` ends this call after that many steps without a
    final checkpoint, which simulates a preempted session in tests. Returns this call's log rows.
    """
    set_seed(cfg.seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    scheduler = make_scheduler(optimizer, cfg)
    scaler = make_scaler(cfg.precision, device.type)

    step = 0
    checkpoint = latest_checkpoint(output_dir)
    if checkpoint is not None:
        step = load_checkpoint(checkpoint, model, optimizer, scheduler, scaler)

    stream = micro_batch_stream(
        len(dataset), cfg.batch_size, cfg.seed, start=step * cfg.grad_accum_steps
    )
    loader = DataLoader(
        dataset, batch_sampler=stream, collate_fn=partial(collate, pad_token_id=pad_token_id)
    )
    batches = iter(loader)

    history: list[dict[str, float]] = []
    with (output_dir / "train_log.jsonl").open("a", encoding="utf-8") as log:
        while step < cfg.max_steps and (stop_after is None or len(history) < stop_after):
            window = [
                {k: v.to(device) for k, v in next(batches).items()}
                for _ in range(cfg.grad_accum_steps)
            ]
            result = train_step(model, window, optimizer, scheduler, scaler, cfg)
            step += 1
            row = {"step": float(step), **asdict(result)}
            history.append(row)
            log.write(json.dumps(row) + "\n")
            if step % cfg.checkpoint_every == 0 or step == cfg.max_steps:
                save_checkpoint(output_dir, step, model, optimizer, scheduler, scaler)
    return history
