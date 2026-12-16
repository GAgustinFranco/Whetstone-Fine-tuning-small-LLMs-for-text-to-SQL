"""The hand-written training loop (T07) on a tiny random Qwen2 model, CPU only.

Tests marked "needs train_step" fail with NotImplementedError until the maintainer implements
``whetstone.train_loop.train_step``; the others check the scaffold.
"""

import copy
import itertools
import json
from pathlib import Path
from typing import Any

import pytest
import torch
from torch.optim.lr_scheduler import LambdaLR

from whetstone import train_loop as tl
from whetstone.prompt import build_completion, build_prompt

SCHEMA = "CREATE TABLE singer (name TEXT, age INT);"
SQLS = [
    "SELECT name FROM singer",
    "SELECT COUNT ( * ) FROM singer WHERE age > 20",
    "SELECT name FROM singer WHERE age > 20",
    "SELECT COUNT ( * ) FROM singer",
]


def record(sql: str, question: str = "Which singers?") -> dict[str, Any]:
    return {"prompt": build_prompt(SCHEMA, question), "completion": build_completion(sql)}


def load_tokenizer(path: Path) -> Any:
    # The saved word-level tokenizer as is: AutoTokenizer would rebuild it as a Qwen2 BPE
    # tokenizer (from config.json's model type) without merges, dropping most words.
    from transformers import PreTrainedTokenizerFast

    return PreTrainedTokenizerFast.from_pretrained(path)


def load_model(path: Path) -> Any:
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)


@pytest.fixture
def model_and_tokenizer(tiny_model: Path) -> tuple[Any, Any]:
    return load_model(tiny_model), load_tokenizer(tiny_model)


def batch_of(tokenizer: Any, sqls: list[str]) -> tl.Batch:
    examples = [tl.encode_example(tokenizer, **record(s), max_length=512) for s in sqls]
    return tl.collate(examples, tokenizer.pad_token_id)


def constant_scheduler(optimizer: torch.optim.Optimizer) -> LambdaLR:
    return LambdaLR(optimizer, lambda _: 1.0)


# --- Masking ----------------------------------------------------------------------------------


def test_encode_masks_prompt_and_keeps_completion(model_and_tokenizer: tuple[Any, Any]) -> None:
    _, tokenizer = model_and_tokenizer
    rec = record(SQLS[1])
    example = tl.encode_example(tokenizer, rec["prompt"], rec["completion"], max_length=512)
    prompt_text = tokenizer.apply_chat_template(
        rec["prompt"], tokenize=False, add_generation_prompt=True
    )
    n_prompt = len(tokenizer(prompt_text, add_special_tokens=False)["input_ids"])

    ids, labels = example["input_ids"], example["labels"]
    assert len(ids) == len(labels)
    assert labels[:n_prompt] == [tl.IGNORE_INDEX] * n_prompt
    assert labels[n_prompt:] == ids[n_prompt:]  # completion tokens are their own targets
    assert tokenizer.decode(ids[n_prompt:]).startswith(SQLS[1])  # then the end-of-turn marker


def test_dataset_truncates_and_skips_unsupervised_records(
    model_and_tokenizer: tuple[Any, Any],
) -> None:
    _, tokenizer = model_and_tokenizer
    full = tl.encode_example(tokenizer, **record(SQLS[0]), max_length=512)
    n_prompt = full["labels"].count(tl.IGNORE_INDEX)

    cut = tl.encode_example(tokenizer, **record(SQLS[0]), max_length=n_prompt + 2)
    assert len(cut["input_ids"]) == n_prompt + 2
    assert cut["labels"][-2:] == full["labels"][n_prompt : n_prompt + 2]

    dataset = tl.ChatSFTDataset([record(SQLS[0]), record(SQLS[1])], tokenizer, n_prompt)
    assert (len(dataset), dataset.skipped) == (0, 2)  # only prompt tokens fit: nothing to learn
    dataset = tl.ChatSFTDataset([record(SQLS[0]), record(SQLS[1])], tokenizer, 512)
    assert (len(dataset), dataset.skipped) == (2, 0)


def test_collate_right_pads_with_masked_labels() -> None:
    examples = [
        {"input_ids": [5, 6, 7], "labels": [-100, 6, 7]},
        {"input_ids": [8], "labels": [8]},
    ]
    batch = tl.collate(examples, pad_token_id=1)
    assert batch["input_ids"].tolist() == [[5, 6, 7], [8, 1, 1]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]
    assert batch["labels"].tolist() == [[-100, 6, 7], [8, -100, -100]]


def test_completion_loss_ignores_masked_positions() -> None:
    torch.manual_seed(0)
    logits = torch.randn(1, 4, 10)
    labels = torch.tensor([[-100, -100, 3, 4]])  # positions 1 and 2 predict tokens 3 and 4
    expected = torch.nn.functional.cross_entropy(
        logits[0, 1:3], torch.tensor([3, 4]), reduction="sum"
    )
    torch.testing.assert_close(tl.completion_loss_sum(logits, labels), expected)
    assert tl.count_target_tokens(labels) == 2

    changed = logits.clone()
    changed[0, 0] += 5.0  # predicts a masked label: no effect
    changed[0, 3] += 5.0  # last position predicts nothing: no effect
    torch.testing.assert_close(tl.completion_loss_sum(changed, labels), expected)


# --- Scaffold: schedule, data order, checkpoint -------------------------------------------------


def test_lr_schedule_warms_up_then_decays_to_zero() -> None:
    values = [tl.lr_lambda(s, warmup_steps=3, max_steps=10) for s in range(11)]
    assert values[:3] == pytest.approx([0.25, 0.5, 0.75])
    assert values[3] == pytest.approx(1.0)
    assert all(a >= b for a, b in itertools.pairwise(values[3:]))
    assert values[10] == pytest.approx(0.0)


def test_micro_batch_stream_is_seeded_and_resumable() -> None:
    def take(start: int, n: int) -> list[list[int]]:
        stream = tl.micro_batch_stream(5, 2, seed=7, start=start)
        return [next(stream) for _ in range(n)]

    run = take(0, 9)  # 3 micro-batches per epoch, 3 epochs
    assert sorted(i for b in run[:3] for i in b) == [0, 1, 2, 3, 4]
    assert run[:3] != run[3:6]  # reshuffled every epoch
    assert take(0, 9) == run
    assert take(4, 5) == run[4:]  # resume mid-epoch


def test_checkpoint_roundtrip(tmp_path: Path, model_and_tokenizer: tuple[Any, Any]) -> None:
    model, _ = model_and_tokenizer
    cfg = tl.TrainLoopConfig(max_steps=10, warmup_steps=2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
    scheduler = tl.make_scheduler(optimizer, cfg)
    scaler = tl.make_scaler("no", "cpu")
    optimizer.step()  # no gradients: a no-op, but keeps the optimizer-then-scheduler order
    scheduler.step()
    tl.save_checkpoint(tmp_path, 3, model, optimizer, scheduler, scaler)
    tl.save_checkpoint(tmp_path, 12, model, optimizer, scheduler, scaler)
    (tmp_path / "checkpoint-99").mkdir()  # incomplete: no state.pt
    latest = tl.latest_checkpoint(tmp_path)
    assert latest == tmp_path / "checkpoint-12" / "state.pt"

    other = copy.deepcopy(model)
    with torch.no_grad():
        for p in other.parameters():
            p.add_(1.0)
    opt2 = torch.optim.AdamW(other.parameters(), lr=cfg.learning_rate)
    sched2 = tl.make_scheduler(opt2, cfg)
    assert tl.load_checkpoint(latest, other, opt2, sched2, tl.make_scaler("no", "cpu")) == 12
    for a, b in zip(model.parameters(), other.parameters(), strict=True):
        torch.testing.assert_close(a, b)
    assert sched2.last_epoch == scheduler.last_epoch == 1


# --- Needs train_step ---------------------------------------------------------------------------


def test_gradient_accumulation_matches_full_batch(model_and_tokenizer: tuple[Any, Any]) -> None:
    """Needs train_step. Two micro-batches of one example == one batch of both examples.

    The two examples have different numbers of target tokens, so averaging per-micro-batch means
    gives different gradients. Plain SGD makes the update proportional to the gradient, so equal
    parameters after the step mean equal accumulated gradients.
    """
    model, tokenizer = model_and_tokenizer
    full_model, accum_model = copy.deepcopy(model), copy.deepcopy(model)
    pair = [SQLS[0], SQLS[1]]

    results = []
    for m, batches, n_micro in [
        (full_model, [batch_of(tokenizer, pair)], 1),
        (accum_model, [batch_of(tokenizer, [s]) for s in pair], 2),
    ]:
        cfg = tl.TrainLoopConfig(grad_accum_steps=n_micro, max_grad_norm=1e9)
        optimizer = torch.optim.SGD(m.parameters(), lr=1.0)
        m.train()
        results.append(
            tl.train_step(
                m,
                batches,
                optimizer,
                constant_scheduler(optimizer),
                tl.make_scaler("no", "cpu"),
                cfg,
            )
        )

    full, accumulated = results
    assert accumulated.loss == pytest.approx(full.loss, rel=1e-5)
    assert accumulated.grad_norm == pytest.approx(full.grad_norm, rel=1e-4)
    for a, b in zip(full_model.parameters(), accum_model.parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("precision", ["no", "bf16"])
def test_train_step_contract(model_and_tokenizer: tuple[Any, Any], precision: tl.Precision) -> None:
    """Needs train_step. One optimizer + scheduler step, clipping, zeroed grads, reported values."""
    model, tokenizer = model_and_tokenizer
    model.train()
    cfg = tl.TrainLoopConfig(max_steps=10, warmup_steps=2, max_grad_norm=1e-3, precision=precision)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
    scheduler = tl.make_scheduler(optimizer, cfg)
    first_lr = scheduler.get_last_lr()[0]
    before = [p.detach().clone() for p in model.parameters()]

    result = tl.train_step(
        model,
        [batch_of(tokenizer, SQLS[:2])],
        optimizer,
        scheduler,
        tl.make_scaler(precision, "cpu"),
        cfg,
    )

    assert isinstance(result.loss, float) and result.loss > 0
    assert isinstance(result.grad_norm, float) and result.grad_norm > cfg.max_grad_norm
    assert result.lr == pytest.approx(first_lr)
    assert scheduler.last_epoch == 1
    assert scheduler.get_last_lr()[0] == pytest.approx(cfg.learning_rate * tl.lr_lambda(1, 2, 10))
    assert all(optimizer.state[p]["step"] == 1 for p in model.parameters())
    assert all(p.grad is None or not p.grad.any() for p in model.parameters())
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters(), strict=True))


def test_training_overfits_a_tiny_dataset(
    tmp_path: Path, model_and_tokenizer: tuple[Any, Any]
) -> None:
    """Needs train_step. Sanity check: the loss falls when memorizing two examples."""
    model, tokenizer = model_and_tokenizer
    dataset = tl.ChatSFTDataset([record(s) for s in SQLS[:2]], tokenizer, 512)
    cfg = tl.TrainLoopConfig(
        learning_rate=1e-2, batch_size=2, max_steps=40, warmup_steps=4, checkpoint_every=100
    )
    history = tl.train(model, dataset, cfg, tmp_path, pad_token_id=tokenizer.pad_token_id)
    assert len(history) == 40
    assert history[-1]["loss"] < 0.5 * history[0]["loss"]


def test_resume_matches_uninterrupted_run(tmp_path: Path, tiny_model: Path) -> None:
    """Needs train_step. Interrupt after step 3 (last checkpoint at step 2), resume, compare."""
    tokenizer = load_tokenizer(tiny_model)
    dataset = tl.ChatSFTDataset([record(s) for s in SQLS], tokenizer, 512)
    cfg = tl.TrainLoopConfig(
        learning_rate=1e-2, batch_size=1, grad_accum_steps=2, max_steps=5, warmup_steps=1,
        checkpoint_every=2,
    )  # fmt: skip

    def fresh() -> Any:
        return load_model(tiny_model)

    pad = tokenizer.pad_token_id
    straight = fresh()
    full = tl.train(straight, dataset, cfg, tmp_path / "a", pad_token_id=pad)
    tl.train(fresh(), dataset, cfg, tmp_path / "b", pad_token_id=pad, stop_after=3)
    resumed = fresh()  # new process after preemption: weights come from the checkpoint
    rest = tl.train(resumed, dataset, cfg, tmp_path / "b", pad_token_id=pad)

    assert [r["step"] for r in rest] == [3, 4, 5]
    for got, want in zip(rest, full[2:], strict=True):
        assert got == pytest.approx(want, rel=1e-5)
    for a, b in zip(straight.parameters(), resumed.parameters(), strict=True):
        torch.testing.assert_close(a, b)
    log = (tmp_path / "b" / "train_log.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["step"] for line in log] == [1, 2, 3, 3, 4, 5]  # step 3 redone
