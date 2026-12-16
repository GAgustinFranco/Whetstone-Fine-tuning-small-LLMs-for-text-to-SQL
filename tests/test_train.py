"""LoRA training with PEFT + TRL on the tiny random model (CPU smoke tests)."""

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from whetstone.config import load_config
from whetstone.generate import generate, load_model
from whetstone.prompt import build_completion, build_prompt
from whetstone.train import CHECKPOINT_DIR, TrainRunConfig, TrainSettings, load_chat_records, train

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = [
    ("singer", "How many singers?", "SELECT COUNT ( * ) FROM singer"),
    ("singer", "Names of singers?", "SELECT name FROM singer"),
    ("singer", "Singers older than 20?", "SELECT name FROM singer WHERE age > 20"),
    ("singer", "Ages of singers?", "SELECT age FROM singer"),
]


def write_jsonl(path: Path) -> Path:
    with path.open("w", encoding="utf-8") as f:
        for db_id, question, sql in QUESTIONS:
            row = {
                "db_id": db_id,
                "question": question,
                "query": sql,
                "prompt": build_prompt("singer name age", question),
                "completion": build_completion(sql),
                "n_tokens": 30,
            }
            f.write(json.dumps(row) + "\n")
    return path


def tokenizer_of(path: Path) -> Any:
    # AutoTokenizer would rebuild the word-level tokenizer as a Qwen2 BPE one (see T07 tests).
    from transformers import PreTrainedTokenizerFast

    return PreTrainedTokenizerFast.from_pretrained(path)


def make_config(tiny_model: Path, tmp_path: Path, out: str) -> TrainRunConfig:
    data = write_jsonl(tmp_path / "train.jsonl")
    return TrainRunConfig.model_validate(
        {
            "run_name": "smoke",
            "seed": 0,
            "output_dir": tmp_path / out,
            "model": {"name": str(tiny_model), "max_seq_length": 256},
            "train": {
                "train_files": [data],
                "val_files": [data],
                "batch_size": 2,
                "grad_accum_steps": 2,
                "max_steps": 4,
                "learning_rate": 1e-2,
                "lora": {"r": 4, "alpha": 8, "dropout": 0.0},
                "precision": "no",
                "logging_steps": 1,
                "eval_steps": 2,
                "save_steps": 2,
            },
        }
    )


def losses(output_dir: Path) -> dict[int, float]:
    history = json.loads((output_dir / "train_metrics.json").read_text())["log_history"]
    return {row["step"]: row["loss"] for row in history if "loss" in row}


def test_shipped_configs_validate() -> None:
    lora = load_config(ROOT / "configs" / "lora.yaml", TrainRunConfig)
    qlora = load_config(ROOT / "configs" / "qlora.yaml", TrainRunConfig)
    assert (lora.train.method, qlora.train.method) == ("lora", "qlora")
    assert lora.train.precision == qlora.train.precision == "fp16"  # T4: no bf16


def test_qlora_rejects_fp32() -> None:
    with pytest.raises(ValidationError, match="qlora"):
        TrainSettings(method="qlora", precision="no")


def test_load_chat_records_keeps_only_messages(tmp_path: Path) -> None:
    records = load_chat_records([write_jsonl(tmp_path / "t.jsonl")])
    assert len(records) == len(QUESTIONS)
    assert set(records[0]) == {"prompt", "completion"}
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n")
    with pytest.raises(ValueError, match="no training records"):
        load_chat_records([empty])


def test_train_saves_adapter_and_logs(tiny_model: Path, tmp_path: Path) -> None:
    config = make_config(tiny_model, tmp_path, "run")
    adapter = train(config, tokenizer=tokenizer_of(tiny_model))

    assert adapter is not None
    assert (adapter / "adapter_config.json").is_file()
    assert (adapter / "adapter_model.safetensors").is_file()
    assert {p.name for p in (config.output_dir / CHECKPOINT_DIR).iterdir()} >= {
        "checkpoint-2",
        "checkpoint-4",
    }
    metrics = json.loads((config.output_dir / "train_metrics.json").read_text())
    assert metrics["global_step"] == 4
    assert 0 < metrics["trainable_params"] < metrics["total_params"]
    assert metrics["metadata"]["seed"] == 0
    assert any("eval_loss" in row for row in metrics["log_history"])
    log = (config.output_dir / "train_log.jsonl").read_text().splitlines()
    assert len([r for r in map(json.loads, log) if "loss" in r]) == 4

    # The saved adapter is what whetstone.predict evaluates: base model + adapter from its dir.
    model, tokenizer = load_model(str(adapter), "cpu")
    assert type(model).__name__.startswith("Peft") or hasattr(model, "peft_config")
    replies = generate(model, tokenizer, [build_prompt("singer", "How many?")], max_new_tokens=3)
    assert len(replies) == 1


def test_resume_matches_uninterrupted_run(tiny_model: Path, tmp_path: Path) -> None:
    full = make_config(tiny_model, tmp_path, "full")
    assert train(full, tokenizer=tokenizer_of(tiny_model)) is not None

    cut = make_config(tiny_model, tmp_path, "cut")
    assert train(cut, tokenizer=tokenizer_of(tiny_model), stop_after=2) is None
    assert not (cut.output_dir / "adapter").exists()
    assert train(cut, tokenizer=tokenizer_of(tiny_model)) is not None

    metrics = json.loads((cut.output_dir / "train_metrics.json").read_text())
    assert metrics["resumed_from"] == "checkpoint-2"
    assert metrics["global_step"] == 4
    assert sorted(losses(full.output_dir)) == [1, 2, 3, 4]
    assert losses(cut.output_dir) == pytest.approx(losses(full.output_dir), rel=1e-4)
