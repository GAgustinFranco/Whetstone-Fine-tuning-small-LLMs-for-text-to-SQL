"""T16 preference pairs and DPO on SYNTHETIC fixtures and the tiny random model (CPU only).

The databases, questions, "model replies" (a fake sampler) and pairs below are fabricated for
tests: none of these numbers are results.
"""

import json
import random
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from whetstone.config import load_config
from whetstone.preference import (
    DpoRunConfig,
    PairSettings,
    make_pair,
    run_pairs,
    sample_replies,
    train_dpo,
)
from whetstone.prompt import build_completion, build_prompt

ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC = "SYNTHETIC"
# (question, gold SQL) on the synthetic "singer" DB; the fake sampler mixes right and wrong SQL.
QUESTIONS = [
    (f"{SYNTHETIC} how many singers", "SELECT COUNT(*) FROM singer"),
    (f"{SYNTHETIC} names of singers", "SELECT name FROM singer"),
    (f"{SYNTHETIC} singers older than 20", "SELECT name FROM singer WHERE age > 20"),
    (f"{SYNTHETIC} ages of singers", "SELECT age FROM singer"),
    (f"{SYNTHETIC} oldest age", "SELECT MAX(age) FROM singer"),
]
WRONG_SQL = ["SELECT age FROM singer", "SELECT nme FROM singer", "SELECT 1"]


def tokenizer_of(path: Path) -> Any:
    from transformers import PreTrainedTokenizerFast

    return PreTrainedTokenizerFast.from_pretrained(path)


def make_db(database_dir: Path) -> None:
    path = database_dir / "singer" / "singer.sqlite"
    path.parent.mkdir(parents=True)
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE singer (name TEXT, age INTEGER)")
        conn.executemany("INSERT INTO singer VALUES (?, ?)", [("a", 19), ("b", 25), ("c", 31)])


def write_records(path: Path) -> Path:
    with path.open("w", encoding="utf-8") as f:
        for question, sql in QUESTIONS:
            row = {
                "db_id": "singer",
                "question": question,
                "query": sql,
                "prompt": build_prompt("singer(name, age)", question),
                "completion": build_completion(sql),
                "n_tokens": 30,
            }
            f.write(json.dumps(row) + "\n")
    return path


def make_config(tmp_path: Path, model: str = "unused", **dpo: Any) -> DpoRunConfig:
    make_db(tmp_path / "db")
    records = write_records(tmp_path / "train.jsonl")
    evals = tmp_path / "eval.json"
    evals.write_text(json.dumps([{"db_id": "concert", "question": "Eval question?"}]))
    return DpoRunConfig.model_validate(
        {
            "run_name": "dpo-smoke",
            "seed": 0,
            "output_dir": tmp_path / "out",
            "model": {"name": model, "max_seq_length": 256},
            "data": {"exclude_files": [evals]},
            "quarry": {"eval_files": []},
            "pairs": {
                "train_files": [records],
                "val_files": [records],
                "max_train_prompts": None,
                "num_samples": 3,
                "chunk_size": 2,
                "database_dir": tmp_path / "db",
                "output_dir": tmp_path / "pairs",
            },
            "dpo": dpo,
        }
    )


def fake_sampler(prompts: list[list[dict[str, str]]]) -> list[list[str]]:
    """Synthetic replies: per prompt, the gold SQL or wrong SQL, drawn with the seeded RNG."""
    out = []
    for p in prompts:
        question = p[-1]["content"].split("Question: ")[1]
        gold = dict(QUESTIONS)[question]
        out.append([f"```sql\n{random.choice([gold, *WRONG_SQL])};\n```" for _ in range(3)])
    return out


def test_shipped_config_validates() -> None:
    config = load_config(ROOT / "configs" / "dpo.yaml", DpoRunConfig)
    assert config.dpo.precision == "fp16" and config.dpo.sft_run == "lora-qwen05b"
    assert config.dpo.save_steps <= 50  # checkpoint well inside 30 min (RUNBOOK 3.8)
    assert all("eval" not in p.as_posix() for p in config.pairs.train_files)


def test_make_pair_needs_a_right_and_a_wrong_candidate() -> None:
    rng = random.Random(0)
    right = {"sql": "SELECT 1", "status": "match"}
    wrong = {"sql": "SELECT 2", "status": "invalid_sql"}
    empty = {"sql": "", "status": "missing"}
    assert make_pair([right, wrong], rng) == ("SELECT 1", "SELECT 2")
    assert make_pair([right, empty], rng) is None
    assert make_pair([wrong], rng) is None


def test_pairs_are_resumable_and_labelled_by_execution(tmp_path: Path) -> None:
    whole = make_config(tmp_path / "a")
    stats = run_pairs(whole, "train", sampler=fake_sampler)
    assert stats is not None and stats["n_prompts"] == len(QUESTIONS)
    assert stats["contamination_check"]["checked_records"] == len(QUESTIONS)

    split = make_config(tmp_path / "b")
    assert run_pairs(split, "train", sampler=fake_sampler, max_chunks=1) is None
    assert run_pairs(split, "train", sampler=fake_sampler) is not None
    a = (tmp_path / "a" / "pairs" / "train_pairs.jsonl").read_text()
    b = (tmp_path / "b" / "pairs" / "train_pairs.jsonl").read_text()
    assert a == b  # each chunk has its own seed

    pairs = [json.loads(line) for line in a.splitlines()]
    assert len(pairs) == stats["n_pairs"] == stats["outcomes"].get("pair", 0)
    for p in pairs:
        gold = dict(QUESTIONS)[p["question"]]
        assert p["chosen"] == build_completion(gold)  # no wrong SQL matches by chance here
        assert p["rejected"][0]["content"] != p["chosen"][0]["content"]
        assert p["rejected_status"] in ("mismatch", "invalid_sql")


def test_changed_settings_refuse_to_mix_candidates(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    run_pairs(config, "train", sampler=fake_sampler, max_chunks=1)
    other = config.model_copy(update={"pairs": config.pairs.model_copy(update={"top_p": 0.5})})
    with pytest.raises(ValueError, match="other settings"):
        run_pairs(other, "train", sampler=fake_sampler)


@pytest.mark.parametrize(
    ("db_id", "question"),
    [("singer", "Eval question?"), ("concert", f"{SYNTHETIC} something else")],
)
def test_eval_overlap_stops_the_run(tmp_path: Path, db_id: str, question: str) -> None:
    config = make_config(tmp_path)
    path = config.pairs.train_files[0]
    row = {
        "db_id": db_id,
        "question": question,
        "query": "SELECT 1",
        "prompt": build_prompt("s", question),
        "completion": build_completion("SELECT 1"),
    }
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="overlap the eval sets"):
        run_pairs(config, "train", sampler=fake_sampler)


def test_sample_replies_returns_num_samples_per_prompt(tiny_model: Path) -> None:
    from whetstone.generate import load_model

    model, _ = load_model(str(tiny_model), "cpu")
    tokenizer = tokenizer_of(tiny_model)
    tokenizer.padding_side = "left"
    s = PairSettings(num_samples=3, max_new_tokens=4, batch_size=2)
    prompts = [build_prompt("singer", q) for q, _ in QUESTIONS[:3]]
    replies = sample_replies(model, tokenizer, prompts, s)
    assert [len(r) for r in replies] == [3, 3, 3]


def _sft_adapter(tiny_model: Path, out: Path) -> Path:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    torch.manual_seed(0)  # LoRA A is randomly initialized: same SFT adapter in every run
    base = AutoModelForCausalLM.from_pretrained(str(tiny_model))
    lora = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    get_peft_model(base, lora).save_pretrained(str(out))
    return out


def _dpo_config(tmp_path: Path, tiny_model: Path) -> DpoRunConfig:
    adapter = _sft_adapter(tiny_model, tmp_path / "sft")
    config = make_config(
        tmp_path,
        str(tiny_model),
        sft_adapter=adapter,
        precision="no",
        max_steps=4,
        batch_size=2,
        grad_accum_steps=1,
        learning_rate=1e-2,
        logging_steps=1,
        eval_steps=2,
        save_steps=2,
    )
    for split in ("train", "val"):
        assert run_pairs(config, split, sampler=fake_sampler) is not None
    return config


def _losses(out: Path) -> dict[int, float]:
    history = json.loads((out / "train_metrics.json").read_text())["log_history"]
    return {row["step"]: row["loss"] for row in history if "loss" in row}


def test_dpo_trains_saves_adapter_and_resumes(tmp_path: Path, tiny_model: Path) -> None:
    whole = _dpo_config(tmp_path / "a", tiny_model)
    adapter = train_dpo(whole, tokenizer=tokenizer_of(tiny_model))
    assert adapter is not None and (adapter / "adapter_config.json").is_file()
    assert not (adapter / "ref").exists()  # only the trained policy, not TRL's reference copy
    metrics = json.loads((whole.output_dir / "train_metrics.json").read_text())
    assert metrics["global_step"] == 4 and metrics["settings"]["dpo"]["sft_run"] == "lora-qwen05b"
    assert metrics["n_train_pairs"] == metrics["pair_stats"]["train"]["n_pairs"] > 0
    assert any("eval_loss" in h for h in metrics["log_history"])

    split = _dpo_config(tmp_path / "b", tiny_model)
    assert train_dpo(split, tokenizer=tokenizer_of(tiny_model), stop_after=2) is None
    assert train_dpo(split, tokenizer=tokenizer_of(tiny_model)) is not None
    resumed = json.loads((split.output_dir / "train_metrics.json").read_text())
    assert resumed["resumed_from"] == "checkpoint-2"
    assert _losses(split.output_dir) == pytest.approx(_losses(whole.output_dir), rel=1e-4)
