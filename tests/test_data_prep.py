import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest
import yaml

from whetstone.config import RunConfig
from whetstone.contamination import normalize_question
from whetstone.data_prep import (
    length_stats,
    main,
    make_token_counter,
    normalize_sql,
    run_pipeline,
)
from whetstone.prompt import Message

EXACT_EVAL = "What is the average age of all singers?"
FUZZY_EVAL = "Show the names of singers whose age is above the average age"
CHAT_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
)


def count_words(messages: list[Message]) -> int:
    return sum(len(m["content"].split()) for m in messages)


def _make_db(path: Path) -> None:
    path.parent.mkdir(parents=True)
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE singer (id INTEGER PRIMARY KEY, name TEXT, age INTEGER)")
    conn.close()


def _ex(db: str, question: str, query: str = "SELECT count(*) FROM singer;") -> dict[str, str]:
    return {"db_id": db, "question": question, "query": query}


@pytest.fixture
def spider(tmp_path: Path) -> Path:
    """Tiny Spider-shaped dataset: 11 databases, one duplicate, contaminated and long examples."""
    root = tmp_path / "spider_data"
    train = [_ex(f"db{i}", f"List the name of singer number {j} in database {i}") for i in range(10)
             for j in range(3)]  # fmt: skip
    train.append(_ex("db3", "  what is the AVERAGE   age of all singers "))  # exact
    train.append(_ex("db4", "Show the names of all singers whose age is above the average age"))
    train.append(_ex("db5", "word " * 200))  # too long
    others = [_ex("db10", f"Count singers older than {j}") for j in range(3)]
    others.append(_ex("db0", "list the name of singer number 0 in database 0"))  # duplicate
    root.mkdir()
    (root / "train_spider.json").write_text(json.dumps(train), encoding="utf-8")
    (root / "train_others.json").write_text(json.dumps(others), encoding="utf-8")
    for db in {e["db_id"] for e in train + others}:
        _make_db(root / "database" / db / f"{db}.sqlite")
    dev = [
        {"db_id": "dev_db", "question": EXACT_EVAL},
        {"db_id": "dev_db", "question": FUZZY_EVAL},
        {"db_id": "db9", "question": "An unrelated evaluation question on db9"},
    ]
    (root / "dev.json").write_text(json.dumps(dev), encoding="utf-8")
    return root


def _config(spider: Path, out: Path, **overrides: Any) -> RunConfig:
    raw: dict[str, Any] = {
        "run_name": "t03-test",
        "seed": 7,
        "model": {"name": "unused/tokenizer", "max_seq_length": 150},
        "split": {"train": 0.8, "val": 0.2, "test": 0.0},
        "data": {
            "spider_dir": str(spider),
            "exclude_files": [str(spider / "dev.json")],
            "output_dir": str(out),
        },
    }
    raw.update(overrides)
    return RunConfig.model_validate(raw)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_pipeline_counts_and_outputs(spider: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    stats = run_pipeline(_config(spider, out), count_words)
    assert stats["counts"] == {
        "raw": 37,
        "removed_duplicates": 1,
        "removed_eval_database": 3,
        "removed_contaminated_exact": 1,
        "removed_contaminated_fuzzy": 1,
        "removed_too_long": 1,
        "kept": 30,
    }
    assert sorted(p.name for p in out.iterdir()) == [
        "contaminated.jsonl",
        "stats.json",
        "train.jsonl",
        "val.jsonl",
    ]
    saved = json.loads((out / "stats.json").read_text(encoding="utf-8"))
    assert saved["metadata"]["seed"] == 7
    assert saved["splits"]["train"]["databases"] == 8
    assert saved["splits"]["val"]["databases"] == 2
    assert sum(s["examples"] for s in saved["splits"].values()) == 30
    assert saved["splits"]["train"]["tokens"]["max"] <= 150


def test_no_database_in_two_splits(spider: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    run_pipeline(_config(spider, out), count_words)
    train_dbs = {r["db_id"] for r in _read_jsonl(out / "train.jsonl")}
    val_dbs = {r["db_id"] for r in _read_jsonl(out / "val.jsonl")}
    assert train_dbs and val_dbs
    assert not train_dbs & val_dbs


def test_contaminated_questions_and_eval_databases_are_removed(
    spider: Path, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    run_pipeline(_config(spider, out), count_words)
    rows = _read_jsonl(out / "train.jsonl") + _read_jsonl(out / "val.jsonl")
    questions = {normalize_question(r["question"]) for r in rows}
    assert normalize_question(EXACT_EVAL) not in questions
    assert not any("whose age is above" in q for q in questions)
    assert "db9" not in {r["db_id"] for r in rows}
    removed = _read_jsonl(out / "contaminated.jsonl")
    assert sorted(r["match"] for r in removed) == ["exact", "fuzzy"]


def test_record_format(spider: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    run_pipeline(_config(spider, out), count_words)
    record = _read_jsonl(out / "train.jsonl")[0]
    assert [m["role"] for m in record["prompt"]] == ["system", "user"]
    assert "CREATE TABLE singer" in record["prompt"][1]["content"]
    assert record["question"] in record["prompt"][1]["content"]
    assert record["completion"] == [{"role": "assistant", "content": "SELECT count(*) FROM singer"}]
    assert record["n_tokens"] == count_words(record["prompt"] + record["completion"])


def test_same_seed_gives_identical_files(spider: Path, tmp_path: Path) -> None:
    run_pipeline(_config(spider, tmp_path / "a"), count_words)
    run_pipeline(_config(spider, tmp_path / "b"), count_words)
    for name in ("train.jsonl", "val.jsonl"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()


def test_missing_database_is_an_error(spider: Path, tmp_path: Path) -> None:
    (spider / "database" / "db0" / "db0.sqlite").unlink()
    with pytest.raises(FileNotFoundError, match="db0"):
        run_pipeline(_config(spider, tmp_path / "out"), count_words)


def test_normalize_sql() -> None:
    assert normalize_sql("SELECT  *\n FROM t ;; ") == "SELECT * FROM t"


def test_length_stats() -> None:
    assert length_stats([]) == {"min": None, "mean": None, "p50": None, "p95": None, "max": None}
    stats = length_stats(list(range(1, 101)))
    assert stats == {"min": 1, "mean": 50.5, "p50": 50, "p95": 95, "max": 100}


def _offline_tokenizer() -> Any:
    """A word-level tokenizer with a ChatML-style template, built without network access."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(  # type: ignore[no-untyped-call]
        tokenizer_object=backend, unk_token="[UNK]"
    )
    tokenizer.chat_template = CHAT_TEMPLATE
    return tokenizer


def test_token_counter_applies_chat_template() -> None:
    count = make_token_counter(_offline_tokenizer())
    # "<|im_start|>user\nhello world<|im_end|>\n" -> <| im_start |> user hello world <| im_end |>
    assert count([{"role": "user", "content": "hello world"}]) == 9


def test_cli_end_to_end(spider: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    tok_dir = tmp_path / "tokenizer"
    _offline_tokenizer().save_pretrained(tok_dir)
    out = tmp_path / "out"
    config = _config(spider, out, model={"name": "unused/tokenizer", "max_seq_length": 400})
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config.model_dump(mode="json")), encoding="utf-8")
    main(["--config", str(config_path), "--tokenizer", str(tok_dir)])
    assert (out / "train.jsonl").is_file()
    assert '"kept"' in capsys.readouterr().out
