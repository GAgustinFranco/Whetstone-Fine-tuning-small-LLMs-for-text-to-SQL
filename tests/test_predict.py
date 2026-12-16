"""Zero/few-shot prompts, demonstration selection and the predict CLI (tiny random model)."""

import json
import os
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from whetstone import evaluate
from whetstone.evaluate import EvalCase
from whetstone.predict import as_shot, main, postgres_schema, select_shots
from whetstone.prompt import (
    SYSTEM_PROMPT,
    build_completion,
    build_few_shot_prompt,
    build_prompt,
)

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "base.yaml"


def record(db_id: str, question: str, sql: str, n_tokens: int = 50) -> dict[str, Any]:
    """A training record in the T03/T04 JSONL format."""
    return {
        "db_id": db_id,
        "question": question,
        "query": sql,
        "prompt": build_prompt(f"CREATE TABLE {db_id} (x INT);", question),
        "completion": build_completion(sql),
        "n_tokens": n_tokens,
    }


TRAIN = [
    record("pets", "How many pets are there?", "SELECT COUNT(*) FROM pets"),
    record("pets", "List all pet names.", "SELECT name FROM pets"),
    record("cars", "What is the average horsepower?", "SELECT AVG(hp) FROM cars"),
    record("cars", "Show every car maker.", "SELECT maker FROM cars"),
    record("music", "Which album sold the most copies ever?", "SELECT 1", n_tokens=900),
]
CASES = [EvalCase("0", "concert", "How many singers do we have?", "SELECT COUNT(*) FROM singer")]


def test_zero_shot_is_few_shot_without_demonstrations() -> None:
    assert build_few_shot_prompt("S", "Q", []) == build_prompt("S", "Q")


def test_few_shot_inserts_demonstrations_as_chat_turns() -> None:
    messages = build_few_shot_prompt("S", "Q", [("u1", "sql1"), ("u2", "sql2")])
    assert [m["role"] for m in messages] == [
        "system",
        "user",
        "assistant",
        "user",
        "assistant",
        "user",
    ]
    assert messages[0]["content"] == SYSTEM_PROMPT
    assert [m["content"] for m in messages[1:5]] == ["u1", "sql1", "u2", "sql2"]
    assert messages[-1] == build_prompt("S", "Q")[-1]


def test_as_shot_reuses_the_training_format() -> None:
    user, sql = as_shot(TRAIN[0])
    assert user == TRAIN[0]["prompt"][-1]["content"]
    assert sql == "SELECT COUNT(*) FROM pets"


def test_select_shots_is_seeded_and_skips_long_records() -> None:
    def pick(seed: int) -> list[str]:
        shots = select_shots(TRAIN, CASES, k=2, seed=seed, max_tokens=512, fuzzy_threshold=0.8)
        return [r["question"] for r in shots]

    assert pick(1) == pick(1)
    assert pick(1) == [
        r["question"]
        for r in select_shots(
            list(reversed(TRAIN)), CASES, k=2, seed=1, max_tokens=512, fuzzy_threshold=0.8
        )
    ]
    assert all("album" not in q for s in range(10) for q in pick(s))
    assert len({tuple(pick(s)) for s in range(10)}) > 1
    assert select_shots(TRAIN, CASES, k=0, seed=1, max_tokens=512, fuzzy_threshold=0.8) == []


def test_select_shots_refuses_eval_leaks_and_small_pools() -> None:
    leaky = [record("concert", "How many singers do we have", "SELECT COUNT(*) FROM singer")]
    with pytest.raises(ValueError, match="matches an eval question"):
        select_shots(leaky, CASES, k=1, seed=0, max_tokens=512, fuzzy_threshold=0.8)
    with pytest.raises(ValueError, match="need 5"):
        select_shots(TRAIN, CASES, k=5, seed=0, max_tokens=512, fuzzy_threshold=0.8)


@pytest.fixture
def spider_like(tmp_path: Path) -> tuple[Path, Path]:
    """A two-database Spider-format eval set with SQLite files."""
    db_dir = tmp_path / "database"
    dbs: list[tuple[str, str, list[tuple[Any, ...]]]] = [
        ("concert", "CREATE TABLE singer (name TEXT, age INT)", [("A", 30), ("B", 18)]),
        ("zoo", "CREATE TABLE animal (species TEXT)", [("cat",)]),
    ]
    for db_id, ddl, rows in dbs:
        (db_dir / db_id).mkdir(parents=True)
        conn = sqlite3.connect(db_dir / db_id / f"{db_id}.sqlite")
        conn.execute(ddl)
        marks = ",".join("?" * len(rows[0]))
        conn.executemany(f"INSERT INTO {ddl.split()[2]} VALUES ({marks})", rows)
        conn.commit()
        conn.close()
    eval_file = tmp_path / "dev.json"
    items = [
        {
            "db_id": "concert",
            "question": "How many singers?",
            "query": "SELECT COUNT(*) FROM singer",
        },
        {"db_id": "zoo", "question": "List all species.", "query": "SELECT species FROM animal"},
        {
            "db_id": "concert",
            "question": "Singers older than 20?",
            "query": "SELECT name FROM singer WHERE age > 20",
        },
    ]
    eval_file.write_text(json.dumps(items), encoding="utf-8")
    return eval_file, db_dir


def test_cli_few_shot_end_to_end(
    spider_like: tuple[Path, Path], tiny_model: Path, tmp_path: Path
) -> None:
    eval_file, db_dir = spider_like
    shot_file = tmp_path / "train.jsonl"
    shot_file.write_text("".join(json.dumps(r) + "\n" for r in TRAIN), encoding="utf-8")
    out = tmp_path / "preds" / "few_shot_seed1.jsonl"
    argv = [
        "--config", str(CONFIG), "--model", str(tiny_model), "--engine", "sqlite",
        "--eval-file", str(eval_file), "--database-dir", str(db_dir),
        "--shots", "2", "--shot-file", str(shot_file), "--seed", "1",
        "--batch-size", "2", "--max-new-tokens", "4", "--device", "cpu", "--out", str(out),
    ]  # fmt: skip
    main(argv)

    lines = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [line["id"] for line in lines] == ["0", "1", "2"]  # Spider ids = list index
    assert all(set(line) == {"id", "sql"} and isinstance(line["sql"], str) for line in lines)
    meta = json.loads((out.parent / "few_shot_seed1.meta.json").read_text(encoding="utf-8"))
    assert meta["metadata"]["seed"] == 1
    assert meta["settings"]["shots"] == 2
    assert len(meta["shots"]) == 2
    assert all("album" not in s["question"] for s in meta["shots"])
    assert [r["id"] for r in meta["replies"]] == ["0", "1", "2"]

    # Same greedy model + same seed -> identical predictions.
    out2 = out.with_name("again.jsonl")
    main([*argv[:-1], str(out2)])
    assert out2.read_text(encoding="utf-8") == out.read_text(encoding="utf-8")

    # The T05 harness reads the file as is (scores are meaningless for a random model).
    result_path = tmp_path / "eval.json"
    evaluate.main(
        ["--engine", "sqlite", "--eval-file", str(eval_file), "--database-dir", str(db_dir),
         "--run", "1", str(out), "--out", str(result_path)]
    )  # fmt: skip
    result = json.loads(result_path.read_text(encoding="utf-8"))
    assert result["n_items"] == 3
    assert result["runs"][0]["n_gold_errors"] == 0


def test_cli_requires_shot_file_for_few_shot(spider_like: tuple[Path, Path]) -> None:
    eval_file, db_dir = spider_like
    with pytest.raises(SystemExit):
        main(["--config", str(CONFIG), "--engine", "sqlite", "--eval-file", str(eval_file),
              "--database-dir", str(db_dir), "--shots", "3", "--out", "x.jsonl"])  # fmt: skip


@pytest.mark.skipif(
    not os.environ.get("WHETSTONE_TEST_DB_URL"), reason="set WHETSTONE_TEST_DB_URL (seeded DB)"
)
def test_postgres_schema_lists_quarry_tables() -> None:
    schema = postgres_schema(os.environ["WHETSTONE_TEST_DB_URL"])
    assert schema.startswith("CREATE TABLE categories (")
    assert "CREATE TABLE shipments (" in schema
