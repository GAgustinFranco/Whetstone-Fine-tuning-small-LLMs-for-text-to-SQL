"""End-to-end evaluation with a fake model: SQLite fixtures offline; PostgreSQL only when
WHETSTONE_TEST_DB_URL points at the seeded demo DB."""

import json
import os
import sqlite3
from pathlib import Path

import pytest

from whetstone.evaluate import (
    EvalCase,
    EvalResult,
    EvalSettings,
    PostgresExecutor,
    Run,
    SqliteExecutor,
    bootstrap_ci,
    evaluate,
    load_eval_cases,
    load_predictions,
    main,
)

EXTERNAL = Path(__file__).resolve().parents[1] / "data" / "external" / "quarry"
DB_URL = os.environ.get("WHETSTONE_TEST_DB_URL")
needs_db = pytest.mark.skipif(not DB_URL, reason="WHETSTONE_TEST_DB_URL not set")

SPIDER_DEV = [
    {"db_id": "shop", "question": "How many items?", "query": "SELECT count(*) FROM items"},
    {"db_id": "shop", "question": "Item names?", "query": "SELECT name FROM items"},
    {
        "db_id": "shop",
        "question": "Names by price?",
        "query": "SELECT name, price FROM items ORDER BY price DESC",
    },
    {"db_id": "zoo", "question": "Animals?", "query": "SELECT name FROM animals"},
    {"db_id": "shop", "question": "Broken gold?", "query": "SELECT nope FROM items"},
]


def make_db(root: Path, db_id: str, ddl: str, rows: str) -> None:
    (root / db_id).mkdir(parents=True)
    with sqlite3.connect(root / db_id / f"{db_id}.sqlite") as conn:
        conn.executescript(ddl + rows)
    conn.close()


@pytest.fixture
def spider(tmp_path: Path) -> tuple[Path, Path]:
    db_dir = tmp_path / "database"
    make_db(
        db_dir,
        "shop",
        "CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT, price REAL);",
        "INSERT INTO items VALUES (1, 'pen', 1.5), (2, 'book', 12.0), (3, 'bag', 30.25);",
    )
    make_db(
        db_dir,
        "zoo",
        "CREATE TABLE animals (name TEXT);",
        "INSERT INTO animals VALUES ('cat'), ('dog');",
    )
    eval_file = tmp_path / "dev.json"
    eval_file.write_text(json.dumps(SPIDER_DEV), encoding="utf-8")
    return eval_file, db_dir


def fake_model(cases: list[EvalCase], seed: int) -> dict[str, str]:
    """Deterministic stand-in for a model: right, alias/reordered, wrong, invalid or silent."""
    answers = {
        "0": "SELECT count(id) AS n FROM items;",  # alias: match
        "1": "SELECT name FROM items ORDER BY id DESC",  # order ignored: match
        "2": "SELECT price, name FROM items ORDER BY price ASC",  # wrong order: mismatch
        "3": "SELECT nme FROM animals" if seed == 1 else "SELECT name FROM animals",
    }
    return {c.id: answers[c.id] for c in cases if c.id in answers}


def settings(path: Path, engine: str = "sqlite") -> EvalSettings:
    return EvalSettings.model_validate(
        {"eval_file": path.as_posix(), "engine": engine, "bootstrap_samples": 200}
    )


def test_load_spider_cases_sets_ids_and_order_flag(spider: tuple[Path, Path]) -> None:
    cases = load_eval_cases(spider[0])
    assert [c.id for c in cases] == ["0", "1", "2", "3", "4"]
    assert [c.order_matters for c in cases] == [False, False, True, False, False]
    assert cases[0].difficulty == "unknown" and cases[3].db_id == "zoo"


def test_load_quarry_cases_keep_metadata() -> None:
    cases = load_eval_cases(EXTERNAL / "text_to_sql_gold.json")
    assert len(cases) == 100 and cases[0].id == "q001"
    assert cases[0].difficulty == "easy" and cases[0].category == "aggregation"
    assert any(c.order_matters for c in cases)


def test_duplicate_ids_rejected(tmp_path: Path) -> None:
    path = tmp_path / "e.json"
    item = {"id": "a", "question": "q", "sql": "SELECT 1"}
    path.write_text(json.dumps([item, item]), encoding="utf-8")
    with pytest.raises(ValueError, match="unique"):
        load_eval_cases(path)


def test_load_predictions(tmp_path: Path) -> None:
    path = tmp_path / "p.jsonl"
    path.write_text('{"id": "0", "sql": "SELECT 1"}\n\n{"id": "1", "sql": ""}\n', "utf-8")
    assert load_predictions(path) == {"0": "SELECT 1", "1": ""}
    path.write_text('{"id": "0", "sql": "a"}\n{"id": "0", "sql": "b"}\n', "utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_predictions(path)


def test_bootstrap_ci_is_reproducible_and_bounded() -> None:
    values = [1.0] * 7 + [0.0] * 3
    ci = bootstrap_ci(values, samples=500, confidence=0.95, seed=3)
    assert ci == bootstrap_ci(values, samples=500, confidence=0.95, seed=3)
    assert ci is not None and 0.0 <= ci[0] <= 0.7 <= ci[1] <= 1.0
    assert bootstrap_ci([1.0] * 5, samples=50, confidence=0.9, seed=0) == (1.0, 1.0)
    assert bootstrap_ci([], samples=50, confidence=0.9, seed=0) is None


def test_end_to_end_sqlite_with_fake_model(spider: tuple[Path, Path]) -> None:
    eval_file, db_dir = spider
    cases = load_eval_cases(eval_file)
    runs = [Run(seed, fake_model(cases, seed)) for seed in (1, 2)]
    executor = SqliteExecutor(db_dir, timeout_s=5)
    try:
        result = evaluate(cases, runs, executor, settings(eval_file))
    finally:
        executor.close()

    r1, r2 = result.runs
    assert [i.status for i in r1.items] == [
        "match",
        "match",
        "mismatch",
        "invalid_sql",
        "gold_error",
    ]
    assert r1.items[2].reason == "same rows, different order"
    assert r2.items[3].status == "match"
    assert r1.n_scored == 4 and r1.n_gold_errors == 1
    assert r1.execution_accuracy.value == 0.5 and r2.execution_accuracy.value == 0.75
    assert r1.valid_sql_rate.value == 0.75 and r2.valid_sql_rate.value == 1.0
    assert r1.by_difficulty["unknown"].n == 4

    agg = result.aggregate
    assert agg.seeds == [1, 2]
    assert agg.execution_accuracy is not None
    assert agg.execution_accuracy.mean == pytest.approx(0.625)
    assert agg.execution_accuracy.min == 0.5 and agg.execution_accuracy.max == 0.75
    assert agg.execution_accuracy.std == pytest.approx(0.1767767, abs=1e-6)
    assert agg.execution_accuracy.ci_low <= 0.625 <= agg.execution_accuracy.ci_high


def test_missing_prediction_and_extra_rows(spider: tuple[Path, Path]) -> None:
    eval_file, db_dir = spider
    cases = load_eval_cases(eval_file)[:2]
    preds = {"1": "SELECT a.name FROM items AS a, items AS b"}  # 9 rows vs 3: cut after 4
    executor = SqliteExecutor(db_dir, timeout_s=5)
    try:
        result = evaluate(cases, [Run(0, preds)], executor, settings(eval_file))
    finally:
        executor.close()
    first, second = result.runs[0].items
    assert first.status == "missing"
    assert second.status == "mismatch" and second.reason == "more rows than gold (3)"


def test_sqlite_is_read_only_and_one_statement(spider: tuple[Path, Path]) -> None:
    _, db_dir = spider
    executor = SqliteExecutor(db_dir, timeout_s=5)
    try:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            executor.run("DELETE FROM items", "shop")
        with pytest.raises(sqlite3.ProgrammingError):
            executor.run("SELECT 1; SELECT 2", "shop")
        assert len(executor.run("SELECT * FROM items", "shop").rows) == 3
    finally:
        executor.close()


def test_sqlite_timeout_interrupts(spider: tuple[Path, Path]) -> None:
    _, db_dir = spider
    executor = SqliteExecutor(db_dir, timeout_s=0.05)
    endless = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT max(x) FROM c"
    try:
        with pytest.raises(sqlite3.OperationalError, match="interrupted"):
            executor.run(endless, "shop")
    finally:
        executor.close()


def test_cli_writes_stable_json(spider: tuple[Path, Path], tmp_path: Path) -> None:
    eval_file, db_dir = spider
    cases = load_eval_cases(eval_file)
    pred_files = []
    for seed in (1, 2):
        path = tmp_path / f"preds_{seed}.jsonl"
        lines = [json.dumps({"id": k, "sql": v}) for k, v in fake_model(cases, seed).items()]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        pred_files.append(path)
    out = tmp_path / "eval.json"
    main(
        [
            "--eval-file",
            str(eval_file),
            "--engine",
            "sqlite",
            "--database-dir",
            str(db_dir),
            "--run",
            "1",
            str(pred_files[0]),
            "--run",
            "2",
            str(pred_files[1]),
            "--out",
            str(out),
            "--bootstrap-samples",
            "100",
        ]
    )
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert list(payload) == [
        "metadata",
        "schema_version",
        "settings",
        "n_items",
        "runs",
        "aggregate",
    ]
    assert payload["schema_version"] == 1 and payload["n_items"] == 5
    assert payload["metadata"]["seed"] == 0
    assert set(payload["runs"][0]) == {
        "seed",
        "source",
        "n_scored",
        "n_gold_errors",
        "execution_accuracy",
        "valid_sql_rate",
        "by_difficulty",
        "by_category",
        "items",
    }
    payload.pop("metadata")
    assert EvalResult.model_validate(payload).runs[1].execution_accuracy.value == 0.75


@needs_db
def test_end_to_end_postgres_with_fake_model() -> None:
    assert DB_URL is not None
    cases = load_eval_cases(EXTERNAL / "text_to_sql_gold.json")[:20]
    oracle = {c.id: c.sql for c in cases}  # fake model that copies the gold
    broken = {c.id: "SELECT no_such_column FROM customers" for c in cases[:5]}
    executor = PostgresExecutor(DB_URL, timeout_s=30)
    try:
        result = evaluate(
            cases,
            [Run(1, oracle), Run(2, {**oracle, **broken})],
            executor,
            settings(EXTERNAL / "text_to_sql_gold.json", "postgres"),
        )
        with pytest.raises(Exception, match="read-only"):
            executor.run("DELETE FROM customers", "quarry_ecommerce")
    finally:
        executor.close()
    oracle_run, broken_run = result.runs
    assert oracle_run.n_gold_errors == 0
    assert oracle_run.execution_accuracy.value == 1.0
    assert broken_run.execution_accuracy.value == 0.75
    assert broken_run.valid_sql_rate.value == 0.75
    assert set(oracle_run.by_difficulty) <= {"easy", "medium", "hard"}
