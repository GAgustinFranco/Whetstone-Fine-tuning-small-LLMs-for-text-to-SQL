"""T11 analysis on SYNTHETIC fixtures only.

Every query, metrics file, loss curve, training record and model reply below is made up for the
tests (fake executor, hand-written values) and lives in a temporary directory: none of these
numbers are results.
"""

import json
import sqlite3
from pathlib import Path

import pytest

from whetstone.analysis import (
    answer_correct,
    classify,
    diagnose_curve,
    leakage_audit,
    load_general_items,
    main,
    score_forgetting,
    sql_skeleton,
)
from whetstone.evaluate import EvalCase, EvalSettings, ItemResult, QueryResult, Run, evaluate
from whetstone.metadata import collect_metadata, write_result
from whetstone.report import build, render

SYNTHETIC = "SYNTHETIC TEST FIXTURE, not a result"
GOLD = "SELECT name FROM singer WHERE age > 20"


def _item(sql: str | None, status: str = "mismatch", reason: str | None = None) -> ItemResult:
    return ItemResult(
        id="0",
        difficulty="unknown",
        category="unknown",
        status=status,  # type: ignore[arg-type]
        reason=reason,
        predicted_sql=sql,
    )


@pytest.mark.parametrize(
    ("pred", "gold", "expected"),
    [
        (
            "SELECT s.name FROM singer s JOIN concert c ON c.sid = s.id WHERE age > 20",
            GOLD,
            ["wrong_join"],
        ),
        (
            "SELECT name FROM singer LEFT JOIN concert ON a = b",
            "SELECT name FROM singer JOIN concert ON a = b",
            ["wrong_join"],
        ),
        (
            "SELECT COUNT(name) FROM singer",
            "SELECT COUNT(DISTINCT name) FROM singer",
            ["aggregation"],
        ),
        (
            "SELECT country, COUNT(*) FROM singer GROUP BY country",
            "SELECT country, COUNT(*) FROM singer GROUP BY country HAVING COUNT(*) > 1",
            ["aggregation"],
        ),
        (
            "SELECT name FROM orders WHERE created_at >= NOW() - INTERVAL '7 days'",
            "SELECT name FROM orders WHERE created_at >= NOW() - INTERVAL '30 days'",
            ["date_logic"],
        ),
        (
            "SELECT name FROM orders WHERE d >= '2024-01-01'",
            "SELECT name FROM orders WHERE d >= '2025-01-01'",
            ["date_logic"],
        ),
        ("SELECT name FROM singer WHERE age > 30", GOLD, ["filter"]),
        ("SELECT name, age FROM singer WHERE age > 20", GOLD, ["projection"]),
        ("SELECT name FROM singer WHERE age > 20 ORDER BY age LIMIT 3", GOLD, ["ordering_limit"]),
        ("SELECT DISTINCT name FROM singer WHERE age > 20", GOLD, ["other"]),
        ("SELECT t.name FROM singer AS t WHERE t.age > 20", GOLD, ["other"]),  # aliases ignored
    ],
)
def test_classify_structural(pred: str, gold: str, expected: list[str]) -> None:
    assert classify(_item(pred), gold, "postgres") == expected


def test_classify_errors_and_missing() -> None:
    assert classify(_item(None, "missing", "no prediction"), GOLD, "sqlite") == ["missing"]
    syntax = _item("SELEC name FROM", "invalid_sql", "OperationalError: near 'SELEC': syntax error")
    assert classify(syntax, GOLD, "sqlite") == ["syntax_error"]
    unknown = _item(
        "SELECT bogus FROM singer WHERE age > 20",
        "invalid_sql",
        "OperationalError: no such column: bogus",
    )
    assert classify(unknown, GOLD, "sqlite") == ["hallucinated_schema", "projection"]
    pg = _item(
        "SELECT name FROM singers WHERE age > 20",
        "invalid_sql",
        'UndefinedTable: relation "singers" does not exist',
    )
    assert classify(pg, GOLD, "postgres")[0] == "hallucinated_schema"
    timeout = _item(GOLD, "invalid_sql", "QueryCanceled: canceling statement due to timeout")
    assert classify(timeout, GOLD, "postgres") == ["execution_error"]
    with pytest.raises(ValueError, match="did not fail"):
        classify(_item(GOLD, "match"), GOLD, "sqlite")


def _curve(evals: list[float], trains: list[float]) -> list[dict[str, float]]:
    history: list[dict[str, float]] = []
    for i, (e, t) in enumerate(zip(evals, trains, strict=True), start=1):
        history += [{"step": 10 * i, "loss": t}, {"step": 10 * i, "eval_loss": e}]
    return history


def test_diagnose_curve_verdicts() -> None:
    falling = [2.0, 1.5, 1.2, 1.0]
    over = diagnose_curve(_curve([1.0, 0.8, 0.9, 1.0], falling), "r", SYNTHETIC)
    assert over.verdict == "overfitting"
    assert (over.best_eval_step, over.final_eval_step) == (20, 40)
    assert over.rise_from_best == pytest.approx(0.25)
    assert over.train_loss_at_best == 1.5
    assert over.final_gap == pytest.approx(0.0)
    assert diagnose_curve(_curve([1.0, 0.9, 0.8, 0.7], falling), "r", "").verdict == (
        "still_improving"
    )
    assert diagnose_curve(_curve([1.0, 0.8, 0.81, 0.82], falling), "r", "").verdict == "plateau"
    assert diagnose_curve([{"step": 5, "loss": 1.0}], "r", "").verdict == "no_eval_curve"


def test_leakage_audit_flags_each_kind() -> None:
    train = [
        {"db_id": "shop", "question": "How many singers are there?", "query": "SELECT 1"},
        {
            "db_id": "shop",
            "question": "List all singer names sorted by age please",
            "query": "SELECT 2",
        },
        {"db_id": "shop", "question": "unrelated question one", "query": "select name  from t;"},
        {
            "db_id": "other",
            "question": "unrelated question two",
            "query": "SELECT a FROM t WHERE x = 'b' AND y > 7",
        },
    ]
    cases = [
        EvalCase("e1", "shop", "How many singers are there?", "SELECT COUNT(*) FROM s"),
        EvalCase("e2", "shop", "Please list all singer names sorted by age", "SELECT n FROM s"),
        EvalCase("e3", "shop", "A brand new question", "SELECT name FROM t"),
        EvalCase("e4", "shop", "Another new question", "SELECT a FROM t WHERE x = 'c' AND y > 3"),
    ]
    audit = leakage_audit(SYNTHETIC, train, cases, train_files=[], eval_files=[])
    assert (audit.question_exact, audit.question_fuzzy) == (["e1"], ["e2"])
    assert audit.sql_exact == ["e3"]
    assert audit.sql_skeleton == ["e3", "e4"]
    assert audit.shared_databases == ["shop"]
    assert audit.verdict == "leak_found"
    clean = leakage_audit(
        SYNTHETIC, train[3:], cases[2:3], train_files=[], eval_files=[], expected_shared=["shop"]
    )
    assert clean.verdict == "clean"
    assert sql_skeleton("SELECT * FROM t WHERE a = 'x' AND b = 2.5") == (
        "select * from t where a = ? and b = ?"
    )


def test_answer_matching_and_forgetting_scores() -> None:
    assert answer_correct("The answer is 56.", ["56"])
    assert not answer_correct("It is 8.9", ["9"])  # a decimal is not the integer
    assert not answer_correct("Parisian", ["Paris"])
    items = load_general_items(Path("data/general_check.json"))
    assert len(items) == 40
    first = items[:4]
    replies = {
        "base": [first[0].answers[0], first[1].answers[0], "no idea", first[3].answers[0]],
        "tuned": [first[0].answers[0], "no idea", "no idea", "no idea"],
    }  # synthetic replies
    check = score_forgetting(first, replies, general_file=SYNTHETIC, max_new_tokens=8, samples=200)
    base, tuned = check.models
    assert (base.accuracy, tuned.accuracy) == (0.75, 0.25)
    assert base.diff_vs_base is None
    assert tuned.diff_vs_base == pytest.approx(-0.5)
    assert tuned.diff_ci_low is not None and tuned.diff_ci_high is not None
    assert tuned.diff_ci_low <= -0.5 <= tuned.diff_ci_high
    assert tuned.correct == {
        first[0].id: True,
        first[1].id: False,
        first[2].id: False,
        first[3].id: False,
    }


class FakeExecutor:
    """Gold SQL returns ``("ok",)``; ``bogus`` raises an unknown-column error; else other rows."""

    def run(self, sql: str, db_id: str, max_rows: int | None = None) -> QueryResult:
        if "bogus" in sql:
            raise sqlite3.OperationalError("no such column: bogus")
        return QueryResult(("x",), [("ok",)] if sql.startswith("SELECT name") else [("no",)])

    def close(self) -> None:
        pass


def test_cli_and_report_end_to_end(tmp_path: Path) -> None:
    results, figures = tmp_path / "results", tmp_path / "figures"
    eval_file = tmp_path / "dev.json"
    gold = [GOLD, "SELECT name FROM singer JOIN concert ON a = b", "SELECT name FROM t"]
    spider = [
        {"db_id": "db", "question": f"{SYNTHETIC} {i}", "query": q} for i, q in enumerate(gold)
    ]
    eval_file.write_text(json.dumps(spider), encoding="utf-8")
    cases = [EvalCase(str(i), "db", f"{SYNTHETIC} {i}", q) for i, q in enumerate(gold)]
    preds = {"0": GOLD, "1": "SELECT x FROM singer", "2": "SELECT bogus FROM t"}
    settings = EvalSettings(eval_file=eval_file.as_posix(), engine="sqlite", bootstrap_samples=50)
    result = evaluate(cases, [Run(1, preds), Run(2, preds)], FakeExecutor(), settings)
    write_result(
        results / "baselines" / "spider_dev_zero_shot.json",
        result.model_dump(mode="json"),
        collect_metadata(settings, 0),
    )
    history = _curve([1.0, 0.8, 0.9, 1.0], [2.0, 1.5, 1.2, 1.0])
    run_dir = results / "train" / "synthetic-run"
    run_dir.mkdir(parents=True)
    (run_dir / "train_metrics.json").write_text(json.dumps({"log_history": history}), "utf-8")
    train_file = tmp_path / "train.jsonl"
    train_file.write_text(json.dumps({"db_id": "other", "question": "q", "query": "SELECT 1"}))

    main(["--results-dir", str(results), "taxonomy"])
    main(["--results-dir", str(results), "overfitting"])
    main(
        [
            "--results-dir",
            str(results),
            "leakage",
            "--name",
            "synthetic",
            "--train",
            str(train_file),
            "--eval",
            str(eval_file),
        ]
    )

    tax = json.loads((results / "analysis" / "taxonomy.json").read_text(encoding="utf-8"))
    (entry,) = tax["entries"]
    assert (entry["n_scored"], entry["n_failures"]) == (6, 4)
    assert entry["primary"] == {"hallucinated_schema": 2, "wrong_join": 2}
    assert "metadata" in tax
    ovf = json.loads((results / "analysis" / "overfitting.json").read_text(encoding="utf-8"))
    assert ovf["runs"][0]["verdict"] == "overfitting"

    _, _, sections = build(results, figures)
    assert {"taxonomy", "overfitting", "leakage"} <= sections.keys()
    assert (figures / "error_taxonomy.png").is_file()
    full = render(sections, figures, "", full=True)
    assert "Error analysis and checks (T11)" in full and "| synthetic |" in full
    assert "docs/REPORT.md" in render(sections, figures, "", full=False)
