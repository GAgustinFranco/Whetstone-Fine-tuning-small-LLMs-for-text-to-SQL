"""Quarry/Assay bridge on SYNTHETIC fixtures only.

The metrics files and Quarry harness reports below are fabricated for tests (fake executor,
made-up items and verdicts): none of these numbers are results.
"""

import json
from pathlib import Path
from typing import Any

import pytest

from whetstone.assay_export import (
    CHECK,
    FORMAT,
    UNMEASURED,
    ExportSettings,
    breakdown,
    export_results,
    main,
    stage,
)
from whetstone.evaluate import EvalCase, EvalResult, EvalSettings, QueryResult, Run, evaluate

SYNTHETIC = "SYNTHETIC TEST FIXTURE, not a result"
# Keys of one record written by quarry_api.evals.assay.result_record (Quarry T20).
QUARRY_RECORD_KEYS = {
    "key",
    "repetition",
    "status",
    "output",
    "provider",
    "model",
    "input_tokens",
    "output_tokens",
    "latency_ms",
    "cost_usd",
    "checks",
    "checks_passed",
}


class FakeExecutor:
    """``good_<id>`` and ``gold_<id>`` return the gold rows; ``broken`` raises; else other rows."""

    def run(self, sql: str, db_id: str, max_rows: int | None = None) -> QueryResult:
        if sql == "broken":
            raise RuntimeError("syntax error")
        if sql.startswith(("gold_", "good_")):
            return QueryResult(columns=("x",), rows=[(sql.split("_", 1)[1],)])
        return QueryResult(columns=("x",), rows=[("wrong",)])

    def close(self) -> None:
        pass


def _metrics(ids: list[str], correct: dict[int, set[str]], broken_gold: str = "") -> EvalResult:
    cases = [
        EvalCase(
            id=i, db_id="db", question=SYNTHETIC, sql="broken" if i == broken_gold else f"gold_{i}"
        )
        for i in ids
    ]
    settings = EvalSettings(
        eval_file=f"data/{SYNTHETIC}.json", engine="sqlite", bootstrap_samples=50
    )
    runs = [
        Run(seed, {i: f"good_{i}" if i in ok else "bad" for i in ids})
        for seed, ok in correct.items()
    ]
    return evaluate(cases, runs, FakeExecutor(), settings)


def _settings(**kw: Any) -> ExportSettings:
    base: dict[str, Any] = {
        "command": "results",
        "label": "synthetic",
        "sources": [SYNTHETIC],
        "model": "synthetic-model",
        "provider": "whetstone",
        "prompt": "zero_shot",
        "bootstrap_samples": 200,
    }
    return ExportSettings(**{**base, **kw})


def test_export_merges_eval_sets_and_keeps_seeds_as_repetitions() -> None:
    gold = _metrics(["q1", "q2"], {1: {"q1"}, 2: {"q1", "q2"}})
    adapted = _metrics(["a1", "a2"], {1: set(), 2: {"a2"}}, broken_gold="a1")
    export = export_results([gold, adapted], _settings())

    assert export["format"] == FORMAT
    run = export["run"]
    assert run["cases"] == 3 and run["repetitions"] == 2 and run["seeds"] == [1, 2]
    assert run["gold_errors_excluded"] == ["a1"]
    passed = {(r["repetition"], r["key"]): r["checks_passed"] for r in export["results"]}
    assert passed == {
        (0, "q1"): True,
        (0, "q2"): False,
        (0, "a2"): False,
        (1, "q1"): True,
        (1, "q2"): True,
        (1, "a2"): True,
    }


def test_export_records_match_quarry_shape_and_never_invent_costs() -> None:
    export = export_results([_metrics(["q1", "q2"], {0: {"q1"}})], _settings())
    for record in export["results"]:
        assert set(record) == QUARRY_RECORD_KEYS
        assert record["status"] == "completed"  # misses count, like Quarry's export
        assert all(record[k] is None for k in UNMEASURED)
        assert [c["name"] for c in record["checks"]] == [CHECK]
        assert record["checks"][0]["passed"] == record["checks_passed"]
    miss = next(r for r in export["results"] if r["key"] == "q2")
    assert miss["output"] == "bad" and miss["checks"][0]["details"].startswith("mismatch")


def test_export_rejects_inconsistent_inputs() -> None:
    with pytest.raises(ValueError, match="same seeds"):
        export_results([_metrics(["q1"], {0: set()}), _metrics(["a1"], {1: set()})], _settings())
    with pytest.raises(ValueError, match="twice"):
        export_results([_metrics(["q1"], {0: set()}), _metrics(["q1"], {0: set()})], _settings())


def _item(
    i: int, correct: bool, status: str = "answered", reason: str | None = None
) -> dict[str, Any]:
    return {
        "id": f"q{i}",
        "difficulty": "easy",
        "status": status,
        "correct": correct,
        "valid_sql": status == "answered",
        "reason": reason,
    }


def _report(items: list[dict[str, Any]], model: str = "whetstone-sql") -> dict[str, Any]:
    ex = sum(i["correct"] for i in items) / len(items)
    valid = sum(i["valid_sql"] for i in items) / len(items)
    return {
        "meta": {
            "provider": "ollama",
            "model": model,
            "datasets": [SYNTHETIC],
            "max_repairs": 3,
            "pending": 0,
            "generated_at": "2000-01-01T00:00:00+00:00",
        },
        "overall": {"execution_accuracy": ex, "valid_sql_rate": valid},
        "items": items,
    }


QUARRY_ITEMS = [
    _item(0, True),
    _item(1, False, reason="row count differs"),
    _item(2, False, "error", "invalid Understanding after 2 attempt(s)"),
    _item(3, False, "error", "invalid SqlDraft after 2 attempt(s)"),
    _item(4, False, "error", "HTTP 503 after 3 attempt(s)"),
    _item(5, False, "error", "response is not valid JSON"),
    _item(6, False, "blocked", "validator: not a SELECT"),
    _item(7, False, "needs_clarification", "Which year?"),
]


def test_stage_classifies_every_quarry_outcome() -> None:
    assert [stage(i) for i in QUARRY_ITEMS] == [
        "correct",
        "wrong_result",
        "understand_json",
        "sql_json",
        "provider_transient",
        "provider_error",
        "blocked",
        "needs_clarification",
    ]
    assert stage(_item(8, False, "rejected")) == "other"


def test_breakdown_uses_quarry_verdicts_and_checks_them() -> None:
    summary = breakdown([_report(QUARRY_ITEMS)], _settings(command="breakdown"))
    rep = summary["repetitions"][0]
    assert rep["execution_accuracy"]["value"] == pytest.approx(1 / 8)
    assert rep["execution_accuracy"]["ci_low"] <= 1 / 8 <= rep["execution_accuracy"]["ci_high"]
    assert sum(rep["stages"].values()) == 8 and rep["stages"]["sql_json"] == 1
    assert summary["incomplete"] is False

    tampered = _report(QUARRY_ITEMS)
    tampered["overall"]["execution_accuracy"] = 0.5
    with pytest.raises(ValueError, match="overall says"):
        breakdown([tampered], _settings(command="breakdown"))
    with pytest.raises(ValueError, match="same provider"):
        breakdown(
            [_report(QUARRY_ITEMS), _report(QUARRY_ITEMS, model="other")],
            _settings(command="breakdown"),
        )


def test_cli_writes_both_files(tmp_path: Path) -> None:
    metrics = tmp_path / "quarry_gold_zero_shot.json"
    metrics.write_text(_metrics(["q1"], {0: {"q1"}}).model_dump_json(), encoding="utf-8")
    main(
        [
            "results",
            str(metrics),
            "--label",
            "base zero/shot",
            "--model",
            "synthetic",
            "--prompt",
            "zero_shot",
            "--out",
            str(tmp_path / "assay"),
        ]
    )
    written = json.loads((tmp_path / "assay" / "assay_results_base-zero-shot.json").read_text())
    assert written["run"]["label"] == "base-zero-shot" and "metadata" in written

    report = tmp_path / "execution_accuracy.json"
    incomplete = _report(QUARRY_ITEMS)
    incomplete["meta"]["pending"] = 2
    report.write_text(json.dumps(incomplete), encoding="utf-8")
    main(["breakdown", str(report), "--label", "ft", "--out", str(tmp_path / "quarry")])
    summary = json.loads((tmp_path / "quarry" / "ft" / "breakdown.json").read_text())
    assert summary["incomplete"] is True and summary["model"] == "whetstone-sql"
