import json
from pathlib import Path

import pytest

from whetstone.contamination import (
    ContaminationIndex,
    EvalQuestion,
    jaccard,
    load_exclusions,
    normalize_question,
)


def test_normalize_question() -> None:
    assert normalize_question("  How many  Singers?!") == "how many singers"
    assert normalize_question("singer_name, age") == "singer name age"


def test_jaccard() -> None:
    assert jaccard(frozenset("ab"), frozenset("ab")) == 1.0
    assert jaccard(frozenset("ab"), frozenset("bc")) == pytest.approx(1 / 3)


def test_exact_match_ignores_case_and_punctuation() -> None:
    index = ContaminationIndex(["How many singers are there?"], fuzzy_threshold=0.8)
    assert index.match("how many singers are there") == "exact"


def test_fuzzy_match_and_threshold() -> None:
    index = ContaminationIndex(
        ["What are the names of all singers older than 30 sorted by age?"], fuzzy_threshold=0.8
    )
    # One new word ("who"): 13 shared of 14 distinct words.
    near = "What are the names of all singers who are older than 30, sorted by age"
    assert index.match(near) == "fuzzy"
    assert index.match("How many concerts happened in 2014?") is None


def test_similar_but_different_question_is_kept() -> None:
    index = ContaminationIndex(["How many singers are there?"], fuzzy_threshold=0.8)
    assert index.match("How many concerts are there?") is None  # Jaccard 4/6


def test_invalid_threshold() -> None:
    with pytest.raises(ValueError):
        ContaminationIndex([], fuzzy_threshold=0.0)


def test_load_exclusions_formats(tmp_path: Path) -> None:
    (tmp_path / "dev.json").write_text(
        json.dumps([{"question": "Q1", "db_id": "db_a"}]), encoding="utf-8"
    )
    (tmp_path / "eval.jsonl").write_text('{"question": "Q2"}\n\n', encoding="utf-8")
    (tmp_path / "extra.txt").write_text("Q3\n\n", encoding="utf-8")
    got = load_exclusions([tmp_path / "dev.json", tmp_path / "eval.jsonl", tmp_path / "extra.txt"])
    assert got == [EvalQuestion("Q1", "db_a"), EvalQuestion("Q2"), EvalQuestion("Q3")]


def test_load_exclusions_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_exclusions([tmp_path / "missing.json"])
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([{"q": "x"}]), encoding="utf-8")
    with pytest.raises(ValueError, match="question"):
        load_exclusions([bad])
    csv = tmp_path / "x.csv"
    csv.write_text("q\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported"):
        load_exclusions([csv])
