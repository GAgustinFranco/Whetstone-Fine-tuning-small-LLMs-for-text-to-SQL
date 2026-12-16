import json
from collections import Counter
from pathlib import Path

import pytest

from whetstone.config import RunConfig
from whetstone.contamination import jaccard, normalize_question
from whetstone.prompt import Message
from whetstone.quarry_db import load_generator
from whetstone.quarry_domain import (
    DIFFICULTIES,
    TEMPLATES,
    EvalGuard,
    Item,
    Template,
    balance,
    check_values,
    clean_paraphrase,
    expand,
    load_eval_items,
    paraphrase_items,
    run_pipeline,
    slot_values,
    sql_literal,
)

EXTERNAL = Path(__file__).resolve().parents[1] / "data" / "external" / "quarry"
EVAL_FILES = (EXTERNAL / "text_to_sql_gold.json", EXTERNAL / "text_to_sql_adapted.json")


def real_pools() -> dict[str, list[dict[str, str]]]:
    schema_sql = (EXTERNAL / "schema.sql").read_text(encoding="utf-8")
    return slot_values(load_generator(EXTERNAL), schema_sql)


def count_words(messages: list[Message]) -> int:
    return sum(len(m["content"].split()) for m in messages)


def make_config(tmp_path: Path, per_difficulty: int = 4) -> RunConfig:
    return RunConfig.model_validate(
        {
            "run_name": "t04",
            "model": {"name": "tiny", "max_seq_length": 10_000},
            "quarry": {
                "external_dir": str(EXTERNAL),
                "eval_files": [str(p) for p in EVAL_FILES],
                "per_difficulty": per_difficulty,
                "output_dir": str(tmp_path / "out"),
            },
        }
    )


# --- strict disjointness from Quarry's evaluation set (the T04 acceptance test) ---


def test_every_generated_item_is_disjoint_from_quarry_eval() -> None:
    eval_items = load_eval_items(EVAL_FILES)
    assert len(eval_items) == 113  # 100 gold + 13 adapted: the files really were read
    guard = EvalGuard(eval_items, fuzzy_threshold=0.8)
    candidates = expand(TEMPLATES, real_pools())
    assert len(candidates) > 500
    eval_norm = {normalize_question(e.question) for e in eval_items}
    eval_words = [frozenset(q.split()) for q in eval_norm]
    for it in candidates:
        norm = normalize_question(it.question)
        assert norm not in eval_norm, it.question  # exact
        words = frozenset(norm.split())
        assert max(jaccard(words, w) for w in eval_words) < 0.8, it.question  # fuzzy
        assert guard.match(it.question, it.sql) is None, it.question  # incl. exact SQL


def test_guard_catches_exact_fuzzy_and_sql_copies_of_eval_items() -> None:
    eval_items = load_eval_items(EVAL_FILES)
    guard = EvalGuard(eval_items, fuzzy_threshold=0.8)
    first = eval_items[0]
    assert guard.match(first.question.upper() + "  ", "SELECT 1") == "exact"
    assert guard.match("How many customers do we have now?", "SELECT 1") == "fuzzy"
    spaced_sql = "  " + first.sql.replace(" ", "   ").lower() + " ;"
    assert guard.match("A completely different question", spaced_sql) == "sql"
    assert guard.match("Which carrier delivered order 7?", "SELECT 2") is None


def test_load_eval_items_rejects_items_without_sql(tmp_path: Path) -> None:
    bad = tmp_path / "eval.json"
    bad.write_text(json.dumps([{"question": "q"}]), encoding="utf-8")
    with pytest.raises(ValueError, match="'sql'"):
        load_eval_items([bad])


# --- slot values come from Quarry's own files, never invented ---


def test_slot_values_come_from_quarry_files() -> None:
    pools = real_pools()
    generator = load_generator(EXTERNAL)
    assert [b["country"] for b in pools["country"]] == list(generator.GEOGRAPHY)
    assert [b["channel"] for b in pools["channel"]] == ["web", "mobile", "marketplace"]
    assert [b["year"] for b in pools["year"]] == ["2024", "2025"]
    assert len(pools["month"]) == 24
    assert pools["month"][-1]["month_end"] == "2026-01-01"
    assert {b["shipment_status"] for b in pools["shipment_status"]} == {
        "in_transit",
        "delivered",
        "returned",
    }


def test_check_values_is_scoped_per_table() -> None:
    sql = (
        "CREATE TABLE a (status text CHECK (status IN ('x', 'y')));\n"
        "CREATE TABLE b (status text CHECK (status IN ('z')));"
    )
    assert check_values(sql) == {("a", "status"): ["x", "y"], ("b", "status"): ["z"]}


def test_expand_quotes_sql_literals_and_keeps_question_literals() -> None:
    template = Template(
        "t", "easy", "filtering", "Units of {category} in {year}?",
        "SELECT 1 WHERE c = {category_sql} AND y = '{year_start}'", ("category", "year"),
    )  # fmt: skip
    pools = {
        "category": [{"category": "Men's Clothing", "category_sql": sql_literal("Men's Clothing")}],
        "year": [{"year": "2025", "year_start": "2025-01-01", "year_end": "2026-01-01"}],
    }
    (item,) = expand([template], pools)
    assert item.question == "Units of Men's Clothing in 2025?"
    assert item.sql == "SELECT 1 WHERE c = 'Men''s Clothing' AND y = '2025-01-01'"
    assert item.literals == ("Men's Clothing", "2025")


def test_templates_cover_every_difficulty_with_unique_ids() -> None:
    assert len({t.id for t in TEMPLATES}) == len(TEMPLATES)
    per = Counter(t.difficulty for t in TEMPLATES)
    assert all(per[d] >= 10 for d in DIFFICULTIES)


# --- balancing and paraphrasing ---


def _item(tid: str, difficulty: str, i: int) -> Item:
    return Item(tid, difficulty, "filtering", False, f"q {tid} {i}", f"SELECT {i}", ())  # type: ignore[arg-type]


def test_balance_takes_equal_counts_round_robin_over_templates() -> None:
    items = [_item("a", "easy", i) for i in range(10)] + [_item("b", "easy", i) for i in range(2)]
    items += [_item("c", d, i) for d in ("medium", "hard") for i in range(5)]
    out = balance(items, per_difficulty=4, seed=0)
    assert Counter(it.difficulty for it in out) == {"easy": 4, "medium": 4, "hard": 4}
    easy = Counter(it.template_id for it in out if it.difficulty == "easy")
    assert easy == {"a": 2, "b": 2}
    assert balance(items, 4, seed=0) == out  # deterministic


def test_paraphrase_items_keeps_only_safe_rewrites() -> None:
    eval_q = load_eval_items(EVAL_FILES)[0].question
    guard = EvalGuard(load_eval_items(EVAL_FILES), 0.8)
    base = Item("t", "easy", "filtering", False, "Orders from France in 2025?", "SELECT 1",
                ("France", "2025"))  # fmt: skip
    out, _ = paraphrase_items([base], lambda _p: '"How many 2025 orders came from France?"', guard)
    assert [(it.question, it.sql, it.source) for it in out] == [
        ("How many 2025 orders came from France?", "SELECT 1", "paraphrase")
    ]
    no_literals = Item("t", "easy", "aggregation", False, "Customer count?", "SELECT 1", ())
    cases = [
        (base, "How many orders came from Spain in 2025?", "missing_literal"),
        (base, "orders from FRANCE in 2025", "empty_or_duplicate"),
        (no_literals, eval_q, "contaminated"),
    ]
    for item, reply, reason in cases:

        def fixed(_prompt: str, r: str = reply) -> str:
            return r

        out, rejected = paraphrase_items([item], fixed, guard)
        assert out == [] and rejected == {reason: 1}, reason


def test_clean_paraphrase_takes_first_line_without_quotes() -> None:
    assert clean_paraphrase('\n  "Which city?"\nExtra text') == "Which city?"
    assert clean_paraphrase("   ") == ""


# --- full pipeline with a fake DB ---


def test_run_pipeline_writes_balanced_records_and_stats(tmp_path: Path) -> None:
    config = make_config(tmp_path, per_difficulty=4)
    executed: list[str] = []

    def execute(sql: str) -> int:
        executed.append(sql)
        return 0 if "INTERSECT" in sql else 3  # pretend set-operation queries come back empty

    stats = run_pipeline(config, execute, "CREATE TABLE orders (order_id INTEGER);", count_words)
    counts = stats["counts"]
    assert counts["candidates"] == len(executed) == counts["executed_ok"]
    assert counts["removed_empty_result"] > 0
    assert stats["distribution"]["difficulty"] == {"easy": 4, "medium": 4, "hard": 4}
    rows = [
        json.loads(line)
        for line in (tmp_path / "out" / "quarry_domain.jsonl").read_text("utf-8").splitlines()
    ]
    assert len(rows) == counts["kept"] == 12
    assert all("INTERSECT" not in r["query"] for r in rows)
    assert rows[0]["prompt"][1]["content"].startswith("Database schema:\nCREATE TABLE orders")
    assert rows[0]["completion"] == [{"role": "assistant", "content": rows[0]["query"]}]
    saved = json.loads((tmp_path / "out" / "stats.json").read_text("utf-8"))
    assert saved["counts"] == counts and "metadata" in saved


def test_run_pipeline_stops_on_a_sql_error(tmp_path: Path) -> None:
    def execute(sql: str) -> int:
        raise ValueError("syntax error")

    with pytest.raises(RuntimeError, match="failed on the DB"):
        run_pipeline(make_config(tmp_path), execute, "", count_words)


def test_run_pipeline_adds_paraphrases(tmp_path: Path) -> None:
    def paraphrase(prompt: str) -> str:
        question = prompt.rsplit("Question: ", 1)[1]
        return "Please tell me: " + question

    stats = run_pipeline(make_config(tmp_path, 2), lambda _s: 1, "", count_words, paraphrase)
    assert stats["counts"]["paraphrases_kept"] == 6
    assert stats["distribution"]["source"] == {"template": 6, "paraphrase": 6}
