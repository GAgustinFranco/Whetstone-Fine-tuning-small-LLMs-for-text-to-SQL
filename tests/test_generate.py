"""Batched generation with a tiny random Qwen2 model built offline, and SQL extraction."""

from pathlib import Path

import pytest

from whetstone.generate import extract_sql, generate, load_model
from whetstone.prompt import build_prompt


@pytest.mark.parametrize(
    ("reply", "sql"),
    [
        ("SELECT 1", "SELECT 1"),
        ("  SELECT 1;  ", "SELECT 1"),
        ("SELECT 1; SELECT 2;", "SELECT 1"),
        ("SELECT 'a;b' FROM t; -- done", "SELECT 'a;b' FROM t"),
        ('SELECT "x;y" FROM t', 'SELECT "x;y" FROM t'),
        ("```sql\nSELECT 1\n```\nThis query returns one.", "SELECT 1"),
        ("Here it is:\n```\nSELECT 2;\n```", "SELECT 2"),
        ("```sql\nSELECT 3", "SELECT 3"),  # unterminated fence (hit max_new_tokens)
        ("", ""),
        ("```sql\n```", ""),
    ],
)
def test_extract_sql(reply: str, sql: str) -> None:
    assert extract_sql(reply) == sql


def test_generate_is_deterministic_and_keeps_order(tiny_model: Path) -> None:
    model, tokenizer = load_model(str(tiny_model), "cpu")
    assert tokenizer.padding_side == "left"
    prompts = [
        build_prompt("CREATE TABLE singer (name TEXT);", "How many singers?"),
        build_prompt("CREATE TABLE singer (name TEXT, age INT);", "Names of singers over 20?"),
        build_prompt("CREATE TABLE t (a INT);", "a"),
    ]
    batched = generate(model, tokenizer, prompts, batch_size=3, max_new_tokens=5)
    again = generate(model, tokenizer, prompts, batch_size=3, max_new_tokens=5)
    one_by_one = generate(model, tokenizer, prompts, batch_size=1, max_new_tokens=5)
    assert len(batched) == 3
    assert all(isinstance(r, str) for r in batched)
    assert batched == again
    # Left padding + attention mask: batching does not change a greedy reply.
    assert batched == one_by_one
