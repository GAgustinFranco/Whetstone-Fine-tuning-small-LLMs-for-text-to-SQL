"""Quarry DB helpers. DB tests run only when WHETSTONE_TEST_DB_URL points at a seeded demo DB
(``python -m whetstone.quarry_db``); CI stays offline and skips them."""

import os
from pathlib import Path

import pytest

from whetstone.quarry_db import ALLOWED_TABLES, load_generator
from whetstone.quarry_domain import TEMPLATES, expand, slot_values

EXTERNAL = Path(__file__).resolve().parents[1] / "data" / "external" / "quarry"
DB_URL = os.environ.get("WHETSTONE_TEST_DB_URL")
needs_db = pytest.mark.skipif(not DB_URL, reason="WHETSTONE_TEST_DB_URL not set")


def test_load_generator_requires_the_copied_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"generate\.py"):
        load_generator(tmp_path)


def test_copied_generator_is_deterministic_and_matches_schema_tables() -> None:
    generator = load_generator(EXTERNAL)
    assert generator.SEED == 42
    assert set(ALLOWED_TABLES) <= set(generator.COLUMNS)


@needs_db
def test_every_template_sql_executes_on_the_demo_db() -> None:
    from whetstone.quarry_domain import postgres_executor

    assert DB_URL is not None
    execute, schema, close = postgres_executor(DB_URL)
    try:
        pools = slot_values(load_generator(EXTERNAL), (EXTERNAL / "schema.sql").read_text("utf-8"))
        for item in expand(TEMPLATES, pools):
            execute(item.sql)  # raises on any error
        text = schema()
    finally:
        close()
    assert text.count("CREATE TABLE") == len(ALLOWED_TABLES)
    assert "payment_tokens" not in text and "employees" not in text
    assert "FOREIGN KEY (customer_id) REFERENCES customers (customer_id)" in text
