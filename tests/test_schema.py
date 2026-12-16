import sqlite3
from pathlib import Path

from whetstone.schema import Column, ForeignKey, Table, schema_from_sqlite, serialize_schema

DDL = """
CREATE TABLE customers (id INTEGER PRIMARY KEY, name text, "e-mail" varchar(80));
CREATE TABLE orders (
    order_id INT,
    line INT,
    customer_id INT,
    PRIMARY KEY (line, order_id),
    FOREIGN KEY (customer_id) REFERENCES customers (id)
);
CREATE TABLE notes (body, order_id INT, line INT, author INT,
    FOREIGN KEY (author) REFERENCES customers,
    FOREIGN KEY (line, order_id) REFERENCES orders (line, order_id));
"""

EXPECTED = """CREATE TABLE customers (
  id INTEGER,
  name TEXT,
  "e-mail" VARCHAR(80),
  PRIMARY KEY (id)
);

CREATE TABLE orders (
  order_id INT,
  line INT,
  customer_id INT,
  PRIMARY KEY (line, order_id),
  FOREIGN KEY (customer_id) REFERENCES customers (id)
);

CREATE TABLE notes (
  body,
  order_id INT,
  line INT,
  author INT,
  FOREIGN KEY (author) REFERENCES customers (id),
  FOREIGN KEY (line, order_id) REFERENCES orders (line, order_id)
);"""


def _make_db(tmp_path: Path) -> Path:
    path = tmp_path / "shop.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript(DDL)
    conn.close()
    return path


def test_sqlite_roundtrip_matches_canonical_format(tmp_path: Path) -> None:
    assert serialize_schema(schema_from_sqlite(_make_db(tmp_path))) == EXPECTED


def test_introspection_preserves_key_order(tmp_path: Path) -> None:
    tables = {t.name: t for t in schema_from_sqlite(_make_db(tmp_path))}
    assert tables["orders"].primary_key == ("line", "order_id")
    assert tables["notes"].foreign_keys == (
        ForeignKey(("author",), "customers", ("id",)),
        ForeignKey(("line", "order_id"), "orders", ("line", "order_id")),
    )


def test_serialize_is_deterministic_and_quotes_odd_names() -> None:
    table = Table(
        name="Order Items",
        columns=(Column("1st", "int"), Column('we"ird', ""), Column("qty", " integer ")),
    )
    out = serialize_schema([table])
    assert out == serialize_schema([table])
    assert out == 'CREATE TABLE "Order Items" (\n  "1st" INT,\n  "we""ird",\n  qty INTEGER\n);'


def test_empty_schema() -> None:
    assert serialize_schema([]) == ""
