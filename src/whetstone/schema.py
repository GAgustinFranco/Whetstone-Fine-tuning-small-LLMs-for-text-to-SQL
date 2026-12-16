"""Database schema -> prompt text, in one canonical CREATE TABLE style.

Every pipeline stage (training data, baselines, evaluation, demo) serializes schemas through
``serialize_schema`` so the model always sees the same format. The format is deterministic:
tables and columns keep their declaration order, types are upper-cased, and primary/foreign keys
are written as table constraints.
"""

import sqlite3
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Column:
    name: str
    type: str = ""


@dataclass(frozen=True)
class ForeignKey:
    columns: tuple[str, ...]
    ref_table: str
    ref_columns: tuple[str, ...]


@dataclass(frozen=True)
class Table:
    name: str
    columns: tuple[Column, ...]
    primary_key: tuple[str, ...] = ()
    foreign_keys: tuple[ForeignKey, ...] = field(default=())


def _quote(identifier: str) -> str:
    """Quote an identifier only when it is not a plain lowercase-safe name."""
    if identifier.replace("_", "").isalnum() and not identifier[0].isdigit():
        return identifier
    return '"' + identifier.replace('"', '""') + '"'


def _names(names: tuple[str, ...]) -> str:
    return ", ".join(_quote(n) for n in names)


def serialize_table(table: Table) -> str:
    lines = []
    for col in table.columns:
        col_type = col.type.strip().upper()
        lines.append(f"  {_quote(col.name)} {col_type}".rstrip())
    if table.primary_key:
        lines.append(f"  PRIMARY KEY ({_names(table.primary_key)})")
    for fk in table.foreign_keys:
        lines.append(
            f"  FOREIGN KEY ({_names(fk.columns)}) "
            f"REFERENCES {_quote(fk.ref_table)} ({_names(fk.ref_columns)})"
        )
    body = ",\n".join(lines)
    return f"CREATE TABLE {_quote(table.name)} (\n{body}\n);"


def serialize_schema(tables: list[Table] | tuple[Table, ...]) -> str:
    """Serialize tables as CREATE TABLE statements separated by a blank line."""
    return "\n\n".join(serialize_table(t) for t in tables)


def schema_from_sqlite(path: str | Path) -> list[Table]:
    """Introspect a SQLite database file (read-only) into ``Table`` objects."""
    uri = f"{Path(path).resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        names = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' "
                "AND name NOT LIKE 'sqlite_%' ORDER BY rowid"
            )
        ]
        return [_read_table(conn, name) for name in names]
    finally:
        conn.close()


def _primary_key(conn: sqlite3.Connection, table: str) -> tuple[str, ...]:
    quoted = table.replace('"', '""')
    info = conn.execute(f'PRAGMA table_info("{quoted}")').fetchall()
    return tuple(r[1] for r in sorted((r for r in info if r[5] > 0), key=lambda r: r[5]))


def _read_table(conn: sqlite3.Connection, name: str) -> Table:
    quoted = name.replace('"', '""')
    # table_info rows: (cid, name, type, notnull, dflt_value, pk) where pk is the 1-based
    # position inside the primary key (0 = not part of it).
    info = conn.execute(f'PRAGMA table_info("{quoted}")').fetchall()
    columns = tuple(Column(name=r[1], type=r[2] or "") for r in info)
    # foreign_key_list rows: (id, seq, table, from, to, ...); group composite keys by id.
    grouped: dict[int, list[tuple[str, str, str]]] = {}
    for r in conn.execute(f'PRAGMA foreign_key_list("{quoted}")').fetchall():
        grouped.setdefault(r[0], []).append((r[2], r[3], r[4]))
    fks = []
    for fk_id in sorted(grouped):
        parts = grouped[fk_id]
        ref_table = parts[0][0]
        ref_cols = tuple(p[2] for p in parts)
        if any(c is None for c in ref_cols):
            # A NULL "to" means the reference targets the referenced table's primary key.
            ref_cols = _primary_key(conn, ref_table)
        fks.append(
            ForeignKey(
                columns=tuple(p[1] for p in parts), ref_table=ref_table, ref_columns=ref_cols
            )
        )
    # foreign_key_list returns ids in reverse declaration order; restore declaration order.
    return Table(
        name=name,
        columns=columns,
        primary_key=_primary_key(conn, name),
        foreign_keys=tuple(reversed(fks)),
    )
