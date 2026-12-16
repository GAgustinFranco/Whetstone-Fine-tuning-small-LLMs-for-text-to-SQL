"""Quarry's demo e-commerce DB: seed it into the compose PostgreSQL and read its schema.

Usage (``docker compose up -d`` first): ``uv run python -m whetstone.quarry_db [--db-url URL]``

The maintainer copies Quarry's ``schema.sql`` and ``generate.py`` (pure-Python, deterministic
data, ``SEED = 42``) into ``data/external/quarry/`` unchanged. Seeding runs both exactly like
Quarry's own seed (drop + create schema, COPY every table, one transaction), so both projects
query identical data; the printed fingerprint can be compared with Quarry's seed output.
Quarry's read-only role and grants are left out: Whetstone only needs the data.
"""

import argparse
import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import psycopg

from whetstone.config import RunConfig, load_config
from whetstone.schema import Column, ForeignKey, Table

# The tables Quarry's agent may read (Quarry's seed.py allow-list). Prompts show only these.
ALLOWED_TABLES = (
    "categories",
    "products",
    "customers",
    "orders",
    "order_items",
    "payments",
    "shipments",
)


def load_generator(external_dir: str | Path) -> ModuleType:
    """Import the copied ``generate.py`` as a module (it only uses the standard library)."""
    path = Path(external_dir) / "generate.py"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found: copy it from the Quarry repo (see DATA.md)")
    spec = importlib.util.spec_from_file_location("quarry_generate", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def seed_database(db_url: str, external_dir: str | Path) -> dict[str, Any]:
    """Recreate Quarry's schema and data in one transaction; return row counts and fingerprint."""
    external = Path(external_dir)
    generator = load_generator(external)
    data = generator.generate()
    schema_sql = (external / "schema.sql").read_text(encoding="utf-8")
    with psycopg.connect(db_url) as conn, conn.cursor() as cur:
        cur.execute(schema_sql.encode())  # bytes: a file is not a LiteralString
        for name, rows in data.tables.items():
            table = ".".join(f'"{part}"' for part in name.split("."))
            columns = ", ".join(f'"{c}"' for c in generator.COLUMNS[name])
            with cur.copy(f"COPY {table} ({columns}) FROM STDIN".encode()) as copy:
                for row in rows:
                    copy.write_row(row)
        cur.execute("ANALYZE")
    return {"counts": data.counts(), "fingerprint": data.fingerprint()}


def introspect_schema(
    conn: psycopg.Connection[Any], tables: tuple[str, ...] = ALLOWED_TABLES
) -> list[Table]:
    """Read tables (declaration column order, PK, FKs) from PostgreSQL's catalogs."""
    out = []
    for name in tables:
        columns = conn.execute(
            "SELECT attname, format_type(atttypid, atttypmod) FROM pg_attribute "
            "WHERE attrelid = %s::regclass AND attnum > 0 AND NOT attisdropped ORDER BY attnum",
            (name,),
        ).fetchall()
        pk = conn.execute(
            "SELECT a.attname FROM pg_constraint c "
            "CROSS JOIN LATERAL unnest(c.conkey) WITH ORDINALITY AS k(attnum, ord) "
            "JOIN pg_attribute a ON a.attrelid = c.conrelid AND a.attnum = k.attnum "
            "WHERE c.conrelid = %s::regclass AND c.contype = 'p' ORDER BY k.ord",
            (name,),
        ).fetchall()
        fk_rows = conn.execute(
            "SELECT c.oid, c.confrelid::regclass::text, a.attname, af.attname "
            "FROM pg_constraint c "
            "CROSS JOIN LATERAL unnest(c.conkey, c.confkey) WITH ORDINALITY AS k(att, fatt, ord) "
            "JOIN pg_attribute a ON a.attrelid = c.conrelid AND a.attnum = k.att "
            "JOIN pg_attribute af ON af.attrelid = c.confrelid AND af.attnum = k.fatt "
            "WHERE c.conrelid = %s::regclass AND c.contype = 'f' ORDER BY c.oid, k.ord",
            (name,),
        ).fetchall()
        grouped: dict[int, list[tuple[str, str, str]]] = {}
        for oid, ref_table, col, ref_col in fk_rows:
            grouped.setdefault(oid, []).append((ref_table, col, ref_col))
        fks = tuple(
            ForeignKey(
                columns=tuple(p[1] for p in parts),
                ref_table=parts[0][0],
                ref_columns=tuple(p[2] for p in parts),
            )
            for parts in grouped.values()
        )
        out.append(
            Table(
                name=name,
                columns=tuple(Column(n, t) for n, t in columns),
                primary_key=tuple(r[0] for r in pk),
                foreign_keys=fks,
            )
        )
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--db-url", help="PostgreSQL URL (default: the config's quarry.db_url)")
    args = parser.parse_args(argv)
    config = load_config(args.config, RunConfig).quarry
    result = seed_database(args.db_url or config.db_url, config.external_dir)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
