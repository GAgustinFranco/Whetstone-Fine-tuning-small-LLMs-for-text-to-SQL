"""Run a model on an evaluation set: zero-shot or few-shot prompts -> predictions JSONL.

Usage (GPU; see docs/RUNBOOK.md for the exact baseline cells)::

    uv run python -m whetstone.predict --engine sqlite \
        --eval-file data/raw/spider/spider_data/dev.json \
        --database-dir data/raw/spider/spider_data/database \
        --out outputs/baselines/spider_dev_zero_shot.jsonl
    uv run python -m whetstone.predict --engine postgres --db-url URL \
        --eval-file data/external/quarry/text_to_sql_gold.json \
        --shots 3 --shot-file data/processed/quarry/quarry_domain.jsonl --seed 1 \
        --out outputs/baselines/quarry_gold_few_shot_seed1.jsonl

The output has one ``{"id", "sql"}`` line per eval item, as read by ``whetstone.evaluate``; a
``<out stem>.meta.json`` next to it holds the settings, run metadata, the demonstrations used and
the raw replies. Schemas are serialized exactly as in the training data (``whetstone.schema``).

Few-shot demonstrations come only from a training file (T03/T04 JSONL); they are drawn with
``--seed`` from the records of at most ``--max-shot-tokens`` tokens, and the run stops if any of
them matches an eval question (exact or fuzzy). Decoding is greedy, so seeds only change which
demonstrations a few-shot run sees.
"""

import argparse
import json
import random
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import psycopg
from pydantic import Field

from whetstone.config import RunConfig, StrictModel, load_config
from whetstone.contamination import ContaminationIndex
from whetstone.evaluate import Engine, EvalCase, load_eval_cases
from whetstone.generate import extract_sql, generate, load_model
from whetstone.metadata import collect_metadata, write_result
from whetstone.prompt import Message, Shot, build_few_shot_prompt
from whetstone.quarry_db import introspect_schema
from whetstone.repro import set_seed
from whetstone.schema import schema_from_sqlite, serialize_schema


class PredictSettings(StrictModel):
    """Everything a predictions file depends on (hashed into its run metadata)."""

    model: str
    eval_file: str
    engine: Engine
    shots: int = Field(default=0, ge=0)
    shot_file: str | None = None
    max_shot_tokens: int = Field(default=768, gt=0)  # Quarry records: 542-735
    fuzzy_threshold: float = Field(default=0.8, gt=0.0, le=1.0)
    seed: int = Field(default=42, ge=0)
    batch_size: int = Field(default=8, gt=0)
    max_new_tokens: int = Field(default=256, gt=0)
    limit: int | None = Field(default=None, gt=0)


def load_training_records(path: str | Path) -> list[dict[str, Any]]:
    """T03/T04 training JSONL (``db_id``, ``question``, ``prompt``, ``completion``, ...)."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def select_shots(
    records: Sequence[dict[str, Any]],
    cases: Sequence[EvalCase],
    *,
    k: int,
    seed: int,
    max_tokens: int,
    fuzzy_threshold: float,
) -> list[dict[str, Any]]:
    """Draw ``k`` short training records with a private RNG; refuse any that leaks an eval
    question (the training pipelines already removed those, so a hit means a wrong file)."""
    if k == 0:
        return []
    pool = sorted(
        (r for r in records if r["n_tokens"] <= max_tokens),
        key=lambda r: (r["db_id"], r["question"]),
    )
    if len(pool) < k:
        raise ValueError(f"only {len(pool)} training records have <= {max_tokens} tokens, need {k}")
    shots = random.Random(seed).sample(pool, k)
    index = ContaminationIndex((c.question for c in cases), fuzzy_threshold)
    for r in shots:
        if (match := index.match(r["question"])) is not None:
            raise ValueError(f"demonstration matches an eval question ({match}): {r['question']!r}")
    return shots


def as_shot(record: dict[str, Any]) -> Shot:
    """(user content, SQL) of a training record, exactly as the model is trained on it."""
    user = next(m["content"] for m in reversed(record["prompt"]) if m["role"] == "user")
    return user, record["completion"][-1]["content"]


def sqlite_schemas(database_dir: str | Path, db_ids: Sequence[str]) -> dict[str, str]:
    out = {}
    for db_id in sorted(set(db_ids)):
        path = Path(database_dir) / db_id / f"{db_id}.sqlite"
        if not path.is_file():
            raise FileNotFoundError(f"database not found: {path}")
        out[db_id] = serialize_schema(schema_from_sqlite(path))
    return out


def postgres_schema(db_url: str) -> str:
    """Quarry's allow-listed tables, introspected like the T04 training data."""
    with psycopg.connect(db_url) as conn:
        return serialize_schema(introspect_schema(conn))


def build_prompts(
    cases: Sequence[EvalCase], schemas: dict[str, str], shots: Sequence[Shot]
) -> list[list[Message]]:
    return [build_few_shot_prompt(schemas[c.db_id], c.question, shots) for c in cases]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--model", help="hub id or local dir (default: the config's model.name)")
    parser.add_argument("--eval-file", type=Path, required=True)
    parser.add_argument("--engine", choices=["sqlite", "postgres"], required=True)
    parser.add_argument("--database-dir", type=Path, help="sqlite: <dir>/<db_id>/<db_id>.sqlite")
    parser.add_argument("--db-url", help="postgres URL (default: the config's quarry.db_url)")
    parser.add_argument("--shots", type=int, default=0, help="0 = zero-shot")
    parser.add_argument("--shot-file", type=Path, help="training JSONL for demonstrations")
    parser.add_argument("--max-shot-tokens", type=int, default=768)
    parser.add_argument("--seed", type=int, help="default: the config's seed")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--limit", type=int, help="first N items only (smoke runs, not reported)")
    parser.add_argument("--device", help="default: cuda if available, else cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    config = load_config(args.config, RunConfig)
    if args.shots > 0 and args.shot_file is None:
        parser.error("--shot-file is required with --shots > 0")
    if args.engine == "sqlite" and args.database_dir is None:
        parser.error("--database-dir is required with --engine sqlite")
    settings = PredictSettings(
        model=args.model or config.model.name,
        eval_file=args.eval_file.as_posix(),
        engine=args.engine,
        shots=args.shots,
        shot_file=args.shot_file.as_posix() if args.shots > 0 else None,
        max_shot_tokens=args.max_shot_tokens,
        seed=config.seed if args.seed is None else args.seed,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        limit=args.limit,
    )
    set_seed(settings.seed)

    cases = load_eval_cases(args.eval_file)[: settings.limit]
    records = load_training_records(args.shot_file) if settings.shots > 0 else []
    chosen = select_shots(
        records,
        cases,
        k=settings.shots,
        seed=settings.seed,
        max_tokens=settings.max_shot_tokens,
        fuzzy_threshold=settings.fuzzy_threshold,
    )
    if args.engine == "sqlite":
        schemas = sqlite_schemas(args.database_dir, [c.db_id for c in cases])
    else:
        schema = postgres_schema(args.db_url or config.quarry.db_url)
        schemas = {c.db_id: schema for c in cases}
    prompts = build_prompts(cases, schemas, [as_shot(r) for r in chosen])

    model, tokenizer = load_model(settings.model, args.device)
    print(f"{settings.model} on {model.device}: {len(cases)} items, {settings.shots} shots")
    start = time.monotonic()
    replies = generate(
        model,
        tokenizer,
        prompts,
        batch_size=settings.batch_size,
        max_new_tokens=settings.max_new_tokens,
    )
    elapsed = time.monotonic() - start

    args.out.parent.mkdir(parents=True, exist_ok=True)
    sqls = [extract_sql(r) for r in replies]
    with args.out.open("w", encoding="utf-8", newline="\n") as f:
        for case, sql in zip(cases, sqls, strict=True):
            f.write(json.dumps({"id": case.id, "sql": sql}, ensure_ascii=False) + "\n")
    meta_path = args.out.with_name(f"{args.out.stem}.meta.json")
    summary = {
        "settings": settings.model_dump(mode="json"),
        "n_items": len(cases),
        "n_empty_sql": sum(not s for s in sqls),
        "generation_seconds": round(elapsed, 1),
        "shots": [{"db_id": r["db_id"], "question": r["question"]} for r in chosen],
        "replies": [{"id": c.id, "raw": r} for c, r in zip(cases, replies, strict=True)],
    }
    write_result(meta_path, summary, collect_metadata(settings, settings.seed))
    print(f"{len(cases)} predictions ({summary['n_empty_sql']} empty) in {elapsed:.0f}s")
    print(f"wrote {args.out} and {meta_path}")


if __name__ == "__main__":
    main()
