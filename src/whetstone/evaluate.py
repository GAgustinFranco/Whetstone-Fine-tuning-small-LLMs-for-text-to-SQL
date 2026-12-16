"""Evaluation harness: execution accuracy of predicted SQL on SQLite or PostgreSQL.

Usage (one ``--run SEED PREDICTIONS`` per seed; predictions are JSONL lines ``{"id", "sql"}``)::

    uv run python -m whetstone.evaluate --engine sqlite \
        --eval-file data/raw/spider/spider_data/dev.json \
        --database-dir data/raw/spider/spider_data/database \
        --run 1 preds_seed1.jsonl --run 2 preds_seed2.jsonl --out outputs/eval/spider_dev.json
    uv run python -m whetstone.evaluate --engine postgres --db-url URL \
        --eval-file data/external/quarry/text_to_sql_gold.json \
        --run 42 preds.jsonl --out outputs/eval/quarry_gold.json

Eval files: Spider format (``db_id``, ``question``, ``query``; item id = list index) or Quarry
format (``id``, ``difficulty``, ``category``, ``order_matters``, ``question``, ``sql``).
Metrics, statuses, comparison rules and the JSON schema: docs/EVALUATION.md.
"""

import argparse
import json
import math
import random
import re
import sqlite3
import statistics
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import psycopg
from pydantic import BaseModel, Field

from whetstone.compare import compare_results
from whetstone.config import RunConfig, StrictModel, load_config
from whetstone.data_prep import load_spider_examples
from whetstone.metadata import collect_metadata, write_result
from whetstone.quarry_domain import DB_ID, load_eval_items

SCHEMA_VERSION = 1
UNKNOWN = "unknown"
Engine = Literal["sqlite", "postgres"]
Status = Literal["match", "mismatch", "invalid_sql", "missing", "gold_error"]
_ORDER_BY = re.compile(r"\border\s+by\b", re.IGNORECASE)


@dataclass(frozen=True)
class EvalCase:
    id: str
    db_id: str
    question: str
    sql: str
    difficulty: str = UNKNOWN
    category: str = UNKNOWN
    order_matters: bool = False


def load_eval_cases(path: str | Path) -> list[EvalCase]:
    """Read a Spider-format or Quarry-format eval file; item ids must be unique."""
    records = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError(f"{path}: expected a list of objects")
    if records and all("query" in r and "db_id" in r for r in records):
        # Spider: no ids, difficulty or order flag; row order counts when the gold has ORDER BY
        # (as in Spider's official evaluation).
        cases = [
            EvalCase(
                str(i),
                ex.db_id,
                ex.question,
                ex.query,
                order_matters=bool(_ORDER_BY.search(ex.query)),
            )
            for i, ex in enumerate(load_spider_examples(path))
        ]
    else:
        cases = [
            EvalCase(
                id=item.id,
                db_id=DB_ID,
                question=item.question,
                sql=item.sql,
                difficulty=item.difficulty or UNKNOWN,
                category=item.category or UNKNOWN,
                order_matters=item.order_matters,
            )
            for item in load_eval_items([path])
        ]
    ids = [c.id for c in cases]
    if "" in ids or len(set(ids)) != len(ids):
        raise ValueError(f"{path}: every item needs a unique non-empty 'id'")
    return cases


def load_predictions(path: str | Path) -> dict[str, str]:
    """JSONL predictions, one ``{"id": str, "sql": str}`` object per line."""
    out: dict[str, str] = {}
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        record = json.loads(line)
        if not isinstance(record.get("id"), str) or not isinstance(record.get("sql"), str):
            raise ValueError(f"{path}:{n}: expected string 'id' and 'sql'")
        if record["id"] in out:
            raise ValueError(f"{path}:{n}: duplicate id {record['id']!r}")
        out[record["id"]] = record["sql"]
    return out


# --- execution ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class QueryResult:
    columns: tuple[str, ...]
    rows: list[tuple[Any, ...]]
    truncated: bool = False  # more than ``max_rows`` rows existed


class Executor(Protocol):
    def run(self, sql: str, db_id: str, max_rows: int | None = None) -> QueryResult:
        """Execute read-only; raise on any error or timeout."""
        ...

    def close(self) -> None: ...


def _fetch(
    description: Sequence[Any] | None,
    fetch: Callable[[int | None], list[Any]],
    max_rows: int | None,
) -> QueryResult:
    if description is None:
        raise ValueError("statement returned no result set")
    columns = tuple(str(d[0]) for d in description)
    rows = [tuple(r) for r in fetch(None if max_rows is None else max_rows + 1)]
    if max_rows is not None and len(rows) > max_rows:
        return QueryResult(columns, rows[:max_rows], truncated=True)
    return QueryResult(columns, rows)


class SqliteExecutor:
    """Spider-style ``<database_dir>/<db_id>/<db_id>.sqlite`` files, opened read-only."""

    def __init__(self, database_dir: str | Path, timeout_s: float) -> None:
        self.database_dir = Path(database_dir)
        self.timeout_s = timeout_s
        self._conns: dict[str, sqlite3.Connection] = {}

    def _connect(self, db_id: str) -> sqlite3.Connection:
        if db_id not in self._conns:
            path = self.database_dir / db_id / f"{db_id}.sqlite"
            if not path.is_file():
                raise FileNotFoundError(f"database not found: {path}")
            conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
            conn.text_factory = lambda b: b.decode("utf-8", errors="replace")  # some Spider DBs
            self._conns[db_id] = conn
        return self._conns[db_id]

    def run(self, sql: str, db_id: str, max_rows: int | None = None) -> QueryResult:
        conn = self._connect(db_id)
        deadline = time.monotonic() + self.timeout_s
        conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
        try:
            cur = conn.execute(sql)

            def fetch(n: int | None) -> list[Any]:
                return cur.fetchall() if n is None else cur.fetchmany(n)

            return _fetch(cur.description, fetch, max_rows)
        finally:
            conn.set_progress_handler(None, 0)
            conn.rollback()

    def close(self) -> None:
        for conn in self._conns.values():
            conn.close()
        self._conns.clear()


class PostgresExecutor:
    """One database (``db_id`` ignored); every query in a read-only transaction, rolled back."""

    def __init__(self, db_url: str, timeout_s: float) -> None:
        self.timeout_ms = str(int(timeout_s * 1000))
        self._conn = psycopg.connect(db_url, autocommit=True)

    def run(self, sql: str, db_id: str, max_rows: int | None = None) -> QueryResult:
        with self._conn.cursor() as cur:
            cur.execute("BEGIN READ ONLY")
            try:
                cur.execute("SELECT set_config('statement_timeout', %s, true)", (self.timeout_ms,))
                cur.execute(sql.encode())  # bytes: model output is not a LiteralString

                def fetch(n: int | None) -> list[Any]:
                    return cur.fetchall() if n is None else cur.fetchmany(n)

                return _fetch(cur.description, fetch, max_rows)
            finally:
                cur.execute("ROLLBACK")

    def close(self) -> None:
        self._conn.close()


# --- results schema ----------------------------------------------------------------------------


class EvalSettings(StrictModel):
    """What the scores depend on besides the predictions (hashed into the run metadata)."""

    eval_file: str
    engine: Engine
    bootstrap_samples: int = Field(default=1000, gt=0)
    confidence: float = Field(default=0.95, gt=0.0, lt=1.0)
    bootstrap_seed: int = Field(default=0, ge=0)
    timeout_s: float = Field(default=30.0, gt=0.0)


class Estimate(BaseModel):
    """A rate over items with a percentile-bootstrap CI (all None when there are no items)."""

    value: float | None
    ci_low: float | None
    ci_high: float | None


class GroupMetrics(BaseModel):
    n: int
    execution_accuracy: Estimate


class ItemResult(BaseModel):
    id: str
    difficulty: str
    category: str
    status: Status
    reason: str | None
    predicted_sql: str | None


class RunResult(BaseModel):
    seed: int
    source: str | None  # predictions file
    n_scored: int  # items minus gold errors: the denominator of every rate
    n_gold_errors: int
    execution_accuracy: Estimate
    valid_sql_rate: Estimate
    by_difficulty: dict[str, GroupMetrics]
    by_category: dict[str, GroupMetrics]
    items: list[ItemResult]


class SeedAggregate(BaseModel):
    """Across seeds: mean/std/min/max of the per-seed rates; the CI bootstraps items over their
    per-item mean across seeds (so it reflects item sampling, not only seed noise)."""

    n: int
    mean: float
    std: float | None  # sample std; None with one seed
    min: float
    max: float
    ci_low: float
    ci_high: float


class Aggregate(BaseModel):
    seeds: list[int]
    execution_accuracy: SeedAggregate | None
    valid_sql_rate: SeedAggregate | None
    by_difficulty: dict[str, SeedAggregate]
    by_category: dict[str, SeedAggregate]


class EvalResult(BaseModel):
    schema_version: int = SCHEMA_VERSION
    settings: EvalSettings
    n_items: int
    runs: list[RunResult]
    aggregate: Aggregate


# --- scoring -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Run:
    seed: int
    predictions: Mapping[str, str]
    source: str | None = None


def bootstrap_ci(
    values: Sequence[float], *, samples: int, confidence: float, seed: int
) -> tuple[float, float] | None:
    """Percentile bootstrap CI of the mean, with a private RNG (reproducible per seed)."""
    n = len(values)
    if n == 0:
        return None
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(samples))
    alpha = (1.0 - confidence) / 2.0
    return means[math.floor(alpha * (samples - 1))], means[math.ceil((1 - alpha) * (samples - 1))]


def _error(exc: BaseException) -> str:
    text = str(exc).strip().splitlines()
    return f"{type(exc).__name__}: {text[0] if text else ''}"[:300]


def score_item(
    case: EvalCase, gold: QueryResult | str, sql: str | None, ex: Executor
) -> ItemResult:
    def result(status: Status, reason: str | None = None) -> ItemResult:
        return ItemResult(
            id=case.id,
            difficulty=case.difficulty,
            category=case.category,
            status=status,
            reason=reason,
            predicted_sql=sql,
        )

    if isinstance(gold, str):
        return result("gold_error", gold)
    if sql is None or not sql.strip():
        return result("missing", "no prediction")
    try:
        # One row more than the gold is enough to know the prediction cannot match.
        pred = ex.run(sql, case.db_id, max_rows=len(gold.rows))
    except Exception as exc:
        return result("invalid_sql", _error(exc))
    if pred.truncated:
        return result("mismatch", f"more rows than gold ({len(gold.rows)})")
    match = compare_results(
        pred.rows, pred.columns, gold.rows, gold.columns, order_matters=case.order_matters
    )
    return result("match") if match.ok else result("mismatch", match.reason)


def _ex(item: ItemResult) -> float:
    return 1.0 if item.status == "match" else 0.0


def _valid(item: ItemResult) -> float:
    return 1.0 if item.status in ("match", "mismatch") else 0.0


def _groups(items: list[ItemResult], key: Callable[[ItemResult], str]) -> dict[str, list[int]]:
    """Indices of scored items per group, keys sorted."""
    out: dict[str, list[int]] = {}
    for i, item in enumerate(items):
        if item.status != "gold_error":
            out.setdefault(key(item), []).append(i)
    return dict(sorted(out.items()))


def _estimate(values: list[float], s: EvalSettings) -> Estimate:
    ci = bootstrap_ci(
        values, samples=s.bootstrap_samples, confidence=s.confidence, seed=s.bootstrap_seed
    )
    if ci is None:
        return Estimate(value=None, ci_low=None, ci_high=None)
    return Estimate(value=sum(values) / len(values), ci_low=ci[0], ci_high=ci[1])


def _run_result(run: Run, items: list[ItemResult], s: EvalSettings) -> RunResult:
    scored = [i for i in items if i.status != "gold_error"]

    def breakdown(key: Callable[[ItemResult], str]) -> dict[str, GroupMetrics]:
        return {
            name: GroupMetrics(
                n=len(idx), execution_accuracy=_estimate([_ex(items[i]) for i in idx], s)
            )
            for name, idx in _groups(items, key).items()
        }

    return RunResult(
        seed=run.seed,
        source=run.source,
        n_scored=len(scored),
        n_gold_errors=len(items) - len(scored),
        execution_accuracy=_estimate([_ex(i) for i in scored], s),
        valid_sql_rate=_estimate([_valid(i) for i in scored], s),
        by_difficulty=breakdown(lambda i: i.difficulty),
        by_category=breakdown(lambda i: i.category),
        items=items,
    )


def _seed_aggregate(per_run: list[list[float]], s: EvalSettings) -> SeedAggregate | None:
    """``per_run[r][i]``: value of item ``i`` in run ``r`` (same items in every run)."""
    if not per_run or not per_run[0]:
        return None
    rates = [sum(v) / len(v) for v in per_run]
    item_means = [sum(col) / len(col) for col in zip(*per_run, strict=True)]
    ci = bootstrap_ci(
        item_means, samples=s.bootstrap_samples, confidence=s.confidence, seed=s.bootstrap_seed
    )
    assert ci is not None
    return SeedAggregate(
        n=len(item_means),
        mean=statistics.fmean(rates),
        std=statistics.stdev(rates) if len(rates) > 1 else None,
        min=min(rates),
        max=max(rates),
        ci_low=ci[0],
        ci_high=ci[1],
    )


def _aggregate(runs: list[RunResult], s: EvalSettings) -> Aggregate:
    items = [r.items for r in runs]

    def over(idx: list[int], metric: Callable[[ItemResult], float]) -> SeedAggregate | None:
        return _seed_aggregate([[metric(run[i]) for i in idx] for run in items], s)

    def breakdown(key: Callable[[ItemResult], str]) -> dict[str, SeedAggregate]:
        out = {name: over(idx, _ex) for name, idx in _groups(items[0], key).items()}
        return {k: v for k, v in out.items() if v is not None}

    scored = [i for i, item in enumerate(items[0]) if item.status != "gold_error"] if items else []
    return Aggregate(
        seeds=[r.seed for r in runs],
        execution_accuracy=over(scored, _ex),
        valid_sql_rate=over(scored, _valid),
        by_difficulty=breakdown(lambda i: i.difficulty) if items else {},
        by_category=breakdown(lambda i: i.category) if items else {},
    )


def evaluate(
    cases: Sequence[EvalCase], runs: Sequence[Run], executor: Executor, settings: EvalSettings
) -> EvalResult:
    """Score every run (one per seed) against the gold results, executed once per item."""
    if not runs:
        raise ValueError("at least one run is required")
    gold: dict[str, QueryResult | str] = {}
    for case in cases:
        try:
            gold[case.id] = executor.run(case.sql, case.db_id)
        except Exception as exc:  # reported per item as gold_error, excluded from every rate
            gold[case.id] = _error(exc)
    results = [
        _run_result(
            run,
            [score_item(c, gold[c.id], run.predictions.get(c.id), executor) for c in cases],
            settings,
        )
        for run in runs
    ]
    return EvalResult(
        settings=settings, n_items=len(cases), runs=results, aggregate=_aggregate(results, settings)
    )


def _fmt(e: Estimate) -> str:
    if e.value is None or e.ci_low is None or e.ci_high is None:
        return "n/a"
    return f"{e.value:.3f} [{e.ci_low:.3f}, {e.ci_high:.3f}]"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--eval-file", type=Path, required=True)
    parser.add_argument("--engine", choices=["sqlite", "postgres"], required=True)
    parser.add_argument("--database-dir", type=Path, help="sqlite: <dir>/<db_id>/<db_id>.sqlite")
    parser.add_argument("--db-url", help="postgres URL (default: the config's quarry.db_url)")
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument(
        "--run", nargs=2, action="append", required=True, metavar=("SEED", "PREDICTIONS")
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=30.0, help="seconds per query")
    args = parser.parse_args(argv)

    settings = EvalSettings(
        eval_file=args.eval_file.as_posix(),
        engine=args.engine,
        bootstrap_samples=args.bootstrap_samples,
        confidence=args.confidence,
        bootstrap_seed=args.bootstrap_seed,
        timeout_s=args.timeout,
    )
    cases = load_eval_cases(args.eval_file)
    runs = [
        Run(int(seed), load_predictions(path), Path(path).as_posix()) for seed, path in args.run
    ]
    executor: Executor
    if args.engine == "sqlite":
        if args.database_dir is None:
            parser.error("--database-dir is required with --engine sqlite")
        executor = SqliteExecutor(args.database_dir, args.timeout)
    else:
        db_url = args.db_url or load_config(args.config, RunConfig).quarry.db_url
        executor = PostgresExecutor(db_url, args.timeout)
    try:
        result = evaluate(cases, runs, executor, settings)
    finally:
        executor.close()
    write_result(
        args.out, result.model_dump(mode="json"), collect_metadata(settings, args.bootstrap_seed)
    )
    for run in result.runs:
        print(
            f"seed {run.seed}: EX {_fmt(run.execution_accuracy)}  "
            f"valid {_fmt(run.valid_sql_rate)}  (n={run.n_scored}, gold errors={run.n_gold_errors})"
        )
    agg = result.aggregate.execution_accuracy
    if agg is not None and len(result.runs) > 1:
        print(f"mean EX over {len(result.runs)} seeds: {agg.mean:.3f} (std {agg.std:.3f})")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
