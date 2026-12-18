"""Error analysis and sanity checks (T11): failure taxonomy, overfitting diagnosis, leakage audit
and a catastrophic-forgetting check.

Usage (all CPU except ``forgetting``, which loads models; see docs/RUNBOOK.md section 3.4)::

    uv run python -m whetstone.analysis taxonomy [--eval-file quarry_gold=PATH ...]
    uv run python -m whetstone.analysis overfitting
    uv run python -m whetstone.analysis leakage --name spider \
        --train data/processed/spider/train.jsonl --eval data/raw/spider/spider_data/dev.json
    uv run python -m whetstone.analysis forgetting --model Qwen/Qwen2.5-Coder-0.5B-Instruct \
        --model outputs/lora-qwen05b/adapter

Each command writes ``results/analysis/<name>.json`` (through ``write_result``); the report
(``whetstone.report``) turns those files into tables. Every rule below is a documented
heuristic over real files: nothing is estimated.

- taxonomy: every failed item (status mismatch, invalid_sql or missing) of the T05 metrics files
  in ``results/baselines/`` and ``results/train/<run>/`` gets labels from comparing its predicted
  SQL with the gold SQL (sqlglot ASTs) and from the execution error; the primary label is the
  first one in ``CATEGORIES`` order.
- overfitting: eval-loss curve of each ``train_metrics.json`` (T08 runs and T10 sweep runs).
- leakage: training records vs evaluation items (questions exact/fuzzy, SQL exact, SQL skeleton,
  shared databases), re-checked independently of the data pipelines' own filters.
- forgetting: greedy replies of each model on ``data/general_check.json`` (short general
  questions, authored for this project), scored by answer matching, paired against the first
  model (the base) with a bootstrap CI over items.
"""

import argparse
import json
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import sqlglot
from pydantic import BaseModel
from sqlglot import exp

from whetstone.contamination import ContaminationIndex
from whetstone.data_prep import normalize_sql
from whetstone.evaluate import EvalCase, EvalResult, ItemResult, bootstrap_ci, load_eval_cases
from whetstone.metadata import collect_metadata, write_result
from whetstone.report import discover

# Priority order: the primary label of a failure is the first that applies.
CATEGORIES = (
    "missing",  # no prediction
    "syntax_error",  # sqlglot cannot parse it, or the engine reports a syntax error
    "hallucinated_schema",  # the engine reports an unknown column or table
    "wrong_join",  # different tables, number or kinds of joins
    "aggregation",  # different aggregate functions, GROUP BY columns or HAVING
    "date_logic",  # different date/time functions, intervals or date literals
    "filter",  # different WHERE columns or values
    "projection",  # different number of selected expressions or their columns
    "ordering_limit",  # different ORDER BY or LIMIT
    "execution_error",  # other engine error (type error, ambiguity, timeout)
    "other",  # same shape on all the above (e.g. DISTINCT, value-level differences)
)
DIALECTS = {"sqlite": "sqlite", "postgres": "postgres"}
_SCHEMA_ERROR = re.compile(
    r"no such (column|table)|Undefined(Column|Table)|(column|relation) \S+ does not exist", re.I
)
_SYNTAX_ERROR = re.compile(r"syntax error|SyntaxError|incomplete input", re.I)
_DATE_LITERAL = re.compile(r"^\d{4}-\d{2}(-\d{2})?")
_DATE_FUNCS = re.compile(r"^(now|age)$|date|time|extract|julianday|strftime|to_char", re.I)
_STRING = re.compile(r"'(?:[^']|'')*'")
_BARE_DOT = re.compile(r"(?<!\d)\.|\.(?!\d)")
_NON_ANSWER = re.compile(r"[^\w.]+")
_NUMBER = re.compile(r"\b\d+(\.\d+)?\b")
RESULTS_SUBDIR = "analysis"


# --- failure taxonomy --------------------------------------------------------------------------


@dataclass(frozen=True)
class Shape:
    """The parts of a query that the taxonomy compares (identifiers lowercased, unqualified)."""

    tables: frozenset[str]
    joins: tuple[str, ...]
    aggregates: tuple[str, ...]
    group_by: frozenset[str]
    having: int
    dates: tuple[str, ...]
    where_columns: frozenset[str]
    where_values: frozenset[str]
    projection: tuple[int, frozenset[str]]
    order: tuple[str, ...]
    limits: tuple[str, ...]


def _columns(node: exp.Expr) -> frozenset[str]:
    return frozenset(c.name.lower() for c in node.find_all(exp.Column))


def _unqualified(node: exp.Expr, dialect: str) -> str:
    def strip(n: exp.Expr) -> exp.Expr:
        return exp.column(n.name) if isinstance(n, exp.Column) else n

    return node.copy().transform(strip).sql(dialect=dialect).lower()


def _date_parts(tree: exp.Expr, dialect: str) -> tuple[str, ...]:
    parts: list[str] = []
    for node in tree.walk():
        if isinstance(node, exp.Interval):
            parts.append(_unqualified(node, dialect))
        elif isinstance(node, exp.Cast) and node.to.is_type(*exp.DataType.TEMPORAL_TYPES):
            parts.append(f"cast:{node.to.sql(dialect=dialect).lower()}")
        elif isinstance(node, exp.Func) and not isinstance(node, exp.Cast):
            name = node.name if isinstance(node, exp.Anonymous) else type(node).__name__
            if _DATE_FUNCS.search(name):
                parts.append(name.lower())
        elif isinstance(node, exp.Literal) and node.is_string and _DATE_LITERAL.match(node.this):
            parts.append(f"'{node.this}'")
    return tuple(sorted(parts))


def query_shape(sql: str, dialect: str) -> Shape:
    """Parse ``sql``; raises ``sqlglot.errors.ParseError`` (or ValueError) when it cannot."""
    tree = sqlglot.parse_one(sql, read=dialect)
    if tree is None:
        raise ValueError("empty statement")
    aggregates = [
        type(n).__name__.lower() + ("_distinct" if n.find(exp.Distinct) else "")
        for n in tree.find_all(exp.AggFunc)
    ]
    joins = [(j.side or j.kind or "inner").lower() for j in tree.find_all(exp.Join)]
    wheres = list(tree.find_all(exp.Where))
    top = tree if isinstance(tree, exp.Select) else tree.find(exp.Select)
    projection = (
        (len(top.expressions), frozenset().union(*(_columns(e) for e in top.expressions)))
        if top is not None
        else (0, frozenset())
    )
    return Shape(
        tables=frozenset(t.name.lower() for t in tree.find_all(exp.Table)),
        joins=tuple(sorted(joins)),
        aggregates=tuple(sorted(aggregates)),
        group_by=frozenset().union(*(_columns(g) for g in tree.find_all(exp.Group))),
        having=sum(1 for _ in tree.find_all(exp.Having)),
        dates=_date_parts(tree, dialect),
        where_columns=frozenset().union(*(_columns(w) for w in wheres)),
        where_values=frozenset(  # date literals and intervals belong to date_logic
            str(lit.this).lower()
            for w in wheres
            for lit in w.find_all(exp.Literal)
            if not lit.find_ancestor(exp.Interval) and not _DATE_LITERAL.match(str(lit.this))
        ),
        projection=projection,
        order=tuple(_unqualified(o, dialect) for o in tree.find_all(exp.Ordered)),
        limits=tuple(_unqualified(lim, dialect) for lim in tree.find_all(exp.Limit)),
    )


def _try_shape(sql: str, dialect: str) -> Shape | None:
    try:
        return query_shape(sql, dialect)
    except (sqlglot.errors.SqlglotError, ValueError):
        return None


def structural_labels(pred: Shape, gold: Shape) -> list[str]:
    labels: list[str] = []
    if pred.tables != gold.tables or pred.joins != gold.joins:
        labels.append("wrong_join")
    if (pred.aggregates, pred.group_by, pred.having) != (
        gold.aggregates,
        gold.group_by,
        gold.having,
    ):
        labels.append("aggregation")
    if pred.dates != gold.dates:
        labels.append("date_logic")
    if (pred.where_columns, pred.where_values) != (gold.where_columns, gold.where_values):
        labels.append("filter")
    if pred.projection != gold.projection:
        labels.append("projection")
    if (pred.order, pred.limits) != (gold.order, gold.limits):
        labels.append("ordering_limit")
    return labels


def classify(item: ItemResult, gold_sql: str, dialect: str) -> list[str]:
    """Labels of a failed item, in ``CATEGORIES`` order (never empty)."""
    if item.status in ("match", "gold_error"):
        raise ValueError(f"item {item.id} did not fail (status {item.status})")
    sql = item.predicted_sql or ""
    if item.status == "missing" or not sql.strip():
        return ["missing"]
    reason = item.reason or ""
    labels: set[str] = set()
    pred = _try_shape(sql, dialect)
    if pred is None or (item.status == "invalid_sql" and _SYNTAX_ERROR.search(reason)):
        labels.add("syntax_error")
    if item.status == "invalid_sql" and _SCHEMA_ERROR.search(reason):
        labels.add("hallucinated_schema")
    gold = _try_shape(gold_sql, dialect)
    if pred is not None and gold is not None:
        labels.update(structural_labels(pred, gold))
    if item.status == "invalid_sql" and not labels & {"syntax_error", "hallucinated_schema"}:
        labels.add("execution_error")
    return [c for c in CATEGORIES if c in labels] or ["other"]


class FailureLabels(BaseModel):
    seed: int
    id: str
    status: str
    labels: list[str]


class TaxonomyEntry(BaseModel):
    eval_set: str
    system: str
    source: str  # metrics file
    seeds: list[int]
    n_scored: int  # scored items summed over seeds
    n_failures: int
    primary: dict[str, int]  # failures per primary label (sums to n_failures)
    labels: dict[str, int]  # failures carrying each label (multi-label)
    items: list[FailureLabels]


def taxonomy(result: EvalResult, cases: Sequence[EvalCase]) -> tuple[int, list[FailureLabels]]:
    """Scored items over all seeds, and the labels of every failed item."""
    gold = {c.id: c.sql for c in cases}
    dialect = DIALECTS[result.settings.engine]
    n_scored = 0
    out: list[FailureLabels] = []
    for run in result.runs:
        for item in run.items:
            if item.status == "gold_error":
                continue
            n_scored += 1
            if item.status != "match":
                if item.id not in gold:
                    raise ValueError(f"item {item.id!r} not in the eval file")
                labels = classify(item, gold[item.id], dialect)
                out.append(
                    FailureLabels(seed=run.seed, id=item.id, status=item.status, labels=labels)
                )
    return n_scored, out


def taxonomy_entry(
    eval_set: str, system: str, source: Path, result: EvalResult, cases: Sequence[EvalCase]
) -> TaxonomyEntry:
    n_scored, failures = taxonomy(result, cases)
    primary = Counter(f.labels[0] for f in failures)
    labels = Counter(label for f in failures for label in f.labels)
    return TaxonomyEntry(
        eval_set=eval_set,
        system=system,
        source=source.as_posix(),
        seeds=[r.seed for r in result.runs],
        n_scored=n_scored,
        n_failures=len(failures),
        primary={c: primary[c] for c in CATEGORIES if primary[c]},
        labels={c: labels[c] for c in CATEGORIES if labels[c]},
        items=failures,
    )


# --- overfitting diagnosis ---------------------------------------------------------------------


class CurveDiagnosis(BaseModel):
    run: str
    source: str
    n_eval_points: int
    best_eval_step: int | None
    best_eval_loss: float | None
    final_eval_step: int | None
    final_eval_loss: float | None
    rise_from_best: float | None  # (final - best) / best
    train_loss_at_best: float | None  # last train loss logged at or before the best eval step
    final_train_loss: float | None
    final_gap: float | None  # final eval loss - final train loss
    verdict: str  # no_eval_curve | still_improving | plateau | overfitting


def diagnose_curve(
    log_history: list[dict[str, Any]], run: str, source: str, tolerance: float = 0.05
) -> CurveDiagnosis:
    """Rule: ``overfitting`` when the final eval loss is at least ``tolerance`` (relative) above
    its minimum while the train loss kept falling after that minimum; ``still_improving`` when
    the minimum is the last eval point; ``plateau`` otherwise."""
    evals = [(int(e["step"]), float(e["eval_loss"])) for e in log_history if "eval_loss" in e]
    trains = [(int(e["step"]), float(e["loss"])) for e in log_history if "loss" in e]
    final_train = trains[-1][1] if trains else None
    if len(evals) < 2:
        last = evals[-1] if evals else (None, None)
        return CurveDiagnosis(
            run=run,
            source=source,
            n_eval_points=len(evals),
            best_eval_step=last[0],
            best_eval_loss=last[1],
            final_eval_step=last[0],
            final_eval_loss=last[1],
            rise_from_best=None,
            train_loss_at_best=None,
            final_train_loss=final_train,
            final_gap=None,
            verdict="no_eval_curve",
        )
    best_step, best = min(evals, key=lambda p: p[1])
    final_step, final = evals[-1]
    rise = (final - best) / best if best > 0 else None
    before = [loss for step, loss in trains if step <= best_step]
    at_best = before[-1] if before else None
    if best_step == final_step:
        verdict = "still_improving"
    elif (
        rise is not None
        and rise >= tolerance
        and at_best is not None
        and final_train is not None
        and final_train < at_best
    ):
        verdict = "overfitting"
    else:
        verdict = "plateau"
    return CurveDiagnosis(
        run=run,
        source=source,
        n_eval_points=len(evals),
        best_eval_step=best_step,
        best_eval_loss=best,
        final_eval_step=final_step,
        final_eval_loss=final,
        rise_from_best=rise,
        train_loss_at_best=at_best,
        final_train_loss=final_train,
        final_gap=None if final_train is None else final - final_train,
        verdict=verdict,
    )


def training_files(results_dir: Path) -> list[tuple[str, Path]]:
    """``(run name, train_metrics.json)`` of T08 runs and T10 sweep runs."""
    out = [(p.parent.name, p) for p in sorted((results_dir / "train").glob("*/train_metrics.json"))]
    for p in sorted((results_dir / "sweeps").glob("*/*/train_metrics.json")):
        out.append((f"{p.parent.parent.name}/{p.parent.name}", p))
    return out


# --- leakage audit -----------------------------------------------------------------------------


def sql_key(sql: str) -> str:
    return normalize_sql(sql).lower()


def sql_skeleton(sql: str) -> str:
    """SQL with string and number literals replaced by ``?`` (same query template)."""
    return _NUMBER.sub("?", _STRING.sub("?", sql_key(sql)))


def load_train_records(paths: Iterable[Path]) -> list[dict[str, Any]]:
    """T03/T04 JSONL records with ``question``, ``query`` and ``db_id``."""
    out: list[dict[str, Any]] = []
    for path in paths:
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if line.strip():
                record = json.loads(line)
                if not all(isinstance(record.get(k), str) for k in ("question", "query", "db_id")):
                    raise ValueError(f"{path}:{n}: needs string 'question', 'query', 'db_id'")
                out.append(record)
    return out


class LeakageAudit(BaseModel):
    name: str
    train_files: list[str]
    eval_files: list[str]
    fuzzy_threshold: float
    n_train: int
    n_eval: int
    question_exact: list[str]  # eval item ids
    question_fuzzy: list[str]
    sql_exact: list[str]
    sql_skeleton: list[str]  # informational: same template, different literals
    shared_databases: list[str]
    expected_shared_databases: list[str]  # by design (e.g. Quarry-domain data on Quarry's DB)
    verdict: str  # clean | leak_found


def leakage_audit(
    name: str,
    train: Sequence[dict[str, Any]],
    cases: Sequence[EvalCase],
    *,
    train_files: Sequence[str],
    eval_files: Sequence[str],
    fuzzy_threshold: float = 0.8,
    expected_shared: Sequence[str] = (),
) -> LeakageAudit:
    index = ContaminationIndex((r["question"] for r in train), fuzzy_threshold)
    sqls = {sql_key(r["query"]) for r in train}
    skeletons = {sql_skeleton(r["query"]) for r in train}
    exact: list[str] = []
    fuzzy: list[str] = []
    for case in cases:
        match = index.match(case.question)
        if match == "exact":
            exact.append(case.id)
        elif match == "fuzzy":
            fuzzy.append(case.id)
    sql_exact = [c.id for c in cases if sql_key(c.sql) in sqls]
    skeleton = [c.id for c in cases if sql_skeleton(c.sql) in skeletons]
    shared = sorted({r["db_id"] for r in train} & {c.db_id for c in cases})
    unexpected = set(shared) - set(expected_shared)
    leak = bool(exact or fuzzy or sql_exact or unexpected)
    return LeakageAudit(
        name=name,
        train_files=list(train_files),
        eval_files=list(eval_files),
        fuzzy_threshold=fuzzy_threshold,
        n_train=len(train),
        n_eval=len(cases),
        question_exact=exact,
        question_fuzzy=fuzzy,
        sql_exact=sql_exact,
        sql_skeleton=skeleton,
        shared_databases=shared,
        expected_shared_databases=sorted(expected_shared),
        verdict="leak_found" if leak else "clean",
    )


# --- catastrophic-forgetting check -------------------------------------------------------------


class GeneralItem(BaseModel):
    id: str
    category: str
    prompt: str
    answers: list[str]  # any one, as a whole phrase of the normalized reply, counts as correct


def load_general_items(path: Path) -> list[GeneralItem]:
    items = [GeneralItem.model_validate(r) for r in json.loads(path.read_text(encoding="utf-8"))]
    if len({i.id for i in items}) != len(items):
        raise ValueError(f"{path}: duplicate ids")
    return items


def normalize_answer(text: str) -> str:
    """Lowercase words and numbers; a dot survives only between digits ("8.9" is not "9")."""
    return " ".join(_NON_ANSWER.sub(" ", _BARE_DOT.sub(" ", text.lower())).split())


def answer_correct(reply: str, answers: Sequence[str]) -> bool:
    text = f" {normalize_answer(reply)} "
    return any(f" {normalize_answer(a)} " in text for a in answers)


class ModelScore(BaseModel):
    model: str
    accuracy: float
    ci_low: float
    ci_high: float
    by_category: dict[str, float]
    diff_vs_base: float | None  # accuracy - base accuracy, paired over the same items
    diff_ci_low: float | None
    diff_ci_high: float | None
    replies: dict[str, str]
    correct: dict[str, bool]


class ForgettingCheck(BaseModel):
    general_file: str
    n_items: int
    max_new_tokens: int
    confidence: float
    bootstrap_samples: int
    models: list[ModelScore]  # the first is the base model


def score_forgetting(
    items: Sequence[GeneralItem],
    replies: dict[str, list[str]],  # model -> replies in item order; first model = base
    *,
    general_file: str,
    max_new_tokens: int,
    samples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> ForgettingCheck:
    def ci(values: list[float]) -> tuple[float, float]:
        out = bootstrap_ci(values, samples=samples, confidence=confidence, seed=seed)
        assert out is not None
        return out

    base: list[float] | None = None
    models: list[ModelScore] = []
    for model, texts in replies.items():
        ok = [
            1.0 if answer_correct(t, i.answers) else 0.0 for t, i in zip(texts, items, strict=True)
        ]
        low, high = ci(ok)
        cats: dict[str, list[float]] = {}
        for item, v in zip(items, ok, strict=True):
            cats.setdefault(item.category, []).append(v)
        diff = d_low = d_high = None
        if base is None:
            base = ok
        else:
            deltas = [a - b for a, b in zip(ok, base, strict=True)]
            diff = sum(deltas) / len(deltas)
            d_low, d_high = ci(deltas)
        models.append(
            ModelScore(
                model=model,
                accuracy=sum(ok) / len(ok),
                ci_low=low,
                ci_high=high,
                by_category={k: sum(v) / len(v) for k, v in sorted(cats.items())},
                diff_vs_base=diff,
                diff_ci_low=d_low,
                diff_ci_high=d_high,
                replies={i.id: t for i, t in zip(items, texts, strict=True)},
                correct={i.id: v == 1.0 for i, v in zip(items, ok, strict=True)},
            )
        )
    return ForgettingCheck(
        general_file=general_file,
        n_items=len(items),
        max_new_tokens=max_new_tokens,
        confidence=confidence,
        bootstrap_samples=samples,
        models=models,
    )


# --- CLI ---------------------------------------------------------------------------------------


class AnalysisSettings(BaseModel):
    """Hashed into the metadata of every analysis file."""

    command: str
    args: dict[str, Any]


def _write(out_dir: Path, name: str, payload: dict[str, Any], args: dict[str, Any]) -> Path:
    settings = AnalysisSettings(command=name, args=args)
    path = write_result(out_dir / f"{name}.json", payload, collect_metadata(settings, 0))
    print(f"wrote {path}")
    return path


def _eval_overrides(pairs: Sequence[str]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for pair in pairs:
        name, sep, path = pair.partition("=")
        if not sep:
            raise ValueError(f"--eval-file expects NAME=PATH, got {pair!r}")
        out[name] = Path(path)
    return out


def run_taxonomy(results_dir: Path, overrides: dict[str, Path]) -> list[TaxonomyEntry]:
    evals, _ = discover(results_dir)
    cache: dict[Path, list[EvalCase]] = {}
    entries: list[TaxonomyEntry] = []
    for e in evals:
        path = overrides.get(e.eval_set, Path(e.result.settings.eval_file))
        if not path.is_file():
            print(
                f"skipped {e.path}: eval file {path} not found (pass --eval-file {e.eval_set}=PATH)"
            )
            continue
        if path not in cache:
            cache[path] = load_eval_cases(path)
        entries.append(taxonomy_entry(e.eval_set, e.system, e.path, e.result, cache[path]))
    return entries


def run_forgetting(
    models: Sequence[str], items: Sequence[GeneralItem], max_new_tokens: int, batch_size: int
) -> dict[str, list[str]]:
    from whetstone.generate import generate, load_model
    from whetstone.repro import set_seed

    set_seed(0)
    prompts = [[{"role": "user", "content": i.prompt}] for i in items]
    out: dict[str, list[str]] = {}
    for name in models:
        model, tokenizer = load_model(name)
        out[name] = generate(
            model, tokenizer, prompts, batch_size=batch_size, max_new_tokens=max_new_tokens
        )
        del model
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    sub = parser.add_subparsers(dest="command", required=True)
    tax = sub.add_parser("taxonomy", help="failure labels of every metrics file")
    tax.add_argument(
        "--eval-file",
        action="append",
        default=[],
        metavar="EVAL_SET=PATH",
        help="gold eval file (default: the path recorded in the metrics file)",
    )
    ovf = sub.add_parser("overfitting", help="diagnose every eval-loss curve")
    ovf.add_argument("--tolerance", type=float, default=0.05)
    leak = sub.add_parser("leakage", help="training records vs evaluation items")
    leak.add_argument("--name", required=True, help="output: results/analysis/leakage_<name>.json")
    leak.add_argument("--train", type=Path, nargs="+", required=True)
    leak.add_argument("--eval", type=Path, nargs="+", required=True)
    leak.add_argument("--fuzzy-threshold", type=float, default=0.8)
    leak.add_argument("--expected-shared-db", action="append", default=[])
    fgt = sub.add_parser("forgetting", help="general-capability check (loads every model)")
    fgt.add_argument("--model", action="append", required=True, help="first = base model")
    fgt.add_argument("--general-file", type=Path, default=Path("data/general_check.json"))
    fgt.add_argument("--max-new-tokens", type=int, default=64)
    fgt.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args(argv)

    out_dir = args.results_dir / RESULTS_SUBDIR
    if args.command == "taxonomy":
        overrides = _eval_overrides(args.eval_file)
        entries = run_taxonomy(args.results_dir, overrides)
        payload = {"categories": list(CATEGORIES), "entries": [e.model_dump() for e in entries]}
        _write(out_dir, "taxonomy", payload, {"eval_file": sorted(args.eval_file)})
        for e in entries:
            print(f"{e.eval_set} {e.system}: {e.n_failures}/{e.n_scored} failed {e.primary}")
    elif args.command == "overfitting":
        diagnoses = []
        for run, path in training_files(args.results_dir):
            data = json.loads(path.read_text(encoding="utf-8"))
            d = diagnose_curve(data["log_history"], run, path.as_posix(), args.tolerance)
            diagnoses.append(d)
            print(f"{run}: {d.verdict}")
        payload = {"tolerance": args.tolerance, "runs": [d.model_dump() for d in diagnoses]}
        _write(out_dir, "overfitting", payload, {"tolerance": args.tolerance})
    elif args.command == "leakage":
        cases = [c for path in args.eval for c in load_eval_cases(path)]
        audit = leakage_audit(
            args.name,
            load_train_records(args.train),
            cases,
            train_files=[p.as_posix() for p in args.train],
            eval_files=[p.as_posix() for p in args.eval],
            fuzzy_threshold=args.fuzzy_threshold,
            expected_shared=args.expected_shared_db,
        )
        _write(
            out_dir,
            f"leakage_{args.name}",
            audit.model_dump(),
            audit.model_dump(include={"name", "train_files", "eval_files", "fuzzy_threshold"}),
        )
        print(
            f"{audit.name}: {audit.verdict} (question exact {len(audit.question_exact)}, "
            f"fuzzy {len(audit.question_fuzzy)}, SQL exact {len(audit.sql_exact)}, "
            f"skeleton {len(audit.sql_skeleton)}, shared DBs {audit.shared_databases})"
        )
    else:
        items = load_general_items(args.general_file)
        replies = run_forgetting(args.model, items, args.max_new_tokens, args.batch_size)
        check = score_forgetting(
            items,
            replies,
            general_file=args.general_file.as_posix(),
            max_new_tokens=args.max_new_tokens,
        )
        _write(
            out_dir,
            "forgetting",
            check.model_dump(),
            {
                "models": args.model,
                "general_file": args.general_file.as_posix(),
                "max_new_tokens": args.max_new_tokens,
            },
        )
        for m in check.models:
            print(f"{m.model}: {m.accuracy:.3f} [{m.ci_low:.3f}, {m.ci_high:.3f}]")


if __name__ == "__main__":
    main()
