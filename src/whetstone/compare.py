"""Execution match: does a predicted result set equal the gold result set?

The rules reimplement Quarry's (``apps/api/evals/README.md``, "Result comparison rules") so a
Whetstone score and a Quarry score mean the same thing. Documented in docs/EVALUATION.md.

- Column names are ignored (aliases do not matter), but the column count must equal the gold's.
  Columns may come in another order: predicted columns are paired with the gold column that
  holds the same (rounded, sorted) values.
- Rows are a multiset (order-insensitive, duplicates count) unless ``order_matters``; then row
  order must match too. Row counts must be equal.
- Numbers (int, float, Decimal) match within 0.01 absolute or 1e-6 relative tolerance. A ratio
  and the same value as a percentage (0.25 vs 25) differ. Booleans are not numbers.
- Timestamps are compared in UTC; a naive timestamp is taken as UTC and a date as midnight.
- Strings match after stripping surrounding spaces (case-sensitive); NULL matches only NULL.
- A truncated predicted result never matches.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Any

ABS_TOL = 0.01
REL_TOL = 1e-6
# Above this many rows, skip the quadratic greedy fallback after a failed sorted comparison.
MAX_GREEDY_ROWS = 2_000

Row = tuple[Any, ...]


@dataclass(frozen=True)
class Match:
    ok: bool
    reason: str | None = None  # why it did not match; None when ok


def normalize(value: Any) -> Any:
    """Map values of equivalent meaning from either engine to one Python type."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int | float | Decimal):
        return float(value)
    if isinstance(value, datetime):
        return value.astimezone(UTC).replace(tzinfo=None) if value.tzinfo else value
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day)
    if isinstance(value, str):
        return value.strip()
    return value


def cells_equal(a: Any, b: Any) -> bool:
    """Equality of two normalized cells, with the numeric tolerance."""
    if isinstance(a, bool) or isinstance(b, bool):  # Python says True == 1.0
        return type(a) is type(b) and a == b
    if isinstance(a, float) and isinstance(b, float):  # every number is a float after normalize
        if math.isnan(a) or math.isnan(b):
            return math.isnan(a) and math.isnan(b)
        return math.isclose(a, b, rel_tol=REL_TOL, abs_tol=ABS_TOL)
    return bool(a == b)


def _sort_key(value: Any) -> tuple[int, Any]:
    """Total order over mixed normalized cells; numbers are rounded so near values group."""
    if value is None:
        return (0, 0)
    if isinstance(value, bool):
        return (1, int(value))
    if isinstance(value, float):
        return (2, 0.0 if math.isnan(value) else round(value, 2))
    if isinstance(value, datetime):
        return (3, value.isoformat())
    if isinstance(value, str):
        return (4, value)
    return (5, repr(value))


def _rows_equal(a: Row, b: Row) -> bool:
    return all(cells_equal(x, y) for x, y in zip(a, b, strict=True))


def _multiset_equal(pred: list[Row], gold: list[Row]) -> bool:
    def key(row: Row) -> tuple[tuple[int, Any], ...]:
        return tuple(_sort_key(v) for v in row)

    if all(
        _rows_equal(p, g) for p, g in zip(sorted(pred, key=key), sorted(gold, key=key), strict=True)
    ):
        return True
    if len(gold) > MAX_GREEDY_ROWS:
        return False
    # Rounding for the sort can split values that are equal within tolerance: match greedily.
    unmatched = list(pred)
    for row in gold:
        for i, candidate in enumerate(unmatched):
            if _rows_equal(candidate, row):
                del unmatched[i]
                break
        else:
            return False
    return True


def _column_order(pred: list[Row], gold: list[Row], width: int) -> list[int] | None:
    """Predicted column index for each gold column, paired by their sorted rounded values."""

    def signature(rows: list[Row], col: int) -> tuple[tuple[int, Any], ...]:
        return tuple(sorted(_sort_key(row[col]) for row in rows))

    pred_sigs = [signature(pred, c) for c in range(width)]
    order: list[int] = []
    for col in range(width):
        target = signature(gold, col)
        free = [c for c in range(width) if c not in order and pred_sigs[c] == target]
        if not free:
            return None
        order.append(free[0])
    return order


def compare_results(
    pred_rows: Sequence[Sequence[Any]],
    pred_columns: Sequence[str],
    gold_rows: Sequence[Sequence[Any]],
    gold_columns: Sequence[str],
    *,
    order_matters: bool,
    truncated: bool = False,
) -> Match:
    """Execution match of a predicted result against the gold result (see module rules)."""
    if truncated:
        return Match(False, "predicted result was truncated")
    width = len(gold_columns)
    if len(pred_columns) != width:
        return Match(False, f"column count {len(pred_columns)} != gold {width}")
    if len(pred_rows) != len(gold_rows):
        return Match(False, f"row count {len(pred_rows)} != gold {len(gold_rows)}")
    pred = [tuple(normalize(v) for v in row) for row in pred_rows]
    gold = [tuple(normalize(v) for v in row) for row in gold_rows]

    def equal(rows: list[Row]) -> bool:
        if order_matters:
            return all(_rows_equal(p, g) for p, g in zip(rows, gold, strict=True))
        return _multiset_equal(rows, gold)

    if equal(pred):
        return Match(True)
    order = _column_order(pred, gold, width)
    rows = pred if order is None else [tuple(row[c] for c in order) for row in pred]
    if order is not None and order != list(range(width)) and equal(rows):
        return Match(True)
    if order_matters and _multiset_equal(rows, gold):
        return Match(False, "same rows, different order")
    return Match(False, "values differ")
