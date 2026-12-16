"""Edge cases of the result-set comparison rules (docs/EVALUATION.md)."""

from datetime import UTC, date, datetime, timedelta, timezone
from decimal import Decimal
from typing import Any

from whetstone.compare import cells_equal, compare_results, normalize


def ok(pred: list[tuple[Any, ...]], gold: list[tuple[Any, ...]], order: bool = False) -> bool:
    width_p = len(pred[0]) if pred else len(gold[0]) if gold else 1
    width_g = len(gold[0]) if gold else width_p
    return compare_results(
        pred,
        [f"p{i}" for i in range(width_p)],
        gold,
        [f"g{i}" for i in range(width_g)],
        order_matters=order,
    ).ok


def test_column_names_are_ignored() -> None:
    assert compare_results([(1,)], ["n"], [(1,)], ["count"], order_matters=False).ok


def test_extra_column_is_a_miss() -> None:
    m = compare_results([(1, "a")], ["id", "name"], [("a",)], ["name"], order_matters=False)
    assert not m.ok and m.reason is not None and "column count" in m.reason


def test_swapped_columns_match() -> None:
    assert ok([("a", 1), ("b", 2)], [(1, "a"), (2, "b")])


def test_swapped_columns_with_order_matters() -> None:
    assert ok([("a", 1), ("b", 2)], [(1, "a"), (2, "b")], order=True)
    assert not ok([("b", 2), ("a", 1)], [(1, "a"), (2, "b")], order=True)


def test_row_order_ignored_unless_order_matters() -> None:
    assert ok([(2,), (1,)], [(1,), (2,)])
    m = compare_results([(2,), (1,)], ["x"], [(1,), (2,)], ["x"], order_matters=True)
    assert not m.ok and m.reason == "same rows, different order"


def test_duplicates_count() -> None:
    assert not ok([(1,), (1,), (2,)], [(1,), (2,), (2,)])
    assert not ok([(1,), (2,)], [(1,), (1,), (2,)])


def test_numeric_tolerance_and_types() -> None:
    assert ok([(Decimal("12.35"),)], [(12.345678,)])  # gold rounding vs unrounded
    assert ok([(3,)], [(3.0,)])
    assert not ok([(0.25,)], [(25,)])  # ratio vs percentage
    assert cells_equal(normalize(1e9), normalize(1e9 + 1))  # relative tolerance
    assert not ok([(1.0,)], [(1.02,)])


def test_booleans_are_not_numbers() -> None:
    assert not ok([(True,)], [(1,)])
    assert ok([(True,)], [(True,)])


def test_timestamps_in_utc_and_dates_as_midnight() -> None:
    local = datetime(2024, 1, 1, 3, 0, tzinfo=timezone(timedelta(hours=3)))
    assert ok([(local,)], [(datetime(2024, 1, 1, 0, 0),)])
    assert ok([(datetime(2024, 3, 1, tzinfo=UTC),)], [(date(2024, 3, 1),)])
    assert not ok([(date(2024, 3, 2),)], [(date(2024, 3, 1),)])


def test_strings_stripped_but_case_sensitive_and_null_only_null() -> None:
    assert ok([(" Ana ",)], [("Ana",)])
    assert not ok([("ana",)], [("Ana",)])
    assert ok([(None,)], [(None,)])
    assert not ok([(None,)], [(0,)])
    assert not ok([("",)], [(None,)])


def test_truncated_never_matches() -> None:
    m = compare_results([(1,)], ["x"], [(1,)], ["x"], order_matters=False, truncated=True)
    assert not m.ok


def test_empty_results_match() -> None:
    assert compare_results([], ["a"], [], ["b"], order_matters=False).ok


def test_tolerance_across_sort_boundary_uses_greedy_fallback() -> None:
    # 0.006 rounds to 0.01 and 0.004 to 0.0, so sorting pairs the wrong rows; both are equal
    # within 0.01, which the greedy fallback finds.
    assert ok([(0.006, "a"), (0.001, "b")], [(0.004, "a"), (0.002, "b")])
