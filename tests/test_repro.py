import random

from whetstone.config import SplitConfig
from whetstone.repro import set_seed, split_by_group

Row = tuple[str, int]
ROWS: list[Row] = [(f"db_{i % 20}", i) for i in range(200)]


def _db(row: Row) -> str:
    return row[0]


def test_same_seed_gives_identical_splits() -> None:
    a = split_by_group(ROWS, _db, SplitConfig(), seed=7)
    b = split_by_group(ROWS, _db, SplitConfig(), seed=7)
    assert a == b


def test_split_ignores_input_order_and_global_rng() -> None:
    a = split_by_group(ROWS, _db, SplitConfig(), seed=7)
    shuffled = ROWS.copy()
    random.Random(0).shuffle(shuffled)
    random.seed(123)
    b = split_by_group(shuffled, _db, SplitConfig(), seed=7)
    assert {k: sorted(v) for k, v in a.items()} == {k: sorted(v) for k, v in b.items()}


def test_different_seed_changes_split() -> None:
    a = split_by_group(ROWS, _db, SplitConfig(), seed=1)
    b = split_by_group(ROWS, _db, SplitConfig(), seed=2)
    assert a != b


def test_no_database_in_two_splits_and_nothing_lost() -> None:
    parts = split_by_group(ROWS, _db, SplitConfig(), seed=3)
    dbs = {name: {_db(r) for r in rows} for name, rows in parts.items()}
    assert dbs["train"].isdisjoint(dbs["val"])
    assert dbs["train"].isdisjoint(dbs["test"])
    assert dbs["val"].isdisjoint(dbs["test"])
    assert sum(len(v) for v in parts.values()) == len(ROWS)
    assert [len(dbs[k]) for k in ("train", "val", "test")] == [16, 2, 2]


def test_set_seed_makes_python_random_repeatable() -> None:
    set_seed(5)
    first = [random.random() for _ in range(3)]
    set_seed(5)
    assert [random.random() for _ in range(3)] == first
