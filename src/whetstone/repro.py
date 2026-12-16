"""Seeding and deterministic, database-level data splits."""

import importlib
import random
from collections.abc import Callable, Hashable, Sequence
from typing import Any

from whetstone.config import SplitConfig


def set_seed(seed: int) -> None:
    """Seed Python, and NumPy/PyTorch when they are installed.

    Note: string hashing (PYTHONHASHSEED) cannot be changed from inside a running process, which
    is why ``split_by_group`` never relies on set/dict iteration order.
    """
    random.seed(seed)
    numpy: Any = _optional_import("numpy")
    if numpy is not None:
        numpy.random.seed(seed)
    torch: Any = _optional_import("torch")
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def _optional_import(name: str) -> object | None:
    try:
        return importlib.import_module(name)
    except ImportError:
        return None


def split_by_group[T](
    items: Sequence[T],
    group_of: Callable[[T], Hashable],
    split: SplitConfig,
    seed: int,
) -> dict[str, list[T]]:
    """Split ``items`` into train/val/test so that no group (database) spans two splits.

    Groups are sorted by their string form before shuffling with a private RNG, so the result
    depends only on the data and the seed, not on input order or global random state.
    """
    groups = sorted({group_of(item) for item in items}, key=str)
    random.Random(seed).shuffle(groups)

    n = len(groups)
    n_train = round(n * split.train)
    n_val = round(n * split.val)
    assignment: dict[Hashable, str] = {}
    for i, group in enumerate(groups):
        if i < n_train:
            assignment[group] = "train"
        elif i < n_train + n_val:
            assignment[group] = "val"
        else:
            assignment[group] = "test"

    result: dict[str, list[T]] = {"train": [], "val": [], "test": []}
    for item in items:
        result[assignment[group_of(item)]].append(item)
    return result
