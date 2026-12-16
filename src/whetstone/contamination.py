"""Contamination checks of training questions against evaluation questions.

Two levels, both on normalized text (lowercase, punctuation removed, whitespace collapsed):

- exact: the normalized strings are equal;
- fuzzy: the Jaccard similarity of their word sets is >= a threshold. Word sets ignore order, so
  this errs on the side of removing too much (e.g. swapped entities), which is the safe side.
"""

import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

_NON_WORD = re.compile(r"[\W_]+")

Match = Literal["exact", "fuzzy"]


def normalize_question(text: str) -> str:
    """Lowercase, replace punctuation with spaces and collapse whitespace."""
    return _NON_WORD.sub(" ", text.lower()).strip()


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


@dataclass(frozen=True)
class EvalQuestion:
    question: str
    db_id: str | None = None


def load_exclusions(paths: Sequence[str | Path]) -> list[EvalQuestion]:
    """Read evaluation questions to exclude from training.

    Supported formats: ``.json`` (a list of objects, Spider style), ``.jsonl`` (one object per
    line); objects need a ``question`` key and may have a ``db_id``. ``.txt``: one question per
    line. A missing file is an error: silently skipping it would disable the check.
    """
    out: list[EvalQuestion] = []
    for raw_path in paths:
        path = Path(raw_path)
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".txt":
            out.extend(EvalQuestion(line.strip()) for line in text.splitlines() if line.strip())
            continue
        if path.suffix == ".json":
            records = json.loads(text)
        elif path.suffix == ".jsonl":
            records = [json.loads(line) for line in text.splitlines() if line.strip()]
        else:
            raise ValueError(f"{path}: unsupported exclusion file type {path.suffix!r}")
        if not isinstance(records, list):
            raise ValueError(f"{path}: expected a list of objects")
        for record in records:
            if not isinstance(record, dict) or not isinstance(record.get("question"), str):
                raise ValueError(f"{path}: every record needs a string 'question'")
            db_id = record.get("db_id")
            out.append(EvalQuestion(record["question"], db_id if isinstance(db_id, str) else None))
    return out


class ContaminationIndex:
    """Answers "is this question (near-)identical to an evaluation question?"."""

    def __init__(self, questions: Iterable[str], fuzzy_threshold: float) -> None:
        if not 0.0 < fuzzy_threshold <= 1.0:
            raise ValueError("fuzzy_threshold must be in (0, 1]")
        self.threshold = fuzzy_threshold
        normalized = {normalize_question(q) for q in questions}
        normalized.discard("")
        self._exact = normalized
        # Sorted so results never depend on set iteration order.
        self._word_sets = [frozenset(q.split()) for q in sorted(normalized)]

    def match(self, question: str) -> Match | None:
        norm = normalize_question(question)
        if not norm:
            return None
        if norm in self._exact:
            return "exact"
        words = frozenset(norm.split())
        n = len(words)
        for other in self._word_sets:
            m = len(other)
            # Jaccard <= min/max of the set sizes: skip pairs that cannot reach the threshold.
            if min(n, m) < self.threshold * max(n, m):
                continue
            if jaccard(words, other) >= self.threshold:
                return "fuzzy"
        return None
