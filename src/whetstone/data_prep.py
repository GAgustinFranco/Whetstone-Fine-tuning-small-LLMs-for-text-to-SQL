"""Training-data pipeline: Spider-format sources -> chat-format train/val JSONL + stats.

Usage: ``uv run python -m whetstone.data_prep --config configs/base.yaml [--tokenizer ID|DIR]``

Steps, in order (each one's count goes into stats.json):
1. load the training files and normalize whitespace (question and SQL);
2. deduplicate on (database, normalized question), keeping the first occurrence;
3. drop every example on a database that appears in the exclusion files (evaluation DBs);
4. drop questions that match an evaluation question exactly, then fuzzily;
5. build prompt/completion messages and drop examples longer than ``model.max_seq_length``
   tokens under the base model's chat template;
6. split by database (no database in two splits) and write ``<split>.jsonl`` and stats.json.
"""

import argparse
import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from whetstone.config import RunConfig, load_config
from whetstone.contamination import ContaminationIndex, load_exclusions, normalize_question
from whetstone.metadata import collect_metadata, write_result
from whetstone.prompt import Message, build_completion, build_prompt
from whetstone.repro import split_by_group
from whetstone.schema import schema_from_sqlite, serialize_schema

TokenCounter = Callable[[list[Message]], int]


@dataclass(frozen=True)
class Example:
    db_id: str
    question: str
    query: str


def normalize_sql(sql: str) -> str:
    """Collapse whitespace and drop trailing semicolons."""
    return " ".join(sql.split()).rstrip(";").rstrip()


def load_spider_examples(path: str | Path) -> list[Example]:
    """Read a Spider-format JSON file (list of objects with db_id, question, query)."""
    records = json.loads(Path(path).read_text(encoding="utf-8"))
    return [
        Example(
            db_id=r["db_id"],
            question=" ".join(r["question"].split()),
            query=normalize_sql(r["query"]),
        )
        for r in records
    ]


def deduplicate(examples: Iterable[Example]) -> list[Example]:
    """Keep the first example per (db_id, normalized question)."""
    seen: set[tuple[str, str]] = set()
    out = []
    for ex in examples:
        key = (ex.db_id, normalize_question(ex.question))
        if key not in seen:
            seen.add(key)
            out.append(ex)
    return out


def make_token_counter(tokenizer: Any) -> TokenCounter:
    """Count tokens of a full conversation rendered with the tokenizer's chat template."""

    def count(messages: list[Message]) -> int:
        text = tokenizer.apply_chat_template(messages, tokenize=False)
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    return count


def length_stats(values: list[int]) -> dict[str, float | int | None]:
    """min/mean/p50/p95/max (nearest-rank percentiles); None for an empty list."""
    if not values:
        return {"min": None, "mean": None, "p50": None, "p95": None, "max": None}
    s = sorted(values)

    def pct(p: int) -> int:
        rank = -(-len(s) * p // 100)  # ceil(n * p / 100), 1-based
        return s[max(rank, 1) - 1]

    return {
        "min": s[0],
        "mean": round(sum(s) / len(s), 2),
        "p50": pct(50),
        "p95": pct(95),
        "max": s[-1],
    }


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_pipeline(config: RunConfig, count_tokens: TokenCounter) -> dict[str, Any]:
    """Run every step and write the outputs to ``config.data.output_dir``; return the stats."""
    data = config.data
    examples: list[Example] = []
    for name in data.train_files:
        examples.extend(load_spider_examples(data.spider_dir / name))
    counts: dict[str, int] = {"raw": len(examples)}

    examples = deduplicate(examples)
    counts["removed_duplicates"] = counts["raw"] - len(examples)

    exclusions = load_exclusions(data.exclude_files)
    eval_dbs = {e.db_id for e in exclusions if e.db_id is not None}
    kept = [ex for ex in examples if ex.db_id not in eval_dbs]
    counts["removed_eval_database"] = len(examples) - len(kept)

    index = ContaminationIndex((e.question for e in exclusions), data.fuzzy_threshold)
    contaminated: list[dict[str, str]] = []
    clean: list[Example] = []
    for ex in kept:
        match = index.match(ex.question)
        if match is None:
            clean.append(ex)
        else:
            contaminated.append({"db_id": ex.db_id, "question": ex.question, "match": match})
    counts["removed_contaminated_exact"] = sum(c["match"] == "exact" for c in contaminated)
    counts["removed_contaminated_fuzzy"] = sum(c["match"] == "fuzzy" for c in contaminated)

    schemas: dict[str, str] = {}
    records: list[dict[str, Any]] = []
    too_long = 0
    for ex in clean:
        if ex.db_id not in schemas:
            db_path = data.spider_dir / data.database_dir / ex.db_id / f"{ex.db_id}.sqlite"
            if not db_path.is_file():
                raise FileNotFoundError(f"database for {ex.db_id!r} not found: {db_path}")
            schemas[ex.db_id] = serialize_schema(schema_from_sqlite(db_path))
        prompt = build_prompt(schemas[ex.db_id], ex.question)
        completion = build_completion(ex.query)
        n_tokens = count_tokens(prompt + completion)
        if n_tokens > config.model.max_seq_length:
            too_long += 1
            continue
        records.append(
            {
                "db_id": ex.db_id,
                "question": ex.question,
                "query": ex.query,
                "prompt": prompt,
                "completion": completion,
                "n_tokens": n_tokens,
            }
        )
    counts["removed_too_long"] = too_long
    counts["kept"] = len(records)

    splits = split_by_group(records, lambda r: r["db_id"], config.split, config.seed)
    dbs_per_split = {name: {r["db_id"] for r in rows} for name, rows in splits.items()}
    names = list(dbs_per_split)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            if dbs_per_split[a] & dbs_per_split[b]:
                raise AssertionError(f"database overlap between {a} and {b}")

    data.output_dir.mkdir(parents=True, exist_ok=True)
    split_stats: dict[str, Any] = {}
    for name, rows in splits.items():
        if name == "test" and not rows:
            continue  # no internal test split configured
        _write_jsonl(data.output_dir / f"{name}.jsonl", rows)
        split_stats[name] = {
            "examples": len(rows),
            "databases": len(dbs_per_split[name]),
            "tokens": length_stats([r["n_tokens"] for r in rows]),
        }
    _write_jsonl(data.output_dir / "contaminated.jsonl", contaminated)

    stats: dict[str, Any] = {
        "tokenizer_max_seq_length": config.model.max_seq_length,
        "fuzzy_threshold": data.fuzzy_threshold,
        "train_files": list(data.train_files),
        "exclude_files": [str(p) for p in data.exclude_files],
        "exclusion_questions": len(exclusions),
        "exclusion_databases": len(eval_dbs),
        "counts": counts,
        "splits": split_stats,
    }
    write_result(data.output_dir / "stats.json", stats, collect_metadata(config, config.seed))
    return stats


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument(
        "--tokenizer", help="tokenizer id or local dir (default: the config's model.name)"
    )
    args = parser.parse_args(argv)
    config = load_config(args.config, RunConfig)

    from transformers import AutoTokenizer  # heavy import, only needed by the CLI

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or config.model.name)
    stats = run_pipeline(config, make_token_counter(tokenizer))
    print(json.dumps({"counts": stats["counts"], "splits": stats["splits"]}, indent=2))
    print(f"wrote {config.data.output_dir}")


if __name__ == "__main__":
    main()
