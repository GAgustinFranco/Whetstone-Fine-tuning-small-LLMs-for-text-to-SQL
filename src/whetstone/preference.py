"""Preference tuning with execution feedback: SFT samples -> preference pairs -> DPO (T16).

Usage (GPU; see docs/RUNBOOK.md section 3.8 for the exact Colab/Kaggle cells)::

    uv run python -m whetstone.preference pairs --config configs/dpo.yaml --split train
    uv run python -m whetstone.preference pairs --config configs/dpo.yaml --split val
    uv run python -m whetstone.preference train --config configs/dpo.yaml

``pairs`` samples ``num_samples`` candidates per training prompt from the SFT adapter (T08),
executes each one and the gold SQL on the record's own training database (Spider train SQLite or
the T04 Quarry-domain PostgreSQL DB) and keeps one pair per prompt that has both a correct
candidate (same result as the gold, ``whetstone.evaluate.score_item``) and an incorrect one
(wrong result or execution error). Prompts where every candidate is right, or every one is wrong,
give no pair. Prompts come only from training files; before sampling, every record is checked
against the evaluation questions and databases (Spider dev/test, Quarry's eval sets) and the run
stops on any hit. Sampling is done in chunks appended to ``<split>_candidates.jsonl``, each with
its own seed, so re-running the same command resumes after a disconnect.

``train`` continues training the SFT adapter with TRL's ``DPOTrainer`` (sigmoid DPO loss). The
reference policy is the SFT adapter itself: TRL copies it into a frozen ``ref`` adapter, so no
second model is loaded. Checkpoints and resume work as in ``whetstone.train``; the final adapter
(``default`` only) goes to ``<output_dir>/adapter`` and is evaluated like any T08 adapter.
"""

import argparse
import hashlib
import json
import random
import time
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from whetstone.config import RunConfig, StrictModel, load_config
from whetstone.contamination import ContaminationIndex, load_exclusions
from whetstone.evaluate import (
    _ORDER_BY,
    EvalCase,
    Executor,
    PostgresExecutor,
    QueryResult,
    SqliteExecutor,
    score_item,
)
from whetstone.generate import extract_sql
from whetstone.metadata import collect_metadata, write_result
from whetstone.prompt import Message, build_completion
from whetstone.quarry_domain import DB_ID
from whetstone.repro import set_seed
from whetstone.train import ADAPTER_DIR, CHECKPOINT_DIR, Precision, _callbacks, subsample

Split = Literal["train", "val"]
Sampler = Callable[[list[list[Message]]], list[list[str]]]
WRONG = ("mismatch", "invalid_sql")  # statuses that make a candidate a "rejected" answer


class PairSettings(StrictModel):
    """How preference pairs are sampled from the SFT adapter (only training data and DBs)."""

    # T03/T04 training JSONL. ``val_files`` = held-out Spider training DBs, for the DPO eval loss.
    train_files: tuple[Path, ...] = (
        Path("data/processed/spider/train.jsonl"),
        Path("data/processed/quarry/quarry_domain.jsonl"),
    )
    val_files: tuple[Path, ...] = (Path("data/processed/spider/val.jsonl"),)
    max_train_prompts: int | None = Field(default=2000, gt=0)
    max_val_prompts: int | None = Field(default=200, gt=0)
    subset_seed: int = Field(default=0, ge=0)
    num_samples: int = Field(default=4, ge=2)
    temperature: float = Field(default=0.8, gt=0.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    max_new_tokens: int = Field(default=256, gt=0)
    batch_size: int = Field(default=8, gt=0, description="prompts per generate() call")
    chunk_size: int = Field(default=64, gt=0, description="prompts per resumable chunk")
    database_dir: Path = Path("data/raw/spider/spider_data/database")
    timeout_s: float = Field(default=10.0, gt=0.0)
    output_dir: Path = Path("data/processed/preference")


class DpoSettings(StrictModel):
    """DPO hyperparameters (untuned defaults; LoRA rank etc. come from the SFT adapter)."""

    sft_run: str = Field(default="lora-qwen05b", min_length=1, description="results/train/<run>")
    sft_adapter: Path = Path("outputs/lora-qwen05b/adapter")
    beta: float = Field(default=0.1, gt=0.0)
    learning_rate: float = Field(default=1e-5, gt=0.0)
    batch_size: int = Field(default=4, gt=0)
    grad_accum_steps: int = Field(default=4, gt=0)
    num_epochs: float = Field(default=1.0, gt=0.0)
    max_steps: int | None = Field(default=None, gt=0, description="overrides num_epochs")
    warmup_ratio: float = Field(default=0.1, ge=0.0, lt=1.0)
    max_grad_norm: float = Field(default=1.0, gt=0.0)
    precision: Precision = "fp16"
    gradient_checkpointing: bool = False
    logging_steps: int = Field(default=5, gt=0)
    eval_steps: int = Field(default=25, gt=0)
    save_steps: int = Field(default=25, gt=0)
    save_total_limit: int = Field(default=2, gt=0)


class DpoRunConfig(RunConfig):
    """A ``RunConfig`` with ``pairs`` and ``dpo`` sections (configs/dpo.yaml)."""

    pairs: PairSettings = PairSettings()
    dpo: DpoSettings = DpoSettings()


# --- data --------------------------------------------------------------------------------------


def load_records(paths: Sequence[Path]) -> list[dict[str, Any]]:
    """T03/T04 records (``db_id``, ``question``, ``query``, ``prompt``, ...), in file order."""
    out: list[dict[str, Any]] = []
    for path in paths:
        lines = path.read_text(encoding="utf-8").splitlines()
        out.extend(json.loads(line) for line in lines if line.strip())
    if not out:
        raise ValueError(f"no records in {[p.as_posix() for p in paths]}")
    return out


def check_contamination(records: Sequence[dict[str, Any]], config: RunConfig) -> dict[str, int]:
    """Stop if any record is on an evaluation database or (near-)repeats an eval question.

    The T03/T04 pipelines already removed those, so a hit means a wrong input file.
    """
    exclusions = load_exclusions([*config.data.exclude_files, *config.quarry.eval_files])
    eval_dbs = {e.db_id for e in exclusions if e.db_id is not None}
    index = ContaminationIndex((e.question for e in exclusions), config.data.fuzzy_threshold)
    hits = [
        f"{r['db_id']}: {r['question']!r} ({'eval database' if r['db_id'] in eval_dbs else m})"
        for r in records
        if r["db_id"] in eval_dbs or (m := index.match(r["question"])) is not None
    ]
    if hits:
        raise ValueError(f"{len(hits)} preference prompts overlap the eval sets, e.g. {hits[:3]}")
    return {"checked_records": len(records), "eval_questions": len(exclusions)}


class RoutedExecutor:
    """Spider training DBs on SQLite, the Quarry-domain DB on PostgreSQL (opened on first use)."""

    def __init__(self, database_dir: Path, db_url: str, timeout_s: float) -> None:
        self._sqlite = SqliteExecutor(database_dir, timeout_s)
        self._db_url, self._timeout_s = db_url, timeout_s
        self._pg: PostgresExecutor | None = None

    def run(self, sql: str, db_id: str, max_rows: int | None = None) -> QueryResult:
        if db_id != DB_ID:
            return self._sqlite.run(sql, db_id, max_rows)
        if self._pg is None:
            self._pg = PostgresExecutor(self._db_url, self._timeout_s)
        return self._pg.run(sql, db_id, max_rows)

    def close(self) -> None:
        self._sqlite.close()
        if self._pg is not None:
            self._pg.close()


# --- sampling and labelling ----------------------------------------------------------------------


def sample_replies(
    model: Any, tokenizer: Any, prompts: Sequence[list[Message]], s: PairSettings
) -> list[list[str]]:
    """``s.num_samples`` sampled replies per prompt (temperature + nucleus), in prompt order."""
    import torch

    out: list[list[str]] = []
    for start in range(0, len(prompts), s.batch_size):
        texts = [
            tokenizer.apply_chat_template(p, tokenize=False, add_generation_prompt=True)
            for p in prompts[start : start + s.batch_size]
        ]
        batch = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(
            model.device
        )
        with torch.inference_mode():
            generated = model.generate(
                **batch,
                do_sample=True,
                temperature=s.temperature,
                top_p=s.top_p,
                num_return_sequences=s.num_samples,
                max_new_tokens=s.max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
            )
        replies = tokenizer.batch_decode(
            generated[:, batch["input_ids"].shape[1] :], skip_special_tokens=True
        )
        k = s.num_samples
        out.extend(replies[i : i + k] for i in range(0, len(replies), k))
    return out


def label_candidates(
    record: dict[str, Any], sqls: Sequence[str], executor: Executor
) -> list[dict[str, str]] | None:
    """Distinct candidates with their status vs the gold result; None if the gold fails."""
    case = EvalCase(
        id=str(record.get("id", "")),
        db_id=record["db_id"],
        question=record["question"],
        sql=record["query"],
        order_matters=bool(record.get("order_matters", _ORDER_BY.search(record["query"]))),
    )
    try:
        gold = executor.run(case.sql, case.db_id)
    except Exception:
        return None
    distinct = list(dict.fromkeys(s.strip() for s in sqls))
    return [{"sql": s, "status": score_item(case, gold, s, executor).status} for s in distinct]


def make_pair(candidates: Sequence[dict[str, str]], rng: random.Random) -> tuple[str, str] | None:
    """(chosen, rejected): a random correct and a random incorrect candidate, if both exist."""
    right = [c["sql"] for c in candidates if c["status"] == "match"]
    wrong = [c["sql"] for c in candidates if c["status"] in WRONG and c["sql"]]
    if not right or not wrong:
        return None
    return rng.choice(right), rng.choice(wrong)


def collect_candidates(
    records: Sequence[dict[str, Any]],
    sampler: Sampler,
    executor: Executor,
    out_path: Path,
    *,
    chunk_size: int,
    seed: int,
    max_chunks: int | None = None,
) -> bool:
    """Append labelled candidates chunk by chunk; skip done keys. True when every key is done.

    Chunk ``c`` is always seeded with ``seed + c``, so a resumed run samples like an
    uninterrupted one (up to GPU non-determinism).
    """
    done: set[int] = set()
    if out_path.exists():
        lines = out_path.read_text(encoding="utf-8").splitlines()
        done = {json.loads(line)["key"] for line in lines if line.strip()}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ran = 0
    for c, start in enumerate(range(0, len(records), chunk_size)):
        keys = [k for k in range(start, min(start + chunk_size, len(records))) if k not in done]
        if not keys:
            continue
        if max_chunks is not None and ran >= max_chunks:
            return False
        set_seed(seed + c)
        t0 = time.monotonic()
        replies = sampler([records[k]["prompt"] for k in keys])
        rows = []
        for k, raw in zip(keys, replies, strict=True):
            r = records[k]
            labelled = label_candidates(r, [extract_sql(x) for x in raw], executor)
            rows.append(
                {
                    "key": k,
                    "db_id": r["db_id"],
                    "question": r["question"],
                    "gold_error": labelled is None,
                    "candidates": labelled or [],
                }
            )
        seconds = round((time.monotonic() - t0) / len(keys), 3)
        with out_path.open("a", encoding="utf-8", newline="\n") as f:
            for row in rows:
                f.write(json.dumps({**row, "seconds": seconds}, ensure_ascii=False) + "\n")
        ran += 1
        print(f"chunk {c}: {len(keys)} prompts in {seconds * len(keys):.0f}s")
    return True


def build_pairs(
    rows: Sequence[dict[str, Any]], records: Sequence[dict[str, Any]], seed: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """DPO records (conversational prompt / chosen / rejected) and counts, in key order."""
    rng = random.Random(seed)
    pairs: list[dict[str, Any]] = []
    outcome: Counter[str] = Counter()
    rejected_status: Counter[str] = Counter()
    by_source: Counter[str] = Counter()
    for row in sorted(rows, key=lambda r: r["key"]):
        cands = row["candidates"]
        if row["gold_error"]:
            outcome["gold_error"] += 1
            continue
        pair = make_pair(cands, rng)
        if pair is None:
            any_right = any(c["status"] == "match" for c in cands)
            outcome["no_incorrect" if any_right else "none_correct"] += 1
            continue
        chosen, rejected = pair
        record = records[row["key"]]
        status = next(c["status"] for c in cands if c["sql"] == rejected)
        outcome["pair"] += 1
        rejected_status[status] += 1
        by_source["quarry" if row["db_id"] == DB_ID else "spider"] += 1
        pairs.append(
            {
                "db_id": row["db_id"],
                "question": row["question"],
                "prompt": record["prompt"],
                "chosen": build_completion(chosen),
                "rejected": build_completion(rejected),
                "rejected_status": status,
            }
        )
    stats = {
        "n_prompts": len(rows),
        "n_pairs": len(pairs),
        "outcomes": dict(sorted(outcome.items())),
        "rejected_status": dict(sorted(rejected_status.items())),
        "pairs_by_source": dict(sorted(by_source.items())),
        "mean_distinct_candidates": round(sum(len(r["candidates"]) for r in rows) / len(rows), 3)
        if rows
        else None,
        "generation_seconds": round(sum(r["seconds"] for r in rows), 1),
    }
    return pairs, stats


def _settings_key(config: DpoRunConfig, split: Split) -> str:
    s = config.pairs
    files = s.train_files if split == "train" else s.val_files
    limit = s.max_train_prompts if split == "train" else s.max_val_prompts
    relevant = {
        "split": split,
        "files": [p.as_posix() for p in files],
        "limit": limit,
        "sft_adapter": config.dpo.sft_adapter.as_posix(),
        "seed": config.seed,
        **s.model_dump(mode="json", exclude={"train_files", "val_files", "batch_size"}),
    }
    return hashlib.sha256(json.dumps(relevant, sort_keys=True).encode()).hexdigest()[:16]


def run_pairs(
    config: DpoRunConfig,
    split: Split,
    *,
    sampler: Sampler | None = None,
    executor: Executor | None = None,
    max_chunks: int | None = None,
) -> dict[str, Any] | None:
    """Sample, label and pair one split; return the stats, or None while chunks remain.

    ``sampler``/``executor`` default to the SFT adapter and the training DBs (tests pass fakes).
    """
    s = config.pairs
    files = s.train_files if split == "train" else s.val_files
    limit = s.max_train_prompts if split == "train" else s.max_val_prompts
    records = subsample(load_records(files), limit, s.subset_seed)
    contamination = check_contamination(records, config)

    out = s.output_dir
    out.mkdir(parents=True, exist_ok=True)
    key_path, cand_path = out / f"{split}_settings.txt", out / f"{split}_candidates.jsonl"
    key = _settings_key(config, split)
    if key_path.exists() and key_path.read_text(encoding="utf-8").strip() != key:
        raise ValueError(f"{cand_path} was sampled with other settings; delete it to start over")
    key_path.write_text(key + "\n", encoding="utf-8")

    if sampler is None:
        from whetstone.generate import load_model

        model, tokenizer = load_model(config.dpo.sft_adapter.as_posix())

        def sampler(prompts: list[list[Message]]) -> list[list[str]]:
            return sample_replies(model, tokenizer, prompts, s)

    own = executor is None
    ex: Executor = executor or RoutedExecutor(s.database_dir, config.quarry.db_url, s.timeout_s)
    try:
        complete = collect_candidates(
            records,
            sampler,
            ex,
            cand_path,
            chunk_size=s.chunk_size,
            seed=config.seed,
            max_chunks=max_chunks,
        )
    finally:
        if own:
            ex.close()
    if not complete:
        print(f"{cand_path}: chunks remain; re-run the same command to continue")
        return None

    lines = cand_path.read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    pairs, stats = build_pairs(rows, records, config.seed)
    with (out / f"{split}_pairs.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    stats = {
        "split": split,
        "files": [p.as_posix() for p in files],
        **stats,
        "contamination_check": contamination,
        "settings": s.model_dump(mode="json"),
    }
    write_result(out / f"{split}_stats.json", stats, collect_metadata(config, config.seed))
    print(
        f"{split}: {stats['n_pairs']} pairs from {stats['n_prompts']} prompts {stats['outcomes']}"
    )
    return stats


# --- DPO training --------------------------------------------------------------------------------


def load_pairs(path: Path) -> list[dict[str, Any]]:
    """Only the keys DPOTrainer reads (conversational prompt / chosen / rejected)."""
    lines = path.read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    return [{"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]} for r in rows]


def dpo_config(config: DpoRunConfig, output_dir: Path, *, has_eval: bool) -> Any:
    from trl.trainer.dpo_config import DPOConfig

    d = config.dpo
    return DPOConfig(
        output_dir=str(output_dir / CHECKPOINT_DIR),
        seed=config.seed,
        data_seed=config.seed,
        max_length=config.model.max_seq_length,
        loss_type=["sigmoid"],
        beta=d.beta,
        learning_rate=d.learning_rate,
        per_device_train_batch_size=d.batch_size,
        per_device_eval_batch_size=d.batch_size,
        gradient_accumulation_steps=d.grad_accum_steps,
        num_train_epochs=d.num_epochs,
        max_steps=d.max_steps or -1,
        warmup_steps=d.warmup_ratio,  # a float in [0, 1) is a ratio of total steps
        lr_scheduler_type="cosine",
        max_grad_norm=d.max_grad_norm,
        fp16=d.precision == "fp16",
        bf16=d.precision == "bf16",
        activation_checkpointing=d.gradient_checkpointing,
        logging_steps=d.logging_steps,
        eval_strategy="steps" if has_eval else "no",
        eval_steps=d.eval_steps,
        save_strategy="steps",
        save_steps=d.save_steps,
        save_total_limit=d.save_total_limit,
        report_to="none",
        dataloader_num_workers=0,
    )


def train_dpo(
    config: DpoRunConfig,
    *,
    resume: bool = True,
    tokenizer: Any = None,
    stop_after: int | None = None,
) -> Path | None:
    """DPO on the SFT adapter; return the ``adapter`` dir (None if ``stop_after`` cut it short)."""
    import torch
    from datasets import Dataset  # type: ignore[import-untyped]
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.trainer_utils import get_last_checkpoint as last_checkpoint
    from trl.trainer.dpo_trainer import DPOTrainer

    set_seed(config.seed)
    d, p = config.dpo, config.pairs
    adapter_cfg = json.loads((d.sft_adapter / "adapter_config.json").read_text(encoding="utf-8"))
    if adapter_cfg.get("base_model_name_or_path") != config.model.name:
        raise ValueError(
            f"{d.sft_adapter} was trained on {adapter_cfg.get('base_model_name_or_path')!r}, "
            f"not on model.name {config.model.name!r}"
        )
    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = output_dir / CHECKPOINT_DIR
    train_pairs = load_pairs(p.output_dir / "train_pairs.jsonl")
    val_path = p.output_dir / "val_pairs.jsonl"
    val_pairs = load_pairs(val_path) if val_path.is_file() else []
    if not train_pairs:
        raise ValueError("no training pairs: see train_stats.json (DPO dropped for this run)")

    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(d.sft_adapter)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = {"no": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[d.precision]
    base = AutoModelForCausalLM.from_pretrained(config.model.name, dtype=dtype)
    # LoRA weights are upcast to fp32 (PEFT default), so the fp16 grad scaler can unscale them.
    model = PeftModel.from_pretrained(base, str(d.sft_adapter), is_trainable=True)
    trainer = DPOTrainer(
        model=model,
        ref_model=None,  # TRL copies the SFT adapter into a frozen "ref" adapter
        args=dpo_config(config, output_dir, has_eval=bool(val_pairs)),
        train_dataset=Dataset.from_list(train_pairs),
        eval_dataset=Dataset.from_list(val_pairs) if val_pairs else None,
        processing_class=tokenizer,
        callbacks=_callbacks(output_dir / "train_log.jsonl", stop_after),
    )
    peft_model: Any = trainer.model
    trainable, total = peft_model.get_nb_trainable_parameters()

    find_last: Any = last_checkpoint  # untyped in transformers
    last = find_last(str(checkpoint_dir)) if resume and checkpoint_dir.is_dir() else None
    if last is not None:
        print(f"resuming from {last}")
    result = trainer.train(resume_from_checkpoint=last)
    state = trainer.state
    if stop_after is not None and state.global_step < state.max_steps:
        return None

    adapter_dir = output_dir / ADAPTER_DIR
    peft_model.save_pretrained(str(adapter_dir), selected_adapters=["default"])
    tokenizer.save_pretrained(str(adapter_dir))

    pair_stats = {}
    for split in ("train", "val"):
        path = p.output_dir / f"{split}_stats.json"
        if path.is_file():
            stats = json.loads(path.read_text(encoding="utf-8"))
            pair_stats[split] = {
                k: stats.get(k)
                for k in (
                    "n_prompts",
                    "n_pairs",
                    "outcomes",
                    "rejected_status",
                    "pairs_by_source",
                    "generation_seconds",
                )
            }
    peak_gb = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None
    summary = {
        "settings": config.model_dump(mode="json"),
        "n_train_pairs": len(train_pairs),
        "n_val_pairs": len(val_pairs),
        "pair_stats": pair_stats,
        "trainable_params": trainable,
        "total_params": total,
        "resumed_from": None if last is None else Path(last).name,
        "global_step": state.global_step,
        "train_runtime_seconds": result.metrics.get("train_runtime"),
        "peak_gpu_memory_gb": None if peak_gb is None else round(peak_gb, 2),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "log_history": state.log_history,
    }
    write_result(output_dir / "train_metrics.json", summary, collect_metadata(config, config.seed))
    print(f"wrote {adapter_dir} and {output_dir / 'train_metrics.json'}")
    return adapter_dir


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    sub = parser.add_subparsers(dest="command", required=True)
    pairs = sub.add_parser("pairs", help="sample and label candidates, write preference pairs")
    pairs.add_argument("--config", type=Path, default=Path("configs/dpo.yaml"))
    pairs.add_argument("--split", choices=["train", "val"], default="train")
    pairs.add_argument("--max-chunks", type=int, help="stop after N new chunks (resume later)")
    pairs.add_argument("--db-url", help="Quarry-domain PostgreSQL (default: quarry.db_url)")
    train = sub.add_parser("train", help="DPO on the SFT adapter")
    train.add_argument("--config", type=Path, default=Path("configs/dpo.yaml"))
    train.add_argument("--no-resume", action="store_true", help="ignore existing checkpoints")
    args = parser.parse_args(argv)

    config = load_config(args.config, DpoRunConfig)
    if args.command == "pairs":
        if args.db_url:
            quarry = config.quarry.model_copy(update={"db_url": args.db_url})
            config = config.model_copy(update={"quarry": quarry})
        run_pairs(config, args.split, max_chunks=args.max_chunks)
    else:
        train_dpo(config, resume=not args.no_resume)


if __name__ == "__main__":
    main()
