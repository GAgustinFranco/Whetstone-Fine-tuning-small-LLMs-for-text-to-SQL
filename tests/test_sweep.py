"""Sweep runner: config expansion, run configs and a resumable end-to-end sweep on the tiny
random model (CPU). The data and database below are toy fixtures, not results."""

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from whetstone.config import load_config
from whetstone.prompt import build_completion, build_prompt
from whetstone.sweep import (
    SweepConfig,
    check_same_sweep,
    eval_file,
    expand,
    is_complete,
    run_dirs,
    run_sweep,
    targets_for,
    train_config,
    write_manifest,
)
from whetstone.train import CHECKPOINT_DIR, TrainRunConfig, subsample

ROOT = Path(__file__).resolve().parents[1]
ROWS = [
    ("How many singers?", "SELECT COUNT ( * ) FROM singer"),
    ("Names of singers?", "SELECT name FROM singer"),
    ("Singers older than 20?", "SELECT name FROM singer WHERE age > 20"),
    ("Ages of singers?", "SELECT age FROM singer"),
]


def write_records(path: Path) -> Path:
    """T03-style chat JSONL on a toy ``singer`` database."""
    with path.open("w", encoding="utf-8") as f:
        for question, sql in ROWS:
            row = {
                "db_id": "singer",
                "question": question,
                "query": sql,
                "prompt": build_prompt("singer name age", question),
                "completion": build_completion(sql),
                "n_tokens": 30,
            }
            f.write(json.dumps(row) + "\n")
    return path


def toy_database(root: Path) -> Path:
    (root / "singer").mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(root / "singer" / "singer.sqlite")
    conn.execute("CREATE TABLE IF NOT EXISTS singer (name TEXT, age INTEGER)")
    conn.executemany("INSERT INTO singer VALUES (?, ?)", [("a", 19), ("b", 25)])
    conn.commit()
    conn.close()
    return root


def sweep_config(tmp_path: Path, tiny_model: Path, **overrides: Any) -> SweepConfig:
    tmp_path.mkdir(parents=True, exist_ok=True)
    data = write_records(tmp_path / "train.jsonl")
    base = {
        "run_name": "base",
        "seed": 0,
        "output_dir": str(tmp_path / "unused"),
        "model": {"name": str(tiny_model), "max_seq_length": 256},
        "train": {
            "train_files": [str(data)],
            "val_files": [str(data)],
            "batch_size": 2,
            "grad_accum_steps": 1,
            "learning_rate": 1e-2,
            "lora": {"r": 4, "alpha": 8, "dropout": 0.0},
            "precision": "no",
            "logging_steps": 1,
            "eval_steps": 1,
            "save_steps": 1,
        },
    }
    base_path = tmp_path / "base.yaml"
    base_path.write_text(yaml.safe_dump(base), encoding="utf-8")
    raw = {
        "name": "toy",
        "base_config": str(base_path),
        "predict_config": str(ROOT / "configs" / "base.yaml"),
        "output_root": str(tmp_path / "outputs"),
        "results_root": str(tmp_path / "results"),
        "seeds": [0],
        "max_steps": 2,
        "predict_batch_size": 2,
        "data_mixes": {"toy": [str(data)]},
        "defaults": {"rank": 4, "learning_rate": 1e-2, "data_mix": "toy", "train_size": None},
        "axes": {"rank": [2, 4]},
        "evals": [
            {
                "name": "toy_val",
                "engine": "sqlite",
                "eval_file": str(data),
                "database_dir": str(toy_database(tmp_path / "db")),
            }
        ],
        **overrides,
    }
    return SweepConfig.model_validate(raw)


def tokenizer_of(path: Path) -> Any:
    # AutoTokenizer would rebuild the word-level tokenizer as a Qwen2 BPE one (see T07 tests).
    from transformers import PreTrainedTokenizerFast

    return PreTrainedTokenizerFast.from_pretrained(path)


def test_shipped_sweep_config_expands_one_factor_at_a_time() -> None:
    cfg = load_config(ROOT / "configs" / "sweep.yaml", SweepConfig)
    runs = expand(cfg)
    assert len({r.point for r in runs}) == 9  # 4 axes x 3 values, the defaults shared by all
    assert len(runs) == 9 * len(cfg.seeds)
    assert [r.seed for r in runs[:9]] == [cfg.seeds[0]] * 9  # seed-major
    defaults = next(r for r in runs if r.point == cfg.defaults)
    assert set(defaults.axes) == {"rank", "learning_rate", "data_mix", "train_size"}
    assert len({r.name for r in runs}) == len(runs)
    # quarry_gold (a test set) is scored for the data-mix ablation only.
    gold = [r for r in runs if "quarry_gold" in {t.name for t in targets_for(cfg, r)}]
    assert {r.point.data_mix for r in gold} == {"benchmark", "domain", "mixed"}
    assert all("data_mix" in r.axes for r in gold)
    for files in cfg.data_mixes.values():  # training files only
        assert all("external" not in p.as_posix() and p.name != "dev.json" for p in files)


def test_config_validation(tmp_path: Path, tiny_model: Path) -> None:
    with pytest.raises(ValidationError, match="not defined in data_mixes"):
        sweep_config(tmp_path, tiny_model, axes={"data_mix": ["toy", "other"]})
    bad_eval = {"name": "q", "engine": "postgres", "eval_file": "q.json"}
    with pytest.raises(ValidationError, match="db_url"):
        sweep_config(tmp_path, tiny_model, evals=[bad_eval])


def test_train_config_applies_the_point(tmp_path: Path, tiny_model: Path) -> None:
    cfg = sweep_config(tmp_path, tiny_model, axes={"rank": [2], "train_size": [3]})
    base = load_config(cfg.base_config, TrainRunConfig)
    runs = {r.name: r for r in expand(cfg)}
    assert set(runs) == {"r2-lr0.01-toy-nall-s0", "r4-lr0.01-toy-n3-s0"}
    small = train_config(cfg, base, runs["r2-lr0.01-toy-nall-s0"])
    assert (small.train.lora.r, small.train.lora.alpha) == (2, 4)  # alpha / r kept at 2
    assert small.train.max_steps == 2 and small.seed == 0
    assert small.output_dir == cfg.output_root / "toy" / "r2-lr0.01-toy-nall-s0"
    sized = train_config(cfg, base, runs["r4-lr0.01-toy-n3-s0"])
    assert sized.train.max_train_records == 3


def test_subsample_is_seeded_and_capped() -> None:
    records = [{"i": i} for i in range(10)]
    assert subsample(records, None, 0) == records
    assert subsample(records, 50, 0) == records
    assert subsample(records, 4, 1) == subsample(records, 4, 1)
    assert len(subsample(records, 4, 1)) == 4


def test_jsonl_eval_file_is_converted_with_a_seeded_subset(
    tmp_path: Path, tiny_model: Path
) -> None:
    cfg = sweep_config(tmp_path, tiny_model)
    target = cfg.evals[0].model_copy(update={"limit": 2})
    first = json.loads(eval_file(cfg, target).read_text())
    assert len(first) == 2 and set(first[0]) == {"db_id", "question", "query"}
    assert json.loads(eval_file(cfg, target).read_text()) == first


def test_sweep_skips_completed_runs_and_resumes(tmp_path: Path, tiny_model: Path) -> None:
    cfg = sweep_config(tmp_path, tiny_model)
    tok = tokenizer_of(tiny_model)
    first, second = expand(cfg)

    # A preempted session: training stops after one step, nothing is reported yet.
    assert run_sweep(cfg, max_runs=1, tokenizer=tok, stop_after=1) == [first.name]
    out, res = run_dirs(cfg, first)
    assert (out / CHECKPOINT_DIR / "checkpoint-1").is_dir() and not is_complete(cfg, first)

    # Next session: the first run resumes from its checkpoint and is evaluated.
    assert run_sweep(cfg, max_runs=1, tokenizer=tok) == [first.name]
    metrics = json.loads((res / "train_metrics.json").read_text())
    assert metrics["resumed_from"] == "checkpoint-1" and metrics["global_step"] == 2
    assert {p.name for p in res.iterdir()} == {
        "train_metrics.json",
        "toy_val.json",
        "toy_val.meta.json",
    }
    assert not (out / CHECKPOINT_DIR).exists()  # deleted once training ended
    assert is_complete(cfg, first)

    # The completed run is skipped; the remaining one runs; then nothing is left.
    assert run_sweep(cfg, tokenizer=tok) == [second.name]
    assert run_sweep(cfg, tokenizer=tok) == []

    # A lost metrics file is re-evaluated from the saved predictions, without retraining.
    (res / "toy_val.json").unlink()
    before = (out / "train_metrics.json").stat().st_mtime_ns
    assert run_sweep(cfg, tokenizer=tok) == [first.name]
    assert (res / "toy_val.json").is_file()
    assert (out / "train_metrics.json").stat().st_mtime_ns == before

    manifest = json.loads((cfg.results_root / "toy" / "sweep.json").read_text())
    assert [r["run"] for r in manifest["runs"]] == [first.name, second.name]
    assert manifest["runs"][0]["evals"] == ["toy_val"]


def test_retraining_discards_scores_of_the_lost_adapter(tmp_path: Path, tiny_model: Path) -> None:
    # A new VM: only a partial results folder was restored, its adapter and predictions are gone.
    cfg = sweep_config(tmp_path, tiny_model, axes={"rank": [2]})
    run = expand(cfg)[0]
    _, res = run_dirs(cfg, run)
    res.mkdir(parents=True)
    (res / "toy_val.json").write_text('{"stale": true}')
    assert run_sweep(cfg, tokenizer=tokenizer_of(tiny_model)) == [run.name]
    assert "stale" not in json.loads((res / "toy_val.json").read_text())


def test_changed_config_does_not_join_an_existing_sweep(tmp_path: Path, tiny_model: Path) -> None:
    cfg = sweep_config(tmp_path, tiny_model)
    write_manifest(cfg, expand(cfg))
    check_same_sweep(cfg)
    with pytest.raises(ValueError, match="another config"):
        run_sweep(cfg.model_copy(update={"max_steps": 3}))


def test_dry_run_changes_nothing(tmp_path: Path, tiny_model: Path) -> None:
    cfg = sweep_config(tmp_path, tiny_model)
    assert run_sweep(cfg, dry_run=True) == []
    assert not cfg.results_root.exists() and not cfg.output_root.exists()
