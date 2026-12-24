"""Resumable hyperparameter sweeps over LoRA runs (T10).

Usage (GPU; see docs/RUNBOOK.md section 3.3)::

    uv run python -m whetstone.sweep --config configs/sweep.yaml --dry-run   # list runs + status
    uv run python -m whetstone.sweep --config configs/sweep.yaml --max-runs 4

A sweep varies one factor at a time around ``defaults`` (LoRA rank, learning rate, data mix,
dataset size); every point is trained once per seed with the same ``max_steps`` (a fixed compute
budget), then evaluated with the T06 predictions and the T05 harness. Points shared by several
axes (the defaults) are trained once. Runs are ordered seed-major, so a partial sweep already
covers every point with the first seed.

Re-running the same command skips completed runs and resumes the rest: training resumes from
the newest checkpoint (``whetstone.train``), and each evaluation step is skipped once its output
exists. Layout:

- ``<output_root>/<name>/<run>/``: checkpoints (deleted once training ends), ``adapter/``,
  ``train_metrics.json``, ``predictions/`` (never committed; ``outputs/`` is git-ignored).
- ``<results_root>/<name>/sweep.json``: the expanded runs (point, seed, axes, evals).
- ``<results_root>/<name>/<run>/``: ``train_metrics.json``, ``<eval>.json`` (T05 metrics) and
  ``<eval>.meta.json`` (prediction settings). A run is complete when all of them exist.

``whetstone.report`` summarizes ``results/sweeps/`` (one table per sweep and ``sweep.png``).
"""

import argparse
import gc
import json
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import Field, model_validator

from whetstone import evaluate, predict
from whetstone.config import StrictModel, load_config
from whetstone.metadata import collect_metadata, write_result
from whetstone.train import CHECKPOINT_DIR, TrainRunConfig, train

Axis = Literal["rank", "learning_rate", "data_mix", "train_size"]
AXES: tuple[Axis, ...] = ("rank", "learning_rate", "data_mix", "train_size")
NAME = r"^[a-z0-9_]+(-[a-z0-9_]+)*$"


class Point(StrictModel):
    """One sweep point (training seed aside)."""

    rank: int = Field(gt=0)
    learning_rate: float = Field(gt=0.0)
    data_mix: str
    train_size: int | None = Field(default=None, gt=0, description="None = all records")


class Axes(StrictModel):
    """Values tried per factor; the others stay at ``defaults``. Empty = factor not swept."""

    rank: tuple[int, ...] = ()
    learning_rate: tuple[float, ...] = ()
    data_mix: tuple[str, ...] = ()
    train_size: tuple[int | None, ...] = ()


class EvalTarget(StrictModel):
    """An eval set scored for every run (or only for runs on ``axes``)."""

    name: str = Field(pattern=r"^[a-z0-9_]+$")
    engine: evaluate.Engine
    # Spider/Quarry-format JSON, or T03 chat JSONL (db_id/question/query), e.g. Spider val.jsonl.
    eval_file: Path
    database_dir: Path | None = None
    db_url: str | None = None
    limit: int | None = Field(default=None, gt=0, description="JSONL only: seeded subset size")
    axes: tuple[Axis, ...] = ()

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.engine == "sqlite" and self.database_dir is None:
            raise ValueError(f"eval {self.name!r}: sqlite needs database_dir")
        if self.engine == "postgres" and self.db_url is None:
            raise ValueError(f"eval {self.name!r}: postgres needs db_url")
        if self.limit is not None and self.eval_file.suffix != ".jsonl":
            raise ValueError(f"eval {self.name!r}: limit applies to .jsonl eval files only")
        return self


class SweepConfig(StrictModel):
    name: str = Field(pattern=NAME)
    base_config: Path  # a TrainRunConfig YAML (configs/lora.yaml): everything not swept
    predict_config: Path = Path("configs/base.yaml")  # RunConfig for whetstone.predict
    output_root: Path = Path("outputs/sweeps")
    results_root: Path = Path("results/sweeps")
    seeds: tuple[int, ...] = Field(min_length=1)
    max_steps: int = Field(gt=0)
    subset_seed: int = Field(default=0, ge=0)  # same data subset and eval subset for every run
    predict_batch_size: int = Field(default=8, gt=0)
    data_mixes: dict[str, tuple[Path, ...]]
    defaults: Point
    axes: Axes
    evals: tuple[EvalTarget, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _check(self) -> Self:
        mixes = {self.defaults.data_mix, *self.axes.data_mix}
        if unknown := sorted(mixes - set(self.data_mixes)):
            raise ValueError(f"data mixes not defined in data_mixes: {unknown}")
        for mix in self.data_mixes:
            if not mix.replace("_", "").isalnum() or mix != mix.lower():
                raise ValueError(f"data mix name {mix!r}: use lowercase letters, digits, _")
        if len({e.name for e in self.evals}) != len(self.evals):
            raise ValueError("eval names must be unique")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must be unique")
        return self


@dataclass(frozen=True)
class SweepRun:
    name: str
    seed: int
    point: Point
    axes: tuple[Axis, ...]  # the axes this point belongs to (several for the defaults)


def run_name(point: Point, seed: int) -> str:
    size = "all" if point.train_size is None else str(point.train_size)
    return f"r{point.rank}-lr{point.learning_rate:g}-{point.data_mix}-n{size}-s{seed}"


def expand(cfg: SweepConfig) -> list[SweepRun]:
    """One-factor-at-a-time points (deduplicated) x seeds, seed-major."""
    points: dict[Point, list[Axis]] = {}
    for axis in AXES:
        for value in getattr(cfg.axes, axis):
            point = Point.model_validate({**cfg.defaults.model_dump(), axis: value})
            points.setdefault(point, []).append(axis)
    if not points:
        points[cfg.defaults] = []
    return [
        SweepRun(run_name(p, seed), seed, p, tuple(axes))
        for seed in cfg.seeds
        for p, axes in points.items()
    ]


def train_config(cfg: SweepConfig, base: TrainRunConfig, run: SweepRun) -> TrainRunConfig:
    """The base training config with the run's point, seed, data and output dir."""
    data = base.model_dump()
    lora = data["train"]["lora"]
    alpha = max(1, round(run.point.rank * lora["alpha"] / lora["r"]))  # keep alpha / r fixed
    data.update(run_name=run.name, seed=run.seed, output_dir=cfg.output_root / cfg.name / run.name)
    data["train"].update(
        lora={**lora, "r": run.point.rank, "alpha": alpha},
        learning_rate=run.point.learning_rate,
        train_files=cfg.data_mixes[run.point.data_mix],
        max_train_records=run.point.train_size,
        subset_seed=cfg.subset_seed,
        max_steps=cfg.max_steps,
    )
    return TrainRunConfig.model_validate(data)


def targets_for(cfg: SweepConfig, run: SweepRun) -> list[EvalTarget]:
    return [t for t in cfg.evals if not t.axes or set(t.axes) & set(run.axes)]


def eval_file(cfg: SweepConfig, target: EvalTarget) -> Path:
    """A JSON eval file; T03 JSONL is converted to Spider format (seeded subset if ``limit``)."""
    if target.eval_file.suffix != ".jsonl":
        return target.eval_file
    lines = target.eval_file.read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines if line.strip()]
    items = [{"db_id": r["db_id"], "question": r["question"], "query": r["query"]} for r in records]
    if target.limit is not None and target.limit < len(items):
        items = random.Random(cfg.subset_seed).sample(items, target.limit)
    out = cfg.output_root / cfg.name / "eval" / f"{target.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")  # deterministic
    return out


def run_dirs(cfg: SweepConfig, run: SweepRun) -> tuple[Path, Path]:
    return cfg.output_root / cfg.name / run.name, cfg.results_root / cfg.name / run.name


def is_complete(cfg: SweepConfig, run: SweepRun) -> bool:
    _, res = run_dirs(cfg, run)
    needed = [res / "train_metrics.json"] + [res / f"{t.name}.json" for t in targets_for(cfg, run)]
    return all(p.is_file() for p in needed)


def _engine_args(target: EvalTarget) -> list[str]:
    if target.engine == "sqlite":
        assert target.database_dir is not None
        return ["--engine", "sqlite", "--database-dir", str(target.database_dir)]
    assert target.db_url is not None
    return ["--engine", "postgres", "--db-url", target.db_url]


def _reset_gpu() -> None:
    """Drop the previous model and zero the peak counter: runs share one process, so without this
    a run would start with less free memory and report an earlier run's peak as its own."""
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def run_one(
    cfg: SweepConfig, base: TrainRunConfig, run: SweepRun, eval_files: dict[str, Path], **kw: Any
) -> None:
    """Train (or resume) one run, then predict and evaluate each pending eval set."""
    out, res = run_dirs(cfg, run)
    _reset_gpu()
    if not (out / "train_metrics.json").is_file():
        # A new adapter invalidates scores of an earlier one (partial results restored into a new
        # session without their adapter): never mix two trainings in one run.
        shutil.rmtree(out / "predictions", ignore_errors=True)
        for target in targets_for(cfg, run):
            (res / f"{target.name}.json").unlink(missing_ok=True)
        # train() resumes from <out>/checkpoints; None = stopped early (``stop_after``, tests).
        if train(train_config(cfg, base, run), **kw) is None:
            return
        _reset_gpu()
    res.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out / "train_metrics.json", res / "train_metrics.json")
    shutil.rmtree(out / CHECKPOINT_DIR, ignore_errors=True)  # only needed to resume training
    for target in targets_for(cfg, run):
        result = res / f"{target.name}.json"
        if result.is_file():
            continue
        preds = out / "predictions" / f"{target.name}.jsonl"
        meta = preds.with_name(f"{preds.stem}.meta.json")  # written last: predictions complete
        file = str(eval_files[target.name])
        if not meta.is_file():
            _reset_gpu()
            predict.main(
                ["--config", str(cfg.predict_config), "--model", str(out / "adapter"),
                 "--eval-file", file, *_engine_args(target), "--seed", str(run.seed),
                 "--batch-size", str(cfg.predict_batch_size), "--out", str(preds)]
            )  # fmt: skip
        shutil.copy2(meta, res / meta.name)
        evaluate.main(
            ["--eval-file", file, *_engine_args(target), "--config", str(cfg.predict_config),
             "--run", str(run.seed), str(preds), "--out", str(result)]
        )  # fmt: skip


def write_manifest(cfg: SweepConfig, runs: list[SweepRun]) -> Path:
    entries = [
        {
            "run": r.name,
            "seed": r.seed,
            **r.point.model_dump(),
            "axes": list(r.axes),
            "evals": [t.name for t in targets_for(cfg, r)],
        }
        for r in runs
    ]
    payload = {"sweep": cfg.model_dump(mode="json"), "runs": entries}
    path = cfg.results_root / cfg.name / "sweep.json"
    return write_result(path, payload, collect_metadata(cfg, cfg.seeds[0]))


def check_same_sweep(cfg: SweepConfig) -> None:
    """Refuse to add runs of a changed config to an existing sweep folder."""
    path = cfg.results_root / cfg.name / "sweep.json"
    if not path.is_file():
        return
    if json.loads(path.read_text(encoding="utf-8"))["sweep"] != cfg.model_dump(mode="json"):
        raise ValueError(f"{path} was written with another config: use a new sweep name")


def run_sweep(
    cfg: SweepConfig, *, max_runs: int | None = None, dry_run: bool = False, **kw: Any
) -> list[str]:
    """Run pending runs in order (at most ``max_runs``); return the names of the runs trained or
    evaluated in this call. ``kw`` goes to ``whetstone.train.train`` (tests pass a tokenizer)."""
    runs = expand(cfg)
    pending = [r for r in runs if not is_complete(cfg, r)]
    print(f"sweep {cfg.name}: {len(runs)} runs, {len(runs) - len(pending)} complete")
    for r in runs:
        print(f"  {'pending' if r in pending else 'done   '}  {r.name}  axes={','.join(r.axes)}")
    if dry_run:
        return []
    check_same_sweep(cfg)
    write_manifest(cfg, runs)
    base = load_config(cfg.base_config, TrainRunConfig)
    eval_files = {t.name: eval_file(cfg, t) for t in cfg.evals}
    done: list[str] = []
    for r in pending[:max_runs]:
        print(f"=== {r.name} ({len(done) + 1}/{len(pending[:max_runs])})")
        run_one(cfg, base, r, eval_files, **kw)
        done.append(r.name)
    left = len(pending) - len(done)
    print(f"ran {len(done)} runs; {left} pending" + (" (re-run to continue)" if left else ""))
    return done


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--config", type=Path, default=Path("configs/sweep.yaml"))
    parser.add_argument("--max-runs", type=int, help="stop after N runs (fit a free session)")
    parser.add_argument("--dry-run", action="store_true", help="list runs and status only")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, SweepConfig)
    run_sweep(cfg, max_runs=args.max_runs, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
