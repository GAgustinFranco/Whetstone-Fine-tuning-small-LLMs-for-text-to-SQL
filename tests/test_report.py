"""Reporting pipeline on SYNTHETIC fixtures only.

Every metrics file below is fabricated for tests (fake executor, made-up predictions and loss
values) and written to a temporary directory: none of these numbers are results.
"""

import json
from pathlib import Path
from typing import Any

import pytest

from whetstone.evaluate import EvalCase, EvalSettings, QueryResult, Run, evaluate
from whetstone.metadata import collect_metadata, write_result
from whetstone.report import (
    NO_RESULTS,
    discover,
    discover_sweeps,
    main,
    paired_difference,
    replace_block,
)

SYNTHETIC = "SYNTHETIC TEST FIXTURE, not a result"


class FakeExecutor:
    """SQL ``good_<i>`` returns the gold rows of item i; anything else returns other rows."""

    def run(self, sql: str, db_id: str, max_rows: int | None = None) -> QueryResult:
        rows = [(sql.removeprefix("gold_").removeprefix("good_"),)]
        if not sql.startswith(("gold_", "good_")):
            rows = [("wrong",)]
        return QueryResult(columns=("x",), rows=rows)

    def close(self) -> None:
        pass


def _cases(n: int, quarry: bool) -> list[EvalCase]:
    levels = ["easy", "medium", "hard"]
    return [
        EvalCase(
            id=str(i),
            db_id="db",
            question=f"{SYNTHETIC} {i}",
            sql=f"gold_{i}",
            difficulty=levels[i % 3] if quarry else "unknown",
        )
        for i in range(n)
    ]


def _write_eval(path: Path, n: int, correct: dict[int, set[int]], quarry: bool = True) -> None:
    """Synthetic metrics file: ``correct[seed]`` is the set of item indices predicted right."""
    settings = EvalSettings(eval_file=SYNTHETIC, engine="sqlite", bootstrap_samples=200)
    runs = [
        Run(seed, {str(i): f"good_{i}" if i in ok else "bad" for i in range(n)})
        for seed, ok in correct.items()
    ]
    result = evaluate(_cases(n, quarry), runs, FakeExecutor(), settings)
    write_result(path, result.model_dump(mode="json"), collect_metadata(settings, 0))


def _write_train(run_dir: Path) -> None:
    history: list[dict[str, Any]] = [
        {"step": 10, "loss": 2.0, "learning_rate": 1e-4, "grad_norm": 1.0},
        {"step": 20, "loss": 1.5, "learning_rate": 2e-4, "grad_norm": 0.8},
        {"step": 20, "eval_loss": 1.7},
        {"step": 30, "loss": 1.2, "learning_rate": 1e-4, "grad_norm": 0.6},
        {"step": 30, "eval_loss": 1.6},
    ]
    run_dir.mkdir(parents=True)
    payload = {
        "note": SYNTHETIC,
        "settings": {"train": {"method": "lora"}},
        "global_step": 30,
        "train_runtime_seconds": 600.0,
        "peak_gpu_memory_gb": 5.5,
        "gpu": "synthetic-gpu",
        "log_history": history,
    }
    (run_dir / "train_metrics.json").write_text(json.dumps(payload), encoding="utf-8")


@pytest.fixture
def synthetic_results(tmp_path: Path) -> Path:
    results = tmp_path / "results"
    base = results / "baselines"
    n = 30
    _write_eval(base / "quarry_gold_zero_shot.json", n, {42: set(range(9))})
    _write_eval(base / "quarry_gold_few_shot.json", n, {1: set(range(12)), 2: set(range(15))})
    _write_eval(base / "spider_dev_zero_shot.json", n, {42: set(range(6))}, quarry=False)
    (base / "quarry_gold_zero_shot.meta.json").write_text("{}", encoding="utf-8")
    run = results / "train" / "lora-synthetic"
    _write_train(run)
    _write_eval(run / "quarry_gold.json", n, {42: set(range(27))})
    return results


def _pages(tmp_path: Path) -> tuple[Path, Path]:
    readme, report = tmp_path / "README.md", tmp_path / "docs" / "REPORT.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    readme.write_text("# x\n<!-- report:summary:start -->\nold\n<!-- report:summary:end -->\n")
    report.write_text("# r\n<!-- report:full:start -->\n<!-- report:full:end -->\ntail\n")
    return readme, report


def _run(tmp_path: Path, results: Path) -> tuple[Path, Path, Path]:
    readme, report = _pages(tmp_path)
    figures = tmp_path / "docs" / "figures"
    args = ["--results-dir", str(results), "--figures-dir", str(figures)]
    main([*args, "--readme", str(readme), "--report", str(report)])
    return readme, report, figures


def test_discover_follows_runbook_layout(synthetic_results: Path) -> None:
    evals, trains = discover(synthetic_results)
    assert [(e.eval_set, e.system) for e in evals] == [
        ("quarry_gold", "zero_shot"),
        ("quarry_gold", "few_shot"),
        ("quarry_gold", "lora-synthetic"),
        ("spider_dev", "zero_shot"),
    ]
    assert [t.run for t in trains] == ["lora-synthetic"]


def test_report_writes_figures_tables_and_blocks(tmp_path: Path, synthetic_results: Path) -> None:
    readme, report, figures = _run(tmp_path, synthetic_results)
    for name in ("accuracy.png", "by_difficulty.png", "training_curves.png"):
        assert (figures / name).read_bytes().startswith(b"\x89PNG")
    full = report.read_text(encoding="utf-8")
    # Values computed by the harness from the synthetic predictions: 9/30, mean(12, 15)/30.
    assert "| quarry_gold | zero_shot | 30 | 42 | 30.0 [" in full
    assert "| quarry_gold | few_shot | 30 | 1, 2 | 45.0 [" in full
    assert "lora-synthetic - zero_shot | 30 | +60.0 [" in full
    assert (
        "| lora-synthetic | lora | 30 | 10.0 | 5.50 | synthetic-gpu | 1.2000 | 1.6000 (step 30)"
        in full
    )
    assert "![Training and eval loss curves](figures/training_curves.png)" in full
    assert full.endswith("<!-- report:full:end -->\ntail\n")
    summary = readme.read_text(encoding="utf-8")
    assert "\nold\n" not in summary and "(docs/figures/accuracy.png)" in summary
    assert "Training runs" not in summary  # the README gets the summary only
    assert (figures / "results.md").read_text(encoding="utf-8").count("](accuracy.png)") == 1


def test_no_results_writes_placeholder_and_removes_stale_figures(tmp_path: Path) -> None:
    figures = tmp_path / "docs" / "figures"
    figures.mkdir(parents=True)
    (figures / "accuracy.png").write_bytes(b"stale")
    readme, report, _ = _run(tmp_path, tmp_path / "missing")
    assert NO_RESULTS in readme.read_text(encoding="utf-8")
    assert NO_RESULTS in report.read_text(encoding="utf-8")
    assert not (figures / "accuracy.png").exists()


def test_paired_difference_not_significant_when_systems_agree(synthetic_results: Path) -> None:
    evals, _ = discover(synthetic_results)
    zero = evals[0]
    mean, low, high, n = paired_difference(zero, zero)
    assert (mean, low, high, n) == (0.0, 0.0, 0.0, 30)
    few = evals[1]
    mean, low, high, _ = paired_difference(few, zero)
    assert mean == pytest.approx((3 + 6) / 2 / 30) and low <= mean <= high


def test_invalid_metrics_file_is_rejected(tmp_path: Path) -> None:
    base = tmp_path / "baselines"
    base.mkdir()
    (base / "quarry_gold_zero_shot.json").write_text('{"metadata": {}}', encoding="utf-8")
    with pytest.raises(ValueError, match="metrics file"):
        discover(tmp_path)


def test_replace_block_requires_markers() -> None:
    text = "a\n<!-- report:x:start -->\nold\n<!-- report:x:end -->\nb"
    assert (
        replace_block(text, "x", "new")
        == "a\n<!-- report:x:start -->\nnew\n<!-- report:x:end -->\nb"
    )
    with pytest.raises(ValueError, match="markers"):
        replace_block("no markers", "x", "new")


def _synthetic_sweep(results: Path) -> None:
    """A SYNTHETIC two-seed rank sweep in the whetstone.sweep layout (one run left pending)."""
    root = results / "sweeps" / "synthetic"
    runs = []
    for seed in (1, 2):
        for rank, n_right in ((8, 10), (16, 14), (32, 15)):
            name = f"r{rank}-lr0.0002-mixed-n4000-s{seed}"
            point = {"rank": rank, "learning_rate": 2e-4, "data_mix": "mixed", "train_size": 4000}
            runs.append({"run": name, "seed": seed, **point, "axes": ["rank"],
                         "evals": ["spider_val"]})  # fmt: skip
            if (rank, seed) == (32, 2):
                continue  # still pending: no files yet
            _write_train(root / name)
            payload = json.loads((root / name / "train_metrics.json").read_text())
            payload["n_train_records"] = 4000
            (root / name / "train_metrics.json").write_text(json.dumps(payload))
            _write_eval(root / name / "spider_val.json", 30, {seed: set(range(n_right + seed))},
                        quarry=False)  # fmt: skip
    manifest = {"note": SYNTHETIC, "sweep": {"evals": [{"name": "spider_val"}]}, "runs": runs}
    (root / "sweep.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_sweep_results_are_discovered_and_summarized(tmp_path: Path) -> None:
    results = tmp_path / "results"
    _synthetic_sweep(results)
    runs = discover_sweeps(results)
    assert len(runs) == 5  # the pending run has no files and is skipped
    assert {r.point["rank"] for r in runs} == {8, 16, 32}

    readme, report, figures = _run(tmp_path, results)
    assert (figures / "sweep_synthetic.png").is_file()
    full = report.read_text(encoding="utf-8")
    assert "Sweep `synthetic`" in full and "spider_val EX %" in full
    # rank 8: seeds 1 and 2 got 11/30 and 12/30 right -> 38.3 +- 2.4 (2 seeds)
    assert "| rank | 8 | 4000 | 38.3 \u00b1 2.4 (2 seeds) | 1.6000 |" in full
    assert "| rank | 32 | 4000 | 53.3 (1 seed) | 1.6000 |" in full
    assert "sweep_synthetic.png" in full
    assert "docs/REPORT.md" in readme.read_text()

    # Without sweep results, the sweep figure is removed on the next run.
    _run(tmp_path, tmp_path / "empty")
    assert not (figures / "sweep_synthetic.png").exists()
