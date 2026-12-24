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
    QUARRY_BASE,
    QUARRY_FINETUNED,
    Scores,
    _pairs,
    comparison_systems,
    discover,
    discover_quarry,
    discover_sweeps,
    findings,
    main,
    pair_rows,
    paired_difference,
    replace_block,
    sweep_tables,
)

SYNTHETIC = "SYNTHETIC TEST FIXTURE, not a result"


class FakeExecutor:
    """SQL ``good_<i>`` returns the gold rows of item i; anything else returns other rows."""

    def run(self, sql: str, db_id: str, max_rows: int | None = None) -> QueryResult:
        if sql == "broken":
            raise RuntimeError("synthetic syntax error")
        rows = [(sql.removeprefix("gold_").removeprefix("good_"),)]
        if not sql.startswith(("gold_", "good_")):
            rows = [("wrong",)]
        return QueryResult(columns=("x",), rows=rows)

    def close(self) -> None:
        pass


def _cases(n: int, quarry: bool, prefix: str = "") -> list[EvalCase]:
    levels = ["easy", "medium", "hard"]
    return [
        EvalCase(
            id=f"{prefix}{i}",
            db_id="db",
            question=f"{SYNTHETIC} {i}",
            sql=f"gold_{prefix}{i}",
            difficulty=levels[i % 3] if quarry else "unknown",
        )
        for i in range(n)
    ]


def _write_eval(
    path: Path,
    n: int,
    correct: dict[int, set[int]],
    quarry: bool = True,
    prefix: str = "",
    invalid: set[int] | None = None,
    source: str | None = None,
) -> None:
    """Synthetic metrics file: ``correct[seed]`` is the set of item indices predicted right;
    ``invalid`` items get SQL that fails to execute; ``source`` names the predictions file."""
    settings = EvalSettings(eval_file=SYNTHETIC, engine="sqlite", bootstrap_samples=200)

    def sql(i: int, ok: set[int]) -> str:
        return f"good_{prefix}{i}" if i in ok else "broken" if i in (invalid or ()) else "bad"

    runs = [
        Run(seed, {f"{prefix}{i}": sql(i, ok) for i in range(n)}, source)
        for seed, ok in correct.items()
    ]
    result = evaluate(_cases(n, quarry, prefix), runs, FakeExecutor(), settings)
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


def test_sweep_values_are_sorted_and_paired_with_the_default(tmp_path: Path) -> None:
    root = tmp_path / "results" / "sweeps" / "synthetic"
    default = {"rank": 16, "learning_rate": 2e-4, "data_mix": "mixed", "train_size": 4000}
    # (changed factor, axes, items right of 30), the default first as whetstone.sweep lists it
    points: list[tuple[dict[str, Any], list[str], int]] = [
        ({}, ["rank", "learning_rate"], 15),
        ({"rank": 8}, ["rank"], 16),
        ({"learning_rate": 1e-4}, ["learning_rate"], 3),
        ({"learning_rate": 4e-4}, ["learning_rate"], 28),
    ]
    runs = []
    for seed in (1, 2):
        for k, (change, axes, right) in enumerate(points):
            runs.append({"run": f"p{k}-s{seed}", "seed": seed, **default, **change, "axes": axes,
                         "evals": ["spider_val"]})  # fmt: skip
            _write_eval(root / f"p{k}-s{seed}" / "spider_val.json", 30,
                        {seed: set(range(right))}, quarry=False)  # fmt: skip
    manifest = {"note": SYNTHETIC, "sweep": {"evals": [{"name": "spider_val"}]}, "runs": runs}
    (root / "sweep.json").write_text(json.dumps(manifest), encoding="utf-8")
    text = sweep_tables(discover_sweeps(tmp_path / "results"))
    rates = [line.split("|")[2].strip() for line in text.splitlines()
             if line.startswith("| learning_rate")]  # fmt: skip
    assert rates == ["0.0001", "0.0002", "0.0004", "0.0001 - 0.0002", "0.0004 - 0.0002"]
    assert "| learning_rate | 0.0001 - 0.0002 | spider_val | 2 | 30 | -40.0 [" in text
    small = next(line for line in text.splitlines() if "| 8 - 16 |" in line)
    assert "+3.3 [" in small and "no (CI includes 0)" in small


# --- main comparison (T14), SYNTHETIC fixtures ---------------------------------------------------

IDS = [f"{p}{i}" for p in ("g", "a") for i in range(10)]  # synthetic "gold" + "adapted" ids


def _quarry_report(path: Path, model: str, correct: int, json_fail: int = 0) -> None:
    """A SYNTHETIC Quarry harness report (quarry_api.evals.harness layout): the first ``correct``
    items match, the next ``json_fail`` lose the Understanding JSON, the rest answer wrongly."""
    items = []
    for k, item_id in enumerate(IDS):
        ok, lost = k < correct, correct <= k < correct + json_fail
        reason = None if ok else "invalid Understanding JSON: synthetic" if lost else "differs"
        items.append({"id": item_id, "dataset": SYNTHETIC, "difficulty": "easy",
                      "category": "x", "status": "error" if lost else "answered", "correct": ok,
                      "valid_sql": not lost, "repairs": 0, "latency_ms": 100.0,
                      "input_tokens": 100, "output_tokens": 20, "cost_usd": 0.0, "sql": None,
                      "reason": reason})  # fmt: skip
    n = len(items)
    overall = {"items": n, "execution_accuracy": correct / n, "valid_sql_rate": 0.0,
               "latency_ms_p50": 100.0, "latency_ms_p95": 250.0, "tokens_per_item": 120.0,
               "cost_usd": 0.0}  # fmt: skip
    meta = {"provider": "ollama", "model": f"{model}-quarry", "embedder": "synthetic-embedder",
            "datasets": [SYNTHETIC], "items": n, "max_repairs": 3, "pending": 0}  # fmt: skip
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"meta": meta, "overall": overall, "by_difficulty": {}, "items": items}
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_findings_name_the_items_lost_at_quarrys_triage_step() -> None:
    n = len(IDS)
    zeros = dict.fromkeys(IDS, 0.0)
    scores = Scores(harness="Quarry", sources=(), correct=zeros, valid=zeros, repetitions=1,
                    latency="", tokens="", footprint="",
                    stages={"needs_clarification": n})  # fmt: skip
    text = findings([], [], {("ft", "no_repair"): scores})
    assert f"`ft` / `no_repair`: {n} of {n} misses stopped at the agent's triage step" in text
    assert "JSON-protocol failures" not in text


def _quarry_grid(results: Path) -> None:
    q = results / "quarry"
    _quarry_report(q / "qwen05b-base" / "baseline" / "execution_accuracy.json", "base", 6, 4)
    _quarry_report(q / "whetstone-sql" / "baseline" / "execution_accuracy.json", "ft", 6)
    _quarry_report(q / "whetstone-sql" / "no_repair" / "execution_accuracy.json", "ft", 2)
    _quarry_report(q / "oracle" / "execution_accuracy.json", "oracle", 20)  # ignored: not a model
    (q / "whetstone-sql-baseline").mkdir()
    (q / "whetstone-sql-baseline" / "breakdown.json").write_text("{}", encoding="utf-8")


@pytest.fixture
def comparison_results(tmp_path: Path) -> Path:
    results = tmp_path / "results"
    base, run = results / "baselines", results / "train" / "lora-synthetic"
    for s, prefix in (("gold", "g"), ("adapted", "a")):
        source = f"outputs/baselines/quarry_{s}_zero_shot.jsonl"
        _write_eval(base / f"quarry_{s}_zero_shot.json", 10, {42: {0, 1}}, prefix=prefix,
                    invalid={9} if s == "gold" else None, source=source)  # fmt: skip
        meta = {"generation_seconds": 5.0 if s == "gold" else 15.0, "n_items": 10,
                "settings": {"model": "synthetic/model"}}  # fmt: skip
        (base / f"quarry_{s}_zero_shot.meta.json").write_text(json.dumps(meta), encoding="utf-8")
        _write_eval(base / f"quarry_{s}_few_shot.json", 10, {1: set(range(3)), 2: set(range(5))},
                    prefix=prefix)  # fmt: skip
        _write_eval(run / f"quarry_{s}.json", 10, {42: set(range(9))}, prefix=prefix)
    _write_train(run / "unused")  # the helper creates the folder; move its file up
    (run / "unused" / "train_metrics.json").replace(run / "train_metrics.json")
    (run / "unused").rmdir()
    _quarry_grid(results)
    return results


def _run_comparison(tmp_path: Path, results: Path) -> tuple[str, str, Path]:
    readme, report = _pages(tmp_path)
    figures = tmp_path / "docs" / "figures"
    args = ["--results-dir", str(results), "--figures-dir", str(figures), "--readme", str(readme)]
    main([*args, "--report", str(report), "--finetuned-run", "lora-synthetic"])
    return readme.read_text(encoding="utf-8"), report.read_text(encoding="utf-8"), figures


def test_main_comparison_table_figure_and_findings(
    tmp_path: Path, comparison_results: Path
) -> None:
    summary, full, figures = _run_comparison(tmp_path, comparison_results)
    assert (figures / "comparison.png").read_bytes().startswith(b"\x89PNG")
    # Whetstone rows: gold + adapted merged (20 items); 4/20 right, item g9 fails to execute.
    assert "| Base, zero-shot | Whetstone | 20 | 1 | 20.0 [" in full
    assert "| 95.0 [" in full
    assert "| 1.00 s/item (batched) | not measured | none | transformers, unquantized " in full
    assert "| Base, few-shot (3 demos) | Whetstone | 20 | 2 | 40.0 [" in full  # mean(6, 10)/20
    assert "| Fine-tuned `lora-synthetic`, zero-shot | Whetstone | 20 | 1 | 90.0 [" in full
    assert "training: 10.0 min on synthetic-gpu peak 5.50 GB (`lora-synthetic`)" in full
    # Quarry rows: Quarry's own verdicts; latency and tokens as its report records them.
    assert "| Base + Quarry agent (retrieval + repair) | Quarry | 20 | 1 | 30.0 [" in full
    assert "p50 100 / p95 250 ms per question (agent) | 120 (API $0.0000 total)" in full
    # Paired differences, within one harness only.
    assert "| Fine-tuning: fine-tuned vs base zero-shot | Whetstone | 20 | +70.0 [" in full
    inside = "Fine-tuning inside Quarry (`baseline`): `whetstone-sql` vs `qwen05b-base`"
    assert f"| {inside} | Quarry | 20 | +0.0 [+0.0, +0.0] | 95% | no (CI includes 0) |" in full
    assert (
        "| Repair loop (`whetstone-sql`): `baseline` vs `no_repair` | Quarry | 20 | +20.0" in full
    )
    assert "**not significant**" in full
    assert "4 of 14 misses are JSON-protocol failures" in full
    # Grid: misses by stage (wrong result, JSON protocol, blocked/failed, other); oracle ignored.
    assert "| qwen05b-base | baseline | 20 | 30.0 [" in full and "| 10 | 4 | 0 | 0 |" in full
    assert "| oracle |" not in full
    assert "Not run yet" not in full
    # README: main table and figure only.
    assert "Main comparison (T14)" in summary and "(docs/figures/comparison.png)" in summary
    assert "Paired differences**" not in summary and "docs/REPORT.md" in summary


def test_comparison_never_pairs_rows_across_harnesses(comparison_results: Path) -> None:
    systems = comparison_systems(comparison_results, "lora-synthetic", QUARRY_BASE,
                                 QUARRY_FINETUNED)  # fmt: skip
    grid = discover_quarry(comparison_results)
    assert sorted(grid) == [("qwen05b-base", "baseline"), ("whetstone-sql", "baseline"),
                            ("whetstone-sql", "no_repair")]  # fmt: skip
    rows = pair_rows(_pairs(systems, grid, QUARRY_BASE, QUARRY_FINETUNED))
    assert [r[1] for r in rows] == ["Whetstone"] * 3 + ["Quarry"] * 2


def test_reference_model_is_paired_with_the_finetuned_agent(comparison_results: Path) -> None:
    # SYNTHETIC reference run, e.g. Quarry's own cloud free-tier run on the same items.
    ref = comparison_results / "quarry" / "groq-reference" / "baseline" / "execution_accuracy.json"
    _quarry_report(ref, "groq-reference", 10)
    systems = comparison_systems(comparison_results, "lora-synthetic", QUARRY_BASE,
                                 QUARRY_FINETUNED)  # fmt: skip
    grid = discover_quarry(comparison_results)
    titles = [t for t, _, _ in _pairs(systems, grid, QUARRY_BASE, QUARRY_FINETUNED)]
    gap = "Gap to a hosted model (`baseline`): `whetstone-sql` vs `groq-reference`"
    assert gap in titles
    assert not any("qwen05b-base` vs `groq" in t or "Repair loop (`groq" in t for t in titles)
    rows = pair_rows(_pairs(systems, grid, QUARRY_BASE, QUARRY_FINETUNED))
    assert next(r for r in rows if r[0] == gap)[2] == pytest.approx(-0.2)  # 6/20 vs 10/20


def test_partial_comparison_marks_missing_configurations(tmp_path: Path) -> None:
    results = tmp_path / "results"
    _quarry_grid(results)  # Quarry runs only: no Whetstone metrics yet
    _, full, figures = _run_comparison(tmp_path, results)
    assert "| Base, zero-shot | Whetstone | - | - | not run yet |" in full
    assert "Not run yet (expected files): `" in full and "quarry_gold_zero_shot.json`" in full
    assert "Fine-tuning: fine-tuned" not in full  # no Whetstone pair without its files
    assert (figures / "comparison.png").is_file()


def test_no_results_has_no_comparison(tmp_path: Path) -> None:
    figures = tmp_path / "docs" / "figures"
    figures.mkdir(parents=True)
    (figures / "comparison.png").write_bytes(b"stale")
    _, full, _ = _run_comparison(tmp_path, tmp_path / "missing")
    assert NO_RESULTS in full and "Main comparison" not in full
    assert not (figures / "comparison.png").exists()


def test_invalid_quarry_report_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "quarry" / "m" / "baseline" / "execution_accuracy.json"
    path.parent.mkdir(parents=True)
    path.write_text('{"meta": {}}', encoding="utf-8")
    with pytest.raises(ValueError, match="not a Quarry harness report"):
        discover_quarry(tmp_path)


def test_dpo_run_is_compared_with_its_sft_run(tmp_path: Path, synthetic_results: Path) -> None:
    run = synthetic_results / "train" / "dpo-synthetic"
    _write_train(run)
    metrics = json.loads((run / "train_metrics.json").read_text(encoding="utf-8"))
    metrics["settings"] = {"dpo": {"sft_run": "lora-synthetic"}}
    metrics["n_train_pairs"] = 123
    (run / "train_metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    _write_eval(run / "quarry_gold.json", 30, {42: set(range(24))})
    readme, report, _ = _run(tmp_path, synthetic_results)
    full = report.read_text(encoding="utf-8")
    # Synthetic: 24/30 vs 27/30 on the same items -> -10.0 pp.
    assert "| quarry_gold | dpo-synthetic - lora-synthetic | 123 | 30 | -10.0 [" in full
    assert "| dpo-synthetic | dpo | 30 |" in full
    assert "Preference tuning (T16, DPO vs SFT) is in docs/REPORT.md." in readme.read_text(
        encoding="utf-8"
    )
