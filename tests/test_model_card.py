"""Model card generation on SYNTHETIC fixtures only (none of these numbers are results)."""

import json
from pathlib import Path

import pytest

from test_report import SYNTHETIC, _write_eval, _write_train
from whetstone.model_card import build_card, main

REPO = "someone/whetstone-sql-test"


def _results(root: Path) -> Path:
    results = root / "results"
    (results / "baselines").mkdir(parents=True)
    _write_eval(results / "baselines" / "quarry_gold_zero_shot.json", 6, {42: {0, 1}})
    _write_train(results / "train" / "lora-qwen05b")
    _write_eval(results / "train" / "lora-qwen05b" / "quarry_gold.json", 6, {42: {0, 1, 2, 3}})
    metrics = results / "train" / "lora-qwen05b" / "train_metrics.json"
    data = json.loads(metrics.read_text(encoding="utf-8"))
    data["settings"] = {  # the shape of TrainRunConfig.model_dump(), with made-up values
        "seed": 42,
        "model": {"name": "tiny", "max_seq_length": 128},
        "train": {
            "method": "lora",
            "lora": {"r": 4, "alpha": 8, "dropout": 0.0, "target_modules": ["q_proj"]},
            "learning_rate": 1e-3, "warmup_ratio": 0.0, "batch_size": 2, "grad_accum_steps": 1,
            "num_epochs": 1, "max_steps": 30, "precision": "no",
        },
    }  # fmt: skip
    metrics.write_text(json.dumps(data), encoding="utf-8")
    parity = results / "export" / "lora-qwen05b" / "parity_q4_k_m_raw.json"
    parity.parent.mkdir(parents=True)
    rate = {"value": 0.5, "ci_low": 0.25, "ci_high": 0.75}
    summary = {k: rate for k in ("same_sql", "same_result", "ex_hf", "ex_gguf", "ex_diff")}
    parity.write_text(
        json.dumps(
            {
                "note": SYNTHETIC,
                "settings": {"gguf_file": "x.gguf", "ollama_model": "x", "mode": "raw"},
                "summary": {"n_items": 4, **summary},
            }
        ),
        encoding="utf-8",
    )
    return results


def _figures(root: Path, names: list[str]) -> Path:
    figures = root / "figures"
    figures.mkdir()
    for name in names:
        (figures / name).write_bytes(b"synthetic png")
    return figures


def test_card_without_results_has_placeholders_and_static_sections(tmp_path: Path) -> None:
    card = build_card(tmp_path / "results", _figures(tmp_path, []), "lora-qwen05b", REPO)
    assert card.missing == ["training", "results", "figures", "parity"]
    assert card.markdown.startswith("---\nlicense: cc-by-sa-4.0\nbase_model: Qwen/")
    assert card.markdown.count("_Not available yet") == 4
    for heading in ("Intended use", "Limitations and out-of-scope use", "How to run", "Links"):
        assert f"## {heading}" in card.markdown
    assert f'from_pretrained("{REPO}")' in card.markdown
    assert "yu2018spider" in card.markdown and "Assay" in card.markdown


def test_card_from_results_is_complete(tmp_path: Path) -> None:
    results = _results(tmp_path)
    figures = _figures(tmp_path, ["accuracy.png", "training_curves.png", "error_taxonomy.png",
                                  "by_difficulty.png"])  # fmt: skip
    card = build_card(results, figures, "lora-qwen05b", REPO, space_url="https://example.test/s")
    assert card.missing == []
    assert [p.name for p in card.figures] == [
        "accuracy.png",
        "by_difficulty.png",
        "training_curves.png",
    ]
    assert "![accuracy](figures/accuracy.png)" in card.markdown
    assert "| LoRA rank / alpha / dropout | 4 / 8 / 0.0 |" in card.markdown
    assert "lora-qwen05b" in card.markdown and "Paired difference vs zero-shot" in card.markdown
    assert "| `x.gguf` | raw | 4 | 50.0 [25.0, 75.0] |" in card.markdown
    assert "(https://example.test/s)" in card.markdown


def test_cli_strict_refuses_incomplete_card(tmp_path: Path) -> None:
    args = ["--repo-id", REPO, "--results-dir", str(tmp_path / "none"),
            "--figures-dir", str(tmp_path), "--out", str(tmp_path / "card")]  # fmt: skip
    with pytest.raises(SystemExit) as exc:
        main([*args, "--strict"])
    assert exc.value.code == 1
    assert not (tmp_path / "card").exists()
    main(args)  # preview mode writes the card with placeholders
    assert (tmp_path / "card" / "README.md").is_file()


def test_cli_writes_card_and_copies_figures(tmp_path: Path) -> None:
    results = _results(tmp_path)
    figures = _figures(tmp_path, ["accuracy.png", "training_curves.png"])
    out = tmp_path / "card"
    main(["--repo-id", REPO, "--results-dir", str(results), "--figures-dir", str(figures),
          "--out", str(out), "--strict"])  # fmt: skip
    assert sorted(p.name for p in (out / "figures").iterdir()) == [
        "accuracy.png",
        "training_curves.png",
    ]
    assert "## Results" in (out / "README.md").read_text(encoding="utf-8")
