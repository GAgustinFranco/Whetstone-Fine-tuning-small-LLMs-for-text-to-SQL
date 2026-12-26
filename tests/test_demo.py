"""Gradio demo (T15) on SYNTHETIC fixtures only: made-up eval items, fake executor, tiny random
model and adapter. No number here is a result."""

import json
import re
import sqlite3
import subprocess
import sys
from collections.abc import Set
from pathlib import Path
from typing import Any

import pytest
import yaml

from whetstone import demo
from whetstone.evaluate import EvalSettings, QueryResult, Run, evaluate, load_eval_cases
from whetstone.metadata import collect_metadata, write_result

SYNTHETIC = "SYNTHETIC TEST FIXTURE, not a result"
N = 12
SCHEMA = "CREATE TABLE singer (name TEXT, age INT);"


class EchoExecutor:
    """Rows = the SQL text itself, so a prediction matches iff it equals the gold query."""

    def run(self, sql: str, db_id: str, max_rows: int | None = None) -> QueryResult:
        if sql == "broken":
            raise RuntimeError("synthetic syntax error")
        return QueryResult(columns=("x",), rows=[(sql,)])

    def close(self) -> None:
        pass


def _eval_file(path: Path) -> Path:
    items = [
        {"db_id": "db", "question": f"{SYNTHETIC} {i}", "query": f"SELECT {i}"} for i in range(N)
    ]
    path.write_text(json.dumps(items), encoding="utf-8")
    return path


def _metrics(
    path: Path, eval_file: Path, correct: set[int], broken: Set[int] = frozenset()
) -> Path:
    cases = load_eval_cases(eval_file)
    preds = {
        c.id: c.sql if int(c.id) in correct else "broken" if int(c.id) in broken else "SELECT 99"
        for c in cases
    }
    settings = EvalSettings(eval_file=SYNTHETIC, engine="sqlite", bootstrap_samples=100)
    result = evaluate(cases, [Run(0, preds, SYNTHETIC)], EchoExecutor(), settings)
    write_result(path, result.model_dump(mode="json"), collect_metadata(settings, 0))
    return path


@pytest.fixture
def files(tmp_path: Path) -> tuple[Path, Path, Path]:
    eval_file = _eval_file(tmp_path / "eval.json")
    # both: 0-3, fine-tuned only: 4-8, base only: 9, both wrong: 10-11
    base = _metrics(tmp_path / "base.json", eval_file, {0, 1, 2, 3, 9}, broken={10})
    tuned = _metrics(tmp_path / "tuned.json", eval_file, set(range(9)))
    return eval_file, base, tuned


def test_build_examples_counts_and_samples_every_outcome(files: tuple[Path, Path, Path]) -> None:
    data = demo.build_examples(*files, {"db": SCHEMA}, per_outcome=2, seed=0)
    assert data["outcome_counts"] == {
        "both_correct": 4,
        "finetuned_only": 5,
        "base_only": 1,
        "both_wrong": 2,
    }
    outcomes = [e["outcome"] for e in data["examples"]]
    assert outcomes == ["both_correct"] * 2 + ["finetuned_only"] * 2 + [
        "base_only",
        *["both_wrong"] * 2,
    ]
    for e in data["examples"]:  # every field is copied from the files
        i = int(e["id"])
        assert e["question"] == f"{SYNTHETIC} {i}" and e["gold_sql"] == f"SELECT {i}"
        assert (e["finetuned"]["status"] == "match") == (i < 9)
    assert data["metrics"]["finetuned"]["execution_accuracy"]["value"] == pytest.approx(9 / N)
    assert data["metrics"]["base"]["valid_sql_rate"]["value"] == pytest.approx(11 / N)
    assert data["schemas"] == {"db": SCHEMA}
    assert demo.build_examples(*files, {"db": SCHEMA}, seed=0) == data  # seeded


def test_build_examples_rejects_mismatched_files(
    tmp_path: Path, files: tuple[Path, Path, Path]
) -> None:
    eval_file, base, _ = files
    other = _eval_file(tmp_path / "other.json")
    items = json.loads(other.read_text(encoding="utf-8"))[:5]
    other.write_text(json.dumps(items), encoding="utf-8")
    short = _metrics(tmp_path / "short.json", other, {0})
    with pytest.raises(ValueError, match="same eval items"):
        demo.build_examples(eval_file, base, short, {"db": SCHEMA})
    with pytest.raises(ValueError, match="no schema"):
        demo.build_examples(*files, {})


def test_rendering_and_placeholder(files: tuple[Path, Path, Path]) -> None:
    assert demo.example_choices(None) == [] and demo.show_example(None, "x") == ("", "", "", "")
    data = demo.build_examples(*files, {"db": SCHEMA})
    choices = demo.example_choices(data)
    head, base_sql, tuned_sql, verdict = demo.show_example(data, choices[2])
    e = data["examples"][2]
    assert e["question"] in head and e["gold_sql"] in head
    assert (base_sql, tuned_sql) == (e["base"]["sql"], e["finetuned"]["sql"])
    assert "Fine-tuned: **match**" in verdict


def _cells(row: str) -> list[str]:
    """Visible text of each cell of one table row."""
    return [re.sub("<[^>]+>", "", c) for c in re.findall(r"<t[hd].*?</t[hd]>", row)]


def test_results_view_keeps_every_number_as_text(files: tuple[Path, Path, Path]) -> None:
    data = demo.build_examples(*files, {"db": SCHEMA})
    page = demo.results_html(data)
    rows = [_cells(r) for r in re.findall(r"<tr.*?</tr>", page)]
    for model, label in (("base", "Base"), ("finetuned", "Fine-tuned")):
        for key in ("execution_accuracy", "valid_sql_rate"):
            e = data["metrics"][model][key]
            ci = f"{100 * e['ci_low']:.1f}% to {100 * e['ci_high']:.1f}%"
            assert [label, "", f"{100 * e['value']:.1f}%", ci] in rows
            assert f'class="ws-dot" style="left:{100 * e["value"]:.2f}%"' in page  # drawn to scale
    for label, n in (
        ("Both correct", 4),
        ("Only fine-tuned correct", 5),
        ("Only base correct", 1),
        ("Both wrong", 2),
    ):
        assert [label, "", str(n)] in rows
    assert f'<i style="width:{100 * 5 / N:.2f}%">' in page  # bars are a share of all items
    for text in (data["eval_file"], *data["sources"].values(), f"{N} items", "docs/REPORT.md"):
        assert text in page
    assert "random sample (seed 0) of up to 2 items per outcome, not a selection of wins" in page


def test_results_view_missing_values_and_escaping(files: tuple[Path, Path, Path]) -> None:
    assert demo.results_html(None) == demo.NO_EXAMPLES
    data = demo.build_examples(*files, {"db": SCHEMA})
    none = {"value": None, "ci_low": None, "ci_high": None}
    data["metrics"]["base"] = {"n_scored": 0, "execution_accuracy": none, "valid_sql_rate": none}
    data["outcome_counts"] = dict.fromkeys(demo.OUTCOMES, 0)
    data["eval_file"] = "<b>x"
    page = demo.results_html(data)
    assert page.count('class="ws-dot"') == page.count('class="ws-ci"') == 2  # fine-tuned only
    assert page.count(">n/a<") == 4 and "None" not in page and "<b>x" not in page


def test_cli_refuses_missing_files(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="missing files"):
        demo.main(["build", "--base-result", str(tmp_path / "nope.json"), "--out", str(tmp_path)])


def test_cli_stages_a_self_contained_space(tmp_path: Path, files: tuple[Path, Path, Path]) -> None:
    eval_file, base, tuned = files
    db_dir = tmp_path / "databases"
    (db_dir / "db").mkdir(parents=True)
    with sqlite3.connect(db_dir / "db" / "db.sqlite") as conn:
        conn.execute("CREATE TABLE singer (name TEXT, age INT)")
    out = tmp_path / "space"
    demo.main(
        ["build", "--eval-file", str(eval_file), "--base-result", str(base),
         "--finetuned-result", str(tuned), "--engine", "sqlite", "--database-dir", str(db_dir),
         "--adapter-repo", "user/adapter", "--out", str(out)]
    )  # fmt: skip
    data = demo.load_examples(out / "examples.json")
    assert data is not None and data["adapter"] == "user/adapter" and "metadata" in data
    assert "singer" in data["schemas"]["db"]
    assert "  - user/adapter\n" in (out / "README.md").read_text(encoding="utf-8")
    assert {p.name for p in (out / "whetstone").iterdir()} == set(demo.RUNTIME_MODULES)
    assert (out / "whetstone" / "demo.css").read_bytes() == demo.CSS_FILE.read_bytes()
    # The staged copy imports without the eval/database stack (what the Space installs).
    code = (
        "import sys; import whetstone.demo as d; "
        f"assert d.__file__.startswith({str(out)!r}), d.__file__; "
        "bad = {'psycopg', 'sqlglot', 'datasets', 'whetstone.evaluate'} & set(sys.modules); "
        "assert not bad, bad"
    )
    subprocess.run([sys.executable, "-c", code], cwd=out, check=True)


def test_space_template_meets_hub_and_zerogpu_rules() -> None:
    readme = (demo.SPACE_TEMPLATE / "README.md").read_text(encoding="utf-8")
    meta = yaml.safe_load(readme.split("---")[1])
    assert len(meta["short_description"]) <= 60  # the Hub rejects the upload otherwise
    app = (demo.SPACE_TEMPLATE / "app.py").read_text(encoding="utf-8")
    # `spaces` patches CUDA at import time, so it must come before the code that loads the model.
    assert app.index("import spaces") < app.index("from whetstone")
    assert "**launch_options()" in app  # Gradio 6 takes theme and CSS in launch, not in Blocks


def test_load_examples_missing_and_wrong_version(tmp_path: Path) -> None:
    assert demo.load_examples(tmp_path / "none.json") is None
    (tmp_path / "x.json").write_text('{"schema_version": 99}', encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        demo.load_examples(tmp_path / "x.json")


def test_live_base_column_is_the_adapter_free_model(tiny_model: Path, tmp_path: Path) -> None:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    from whetstone.generate import extract_sql, generate, load_model
    from whetstone.prompt import build_prompt

    config = LoraConfig(
        r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], init_lora_weights=False
    )
    peft: Any = get_peft_model(AutoModelForCausalLM.from_pretrained(tiny_model), config)
    peft.save_pretrained(tmp_path / "adapter")
    model, tokenizer = demo.load_live_model(str(tiny_model), str(tmp_path / "adapter"), "cpu")
    base_sql, tuned_sql = demo.compare_live(model, tokenizer, SCHEMA, "How many singers?", 8)
    plain, plain_tok = load_model(str(tiny_model), "cpu")
    prompt = [build_prompt(SCHEMA, "How many singers?")]
    assert base_sql == extract_sql(generate(plain, plain_tok, prompt, max_new_tokens=8)[0])
    assert isinstance(tuned_sql, str)


def test_build_app_with_and_without_examples(files: tuple[Path, Path, Path]) -> None:
    import gradio as gr

    assert isinstance(demo.build_app(None), gr.Blocks)
    assert isinstance(demo.build_app(demo.build_examples(*files, {"db": SCHEMA})), gr.Blocks)


def test_page_frame_links_and_escaping() -> None:
    assert "Model card" not in demo.header_html(None)  # no adapter repo, no dead link
    assert 'href="https://huggingface.co/user/adapter"' in demo.header_html("user/adapter")
    assert "<b>" not in demo.header_html('"><b>x')
    assert demo.BASE_MODEL in demo.header_html(None)
    css = demo.CSS_FILE.read_text(encoding="utf-8")
    assert "border-top: 3px solid var(--ws-base)" in css  # the SQL panels keep the colour key
    assert "border-top-color: var(--ws-tuned)" in css
    assert "Quarry" in demo.footer_html() and "Assay" in demo.footer_html()


def test_bundled_fonts_have_latin_letters() -> None:
    """Gradio 6.34 ships some subset files without Latin letters: they fail silently."""
    from fontTools.ttLib import TTFont  # type: ignore[import-untyped]
    from gradio.themes.utils.fonts import LocalFont, font_file_path, local_font_available

    theme = demo.launch_options()["theme"]
    local = [f for f in [*theme._font, *theme._font_mono] if isinstance(f, LocalFont)]
    assert {f.name for f in local} == {"IBM Plex Sans", "IBM Plex Mono"}
    for font in local:
        for weight in font.weights:
            cmap = TTFont(font_file_path(font.name, weight)).getBestCmap()
            assert {ord("A"), ord("z"), ord("0")} <= set(cmap), (font.name, weight)
    # A bundled weight would replace the Google Fonts one with such a subset.
    assert not local_font_available("Chakra Petch", (700,))
