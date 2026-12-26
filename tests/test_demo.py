"""Gradio demo (T15) on SYNTHETIC fixtures only: made-up eval items, fake executor, tiny random
model and adapter. No number here is a result."""

import html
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


def _text(fragment: str) -> str:
    return html.unescape(re.sub("<[^>]+>", "", fragment))


def test_explorer_shows_every_example_with_its_verdicts(files: tuple[Path, Path, Path]) -> None:
    data = demo.build_examples(*files, {"db": SCHEMA})
    page = demo.explorer_html(data)
    rows = re.findall(r"<label.*?</label><article.*?</article>", page)
    assert len(rows) == len(data["examples"]) == 7
    assert page.count(" checked>") == 1 and " checked>" in rows[0]
    for row, e in zip(rows, data["examples"], strict=True):
        gold, base, tuned = (_text(s) for s in re.findall(r"<section.*?</section>", row))
        assert row.count(e["question"]) == 2 and f'value="{e["id"]}"' in row
        assert f'href="?example={e["id"]}"' in row
        assert e["gold_sql"] in gold
        for panel, model in ((base, e["base"]), (tuned, e["finetuned"])):
            assert all(text in panel for text in (model["sql"], *demo.VERDICTS[model["status"]]))
    for outcome, n in data["outcome_counts"].items():  # the sample next to the real count
        assert f"{demo.OUTCOME_LABELS[outcome].capitalize()} {min(n, 2)} of {n} shown" in _text(
            page
        )


def test_explorer_worst_cases(files: tuple[Path, Path, Path]) -> None:
    data = demo.build_examples(*files, {"db": SCHEMA})
    e = data["examples"][0]
    e |= {"id": 'a&"/ <1>', "question": "<b>" + "long question " * 60, "difficulty": None}
    e["base"] = {"sql": " \n", "status": "invalid_sql"}  # nothing was run: say so, once
    e["finetuned"] = {"sql": "</pre><script>x</script>", "status": "<new>"}
    page = demo.explorer_html(data | {"examples": [e]})
    assert "<script" not in page and "<b>" not in page and "None" not in page
    assert 'href="?example=a%26%22%2F%20%3C1%3E"' in page
    base, tuned = re.findall(r"<section.*?</section>", page)[1:]
    assert "No answer" in base and "Did not run" not in base and "ws-copy" not in base
    assert "&lt;new&gt;" in tuned and "ws-right" not in tuned
    assert "no sampled examples" in demo.explorer_html(data | {"examples": []})


@pytest.mark.parametrize(
    ("sql", "lines"),
    [
        (
            "SELECT a FROM (SELECT b FROM t WHERE c) x LEFT JOIN y ON z WHERE s = 'it''s FROM' "
            "GROUP BY a ORDER BY b",
            ["SELECT a", "FROM (SELECT b FROM t WHERE c) x", "LEFT JOIN y ON z",
             "WHERE s = 'it''s FROM'", "GROUP BY a", "ORDER BY b"],
        ),
        ("SELECT a FROM b\n  WHERE c", ["SELECT a FROM b", "  WHERE c"]),  # the model's own lines
        ("SELECT 'open FROM t", ["SELECT 'open FROM t"]),
        ("SELECT ((( ", ["SELECT ((("]),
    ],
)  # fmt: skip
def test_sql_line_breaks_only_change_whitespace(sql: str, lines: list[str]) -> None:
    shown = re.split(r'<span class="ws-line">', demo.sql_html(sql))[1:]
    assert [_text(line) for line in shown] == lines
    assert " ".join(lines).split() == sql.split()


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
    data = demo.build_examples(*files, {"db": SCHEMA})
    assert isinstance(demo.build_app(data), gr.Blocks)
    assert isinstance(demo.build_app(data | {"examples": []}), gr.Blocks)


def test_live_problems_name_the_field_and_the_fix() -> None:
    assert demo.live_problems("How many?", SCHEMA) == (None, None)
    assert demo.live_problems("How many?", "create temporary\ntable t (a int)") == (None, None)
    ask, fix = demo.live_problems(" \n", "")
    assert ask and fix and "question" in ask and "CREATE TABLE" in fix
    ask, fix = demo.live_problems("x" * (demo.QUESTION_LIMIT + 1), SCHEMA * 1000)
    assert ask and fix and "1,001" in ask and f"{len(SCHEMA) * 1000:,}" in fix
    assert "CREATE TABLE" in (demo.live_problems("How many?", "singer(name, age)")[1] or "")


def test_live_answers_have_no_verdict_and_worst_cases() -> None:
    frames = [
        demo.live_html(),
        demo.live_html("<b>Q"),
        demo.live_html("<b>Q", ("", "SELECT 1")),
        demo.live_html("Q", ("I'm sorry, <script>x", "-- note\n(SELECT 1) UNION SELECT 2")),
    ]
    for page in frames:  # always the same two panels, so the page does not jump
        assert page.count("<section") == 2 and "ws-verdict" not in page and "ws-pair" not in page
        assert "<b>" not in page and "<script" not in page
    assert "Writing SQL" in frames[1] and "ws-copy" not in frames[1]
    assert ["ws-waiting" in page for page in frames] == [False, True, False, False]  # moving edge
    empty, answered = re.findall(r"<section.*?</section>", frames[2])
    assert "returned no SQL" in empty and "ws-copy" not in empty and "SELECT" in answered
    prose, sql = re.findall(r"<section.*?</section>", frames[3])
    assert "does not start like a SQL query" in prose and "ws-sql-keyword" not in prose
    assert "does not start" not in sql and "ws-sql-keyword" in sql
    assert "not scored" in frames[2]


def _zerogpu(name: str, message: str) -> Exception:
    """Same class names as spaces/zero/errors.py (that package only runs on the Hub)."""
    client = type("ZeroGPUClientError", (Exception,), {})
    error: Exception = type(name, (client,), {})(message)
    return error


def test_live_errors_say_what_to_do_next() -> None:
    quota = _zerogpu("ZeroGPUQuotaExceeded", "(60s requested vs. 2s left). Try again in 5:12:33")
    page = demo.live_error_html(quota)
    assert "quota" in page and "resets in 5:12:33 (h:mm:ss)" in page and 'role="alert"' in page
    assert "ws-to-examples" in page
    assert "ws-to-examples" not in demo.live_error_html(quota, has_examples=False)
    assert "resets" not in demo.live_error_html(_zerogpu("ZeroGPUQuotaExceeded", "limit"))
    assert "No GPU is free" in demo.live_error_html(_zerogpu("ZeroGPUQueueTimeout", "60s"))
    task = RuntimeError("task failed")
    task.exception = type("OutOfMemoryError", (RuntimeError,), {})("CUDA")  # type: ignore[attr-defined]
    assert "does not fit in GPU memory" in demo.live_error_html(task)
    unknown = demo.live_error_html(ValueError("secret /home/path"))
    assert "Try again" in unknown and "secret" not in unknown


def test_live_steps_always_leave_the_waiting_state() -> None:
    def fail(schema: str, question: str) -> tuple[str, str]:
        raise RuntimeError("synthetic failure")

    for ask, text in ((lambda s, q: ("SELECT 1", s + q), "SELECT"), (fail, "could not answer")):
        waiting, done = demo.live_steps(ask, "Q", "S", True)
        assert "Writing SQL" in waiting[0] and waiting[1] == demo.RUNNING_LABEL
        assert text in _text(done[0]) and done[1] == demo.RUN_LABEL


def test_live_app_checks_the_form_before_calling_the_model(
    files: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The wired app with a stubbed ``compare_live``: no model, and no number or answer is real."""
    calls = []

    def stub(model: Any, tokenizer: Any, schema: str, question: str, n: int) -> tuple[str, str]:
        calls.append((schema, question))
        return "SELECT 'base stub'", "SELECT 'tuned stub'"

    monkeypatch.setattr(demo, "compare_live", stub)
    data = demo.build_examples(*files, {"db": SCHEMA})
    app = demo.build_app(data, (None, None))
    run = next(f for f in app.fns.values() if f.api_name == "run_live")
    assert [c["is_valid"] for c in run.validator("", SCHEMA)] == [False, True]
    page, label = list(run.fn("How many singers?", SCHEMA))[-1]
    assert calls == [(SCHEMA, "How many singers?")] and label == demo.RUN_LABEL
    base, tuned = re.findall(r"<section.*?</section>", page)
    assert "ws-is-base" in base and "base stub" in base
    assert "ws-is-tuned" in tuned and "tuned stub" in tuned
    off = demo.build_app(data)  # no form that cannot work, and a reason instead
    assert not any(f.api_name == "run_live" for f in off.fns.values())
    assert "Live generation is off" in json.dumps(off.get_config_file())


def test_page_frame_links_and_escaping() -> None:
    assert "Model card" not in demo.header_html(None)  # no adapter repo, no dead link
    assert 'href="https://huggingface.co/user/adapter"' in demo.header_html("user/adapter")
    assert "<b>" not in demo.header_html('"><b>x')
    assert demo.BASE_MODEL in demo.header_html(None)
    assert "Quarry" in demo.footer_html() and "Assay" in demo.footer_html()


def test_bundled_fonts_have_latin_letters() -> None:
    """Gradio 6.34 ships some subset files without Latin letters: they fail silently."""
    from fontTools.ttLib import TTFont  # type: ignore[import-untyped]
    from gradio.themes.utils.fonts import LocalFont, font_file_path

    theme = demo.launch_options()["theme"]
    local = [f for f in [*theme._font, *theme._font_mono] if isinstance(f, LocalFont)]
    assert {f.name for f in local} == {"IBM Plex Sans", "IBM Plex Mono"}
    for font in local:
        for weight in font.weights:
            cmap = TTFont(font_file_path(font.name, weight)).getBestCmap()
            assert {ord("A"), ord("z"), ord("0")} <= set(cmap), (font.name, weight)


def test_fonts_load_early_and_do_not_block_the_page() -> None:
    from gradio.themes.utils.fonts import STATIC_FONTS_DIR

    options = demo.launch_options()
    assert not options["theme"]._stylesheets  # Gradio draws nothing until these have loaded
    urls = re.findall(r"static/fonts/([\w/-]+\.woff2)", options["head"] + demo.CSS_FILE.read_text())
    assert len(urls) == 3 and all((STATIC_FONTS_DIR / url).is_file() for url in urls)


def test_live_states_are_announced() -> None:
    def status(page: str) -> str:
        return str(re.findall(r'data-status="([^"]*)"', page)[0])

    assert status(demo.live_html()) == ""
    assert "writing" in status(demo.live_html("Q"))
    assert "ready" in status(demo.live_html("Q", ("SELECT 1", "SELECT 2")))
    assert 'role="alert"' in demo.live_error_html(RuntimeError())
    app = demo.build_app(None, (None, None)).get_config_file()
    scripts = [c["props"].get("js_on_load") or "" for c in app["components"]]
    assert any("'role', 'status'" in s and "aria-invalid" in s for s in scripts)
    assert any("root.lang = 'en'" in s for s in scripts)
    # Markdown blocks load later than HTML ones and would push the page down.
    assert not any(c["type"] == "markdown" for c in app["components"])
