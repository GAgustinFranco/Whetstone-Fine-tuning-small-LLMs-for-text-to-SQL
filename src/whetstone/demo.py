"""Gradio demo (T15): base vs fine-tuned model side by side, locally or on Hugging Face Spaces.

Usage::

    # 1. Stage the Space folder: precomputed examples from real metrics files + the app files.
    uv run python -m whetstone.demo build --engine postgres --db-url URL \
        --adapter-repo GAgustinFranco/whetstone-sql-qwen05b --out outputs/space
    # 2. Run it locally (CPU is fine for 0.5B), or upload outputs/space to a Space (RUNBOOK 3.7).
    uv run python -m whetstone.demo serve --examples outputs/space/examples.json [--no-live]

The "Results and examples" tab only shows predictions and metrics read from ``whetstone.evaluate``
files (base zero-shot vs fine-tuned run, same eval set), so it works when the Space is asleep or
the live model is slow. Examples are a seeded sample of each outcome (both right, only fine-tuned
right, only base right, both wrong), shown next to the real counts of every outcome: no
cherry-picking. The "Try it live" tab loads the base model once with the LoRA adapter on top and
gets the base model's reply by disabling the adapter, so both columns share one copy of the weights.

On a ZeroGPU Space the ``spaces`` package (preinstalled there) gives the GPU per call; elsewhere
the decorator is a no-op and generation runs on CPU or a local GPU. Only ``whetstone.prompt`` and
``whetstone.generate`` are needed at runtime (build-time imports are local to ``build``), so the
Space bundles four small modules, one stylesheet and no database driver.
"""

import argparse
import html
import json
import os
import random
import shutil
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from whetstone.generate import extract_sql, generate
from whetstone.prompt import build_prompt

SCHEMA_VERSION = 1
BASE_MODEL = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
OUTCOMES = ("both_correct", "finetuned_only", "base_only", "both_wrong")
OUTCOME_LABELS = {
    "both_correct": "both correct",
    "finetuned_only": "only fine-tuned correct",
    "base_only": "only base correct",
    "both_wrong": "both wrong",
}
SPACE_TEMPLATE = Path(__file__).resolve().parents[2] / "space"
SPACE_FILES = ("app.py", "requirements.txt", "README.md")
RUNTIME_MODULES = ("__init__.py", "prompt.py", "generate.py", "demo.py", "demo.css")
LIVE_MAX_NEW_TOKENS = 192
GITHUB = "https://github.com/GAgustinFranco"
REPO_URL = f"{GITHUB}/Whetstone-Fine-tuning-small-LLMs-for-text-to-SQL"
CSS_FILE = Path(__file__).with_name("demo.css")
HEAD = """
<meta name="theme-color" content="#eff2f3" media="(prefers-color-scheme: light)">
<meta name="theme-color" content="#182025" media="(prefers-color-scheme: dark)">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
"""


class DemoSettings(BaseModel):
    """What examples.json depends on (hashed into its run metadata; no database URL)."""

    eval_file: str
    base_result: str
    finetuned_result: str
    engine: str
    adapter_repo: str | None
    per_outcome: int
    seed: int


NO_EXAMPLES = (
    '<p class="ws-note" lang="en">No precomputed examples yet. They are built from real metrics '
    "files by <code>uv run python -m whetstone.demo build</code> "
    "(docs/RUNBOOK.md, section 3.7).</p>"
)


# --- precomputed examples (build time) -----------------------------------------------------------


def _outcome(base_ok: bool, finetuned_ok: bool) -> str:
    if base_ok and finetuned_ok:
        return "both_correct"
    if finetuned_ok:
        return "finetuned_only"
    return "base_only" if base_ok else "both_wrong"


def _summary(run: Any) -> dict[str, Any]:
    return {
        "seed": run.seed,
        "source": run.source,
        "n_scored": run.n_scored,
        "execution_accuracy": run.execution_accuracy.model_dump(),
        "valid_sql_rate": run.valid_sql_rate.model_dump(),
    }


def build_examples(
    eval_file: Path,
    base_result: Path,
    finetuned_result: Path,
    schemas: dict[str, str],
    *,
    per_outcome: int = 2,
    seed: int = 0,
) -> dict[str, Any]:
    """Examples and headline metrics from two ``whetstone.evaluate`` files on the same eval set.

    Uses the first run of each file (greedy zero-shot runs have one seed). Items with a broken
    gold query are left out, as in the metrics.
    """
    from whetstone.evaluate import EvalResult, load_eval_cases

    cases = {c.id: c for c in load_eval_cases(eval_file)}
    runs = {}
    for name, path in (("base", base_result), ("finetuned", finetuned_result)):
        result = EvalResult.model_validate(json.loads(path.read_text(encoding="utf-8")))
        if not result.runs:
            raise ValueError(f"{path}: no runs")
        runs[name] = result.runs[0]
    items = {name: {i.id: i for i in run.items} for name, run in runs.items()}
    if set(items["base"]) != set(items["finetuned"]):
        raise ValueError("the two metrics files do not cover the same eval items")
    if not set(items["base"]) <= set(cases):
        raise ValueError(f"{eval_file}: does not contain every item of the metrics files")

    by_outcome: dict[str, list[dict[str, Any]]] = {o: [] for o in OUTCOMES}
    for item_id in sorted(items["base"]):
        b, f = items["base"][item_id], items["finetuned"][item_id]
        if "gold_error" in (b.status, f.status):
            continue
        case = cases[item_id]
        outcome = _outcome(b.status == "match", f.status == "match")
        by_outcome[outcome].append(
            {
                "id": item_id,
                "db_id": case.db_id,
                "question": case.question,
                "gold_sql": case.sql,
                "difficulty": case.difficulty,
                "outcome": outcome,
                "base": {"sql": b.predicted_sql or "", "status": b.status},
                "finetuned": {"sql": f.predicted_sql or "", "status": f.status},
            }
        )
    rng = random.Random(seed)
    examples = []
    for outcome in OUTCOMES:
        pool = by_outcome[outcome]
        examples += rng.sample(pool, min(per_outcome, len(pool)))
    missing = sorted({e["db_id"] for e in examples} - set(schemas))
    if missing:
        raise ValueError(f"no schema for databases: {', '.join(missing)}")
    return {
        "schema_version": SCHEMA_VERSION,
        "eval_file": eval_file.as_posix(),
        "sources": {"base": base_result.as_posix(), "finetuned": finetuned_result.as_posix()},
        "sampling": {"per_outcome": per_outcome, "seed": seed},
        "metrics": {name: _summary(run) for name, run in runs.items()},
        "outcome_counts": {o: len(by_outcome[o]) for o in OUTCOMES},
        "examples": examples,
        "schemas": {db: schemas[db] for db in sorted({e["db_id"] for e in examples})},
    }


def stage_space(out: Path, adapter: str | None = None, template: Path = SPACE_TEMPLATE) -> None:
    """Copy the Space files and the runtime modules into ``out`` (examples.json goes next);
    the adapter repo is added to the README's ``models`` list so the Hub links them."""
    out.mkdir(parents=True, exist_ok=True)
    for name in SPACE_FILES:
        shutil.copyfile(template / name, out / name)
    if adapter:
        readme = out / "README.md"
        line = f"  - {BASE_MODEL}\n"
        text = readme.read_text(encoding="utf-8").replace(line, f"{line}  - {adapter}\n", 1)
        readme.write_text(text, encoding="utf-8")
    package = out / "whetstone"
    package.mkdir(exist_ok=True)
    for name in RUNTIME_MODULES:
        shutil.copyfile(Path(__file__).with_name(name), package / name)


# --- rendering (pure, testable without Gradio) ---------------------------------------------------


def load_examples(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"{path}: unsupported schema_version {data.get('schema_version')!r}")
    return data


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"


def _interval_row(model: str, label: str, e: dict[str, Any]) -> str:
    """One model's estimate: name, point and CI line on a 0-100% scale, then the exact numbers."""
    value, low, high = e["value"], e["ci_low"], e["ci_high"]
    has_ci = low is not None and high is not None
    marks = ""
    if has_ci:
        marks += (
            f'<i class="ws-ci" style="left:{100 * low:.2f}%;width:{100 * (high - low):.2f}%"></i>'
        )
    if value is not None:
        marks += f'<i class="ws-dot" style="left:{100 * value:.2f}%"></i>'
    ci = f"{_pct(low)} to {_pct(high)}" if has_ci else "n/a"
    return (
        f'<tr role="row" class="ws-is-{model}"><th role="rowheader" scope="row">{label}</th>'
        f'<td class="ws-plot" aria-hidden="true"><div class="ws-scale">{marks}</div></td>'
        f'<td role="cell" class="ws-value">{_pct(value)}</td>'
        f'<td role="cell" class="ws-range">{ci}</td></tr>'
    )


def _intervals_html(metrics: dict[str, Any]) -> str:
    groups = "".join(
        f'<tbody role="rowgroup"><tr role="row" class="ws-group"><th role="columnheader" '
        f'scope="rowgroup" colspan="4"><strong>{name}</strong> {meaning}</th></tr>'
        + _interval_row("base", "Base", metrics["base"][key])
        + _interval_row("tuned", "Fine-tuned", metrics["finetuned"][key])
        + "</tbody>"
        for key, name, meaning in (
            ("execution_accuracy", "Execution accuracy", "same result as the gold query"),
            ("valid_sql_rate", "Valid SQL", "the query runs without an error"),
        )
    )
    return (
        '<figure class="ws-figure"><figcaption><h3>Accuracy with its uncertainty</h3>'
        "<p>Dot: share of items. Line: 95% bootstrap CI.</p></figcaption>"
        '<table role="table" class="ws-data ws-intervals" aria-label="Metrics per model with 95% '
        'CIs"><thead role="rowgroup"><tr role="row"><th role="columnheader" scope="col">Model</th>'
        '<th class="ws-plot" aria-hidden="true"><div class="ws-axis"><span>0%</span>'
        "<span>50%</span><span>100%</span></div></th>"
        '<th role="columnheader" scope="col" class="ws-value">Value</th>'
        '<th role="columnheader" scope="col" class="ws-range">95% CI</th></tr></thead>'
        f"{groups}</table></figure>"
    )


def _outcomes_html(counts: dict[str, int]) -> str:
    """Counts as bars in one neutral colour; the two squares say which model was right."""
    total = sum(counts.values())
    rows = []
    for outcome in OUTCOMES:
        n = counts.get(outcome, 0)
        right = {"base": ("both_correct", "base_only"), "tuned": ("both_correct", "finetuned_only")}
        squares = "".join(
            f'<i class="ws-is-{m}{" ws-right" if outcome in o else ""}"></i>'
            for m, o in right.items()
        )
        label = OUTCOME_LABELS[outcome].capitalize()
        width = 100 * n / total if total else 0
        rows.append(
            f'<tr role="row"><th role="rowheader" scope="row"><span class="ws-pair" '
            f'aria-hidden="true">{squares}</span>{label}</th>'
            '<td class="ws-plot" aria-hidden="true"><div class="ws-track">'
            f'<i style="width:{width:.2f}%"></i></div></td>'
            f'<td role="cell" class="ws-value">{n}</td></tr>'
        )
    return (
        '<figure class="ws-figure"><figcaption><h3>Outcomes, item by item</h3>'
        f"<p>All {total} items, answered by both models. Filled square: that model was correct."
        "</p></figcaption>"
        '<table role="table" class="ws-data ws-outcomes" aria-label="Items per outcome">'
        '<thead role="rowgroup"><tr role="row"><th role="columnheader" scope="col">Outcome</th>'
        '<th class="ws-plot" aria-hidden="true"></th>'
        '<th role="columnheader" scope="col" class="ws-value">Items</th></tr></thead>'
        f'<tbody role="rowgroup">{"".join(rows)}</tbody></table></figure>'
    )


def results_html(data: dict[str, Any] | None) -> str:
    """Metrics with CIs and outcome counts as charts that are also tables (every value is text),
    all copied from the examples file. No JavaScript."""
    if data is None:
        return NO_EXAMPLES
    m, s = data["metrics"], data["sampling"]
    files = "".join(
        f"<div><dt>{label}</dt><dd><code>{html.escape(path)}</code>{note}</dd></div>"
        for label, path, note in (
            ("Eval set", data["eval_file"], ""),
            ("Base, zero-shot", data["sources"]["base"], f", {m['base']['n_scored']} items"),
            (
                "Fine-tuned (LoRA)",
                data["sources"]["finetuned"],
                f", {m['finetuned']['n_scored']} items",
            ),
        )
    )
    return (
        '<div class="ws-results" lang="en"><div class="ws-figures">'
        f"{_intervals_html(m)}{_outcomes_html(data['outcome_counts'])}</div>"
        '<p class="ws-note">Overlapping CIs mean the gap may not be significant; the paired test '
        "is in docs/REPORT.md. The examples below are a random sample "
        f"(seed {s['seed']}) of up to {s['per_outcome']} items per outcome, not a selection of "
        f'wins.</p><dl class="ws-files">{files}</dl></div>'
    )


def example_choices(data: dict[str, Any] | None) -> list[str]:
    if data is None:
        return []
    return [
        f"{i + 1}. [{OUTCOME_LABELS[e['outcome']]}] {e['question']}"
        for i, e in enumerate(data["examples"])
    ]


def show_example(data: dict[str, Any] | None, choice: str | None) -> tuple[str, str, str, str]:
    """(question + gold markdown, base SQL, fine-tuned SQL, verdicts markdown) for one choice."""
    choices = example_choices(data)
    if data is None or choice not in choices:
        return ("", "", "", "")
    e = data["examples"][choices.index(choice)]
    head = (
        f"**Question** ({e['difficulty']}, database `{e['db_id']}`): {e['question']}\n\n"
        f"**Gold SQL**\n\n```sql\n{e['gold_sql']}\n```"
    )
    verdict = (
        f"Base: **{e['base']['status']}**. Fine-tuned: **{e['finetuned']['status']}** "
        "(match = same result as the gold query when executed)."
    )
    return head, e["base"]["sql"], e["finetuned"]["sql"], verdict


# --- live generation -----------------------------------------------------------------------------


def _gpu(fn: Callable[..., Any]) -> Callable[..., Any]:
    """``spaces.GPU`` on Spaces (ZeroGPU gives a GPU per call), identity elsewhere."""
    try:
        import spaces  # type: ignore[import-not-found,unused-ignore]
    except ImportError:
        return fn
    return spaces.GPU(duration=60)(fn)  # type: ignore[no-any-return,unused-ignore]


def _device() -> str:
    if forced := os.environ.get("WHETSTONE_DEVICE"):
        return forced
    import torch

    on_spaces = bool(os.environ.get("SPACE_ID"))  # ZeroGPU: CUDA is attached per call
    return "cuda" if on_spaces or torch.cuda.is_available() else "cpu"


def load_live_model(base_model: str, adapter: str, device: str | None = None) -> tuple[Any, Any]:
    """Base model with the LoRA adapter on top (unmerged, so it can be switched off)."""
    from peft import PeftModel

    from whetstone.generate import load_model

    model, tokenizer = load_model(base_model, device or _device())
    # Read the adapter file on CPU: ZeroGPU has no real CUDA device at startup.
    peft_model: Any = PeftModel.from_pretrained(model, adapter, torch_device="cpu")
    peft_model.eval()
    return peft_model, tokenizer


def compare_live(
    model: Any, tokenizer: Any, schema: str, question: str, max_new_tokens: int
) -> tuple[str, str]:
    """(base SQL, fine-tuned SQL) for one question, greedy, in the training prompt format."""
    prompt = [build_prompt(schema.strip(), question.strip())]
    with model.disable_adapter():
        base = generate(model, tokenizer, prompt, max_new_tokens=max_new_tokens)[0]
    tuned = generate(model, tokenizer, prompt, max_new_tokens=max_new_tokens)[0]
    return extract_sql(base), extract_sql(tuned)


# --- look and page frame (tokens documented in docs/ROADMAP.md, "Demo UI") ------------------------


def demo_theme() -> Any:
    """Slate neutrals and the temper colours of steel.

    Gradio 6.34 bundles some fonts without Latin letters (Chakra Petch, IBM Plex at 600), so body
    and code use the complete 400/700 files. The heading font needs weight 700: it is not bundled,
    so it comes from Google Fonts (any bundled weight would be swapped for the broken file).
    """
    from gradio import themes
    from gradio.themes.utils import colors, fonts, sizes

    slate = colors.Color(
        "#f7f9f9", "#eff2f3", "#d3dadd", "#b3bec3", "#a3b0b6", "#66757d",
        "#4f5d65", "#37444b", "#212b31", "#182025", "#131a1e", name="slate",
    )  # fmt: skip
    blue = colors.Color(
        "#edf3fc", "#d9e6f8", "#b5cef1", "#8bb1e8", "#5c8fda", "#3a70c4",
        "#2858a6", "#214785", "#1d3a6a", "#1a3157", "#111f38", name="temper_blue",
    )  # fmt: skip
    sans = fonts.LocalFont("IBM Plex Sans", weights=(400, 700))
    # Listed last only so Gradio loads it; demo.css uses it for headings.
    display = fonts.GoogleFont("Chakra Petch", weights=(700,))
    return themes.Base(
        primary_hue=blue,
        secondary_hue=blue,
        neutral_hue=slate,
        radius_size=sizes.radius_sm,
        text_size=sizes.text_lg,
        font=(sans, "ui-sans-serif", "system-ui", "sans-serif", display),
        font_mono=(
            fonts.LocalFont("IBM Plex Mono", weights=(400, 700)),
            "ui-monospace",
            "monospace",
        ),
    ).set(
        body_background_fill="*neutral_100",
        body_background_fill_dark="*neutral_900",
        body_text_color="#1b2328",
        body_text_color_dark="#e7ebed",
        body_text_color_subdued="*neutral_600",
        body_text_color_subdued_dark="*neutral_400",
        background_fill_primary="#ffffff",
        background_fill_primary_dark="*neutral_800",
        background_fill_secondary="*neutral_50",
        background_fill_secondary_dark="*neutral_950",
        border_color_primary="*neutral_200",
        border_color_primary_dark="*neutral_700",
        block_background_fill="#ffffff",
        block_background_fill_dark="*neutral_800",
        block_border_width="1px",
        block_shadow="none",
        code_background_fill="#ffffff",
        code_background_fill_dark="*neutral_950",
        input_border_color="#7e8c93",
        input_border_color_dark="*neutral_500",
        link_text_color="*primary_600",
        link_text_color_dark="*primary_300",
        button_primary_background_fill="*primary_600",
        button_primary_background_fill_hover="*primary_700",
        button_primary_background_fill_dark="*primary_300",
        button_primary_background_fill_hover_dark="*primary_200",
        button_primary_text_color="#ffffff",
        button_primary_text_color_dark="*neutral_950",
    )


def launch_options() -> dict[str, Any]:
    """Look of the app; Gradio 6 takes it in ``launch``: shared by the CLI and the Space."""
    return {
        "theme": demo_theme(),
        "css_paths": CSS_FILE,
        "head": HEAD,
        "footer_links": ["gradio", "settings"],
    }


def _link(url: str, text: str) -> str:
    return f'<a href="{html.escape(url)}" target="_blank" rel="noopener">{html.escape(text)}</a>'


def header_html(adapter: str | None) -> str:
    """What is compared, in one sentence, plus the colour key used by every view."""
    links = [_link(REPO_URL, "Code and report")]
    if adapter:
        links.append(_link(f"https://huggingface.co/{adapter}", "Model card"))
    return (
        '<header class="ws-header" lang="en">'
        '<div class="ws-bar"><p class="ws-name" translate="no">Whetstone</p>'
        f'<nav class="ws-links" aria-label="Project links">{"".join(links)}</nav></div>'
        "<h1>What fine-tuning changes in a small text-to-SQL model</h1>"
        f'<p class="ws-lede"><span translate="no">{BASE_MODEL}</span> answers the same questions '
        "twice, as released and with "
        "Whetstone&rsquo;s LoRA adapter, using the same prompt and greedy decoding.</p>"
        '<div class="ws-edge" aria-hidden="true"><span></span><span></span></div>'
        '<ul class="ws-key" aria-label="Colour key"><li>Base model</li>'
        "<li>Fine-tuned model</li></ul></header>"
    )


def footer_html() -> str:
    assay = _link(f"{GITHUB}/Assay-Evaluation-and-regression-testing-for-LLM-apps", "Assay")
    quarry = _link(f"{GITHUB}/Quarry-Safe-text-to-SQL-analytics-agent", "Quarry")
    return (
        '<footer class="ws-footer" lang="en">'
        f"<p>Part of a portfolio: {assay} measures LLM apps, {quarry} answers questions with SQL, "
        "and Whetstone fine-tunes the model.</p>"
        "<p>Demo, adapter and adapted examples: CC BY-SA 4.0. Base model: Apache-2.0.</p>"
        "</footer>"
    )


# --- app -----------------------------------------------------------------------------------------


def build_app(
    data: dict[str, Any] | None,
    live: tuple[Any, Any] | None = None,
    max_new_tokens: int = LIVE_MAX_NEW_TOKENS,
) -> Any:
    """The Gradio Blocks app; ``live`` is a loaded (model, tokenizer) or None for examples only."""
    import gradio as gr

    choices = example_choices(data)

    @_gpu
    def run_live(schema: str, question: str) -> tuple[str, str]:
        if live is None:
            raise gr.Error("Live generation is off here: browse the precomputed examples.")
        if not schema.strip() or not question.strip():
            raise gr.Error("Enter a schema and a question.")
        return compare_live(live[0], live[1], schema, question, max_new_tokens)

    with gr.Blocks(title="Whetstone: base vs fine-tuned text-to-SQL") as app:
        gr.HTML(
            header_html((data or {}).get("adapter")),
            apply_default_css=False,
            elem_classes="ws-frame",
        )
        with gr.Tabs(elem_classes="ws-views"):
            with gr.Tab("Results and examples", id="examples"):
                gr.Markdown("## Results on the evaluation set")
                gr.HTML(results_html(data), apply_default_css=False, elem_classes="ws-frame")
                gr.Markdown("## Compare one question", elem_classes="ws-section")
                pick = gr.Dropdown(choices, label="Example", value=choices[0] if choices else None)
                first = show_example(data, choices[0] if choices else None)
                head = gr.Markdown(first[0])
                with gr.Row():
                    base_sql = gr.Code(
                        first[1], language="sql", label="Base model", elem_classes="ws-base"
                    )
                    tuned_sql = gr.Code(
                        first[2], language="sql", label="Fine-tuned model", elem_classes="ws-tuned"
                    )
                verdict = gr.Markdown(first[3])
                pick.change(
                    lambda c: show_example(data, c), pick, [head, base_sql, tuned_sql, verdict]
                )
            with gr.Tab("Try it live", id="live"):
                gr.Markdown("## Ask both models")
                if live is None:
                    gr.Markdown("_Live generation is not enabled in this instance._")
                gr.Markdown(
                    "Both models answer the same prompt. On a free ZeroGPU Space each visitor has "
                    "a small daily GPU quota and the first call can be slow (cold start)."
                )
                schema_value = next(iter(data["schemas"].values()), "") if data else ""
                schema_box = gr.Textbox(schema_value, lines=10, label="Schema (CREATE TABLE …)")
                question_box = gr.Textbox(label="Question")
                go = gr.Button(
                    "Generate with both models", variant="primary", interactive=live is not None
                )
                with gr.Row():
                    live_base = gr.Code(language="sql", label="Base model", elem_classes="ws-base")
                    live_tuned = gr.Code(
                        language="sql", label="Fine-tuned model", elem_classes="ws-tuned"
                    )
                go.click(run_live, [schema_box, question_box], [live_base, live_tuned])
        gr.HTML(footer_html(), apply_default_css=False, elem_classes="ws-frame")
    return app


def serve(examples: Path, adapter: str | None, base_model: str, live: bool) -> Any:
    """Load everything and return the app (``app.py`` on the Space calls this)."""
    data = load_examples(examples)
    adapter = os.environ.get("WHETSTONE_ADAPTER") or adapter or (data or {}).get("adapter")
    model = load_live_model(base_model, adapter) if live and adapter else None
    return build_app(data, model)


# --- CLI -----------------------------------------------------------------------------------------


def _schemas(args: argparse.Namespace, db_ids: Sequence[str]) -> dict[str, str]:
    from whetstone.predict import postgres_schema, sqlite_schemas

    if args.engine == "postgres":
        if not args.db_url:
            raise SystemExit("--db-url is required with --engine postgres")
        schema = postgres_schema(args.db_url)
        return {db: schema for db in db_ids}
    if not args.database_dir:
        raise SystemExit("--database-dir is required with --engine sqlite")
    return sqlite_schemas(args.database_dir, db_ids)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="stage the Space folder with precomputed examples")
    b.add_argument(
        "--eval-file", type=Path, default=Path("data/external/quarry/text_to_sql_gold.json")
    )
    b.add_argument(
        "--base-result", type=Path, default=Path("results/baselines/quarry_gold_zero_shot.json")
    )
    b.add_argument(
        "--finetuned-result", type=Path, default=Path("results/train/lora-qwen05b/quarry_gold.json")
    )
    b.add_argument("--engine", choices=("postgres", "sqlite"), default="postgres")
    b.add_argument("--db-url", help="Quarry demo PostgreSQL (schema for the live tab)")
    b.add_argument("--database-dir", help="Spider databases (with --engine sqlite)")
    b.add_argument("--adapter-repo", help="Hub repo of the LoRA adapter, for the live tab")
    b.add_argument("--per-outcome", type=int, default=2)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--out", type=Path, default=Path("outputs/space"))
    s = sub.add_parser("serve", help="run the app locally")
    s.add_argument("--examples", type=Path, default=Path("outputs/space/examples.json"))
    s.add_argument("--adapter", help="adapter repo id or local path (default: from examples)")
    s.add_argument("--base-model", default=BASE_MODEL)
    s.add_argument("--no-live", action="store_true", help="precomputed examples only")
    args = parser.parse_args(argv)

    if args.command == "serve":
        serve(args.examples, args.adapter, args.base_model, not args.no_live).launch(
            **launch_options()
        )
        return
    needed = [args.eval_file, args.base_result, args.finetuned_result]
    missing = [p.as_posix() for p in needed if not p.is_file()]
    if missing:
        raise SystemExit(
            "missing files (run RUNBOOK 3.1/3.2 first; nothing is invented):\n  "
            + "\n  ".join(missing)
        )
    from whetstone.evaluate import load_eval_cases
    from whetstone.metadata import collect_metadata, write_result

    db_ids = sorted({c.db_id for c in load_eval_cases(args.eval_file)})
    data = build_examples(
        args.eval_file,
        args.base_result,
        args.finetuned_result,
        _schemas(args, db_ids),
        per_outcome=args.per_outcome,
        seed=args.seed,
    )
    data["adapter"] = args.adapter_repo
    stage_space(args.out, args.adapter_repo)
    settings = DemoSettings(
        eval_file=args.eval_file.as_posix(),
        base_result=args.base_result.as_posix(),
        finetuned_result=args.finetuned_result.as_posix(),
        engine=args.engine,
        adapter_repo=args.adapter_repo,
        per_outcome=args.per_outcome,
        seed=args.seed,
    )
    write_result(args.out / "examples.json", data, collect_metadata(settings, args.seed))
    print(f"staged {args.out} ({len(data['examples'])} examples)")


if __name__ == "__main__":
    main()
