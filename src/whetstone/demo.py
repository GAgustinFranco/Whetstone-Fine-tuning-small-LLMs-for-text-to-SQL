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
import logging
import os
import random
import re
import shutil
import threading
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import quote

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
QUESTION_LIMIT = 1_000  # characters; keeps one call short on the shared GPU
SCHEMA_LIMIT = 20_000
GITHUB = "https://github.com/GAgustinFranco"
REPO_URL = f"{GITHUB}/Whetstone-Fine-tuning-small-LLMs-for-text-to-SQL"
CSS_FILE = Path(__file__).with_name("demo.css")
# Fonts start loading here, before the components that use them, so text does not change font (and
# size) on screen. The heading font is not in the theme because Gradio would wait for Google Fonts
# before it draws anything; the other files are bundled with Gradio.
HEAD = """
<meta name="theme-color" content="#eff2f3" media="(prefers-color-scheme: light)">
<meta name="theme-color" content="#182025" media="(prefers-color-scheme: dark)">
<link rel="preload" as="font" type="font/woff2" crossorigin
  href="static/fonts/IBMPlexSans/IBMPlexSans-Regular.woff2">
<link rel="preload" as="font" type="font/woff2" crossorigin
  href="static/fonts/IBMPlexSans/IBMPlexSans-Bold.woff2">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet"
  href="https://fonts.googleapis.com/css2?family=Chakra+Petch:wght@700&display=swap"
  onload="document.fonts.load('700 1em Chakra Petch')">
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


def _squares(outcome: str) -> str:
    """One square per model, filled when that model was correct (always next to the words)."""
    right = {"base": ("both_correct", "base_only"), "tuned": ("both_correct", "finetuned_only")}
    marks = "".join(
        f'<i class="ws-is-{m}{" ws-right" if outcome in o else ""}"></i>' for m, o in right.items()
    )
    return f'<span class="ws-pair" aria-hidden="true">{marks}</span>'


def _outcomes_html(counts: dict[str, int]) -> str:
    """Counts as bars in one neutral colour; the two squares say which model was right."""
    total = sum(counts.values())
    rows = []
    for outcome in OUTCOMES:
        n = counts.get(outcome, 0)
        label = OUTCOME_LABELS[outcome].capitalize()
        width = 100 * n / total if total else 0
        rows.append(
            f'<tr role="row"><th role="rowheader" scope="row">'
            f"{_squares(outcome)}{label}</th>"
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


# --- examples explorer ---------------------------------------------------------------------------

VERDICTS = {
    "match": ("Correct", "It returns the same result as the gold query."),
    "mismatch": ("Wrong result", "It runs, but its result differs from the gold query's."),
    "invalid_sql": ("Did not run", "Running it raised an error, so there is no result to compare."),
    "missing": ("No answer", "The model returned no SQL for this question."),
}
_SQL_TOKEN = re.compile(
    r"(?P<value>'(?:[^']|'')*'?|\b\d+(?:\.\d+)?\b)"
    r"|(?P<plain>\"[^\"]*\"?|`[^`]*`?|--[^\n]*|/\*.*?(?:\*/|\Z))"
    r"|(?P<word>[^\W\d]\w*)|(?P<newline>[ \t\r]*\n)|(?P<other>[ \t]+|.)",
    re.DOTALL,
)
_SQL_CLAUSE = re.compile(
    r"(?:FROM|WHERE|GROUP\s+BY|HAVING|ORDER\s+BY|LIMIT|UNION|EXCEPT|INTERSECT"
    r"|(?:(?:NATURAL|LEFT|RIGHT|FULL|INNER|CROSS|OUTER)\s+)*JOIN)\b",
    re.IGNORECASE,
)
_SQL_KEYWORD = re.compile(
    "ALL|AND|AS|ASC|BETWEEN|BY|CASE|CROSS|DESC|DISTINCT|ELSE|END|EXCEPT|EXISTS|FALSE|FROM|FULL|"
    "GROUP|HAVING|ILIKE|IN|INNER|INTERSECT|INTERVAL|IS|JOIN|LEFT|LIKE|LIMIT|NATURAL|NOT|NULL|"
    "OFFSET|ON|OR|ORDER|OUTER|OVER|PARTITION|RIGHT|SELECT|THEN|TRUE|UNION|USING|WHEN|WHERE|WITH",
    re.IGNORECASE,
)
# What HTML cannot do. Page: ``?view=live`` opens the second tab; Gradio sets the page language from
# the browser, but only its own footer is translated. Both views: copy a query. Explorer: open the
# example named in the URL, and keep the tapped question on screen when an open one above it closes
# (narrow layout). Live view: go to the examples tab without a page load, which would lose what was
# typed; tell screen readers when the models start and finish; mark invalid fields (Gradio only
# colours them) and focus the first one.
OPEN_VIEW_JS = """
() => new URLSearchParams(location.search).get('view') === 'live'
  ? { __type__: 'update', selected: 'live' } : { __type__: 'update' }
"""
PAGE_JS = """
const root = document.documentElement;
const keepEnglish = () => {
  document.querySelector('footer:not(.ws-footer)')?.setAttribute('lang', root.lang);
  root.lang = 'en';
  observer.takeRecords();
};
const observer = new MutationObserver(keepEnglish);
observer.observe(root, { attributeFilter: ['lang'] });
keepEnglish();
"""
COPY_JS = """
element.addEventListener('click', async (e) => {
  const button = e.target.closest('.ws-copy');
  if (!button) return;
  const sql = button.closest('.ws-panel').querySelector('pre');
  const label = button.querySelector('[role=status]');
  try {
    await navigator.clipboard.writeText(sql.innerText);
    label.textContent = 'Copied';
  } catch {
    getSelection().selectAllChildren(sql);
    label.textContent = 'Selected';
  }
  setTimeout(() => (label.textContent = 'Copy'), 2000);
});
"""
LIVE_JS = f"""{COPY_JS}
element.addEventListener('click', (e) => {{
  if (!e.target.closest('.ws-to-examples')) return;
  const tab = document.querySelector('.ws-views [role=tab]');
  tab.click();
  tab.focus();
}});
const live = element.closest('.ws-live');
if (live) {{
  const status = document.createElement('p');
  status.className = 'ws-hidden';
  status.setAttribute('role', 'status');
  element.after(status);
  const invalid = 'validation-error';
  new MutationObserver((changes) => {{
    const text = element.querySelector('[data-status]')?.dataset.status ?? '';
    if (status.textContent !== text) status.textContent = text;
    const fields = [...live.querySelectorAll('textarea')];
    fields.forEach((f) => f.setAttribute('aria-invalid', f.classList.contains(invalid)));
    const isNew = (f) =>
      f.classList.contains(invalid) &&
      changes.some((c) => c.target === f && !c.oldValue?.includes(invalid));
    fields.find(isNew)?.focus();
  }}).observe(live, {{
    subtree: true, childList: true, attributeFilter: ['class'], attributeOldValue: true,
  }});
}}
"""
EXPLORER_JS = f"""{COPY_JS}
const wanted = new URLSearchParams(location.search).get('example');
const input = [...element.querySelectorAll('input')].find((i) => i.value === wanted);
if (input) {{
  input.checked = true;
  input.closest('label').nextElementSibling.scrollIntoView();
}}
element.addEventListener('change', (e) => {{
  e.target.closest('label')?.scrollIntoView({{ block: 'nearest' }});
}});
"""


def sql_html(sql: str) -> str:
    """Highlighted SQL, one block per line so that long lines wrap with a hanging indent.

    A query written on a single line gets a line break before each top-level clause, which lines
    up the three queries of an example; nothing but whitespace changes.
    """
    sql = sql.strip()
    one_line, depth, clause_end = "\n" not in sql, 0, 0
    lines = [""]
    for token in _SQL_TOKEN.finditer(sql):
        text, kind = token.group(), token.lastgroup
        if kind == "newline":
            lines.append("")
            continue
        depth += (text == "(") - (text == ")")
        top_level = one_line and kind == "word" and depth <= 0 and token.start() >= clause_end
        if top_level and (clause := _SQL_CLAUSE.match(sql, token.start())):
            clause_end = clause.end()
            if lines[-1]:
                lines[-1] = lines[-1].rstrip()
                lines.append("")
        shown = html.escape(text)
        if kind == "value":
            shown = f'<span class="ws-sql-value">{shown}</span>'
        elif _SQL_KEYWORD.fullmatch(text):
            shown = f'<span class="ws-sql-keyword">{shown}</span>'
        lines[-1] += shown
    return "".join(f'<span class="ws-line">{line}</span>' for line in lines)


def _panel_html(
    name: str, css: str, sql: str, verdict: str, meaning: str, is_sql: bool = True
) -> str:
    """One query: whose it is, its verdict in words, what that means, then the SQL (or the plain
    reply, when a live answer is not SQL)."""
    copy = body = ""
    if sql.strip():
        copy = (
            '<button type="button" class="ws-copy"><span role="status">Copy</span>'
            f'<span class="ws-hidden"> {"SQL" if is_sql else "reply"}: {name}</span></button>'
        )
        shown = sql_html(sql) if is_sql else html.escape(sql.strip())
        body = f'<pre translate="no"><code>{shown}</code></pre>'
    return (
        f'<section class="ws-panel {css}"><div class="ws-panel-head"><div><h4>{name}</h4>{verdict}'
        f"</div>{copy}</div><p>{meaning}</p>{body}</section>"
    )


def _model_panel(name: str, css: str, answer: dict[str, str]) -> str:
    status = answer["status"] if answer["sql"].strip() else "missing"
    verdict, meaning = VERDICTS.get(status, (html.escape(status), ""))
    right = ' class="ws-right"' if status == "match" else ""
    mark = f'<span class="ws-pair" aria-hidden="true"><i{right}></i></span>'
    return _panel_html(
        name, css, answer["sql"], f'<strong class="ws-verdict">{mark}{verdict}</strong>', meaning
    )


def _example_html(e: dict[str, Any], checked: bool) -> str:
    """A radio button with the question, followed by what it opens (shown by CSS when checked)."""
    question, item_id = html.escape(e["question"]), html.escape(e["id"])
    level = html.escape(e["difficulty"] or "")
    return (
        f'<label class="ws-pick"><input type="radio" name="ws-example" value="{item_id}"'
        f'{" checked" if checked else ""}><span class="ws-question" dir="auto">{question}</span>'
        + (f'<span class="ws-level">{level}</span>' if level else "")
        + f'</label><article class="ws-example"><h3 dir="auto">{question}</h3>'
        f'<p class="ws-about">{f"{level.capitalize()} question" if level else "Question"} '
        f"<code>{item_id}</code> on database <code>{html.escape(e['db_id'])}</code>. "
        f'<a href="?example={quote(e["id"], safe="")}" target="_blank">Link to this example</a></p>'
        + _panel_html(
            "Gold query", "", e["gold_sql"], "", "The reference answer from the evaluation set."
        )
        + _model_panel("Base model", "ws-is-base", e["base"])
        + _model_panel("Fine-tuned model", "ws-is-tuned", e["finetuned"])
        + "</article>"
    )


def explorer_html(data: dict[str, Any]) -> str:
    """Every sampled example, grouped by outcome next to the size of that outcome in the full set.

    Native radio buttons and CSS do the switching: no server call, and arrow keys work. On wide
    screens the open example sits beside the list, on narrow ones right under its question.
    """
    examples = data["examples"]
    if not examples:
        return '<p class="ws-note" lang="en">This file has metrics but no sampled examples.</p>'
    groups, rows = [], 0
    for outcome in OUTCOMES:
        picked = [e for e in examples if e["outcome"] == outcome]
        if not picked:
            continue
        rows += 1 + len(picked)
        groups.append(
            f'<div role="group" aria-labelledby="ws-{outcome}" class="ws-group-items">'
            f'<p class="ws-outcome" id="ws-{outcome}">{_squares(outcome)}'
            f"<strong>{OUTCOME_LABELS[outcome].capitalize()}</strong> "
            f"<span>{len(picked)} of {data['outcome_counts'][outcome]:,} shown</span></p>"
            + "".join(_example_html(e, e is examples[0]) for e in picked)
            + "</div>"
        )
    return (
        '<div class="ws-examples" lang="en"><p class="ws-note">Answers are scored by running them: '
        "a query written differently from the gold one is still correct if it returns the same "
        "result. Filled square: that model was correct.</p>"
        f'<div class="ws-explorer" style="grid-template-rows:repeat({rows},auto) 1fr">'
        f"{''.join(groups)}</div></div>"
    )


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


# --- live view -----------------------------------------------------------------------------------

LIVE_MODELS = (("Base model", "ws-is-base"), ("Fine-tuned model", "ws-is-tuned"))
RUN_LABEL, RUNNING_LABEL = "Generate SQL with both models", "Generating\N{HORIZONTAL ELLIPSIS}"
_CREATE_TABLE = re.compile(r"\bcreate\b[^;(]*\btable\b", re.IGNORECASE)
_SQL_START = re.compile(
    r"(?:\s|\(|--[^\n]*\n|/\*.*?\*/)*(?:SELECT|WITH|VALUES|TABLE|INSERT|UPDATE|DELETE|CREATE|EXPLAIN)\b",
    re.IGNORECASE | re.DOTALL,
)
_RETRY_IN = re.compile(r"Try again in (\d[\w:, ]*)")
TO_EXAMPLES = (
    '<button type="button" class="ws-to-examples">Browse the examples scored on the evaluation set'
    "</button>"
)
# Failures a visitor can act on, by exception class name: the ``spaces`` package (0.53.0,
# spaces/zero/errors.py) exists only on the Hub. The first match in the class hierarchy wins.
LIVE_ERRORS = {
    "ZeroGPUQuotaExceeded": (
        "Your GPU quota does not cover this call",
        "Each visitor gets a free GPU allowance per day. Signing in to Hugging Face raises it.",
    ),
    "ZeroGPUIllegalDuration": (
        "Your GPU quota does not cover this call",
        "Each visitor gets a free GPU allowance per day. Signing in to Hugging Face raises it.",
    ),
    "ZeroGPUTaskAborted": (
        "The call ran out of GPU time",
        "Try a shorter schema: keep only the tables that the question needs.",
    ),
    "OutOfMemoryError": (
        "This schema does not fit in GPU memory",
        "Shorten it: keep only the tables that the question needs.",
    ),
    "ZeroGPUClientError": (  # queue timeout, no GPU, too many calls at once
        "No GPU is free right now",
        "The GPUs are shared with other demos. Try again in a minute.",
    ),
}


def live_problems(question: str, schema: str) -> tuple[str | None, str | None]:
    """What to fix in each field, or None: checked before any GPU time is spent."""
    question, schema = question.strip(), schema.strip()
    ask = fix = None
    if not question:
        ask = "Write a question about this database."
    elif len(question) > QUESTION_LIMIT:
        ask = f"Shorten it to {QUESTION_LIMIT:,} characters: it has {len(question):,}."
    if not schema:
        fix = "Paste the CREATE TABLE statements of your database."
    elif len(schema) > SCHEMA_LIMIT:
        fix = (
            f"Keep only the tables that the question needs: this has {len(schema):,} characters "
            f"and the limit is {SCHEMA_LIMIT:,}."
        )
    elif not _CREATE_TABLE.search(schema):
        fix = "Use CREATE TABLE statements: it is the format the model was fine-tuned on."
    return ask, fix


def _live_panel(name: str, css: str, sql: str) -> str:
    """An unscored answer: no verdict, only a warning when there is no SQL in it."""
    if not sql.strip():
        return _panel_html(name, css, "", "", "The model returned no SQL for this question.")
    if _SQL_START.match(sql):
        return _panel_html(name, css, sql, "", "")
    return _panel_html(name, css, sql, "", "This reply does not start like a SQL query.", False)


def live_html(question: str = "", answers: tuple[str, str] | None = None) -> str:
    """The answer panels, always in the same frame: empty, waiting (question only) or answered."""
    if answers:
        panels = [_live_panel(*m, sql) for m, sql in zip(LIVE_MODELS, answers, strict=True)]
    else:
        text = "Writing SQL\N{HORIZONTAL ELLIPSIS}" if question else "Its SQL will appear here."
        panels = [_panel_html(*m, "", "", text) for m in LIVE_MODELS]
    title = html.escape(question.strip()) or "Answers"
    waiting = question and not answers
    status = "The models are writing SQL." if waiting else ""  # read out by LIVE_JS
    if answers:
        status = "Both answers are ready."
    note = (
        "Calls run one at a time, and the first one can take longer while the GPU starts."
        if waiting
        else "Live answers are not scored: the SQL is not run or compared with a gold query."
    )
    return (
        f'<article class="ws-answers{" ws-waiting" if waiting else ""}" data-status="{status}" '
        f'lang="en"><h3 dir="auto">{title}</h3>'
        f"<p>{note}</p>{''.join(panels)}</article>"
    )


def live_error_html(error: BaseException, has_examples: bool = True) -> str:
    """What went wrong and what to do next, in place of the answers."""
    error = getattr(error, "exception", None) or error  # ZeroGPU wraps what the task raised
    names = [c.__name__ for c in type(error).__mro__]
    title, action = next(
        (LIVE_ERRORS[n] for n in names if n in LIVE_ERRORS),
        ("The models could not answer", "Something failed on the server. Try again."),
    )
    if retry := _RETRY_IN.search(str(error)):
        action += f" It resets in {html.escape(retry.group(1).strip())} (h:mm:ss)."
    return _notice_html(title, f"{action} Your question and schema are still in the form.",
                        has_examples, "alert")  # fmt: skip


def _notice_html(title: str, text: str, has_examples: bool, role: str = "note") -> str:
    return (
        f'<div class="ws-notice" role="{role}" lang="en"><h3>{title}</h3><p>{text}</p>'
        f"{TO_EXAMPLES if has_examples else ''}</div>"
    )


def live_off_html(has_examples: bool) -> str:
    return _notice_html(
        "Live generation is off in this copy",
        "It was started without loading the models, so there is nothing here to answer a new "
        "question. Section 3.7 of docs/RUNBOOK.md explains how to publish a copy with them.",
        has_examples,
    )


def live_steps(
    ask: Callable[[str, str], tuple[str, str]], question: str, schema: str, has_examples: bool
) -> Iterator[tuple[str, str]]:
    """(answers HTML, button label) while waiting and at the end. Never raises: a Gradio error is
    a toast that disappears, away from the form, and would leave the waiting state on screen."""
    yield live_html(question), RUNNING_LABEL
    try:
        result = live_html(question, ask(schema, question))
    except Exception as error:
        logging.getLogger(__name__).exception("live generation failed")
        result = live_error_html(error, has_examples)
    yield result, RUN_LABEL


# --- look and page frame (tokens documented in docs/ROADMAP.md, "Demo UI") ------------------------


def demo_theme() -> Any:
    """Slate neutrals and the temper colours of steel.

    Gradio 6.34 bundles some fonts without Latin letters (Chakra Petch, IBM Plex at 600), so body
    and code use the complete 400/700 files. The heading font comes from Google Fonts (see HEAD).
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
    return themes.Base(
        primary_hue=blue,
        secondary_hue=blue,
        neutral_hue=slate,
        radius_size=sizes.radius_sm,
        text_size=sizes.text_lg,
        font=(sans, "ui-sans-serif", "system-ui", "sans-serif"),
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
        input_background_fill="#ffffff",
        input_background_fill_dark="*neutral_950",
        input_border_width="1px",
        input_placeholder_color="*neutral_500",
        input_placeholder_color_dark="*neutral_400",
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

    @_gpu  # also when live is None: a ZeroGPU Space must declare at least one GPU function
    def ask(schema: str, question: str) -> tuple[str, str]:
        assert live is not None
        return compare_live(live[0], live[1], schema, question, max_new_tokens)

    # The adapter is switched off on the shared model for the base answer, so two calls must never
    # overlap. A lock instead of Gradio's queue: a visitor who has to wait sees the waiting state.
    one_at_a_time = threading.Lock()

    def ask_in_turn(schema: str, question: str) -> tuple[str, str]:
        with one_at_a_time:
            answers: tuple[str, str] = ask(schema, question)
            return answers

    def run_live(question: str, schema: str) -> Iterator[tuple[str, str]]:
        yield from live_steps(ask_in_turn, question, schema, has_examples)

    def validate(question: str, schema: str) -> list[Any]:
        problems = live_problems(question, schema)
        return [gr.validate(problem is None, problem or "") for problem in problems]

    has_examples = bool(data and data["examples"])
    with gr.Blocks(title="Whetstone: base vs fine-tuned text-to-SQL") as app:
        gr.HTML(
            header_html((data or {}).get("adapter")),
            apply_default_css=False,
            elem_classes="ws-frame",
            js_on_load=PAGE_JS,
        )
        with gr.Tabs(elem_classes="ws-views") as views:
            with gr.Tab("Results and examples", id="examples"):
                # Headings share a block with their content: gr.Markdown loads later and moves it.
                gr.HTML(
                    f"<h2>Results on the evaluation set</h2>{results_html(data)}",
                    apply_default_css=False,
                    elem_classes="ws-frame",
                )
                if data is not None:
                    gr.HTML(
                        f"<h2>Compare one question</h2>{explorer_html(data)}",
                        apply_default_css=False,
                        elem_classes=["ws-frame", "ws-section"],
                        js_on_load=EXPLORER_JS,
                    )
            with gr.Tab("Try it live", id="live"):
                if live is None:
                    gr.HTML(
                        f"<h2>Ask both models</h2>{live_off_html(has_examples)}",
                        apply_default_css=False,
                        elem_classes="ws-frame",
                        js_on_load=LIVE_JS,
                    )
                else:
                    gr.HTML(
                        '<h2>Ask both models</h2><p class="ws-note">'
                        "Write a question and compare the SQL that each model writes for the same "
                        f"prompt, up to {max_new_tokens} tokens each. The hosted demo uses a free "
                        "shared GPU: the first answer can take a while, and each visitor has a "
                        "daily quota.</p>",
                        apply_default_css=False,
                        elem_classes="ws-frame",
                    )
                    with gr.Row(elem_classes="ws-live"):
                        with gr.Column():
                            question_box = gr.Textbox(
                                label="Question",
                                placeholder=f"For example: {data['examples'][0]['question']}"
                                if data and has_examples
                                else None,
                                max_lines=6,
                                html_attributes=gr.InputHTMLAttributes(enterkeyhint="go"),
                            )
                            schema_box = gr.Textbox(
                                next(iter(data["schemas"].values()), "") if data else "",
                                label="Database schema",
                                info="CREATE TABLE statements. Replace the example with your own."
                                if has_examples
                                else "CREATE TABLE statements of your database.",
                                lines=12,
                                max_lines=12,
                                elem_classes="ws-schema",
                                html_attributes=gr.InputHTMLAttributes(
                                    autocapitalize="off", autocorrect="off", spellcheck=False
                                ),
                            )
                            go = gr.Button(RUN_LABEL, variant="primary")
                        with gr.Column():
                            answers = gr.HTML(
                                live_html(),
                                apply_default_css=False,
                                elem_classes="ws-frame",
                                js_on_load=LIVE_JS,
                            )
                    gr.on(  # one event for both triggers: repeated clicks are ignored while it runs
                        [go.click, question_box.submit],
                        run_live,
                        [question_box, schema_box],
                        [answers, go],
                        validator=validate,
                        concurrency_limit=20,  # waiting included; see one_at_a_time
                        show_progress="minimal",  # hidden by the CSS, announced to screen readers
                        show_progress_on=answers,
                    )
        gr.HTML(footer_html(), apply_default_css=False, elem_classes="ws-frame")
        app.load(None, None, views, js=OPEN_VIEW_JS)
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
