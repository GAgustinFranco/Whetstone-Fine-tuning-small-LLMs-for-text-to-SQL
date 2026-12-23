"""Hugging Face Hub model card generated from the result files in ``results/`` (T12).

Usage (after ``uv run python -m whetstone.report``; see docs/RUNBOOK.md section 3.5)::

    uv run python -m whetstone.model_card --repo-id GAgustinFranco/whetstone-sql-qwen05b \
        --run lora-qwen05b --out outputs/model_card [--space-url URL] [--strict]

Writes ``<out>/README.md`` (the card) and ``<out>/figures/*.png`` (copied from
``docs/figures/``), ready for ``hf upload``. Every number in the card comes from a result file;
a section whose file is missing shows a placeholder, and ``--strict`` refuses to write a card
with any placeholder left (use it before publishing).
"""

import argparse
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from whetstone.prompt import SYSTEM_PROMPT, user_content
from whetstone.report import accuracy_table, difference_table, discover

BASE_MODEL = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
REPO_URL = "https://github.com/GAgustinFranco/Whetstone-Fine-tuning-small-LLMs-for-text-to-SQL"
QUARRY_URL = "https://github.com/GAgustinFranco/Quarry-Safe-text-to-SQL-analytics-agent"
ASSAY_URL = "https://github.com/GAgustinFranco/Assay-Evaluation-and-regression-testing-for-LLM-apps"
# Preferred order; the card embeds at most MAX_FIGURES of those that exist.
CARD_FIGURES = ("accuracy.png", "by_difficulty.png", "training_curves.png", "error_taxonomy.png")
MAX_FIGURES = 3
MIN_FIGURES = 2
GGUF_FILES = ("whetstone-sql-q4_k_m.gguf", "whetstone-sql-q8_0.gguf")

FRONT_MATTER = f"""---
license: cc-by-sa-4.0
base_model: {BASE_MODEL}
library_name: peft
pipeline_tag: text-generation
language:
- en
datasets:
- xlangai/spider
tags:
- text-to-sql
- sql
- postgresql
- lora
- peft
- gguf
---"""

SPIDER_BIBTEX = """@inproceedings{yu2018spider,
  title     = {Spider: A Large-Scale Human-Labeled Dataset for Complex and Cross-Domain
               Semantic Parsing and Text-to-SQL Task},
  author    = {Yu, Tao and Zhang, Rui and Yang, Kai and Yasunaga, Michihiro and Wang, Dongxu
               and Li, Zifan and Ma, James and Li, Irene and Yao, Qingning and Roman, Shanelle
               and Zhang, Zilin and Radev, Dragomir},
  booktitle = {Proceedings of the 2018 Conference on Empirical Methods in Natural Language
               Processing},
  year      = {2018}
}"""


@dataclass
class Card:
    markdown: str
    figures: list[Path] = field(default_factory=list)  # source PNGs to copy into figures/
    missing: list[str] = field(default_factory=list)  # sections left as placeholders


def _placeholder(what: str, how: str) -> str:
    return f"_Not available yet: {what}. Generated from {how} once the maintainer's run exists._"


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join([*lines, *("| " + " | ".join(r) + " |" for r in rows)])


def _pct(rate: dict[str, Any]) -> str:
    value = f"{100 * rate['value']:.1f}"
    if rate.get("ci_low") is None or rate.get("ci_high") is None:
        return value
    return f"{value} [{100 * rate['ci_low']:.1f}, {100 * rate['ci_high']:.1f}]"


def training_section(train: dict[str, Any] | None, run: str) -> str | None:
    """Hyperparameters and cost of the published run, read from its ``train_metrics.json``."""
    if train is None:
        return None
    s = train["settings"]
    t, lora = s["train"], s["train"]["lora"]
    steps = t["max_steps"] if t.get("max_steps") else f"{t['num_epochs']} epoch(s)"
    runtime = train.get("train_runtime_seconds")
    rows = [
        ["Method", f"{t['method']} (PEFT + TRL `SFTTrainer`, completion-only loss)"],
        ["LoRA rank / alpha / dropout", f"{lora['r']} / {lora['alpha']} / {lora['dropout']}"],
        ["Target modules", ", ".join(lora["target_modules"])],
        ["Learning rate", f"{t['learning_rate']:g} (cosine, warmup ratio {t['warmup_ratio']})"],
        ["Batch (micro x accumulation)", f"{t['batch_size']} x {t['grad_accum_steps']}"],
        ["Training length", f"{steps}; {train.get('global_step')} optimizer steps done"],
        ["Precision", t["precision"]],
        ["Max sequence length", str(s["model"]["max_seq_length"])],
        ["Seed", str(s["seed"])],
        ["Training records", str(train.get("n_train_records"))],
        ["Trainable parameters", f"{train.get('trainable_params')} of {train.get('total_params')}"],
        ["GPU", str(train.get("gpu"))],
        ["Runtime (s)", "n/a" if runtime is None else f"{runtime:.0f}"],
        ["Peak GPU memory (GB)", str(train.get("peak_gpu_memory_gb"))],
    ]
    return f"Run `{run}` (`results/train/{run}/train_metrics.json`).\n\n" + _table(
        ["Setting", "Value"], rows
    )


def parity_section(files: list[Path]) -> str | None:
    """One row per ``results/export/<run>/parity_*.json`` (merged HF model vs GGUF)."""
    if not files:
        return None
    rows = []
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        s, m = data["settings"], data["summary"]
        rows.append(
            [
                f"`{s.get('gguf_file') or s['ollama_model']}`",
                s["mode"],
                str(m["n_items"]),
                _pct(m["same_sql"]),
                _pct(m["same_result"]),
                _pct(m["ex_hf"]),
                _pct(m["ex_gguf"]),
                _pct(m["ex_diff"]),
            ]
        )
    header = ["GGUF", "Mode", "Items", "Same SQL %", "Same result %", "EX HF %", "EX GGUF %"]
    note = (
        "Merged fp16 Hugging Face model vs the GGUF served by Ollama (temperature 0) on the same "
        "seeded sample of Spider dev prompts; 95% percentile bootstrap CIs in brackets. `raw` "
        "sends the prompt rendered by the HF chat template (isolates conversion and "
        "quantization); `chat` goes through the Modelfile template. A difference CI that "
        "includes 0 means no significant accuracy change."
    )
    return note + "\n\n" + _table([*header, "EX diff (GGUF - HF)"], rows)


def build_card(
    results_dir: Path, figures_dir: Path, run: str, repo_id: str, space_url: str | None = None
) -> Card:
    card = Card(markdown="")

    def section(name: str, body: str | None, what: str, how: str) -> str:
        if body:
            return body
        card.missing.append(name)
        return _placeholder(what, how)

    evals, trains = discover(results_dir)
    train = next((t.data for t in trains if t.run == run), None)
    results = None
    if any(e.system == run for e in evals):
        results = "**Execution accuracy** (%, 95% CI).\n\n" + accuracy_table(evals)
        diff = difference_table(evals)
        if diff:
            results += "\n\n**Paired difference vs zero-shot** (same items).\n\n" + diff
    card.figures = [figures_dir / n for n in CARD_FIGURES if (figures_dir / n).is_file()]
    card.figures = card.figures[:MAX_FIGURES]
    figures = (
        "\n\n".join(f"![{p.stem.replace('_', ' ')}](figures/{p.name})" for p in card.figures)
        if len(card.figures) >= MIN_FIGURES
        else None
    )
    parity = parity_section(sorted((results_dir / "export" / run).glob("parity_*.json")))
    space = f"[Demo on Hugging Face Spaces]({space_url})" if space_url else None
    example = user_content(
        "CREATE TABLE singer (\n  name TEXT,\n  age INT\n);", "How many singers are there?"
    )

    parts = [
        FRONT_MATTER,
        f"# Whetstone SQL: {BASE_MODEL.split('/')[1]} + LoRA for text-to-SQL",
        "",
        "A LoRA adapter that fine-tunes a small open code model to answer natural-language "
        "questions with a single SQL query over a given schema, with a focus on PostgreSQL "
        "analytics (the e-commerce schema of the Quarry agent). Part of "
        f"[Whetstone]({REPO_URL}), which compares it with confidence intervals against "
        "zero-shot, few-shot and a retrieval + repair-loop agent.",
        "",
        "## Intended use",
        "",
        "- Generating read-only `SELECT` queries from a question plus a `CREATE TABLE` schema, "
        "in the prompt format below, for analytics assistants and research on small models.",
        "- Behind a guard that validates and runs SQL read-only (as Quarry does), never directly "
        "against a production database.",
        "",
        "## Base model and license",
        "",
        f"- Base model: [{BASE_MODEL}](https://huggingface.co/{BASE_MODEL}), Apache-2.0.",
        "- This adapter (and the merged GGUF files): **CC BY-SA 4.0**, because it is trained on "
        "Spider (CC BY-SA 4.0); attribution below. The GGUF files contain the base model's "
        "weights, which stay under Apache-2.0 (copy in "
        "`gguf/LICENSE-Qwen2.5-Coder-0.5B-Instruct`).",
        "",
        "## Training data",
        "",
        "- [Spider 1.0](https://yale-lily.github.io/spider) training split (`train_spider.json` "
        "+ `train_others.json`), CC BY-SA 4.0, split by database; Spider dev/test are never "
        "trained on.",
        "- Synthetic question/SQL pairs on Quarry's e-commerce schema, generated from templates "
        "and validated by execution on PostgreSQL (released with the Whetstone repository).",
        "- Leakage checks: exact and fuzzy question matching and SQL matching against every "
        "evaluation set before training (Whetstone `docs/DATA.md`, `results/analysis/`).",
        "",
        "## Training procedure and hyperparameters",
        "",
        section(
            "training",
            training_section(train, run),
            "hyperparameters and cost of the published run",
            f"`results/train/{run}/train_metrics.json`",
        ),
        "",
        "## Results",
        "",
        "Execution accuracy (EX): the predicted and gold SQL return the same result set "
        "(order-insensitive unless the question asks for an order, tolerant of column aliases "
        "and numeric types). Systems: base model zero-shot and few-shot, and this adapter.",
        "",
        section(
            "results",
            results,
            "main comparison table",
            f"`results/baselines/` and `results/train/{run}/`",
        ),
        "",
        section(
            "figures",
            figures,
            f"at least {MIN_FIGURES} figures",
            "`docs/figures/` (`uv run python -m whetstone.report`)",
        ),
        "",
        "## GGUF export and parity",
        "",
        section(
            "parity",
            parity,
            "parity of the GGUF files with the merged model",
            f"`results/export/{run}/parity_*.json`",
        ),
        "",
        "## Evaluation methodology",
        "",
        "- Eval sets: Quarry gold and adapted sets (PostgreSQL, same database as the domain "
        "training data but unseen questions: in-domain adaptation) and Spider dev (SQLite, "
        "unseen databases: generalization).",
        "- Greedy decoding, one SQL per question. Few-shot baselines average 3 seeds of "
        "demonstrations.",
        "- 95% percentile bootstrap CIs over items; paired bootstrap for differences against "
        "zero-shot. A CI that includes 0 means the difference is not significant.",
        f"- Full rules: [docs/EVALUATION.md]({REPO_URL}/blob/main/docs/EVALUATION.md); full "
        f"report: [docs/REPORT.md]({REPO_URL}/blob/main/docs/REPORT.md).",
        "",
        "## Limitations and out-of-scope use",
        "",
        "- A 0.5B model: it misses complex joins and nested logic that larger models handle; "
        "check the failure taxonomy in the report before relying on it.",
        "- Trained on one prompt format (below) to reply with bare SQL. Other prompts can fail "
        "completely: inside Quarry's JSON-based agent it rejected every question at the triage "
        "step and wrote no SQL (see the report).",
        "- Quarry's eval sets share the database of the domain training data: those scores "
        "measure in-domain adaptation, not transfer to new schemas.",
        "- English questions only. Few seeds and free GPUs: small differences may be noise.",
        "- Out of scope: data-modifying SQL (`INSERT`, `UPDATE`, `DELETE`, DDL), running "
        "generated SQL without validation or a read-only connection, and decisions that need "
        "guaranteed-correct numbers.",
        "",
        "## How to run",
        "",
        "Prompt format (the training format): system prompt, then the schema and question.",
        "",
        "```text",
        f"[system] {SYSTEM_PROMPT}",
        "[user]",
        example,
        "```",
        "",
        "With transformers + PEFT:",
        "",
        "```python",
        "from peft import AutoPeftModelForCausalLM",
        "from transformers import AutoTokenizer",
        "",
        f'model = AutoPeftModelForCausalLM.from_pretrained("{repo_id}")',
        f'tokenizer = AutoTokenizer.from_pretrained("{repo_id}")',
        "messages = [",
        f'    {{"role": "system", "content": {SYSTEM_PROMPT!r}}},',
        '    {"role": "user", "content": "Database schema:\\n<CREATE TABLE ...>\\n\\n'
        'Question: <question>"},',
        "]",
        "inputs = tokenizer.apply_chat_template(",
        '    messages, add_generation_prompt=True, return_tensors="pt", return_dict=True',
        ")",
        "out = model.generate(**inputs, do_sample=False, max_new_tokens=256)",
        'print(tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))',
        "```",
        "",
        f"With Ollama (GGUF files in `gguf/`: {', '.join(f'`{g}`' for g in GGUF_FILES)}; the "
        "Modelfile sets the system prompt, chat template and greedy decoding):",
        "",
        "```bash",
        f"hf download {repo_id} gguf/{GGUF_FILES[0]} gguf/Modelfile --local-dir whetstone-sql",
        "ollama create whetstone-sql -f whetstone-sql/gguf/Modelfile",
        'ollama run whetstone-sql "Database schema: ... Question: ..."',
        "```",
        "",
        "## Links",
        "",
        f"- Code, data pipeline and report: [Whetstone]({REPO_URL})",
        f"- Agent that uses the model: [Quarry]({QUARRY_URL})",
        f"- Evaluation and regression testing: [Assay]({ASSAY_URL})",
        "- " + (space or "Demo on Hugging Face Spaces: coming soon."),
        "",
        "## Citation and attribution",
        "",
        "Trained on Spider (Yu et al., 2018), CC BY-SA 4.0:",
        "",
        "```bibtex",
        SPIDER_BIBTEX,
        "```",
        "",
        "Every number in this card is generated by `whetstone.model_card` from result files "
        "committed in the Whetstone repository; none are estimated.",
        "",
    ]
    card.markdown = "\n".join(parts)
    return card


def write_card(card: Card, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    figures = out_dir / "figures"
    if figures.exists():
        shutil.rmtree(figures)
    if card.figures:
        figures.mkdir()
        for path in card.figures:
            shutil.copy2(path, figures / path.name)
    readme = out_dir / "README.md"
    readme.write_text(card.markdown, encoding="utf-8", newline="\n")
    return readme


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--repo-id", required=True, help="<hf-user>/<model-repo>")
    parser.add_argument("--run", default="lora-qwen05b", help="published training run")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--figures-dir", type=Path, default=Path("docs/figures"))
    parser.add_argument("--space-url", help="HF Space demo URL (T15)")
    parser.add_argument("--out", type=Path, default=Path("outputs/model_card"))
    parser.add_argument("--strict", action="store_true", help="fail if any section is missing")
    args = parser.parse_args(argv)

    card = build_card(args.results_dir, args.figures_dir, args.run, args.repo_id, args.space_url)
    if args.strict and card.missing:
        parser.exit(1, f"card incomplete, missing: {', '.join(card.missing)}\n")
    readme = write_card(card, args.out)
    print(f"wrote {readme} ({len(card.figures)} figures)")
    if card.missing:
        print(f"placeholders left (do not publish): {', '.join(card.missing)}")


if __name__ == "__main__":
    main()
