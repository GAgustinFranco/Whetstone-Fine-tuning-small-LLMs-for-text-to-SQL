# Whetstone

> Sharpening small open LLMs for text-to-SQL

Whetstone fine-tunes a small open LLM (`Qwen/Qwen2.5-Coder-0.5B-Instruct`, Apache-2.0) with
LoRA/QLoRA to write PostgreSQL. It then compares the result, with bootstrap confidence intervals
and paired tests, against zero-shot prompting, few-shot prompting and
[Quarry](https://github.com/GAgustinFranco/Quarry-Safe-text-to-SQL-analytics-agent)'s
retrieval + repair agent.

**Status:** the code, tests, configs and GPU runbook for every stage are done. **No Whetstone
GPU results are committed yet.** The committed results are the Quarry leakage audit and two
reference runs copied from Quarry (hosted models inside its agent). Every number in this README
and in [docs/REPORT.md](docs/REPORT.md) is generated from files in `results/`, so the tables
below say "not run yet" until the runs are committed. The full plan is in
[docs/ROADMAP.md](docs/ROADMAP.md).

## The problem

Text-to-SQL agents usually call a large hosted model. That costs money per query, sends schema
and questions to a third party, and adds latency. A 0.5B model runs on a laptop CPU through
Ollama, but out of the box it hallucinates columns and gets dialect details wrong. Whetstone asks
one measurable question: **on a real analytics schema, does a LoRA fine-tune of a tiny model
beat prompting the same model, or wrapping it in a retrieval + repair agent, and by how much,
with what uncertainty?** All of it on free GPUs (a 16 GB T4 on Colab or Kaggle). Like Quarry and Assay, Whetstone runs
no model on the maintainer's machine: training, evaluation and the Quarry runs all happen on cloud
GPU VMs, and the demo's live tab runs on Hugging Face ZeroGPU.

## Pipeline

```mermaid
flowchart LR
    A[Spider train + Quarry-domain data<br/>split by database, contamination checks] --> B[LoRA / QLoRA SFT<br/>optional DPO]
    B --> C[Execution-accuracy eval<br/>bootstrap CIs, paired tests]
    B --> D[Merge, GGUF Q4_K_M / Q8_0<br/>parity check]
    D --> E[Ollama]
    E --> F[Quarry agent + Assay<br/>main comparison]
    C --> G[whetstone.report<br/>tables, figures, model card]
    F --> G
    G --> H[HF Hub model card + Space demo]
```

| Stage | Module | Runbook |
|---|---|---|
| Data, splits, leakage checks | `data_prep`, `quarry_domain`, `contamination` | [RUNBOOK](docs/RUNBOOK.md) 3.1, 3.4 |
| Baselines (zero/few-shot) | `predict`, `evaluate`, `compare` | 3.1 |
| LoRA / QLoRA training, sweeps | `train`, `train_loop`, `sweep` | 3.2, 3.3 |
| Error analysis, forgetting | `analysis` | 3.4 |
| Merge, GGUF, Ollama, parity | `export` | 3.5 |
| Quarry harness and Assay | `assay_export` | 3.6 |
| Demo Space | `demo`, `space/` | 3.7 |
| Preference tuning (DPO) | `preference` | 3.8 |
| Tables, figures, model card | `report`, `model_card` | after each run |

## Quick start (CPU, one command)

```bash
uv sync && uv run pytest
```

The tests use tiny random models and synthetic databases, so they need no GPU, no real weights
and no network. Lint and types: `uv run ruff check . && uv run mypy`. The optional demo
PostgreSQL (Quarry's e-commerce schema) runs with `docker compose up -d` on `localhost:5433`.
GPU training and evaluation follow [docs/RUNBOOK.md](docs/RUNBOOK.md) (Colab and Kaggle).

## Results

Generated from the metrics files in `results/` by `uv run python -m whetstone.report`. The full
report, with per-difficulty breakdown, training curves, the fine-tuning vs RAG vs prompting
comparison and the failure analysis, is in [docs/REPORT.md](docs/REPORT.md).

<!-- report:summary:start -->
### Main comparison (T14): prompting vs retrieval + repair vs fine-tuning

Quarry's eval items (gold + adapted). EX and valid SQL: mean over seeds or repetitions, percentile bootstrap CI over items. Each row is scored by its own harness; compare rows only within one harness (docs/EVALUATION.md, "Main comparison").

| System | Harness | Items | Seeds / reps | EX % [CI] | Valid SQL % [CI] | Latency | Tokens / item | GPU cost | Serving footprint | Complexity |
|---|---|---|---|---|---|---|---|---|---|---|
| Base, zero-shot | Whetstone | - | - | not run yet | - | - | - | - | none | - | lowest: one prompt template |
| Base, few-shot (3 demos) | Whetstone | - | - | not run yet | - | - | - | - | none | - | low: + demo pool and leakage filter |
| Base + Quarry agent (retrieval + repair) | Quarry | - | - | not run yet | - | - | - | - | none | - | high: Quarry agent (retriever + embedder, JSON protocol, validator, repair loop) |
| Fine-tuned `lora-qwen05b`, zero-shot | Whetstone | - | - | not run yet | - | - | - | - | not recorded yet | - | medium: data pipeline, GPU training, adapter/GGUF export |
| Fine-tuned + Quarry agent (retrieval + repair) | Quarry | - | - | not run yet | - | - | - | - | not recorded yet | - | highest: training pipeline + Quarry agent |

Not run yet (expected files): `results/baselines/quarry_gold_zero_shot.json`, `results/baselines/quarry_adapted_zero_shot.json`, `results/baselines/quarry_gold_few_shot.json`, `results/baselines/quarry_adapted_few_shot.json`, `results/quarry/qwen05b-base/baseline/execution_accuracy.json`, `results/train/lora-qwen05b/quarry_gold.json`, `results/train/lora-qwen05b/quarry_adapted.json`, `results/quarry/whetstone-sql/baseline/execution_accuracy.json`

Paired differences, findings and the Quarry grid are in docs/REPORT.md.

Error analysis and checks (T11) are in docs/REPORT.md.
<!-- report:summary:end -->

## Model and demo

- **Model card and weights:** [`GAgustinFranco/whetstone-sql-qwen05b`](https://huggingface.co/GAgustinFranco/whetstone-sql-qwen05b)
  holds the LoRA adapter, the GGUF files and the Modelfile. The card is generated from the result
  files by `whetstone.model_card` (RUNBOOK 3.5).
- **Demo:** [Hugging Face Space](https://huggingface.co/spaces/GAgustinFranco/whetstone-sql-demo)
  shows base vs fine-tuned side by side. It uses precomputed examples from the evaluation files,
  so it works while the Space is asleep, plus live generation on ZeroGPU (RUNBOOK 3.7).

Both links go live once the maintainer publishes the model (RUNBOOK 3.5) and deploys the Space
(RUNBOOK 3.7). Build it and preview the precomputed tab locally (no model is loaded):

```bash
uv run python -m whetstone.demo build --db-url postgresql://whetstone:whetstone@localhost:5433/ecommerce --out outputs/space
uv run python -m whetstone.demo serve --examples outputs/space/examples.json --no-live
```

Optional: serve the fine-tuned model in Ollama on your own machine (after RUNBOOK 3.5; this runs
the model on your CPU):

```bash
ollama create whetstone-sql -f outputs/whetstone-sql/gguf/Modelfile
ollama run whetstone-sql
```

## Key decisions

Each decision has an Architecture Decision Record in [docs/adr/](docs/adr/):

1. [LoRA instead of full fine-tuning](docs/adr/0001-lora-vs-full-fine-tuning.md): fits a free
   T4, yields a small adapter that can be published, and QLoRA is measured as an option.
2. [Fine-tuning compared with retrieval, not replacing it](docs/adr/0002-fine-tuning-vs-retrieval.md):
   both are measured, and so is their combination (fine-tuned model inside Quarry's agent).
3. [Split by database](docs/adr/0003-split-by-database.md): no training database is ever seen at
   evaluation, and every eval set gets a contamination check.
4. [GGUF + Ollama serving](docs/adr/0004-gguf-ollama-serving.md): the model runs on CPU in Quarry
   unchanged, with a parity check against the Hugging Face model.
5. [Cloud-only inference](docs/adr/0005-cloud-only-inference.md): as in Quarry and Assay, no
   model runs on the maintainer's machine; Quarry's own hosted-model runs are reference rows.

## Limitations

Full list in [docs/REPORT.md, section 5](docs/REPORT.md#5-limitations). In short:

- Small data (405 domain records from 40 templates, plus Spider train) and small eval sets
  (113 Quarry items), so the CIs are wide. "Not significant" is not "equal".
- Quarry's eval set runs on the training database by design. It measures in-domain adaptation;
  generalization to unseen databases is measured on Spider dev only.
- Free GPUs: a 0.5B model, 1024 tokens, one epoch, one training seed for the main runs.
- Whetstone and Quarry use different harnesses, so their rows are never tested against each other.
- Quarry runs use Quarry's hash embedder (no embedding model), so only BM25 ranks tables.

## Next steps

1. Run RUNBOOK 3.1 to 3.8 on Colab/Kaggle, commit `results/`, regenerate the report.
2. Publish the adapter, GGUF and model card to the Hub, and deploy the Space.
3. Write the prose answer to "fine-tuning vs RAG vs prompting" from the generated tables only.
4. If the budget allows: more training seeds for the main run, the 1.5B model, and Quarry
   templates that cover the in-template eval item (`q034`).

## Part of a portfolio

Three projects, one text-to-SQL problem:

- **[Assay](https://github.com/GAgustinFranco/Assay-Evaluation-and-regression-testing-for-LLM-apps)
  measures it.** Evaluation and regression testing for LLM apps. Whetstone exports its runs in
  Assay's format, so every system is compared case by case.
- **[Quarry](https://github.com/GAgustinFranco/Quarry-Safe-text-to-SQL-analytics-agent) uses the
  model.** A safe text-to-SQL analytics agent with retrieval, validation and a repair loop. It
  provides the schema, the eval set and the agent baseline, and it can serve Whetstone's model
  through Ollama.
- **Whetstone improves it.** It fine-tunes the small model Quarry runs on and shows, with
  confidence intervals, when that beats prompting and retrieval.

## How this was built (use of Claude Code)

The code, tests, configs, runbook and docs were written with
[Claude Code](https://claude.com/claude-code), one roadmap task per session, under rules in
[CLAUDE.md](CLAUDE.md). The maintainer chose the scope, reviewed every change, did all git work
and ran every GPU job. Claude Code had no GPU access and was not allowed to invent, estimate or
"expect" metrics. Every number in this repository comes from a result file written by the code,
with its git SHA and config hash. [docs/LEARNING_LOG.md](docs/LEARNING_LOG.md) records what was
learned in each task.

## License

The LoRA adapter and GGUF files are trained on Spider, so they are released under
**CC BY-SA 4.0** (see the model card). The base model is Apache-2.0. Dataset and model licenses,
with verification dates, are in [docs/DATA.md](docs/DATA.md). The **code** in this repository is
released under the [MIT License](LICENSE); the licenses above still apply to the weights and data.
