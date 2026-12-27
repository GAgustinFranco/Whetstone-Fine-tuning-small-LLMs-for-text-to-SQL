# Whetstone

> Sharpening small open LLMs for text-to-SQL

Whetstone fine-tunes a small open LLM (`Qwen/Qwen2.5-Coder-0.5B-Instruct`, Apache-2.0) with
LoRA/QLoRA to write PostgreSQL. It then compares the result, with bootstrap confidence intervals
and paired tests, against zero-shot prompting, few-shot prompting and
[Quarry](https://github.com/GAgustinFranco/Quarry-Safe-text-to-SQL-analytics-agent)'s
retrieval + repair agent.

**Status:** the code, tests, configs and GPU runbook for every stage are done. Committed GPU
results: base-model baselines and the LoRA/QLoRA runs (RUNBOOK 3.1-3.2), the error analysis and
checks (RUNBOOK 3.4), 27 sweep runs (RUNBOOK 3.3), GGUF export and parity with the adapter and
GGUF files on the Hugging Face Hub (RUNBOOK 3.5), and the base and fine-tuned model inside
Quarry's agent (RUNBOOK 3.6), next to two reference runs copied from Quarry. **Main finding so
far:** fine-tuning beats prompting when the model writes SQL directly, but the fine-tuned model
does not work inside Quarry's agent: it rejected all 113 questions at the triage step and never
wrote SQL ([report, section 3](docs/REPORT.md#3-fine-tuning-vs-rag-vs-prompting-t14)). In short
sweep runs, rank 32 and learning rate 4e-4 each beat the settings of the published model on
validation data ([report, "What the sweeps show"](docs/REPORT.md#what-the-sweeps-show-t10)); it
has not been retrained with them. DPO is not run yet, and the demo Space is built and tested
locally but not deployed yet. Every number in this README and in [docs/REPORT.md](docs/REPORT.md)
is generated from files in `results/`; rows without files say "not run yet". The full plan is in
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
| Base, zero-shot | Whetstone | 113 | 1 | 15.0 [8.8, 22.1] | 41.6 [32.7, 50.4] | 0.38 s/item (batched) | not measured | none | transformers, unquantized (Qwen/Qwen2.5-Coder-0.5B-Instruct) | lowest: one prompt template |
| Base, few-shot (3 demos) | Whetstone | 113 | 3 | 21.5 [15.0, 29.2] | 50.7 [43.4, 58.7] | 0.51 s/item (batched) | not measured | none | transformers, unquantized (Qwen/Qwen2.5-Coder-0.5B-Instruct) | low: + demo pool and leakage filter |
| Base + Quarry agent (retrieval + repair) | Quarry | 113 | 1 | 20.4 [13.3, 28.3] | 45.1 [36.3, 54.9] | p50 1442 / p95 8546 ms per question (agent) | 1998 (API $0.0000 total) | none | ollama `qwen05b-base-quarry` + embedder `fake-hash-v1`, PostgreSQL | high: Quarry agent (retriever + embedder, JSON protocol, validator, repair loop) |
| Fine-tuned `lora-qwen05b`, zero-shot | Whetstone | 113 | 1 | 33.6 [24.8, 43.4] | 76.1 [68.1, 83.2] | 0.68 s/item (batched) | not measured | training: 20.9 min on Tesla T4 peak 7.97 GB (`lora-qwen05b`) | transformers, unquantized (outputs/lora-qwen05b/adapter) | medium: data pipeline, GPU training, adapter/GGUF export |
| Fine-tuned + Quarry agent (retrieval + repair) | Quarry | 113 | 1 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | p50 348 / p95 594 ms per question (agent) | 402 (API $0.0000 total) | training: 20.9 min on Tesla T4 peak 7.97 GB (`lora-qwen05b`) | ollama `whetstone-sql-quarry` + embedder `fake-hash-v1`, PostgreSQL | highest: training pipeline + Quarry agent |

![Main comparison by harness](docs/figures/comparison.png)

Paired differences, findings and the Quarry grid are in docs/REPORT.md.

**Execution accuracy** (mean over seeds; percentile bootstrap over items).

| Eval set | System | n | Seeds | EX % [95% CI] | Seed std | Valid SQL % [95% CI] |
|---|---|---|---|---|---|---|
| quarry_gold | zero_shot | 100 | 42 | 17.0 [10.0, 25.0] | - | 45.0 [36.0, 54.0] |
| quarry_gold | few_shot | 100 | 1, 2, 3 | 23.7 [16.0, 31.3] | 2.3 | 51.3 [42.7, 59.7] |
| quarry_gold | lora-qwen05b | 100 | 42 | 35.0 [26.0, 46.0] | - | 78.0 [69.0, 86.0] |
| quarry_gold | qlora-qwen05b | 100 | 42 | 34.0 [25.0, 44.0] | - | 76.0 [67.0, 84.0] |
| quarry_adapted | zero_shot | 13 | 42 | 0.0 [0.0, 0.0] | - | 15.4 [0.0, 38.5] |
| quarry_adapted | few_shot | 13 | 1, 2, 3 | 5.1 [0.0, 12.8] | 4.4 | 46.2 [25.6, 64.1] |
| quarry_adapted | lora-qwen05b | 13 | 42 | 23.1 [0.0, 46.2] | - | 61.5 [38.5, 84.6] |
| quarry_adapted | qlora-qwen05b | 13 | 42 | 23.1 [0.0, 46.2] | - | 61.5 [38.5, 84.6] |
| spider_dev | zero_shot | 1034 | 42 | 44.0 [41.0, 47.3] | - | 61.3 [58.4, 64.3] |
| spider_dev | few_shot | 1034 | 1, 2, 3 | 45.7 [43.2, 48.4] | 3.5 | 66.5 [64.2, 69.1] |
| spider_dev | lora-qwen05b | 1034 | 42 | 57.6 [54.4, 60.7] | - | 75.1 [72.3, 77.6] |
| spider_dev | qlora-qwen05b | 1034 | 42 | 54.9 [51.8, 57.9] | - | 73.0 [70.1, 75.6] |

![Execution accuracy with CIs](docs/figures/accuracy.png)

**Paired difference vs zero-shot** (same items; a CI that includes 0 means the gap is not significant).

| Eval set | Comparison | Paired items | Δ EX pp [95% CI] | Significant |
|---|---|---|---|---|
| quarry_gold | few_shot - zero_shot | 100 | +6.7 [+2.3, +12.0] | yes |
| quarry_gold | lora-qwen05b - zero_shot | 100 | +18.0 [+10.0, +28.0] | yes |
| quarry_gold | qlora-qwen05b - zero_shot | 100 | +17.0 [+10.0, +26.0] | yes |
| quarry_adapted | few_shot - zero_shot | 13 | +5.1 [+0.0, +12.8] | no (CI includes 0) |
| quarry_adapted | lora-qwen05b - zero_shot | 13 | +23.1 [+0.0, +46.2] | no (CI includes 0) |
| quarry_adapted | qlora-qwen05b - zero_shot | 13 | +23.1 [+0.0, +46.2] | no (CI includes 0) |
| spider_dev | few_shot - zero_shot | 1034 | +1.7 [-0.6, +4.0] | no (CI includes 0) |
| spider_dev | lora-qwen05b - zero_shot | 1034 | +13.6 [+10.5, +16.3] | yes |
| spider_dev | qlora-qwen05b - zero_shot | 1034 | +10.9 [+7.8, +13.6] | yes |

Hyperparameter sweeps (T10) are summarized in docs/REPORT.md.

Error analysis and checks (T11) are in docs/REPORT.md.
<!-- report:summary:end -->

## Model and demo

- **Model card and weights:** [`GAgustinFranco/whetstone-sql-qwen05b`](https://huggingface.co/GAgustinFranco/whetstone-sql-qwen05b)
  holds the LoRA adapter, the GGUF files and the Modelfile. The card is generated from the result
  files by `whetstone.model_card` (RUNBOOK 3.5).
- **Demo (not deployed yet):** a Gradio app for Hugging Face Spaces that
  shows base vs fine-tuned side by side. It uses precomputed examples from the evaluation files,
  so it works while the Space is asleep, plus live generation on ZeroGPU (RUNBOOK 3.7).

The Space link will be added here once it is live. Free ZeroGPU hosting needs a Hugging Face account
older than 30 days (RUNBOOK 3.7). Until then, build the demo and preview the precomputed tab locally
(no model is loaded):

![Demo, results view: accuracy and valid SQL of the base and fine-tuned models with 95% CIs, and how many of the 100 items each model got right](docs/figures/demo_results.png)

![Demo, examples view: a list of sampled questions grouped by outcome, next to the gold, base and fine-tuned queries for one of them](docs/figures/demo_examples.png)

Both screenshots come from the same evaluation files as the tables above; the examples are a random
sample per outcome, not a selection of wins.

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
- The fine-tuned model only follows its training prompt (bare SQL). It is not a drop-in model for
  Quarry's JSON-based agent.

## Next steps

1. Deploy the demo Space (RUNBOOK 3.7) and re-upload the model card with its link.
2. Make the fine-tuned model usable in Quarry: train on the agent's own JSON prompts, or let the
   base model do the triage and the fine-tuned model only write the SQL. Neither is tested.
3. Decide whether to retrain with the sweep's better settings (rank 32, learning rate 4e-4; not
   tested together or in a full-length run), and run or drop DPO (RUNBOOK 3.8).
4. If the budget allows: more training seeds for the main run, the 1.5B model, and Quarry
   templates that cover the in-template eval item (`q034`).

## Part of a portfolio

Three projects, one text-to-SQL problem:

- **[Assay](https://github.com/GAgustinFranco/Assay-Evaluation-and-regression-testing-for-LLM-apps)
  measures it.** Evaluation and regression testing for LLM apps. Whetstone exports its runs in
  Assay's format, so every system is compared case by case.
- **[Quarry](https://github.com/GAgustinFranco/Quarry-Safe-text-to-SQL-analytics-agent) uses the
  model.** A safe text-to-SQL analytics agent with retrieval, validation and a repair loop. It
  provides the schema, the eval set and the agent baseline, and it can load Whetstone's model
  through Ollama (today it fails at Quarry's triage step, see the status above).
- **Whetstone improves it.** It fine-tunes a small model for Quarry's schema and shows, with
  confidence intervals, when that beats prompting and where it breaks.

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
