# Whetstone: case study and report

Can a 0.5B-parameter open model, fine-tuned with LoRA on free GPUs, write PostgreSQL for a real
analytics schema as well as (or better than) prompting the same model or wrapping it in a
retrieval + repair agent? This report describes how Whetstone answers that question, the results
the committed metrics files support, how the model fails, and what the setup cannot show.

> **Status (2026-12-27).** Committed result files: base-model baselines (RUNBOOK 3.1,
> `results/baselines/`, code at `9ba76ff`), the LoRA and QLoRA runs (RUNBOOK 3.2,
> `results/train/{lora,qlora}-qwen05b/`, code at `bdcdaaf`: the only change from `9ba76ff` is
> micro-batch 4 x accumulation 4 instead of 8 x 2, same effective batch 16, after micro-batch 8 ran
> out of memory on a Colab T4), the error analysis and checks (RUNBOOK 3.4, `results/analysis/`,
> code at `abdd831`: taxonomy, forgetting, Spider and Quarry leakage audits), the 27 sweep runs
> (RUNBOOK 3.3, `results/sweeps/t10/`, all at `c27abd3` with a clean checkout, Tesla T4), the
> overfitting diagnosis re-run on CPU at `2da98b3` to add them (the two 3.2 entries are unchanged), GGUF
> parity of `lora-qwen05b` (RUNBOOK 3.5, `results/export/lora-qwen05b/`, code at `42faf5f`; the
> adapter and GGUF files are on the Hub as `GAgustinFranco/whetstone-sql-qwen05b`), the base and
> fine-tuned model inside Quarry's agent with their Assay comparisons (RUNBOOK 3.6,
> `results/quarry/`, `results/assay/`, code at `8f05dee`, Quarry at `f0f06df`, Assay at `1d1c45c`)
> and two reference runs copied from Quarry (`results/quarry/REFERENCE.md`). The 3.2 files are flagged
> `git_dirty` because the 3.1 result files were untracked in the same checkout; likewise every 3.4
> file after `taxonomy.json` (the first one written), the re-run overfitting file and every 3.5 file after
> `parity_q8_0_raw.json`, and every Whetstone file of 3.6 (breakdowns and Assay exports) after
> `assay_results_whetstone-zero_shot-base.json`. **Not run yet:** DPO (3.8);
> the demo Space (3.7) is built but not deployed
> ([Traceability](#7-traceability-every-number-and-its-file)). The results section is
> regenerated from `results/` by `uv run python -m whetstone.report`.

## 1. Method

### Data

- **Spider 1.0** (CC BY-SA 4.0): training questions from `train_spider.json` + `train_others.json`,
  split **by database** 90/10 into train and validation (`configs/base.yaml`, `split`). Spider
  `dev.json` / `test.json` and their databases are evaluation-only and excluded from every
  training file, by question (exact and fuzzy, word-set Jaccard >= 0.8) and by database.
- **Quarry-domain data** (T04): 405 synthetic question/SQL records from 40 templates on Quarry's
  e-commerce PostgreSQL schema, every SQL executed on the seeded demo DB, balanced by difficulty
  (docs/DATA.md, "Quarry domain data"). The record count is the `Train records` value of the
  committed leakage audit.
- **Evaluation sets**: Spider dev (SQLite, generalization to unseen databases) and Quarry's
  `text_to_sql_gold` + `text_to_sql_adapted` (113 items, PostgreSQL, the same database as the
  domain data: in-domain adaptation to unseen questions, not unseen schemas). Files:
  `data/external/quarry/`. Licenses of every source: docs/DATA.md.

### Model and training

- Base model `Qwen/Qwen2.5-Coder-0.5B-Instruct` (Apache-2.0), chosen to fit a free 16 GB T4 with
  room for 1024-token sequences.
- **LoRA** (`configs/lora.yaml`) and **QLoRA** (`configs/qlora.yaml`, 4-bit NF4 base): rank 16,
  alpha 32, dropout 0.05 on all attention and MLP projections; learning rate 2e-4, effective batch
  16, one epoch, fp16 (T4 has no bf16), seed 42. The validation split gives the eval-loss curve
  only; it is never used to pick a checkpoint on an eval set.
- **Sweeps** (T10, `configs/sweep.yaml`): one factor at a time around those defaults (rank,
  learning rate, data mix, data size), 3 training seeds per point, fixed compute (250 steps).
  Selection uses Spider's held-out training databases, never Spider dev or Quarry's eval set.
  The published adapter was trained before the sweeps, with the defaults: no sweep result has been
  applied to it.
- **Preference tuning** (T16, optional, `configs/dpo.yaml`): the SFT adapter samples 4 candidates
  per training prompt; pairs are labelled by execution only (matches the gold result or not);
  DPO (beta 0.1) continues the SFT adapter. Compared with its own SFT run, paired on the same
  items.

### Systems compared (T14)

| Configuration | Prompting | Harness |
|---|---|---|
| Base, zero-shot | schema + question | Whetstone |
| Base, few-shot | + 3 demonstrations from the training pool | Whetstone |
| Base + Quarry agent | Quarry's retrieval, JSON protocol, validator, up to 3 repairs | Quarry |
| Fine-tuned, zero-shot | training format | Whetstone |
| Fine-tuned + Quarry agent | as base + agent, fine-tuned GGUF via Ollama | Quarry |

Quarry runs serve both models identically (same Modelfile template, greedy decoding, Q4_K_M) so
only the weights differ. Harness details: docs/EVALUATION.md, "Main comparison".

### Evaluation and statistics

- **Execution accuracy (EX)**: a prediction is correct when its result equals the gold result
  under Quarry's comparison rules (column order and aliases ignored, numeric tolerance, rows as a
  multiset unless order matters); **valid-SQL rate** = executed without error. Queries run
  read-only with a timeout (docs/EVALUATION.md).
- **Uncertainty**: percentile bootstrap over items (1000 resamples, 95%, seed 0). Differences
  between systems are **paired** on the same items; a CI that includes 0 is reported as "not
  significant", never as a win. Paired tests only compare systems scored by the same harness.
- **Seeds**: zero-shot is greedy (one run, seed 42); few-shot uses 3 seeds (different
  demonstrations); training uses seed 42 (sweeps: seeds 1-3). With several seeds the reported
  value is the mean of per-seed rates, with their sample std.

## 2. Results

Everything between the markers below is generated by `uv run python -m whetstone.report` from
the maintainer's result files (`results/baselines/`, `results/train/<run_name>/`,
`results/sweeps/<sweep>/`, `results/quarry/` and `results/analysis/`, produced by
docs/RUNBOOK.md sections 3.1 to 3.8). Do not edit it by hand: re-run the command instead.
Figures are written to `docs/figures/` and embedded here only when their source files exist.

How to read it:

- **EX**: execution accuracy (docs/EVALUATION.md). With several seeds, the value is the mean of
  the per-seed rates and the CI is a percentile bootstrap over items of their per-item mean
  across seeds; "Seed std" is the sample std of the per-seed rates.
- **Paired difference**: per-item EX difference against zero-shot on the same items, with a
  paired bootstrap CI. A CI that includes 0 means the gap is not significant at that level.
- **Main comparison (T14)**: five configurations on Quarry's 113 items, each scored by its own
  harness (Whetstone's or Quarry's); compare rows and bars only within one harness. Method,
  latency units and what "not measured" means: docs/EVALUATION.md, "Main comparison".
- **DPO vs SFT (T16)**: one training seed; paired bootstrap per eval set.
- **Training runs**: steps, runtime, peak GPU memory and losses as logged by the trainer.
- **Sweeps**: one factor varied at a time; EX % is the mean ± sample std over training seeds
  (selection set: Spider validation split; Quarry gold only for the data-mix ablation).

<!-- report:full:start -->
### Main comparison (T14): prompting vs retrieval + repair vs fine-tuning

Quarry's eval items (gold + adapted). EX and valid SQL: mean over seeds or repetitions, percentile bootstrap CI over items. Each row is scored by its own harness; compare rows only within one harness (docs/EVALUATION.md, "Main comparison").

| System | Harness | Items | Seeds / reps | EX % [CI] | Valid SQL % [CI] | Latency | Tokens / item | GPU cost | Serving footprint | Complexity |
|---|---|---|---|---|---|---|---|---|---|---|
| Base, zero-shot | Whetstone | 113 | 1 | 15.0 [8.8, 22.1] | 41.6 [32.7, 50.4] | 0.38 s/item (batched) | not measured | none | transformers, unquantized (Qwen/Qwen2.5-Coder-0.5B-Instruct) | lowest: one prompt template |
| Base, few-shot (3 demos) | Whetstone | 113 | 3 | 21.5 [15.0, 29.2] | 50.7 [43.4, 58.7] | 0.51 s/item (batched) | not measured | none | transformers, unquantized (Qwen/Qwen2.5-Coder-0.5B-Instruct) | low: + demo pool and leakage filter |
| Base + Quarry agent (retrieval + repair) | Quarry | 113 | 1 | 20.4 [13.3, 28.3] | 45.1 [36.3, 54.9] | p50 1442 / p95 8546 ms per question (agent) | 1998 (API $0.0000 total) | none | ollama `qwen05b-base-quarry` + embedder `fake-hash-v1`, PostgreSQL | high: Quarry agent (retriever + embedder, JSON protocol, validator, repair loop) |
| Fine-tuned `lora-qwen05b`, zero-shot | Whetstone | 113 | 1 | 33.6 [24.8, 43.4] | 76.1 [68.1, 83.2] | 0.68 s/item (batched) | not measured | training: 20.9 min on Tesla T4 peak 7.97 GB (`lora-qwen05b`) | transformers, unquantized (outputs/lora-qwen05b/adapter) | medium: data pipeline, GPU training, adapter/GGUF export |
| Fine-tuned + Quarry agent (retrieval + repair) | Quarry | 113 | 1 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | p50 348 / p95 594 ms per question (agent) | 402 (API $0.0000 total) | training: 20.9 min on Tesla T4 peak 7.97 GB (`lora-qwen05b`) | ollama `whetstone-sql-quarry` + embedder `fake-hash-v1`, PostgreSQL | highest: training pipeline + Quarry agent |

![Main comparison by harness](figures/comparison.png)

**Paired differences** (same harness, same items; a CI that includes 0 means the gap is not significant).

| Question | Harness | Paired items | Δ EX pp [CI] | CI level | Significant |
|---|---|---|---|---|---|
| Prompting: few-shot vs zero-shot | Whetstone | 113 | +6.5 [+2.7, +10.9] | 95% | yes |
| Fine-tuning: fine-tuned vs base zero-shot | Whetstone | 113 | +18.6 [+11.5, +27.4] | 95% | yes |
| Fine-tuning vs prompting: fine-tuned vs base few-shot | Whetstone | 113 | +12.1 [+6.2, +19.5] | 95% | yes |
| Fine-tuning inside Quarry (`baseline`): `whetstone-sql` vs `qwen05b-base` | Quarry | 113 | -20.4 [-27.4, -13.3] | 95% | yes |
| Fine-tuning inside Quarry (`no_repair`): `whetstone-sql` vs `qwen05b-base` | Quarry | 113 | -21.2 [-29.2, -14.2] | 95% | yes |
| Fine-tuning inside Quarry (`no_retrieval`): `whetstone-sql` vs `qwen05b-base` | Quarry | 113 | -16.8 [-23.9, -10.6] | 95% | yes |
| Fine-tuning inside Quarry (`few_shot`): `whetstone-sql` vs `qwen05b-base` | Quarry | 113 | -23.0 [-31.0, -15.9] | 95% | yes |
| Gap to a hosted model (`baseline`): `whetstone-sql` vs `gemini-3.5-flash-lite` | Quarry | 113 | -68.1 [-76.1, -59.3] | 95% | yes |
| Gap to a hosted model (`baseline`): `whetstone-sql` vs `groq-gpt-oss-120b` | Quarry | 113 | -71.7 [-79.6, -63.7] | 95% | yes |
| Repair loop (`qwen05b-base`): `baseline` vs `no_repair` | Quarry | 113 | -0.9 [-2.7, +0.0] | 95% | no (CI includes 0) |
| Schema retrieval (`qwen05b-base`): `baseline` vs `no_retrieval` | Quarry | 113 | +3.5 [-2.7, +9.7] | 95% | no (CI includes 0) |
| Few-shot demos inside Quarry (`qwen05b-base`): `few_shot` vs `baseline` | Quarry | 113 | +2.7 [-2.7, +8.8] | 95% | no (CI includes 0) |
| Repair loop (`whetstone-sql`): `baseline` vs `no_repair` | Quarry | 113 | +0.0 [+0.0, +0.0] | 95% | no (CI includes 0) |
| Schema retrieval (`whetstone-sql`): `baseline` vs `no_retrieval` | Quarry | 113 | +0.0 [+0.0, +0.0] | 95% | no (CI includes 0) |
| Few-shot demos inside Quarry (`whetstone-sql`): `few_shot` vs `baseline` | Quarry | 113 | +0.0 [+0.0, +0.0] | 95% | no (CI includes 0) |

**Findings** (generated from the tables above).

- Prompting: few-shot vs zero-shot (Whetstone harness, 113 paired items): +6.5 pp [+2.7, +10.9], significant at 95%.
- Fine-tuning: fine-tuned vs base zero-shot (Whetstone harness, 113 paired items): +18.6 pp [+11.5, +27.4], significant at 95%.
- Fine-tuning vs prompting: fine-tuned vs base few-shot (Whetstone harness, 113 paired items): +12.1 pp [+6.2, +19.5], significant at 95%.
- Fine-tuning inside Quarry (`baseline`): `whetstone-sql` vs `qwen05b-base` (Quarry harness, 113 paired items): -20.4 pp [-27.4, -13.3], significant at 95%.
- Fine-tuning inside Quarry (`no_repair`): `whetstone-sql` vs `qwen05b-base` (Quarry harness, 113 paired items): -21.2 pp [-29.2, -14.2], significant at 95%.
- Fine-tuning inside Quarry (`no_retrieval`): `whetstone-sql` vs `qwen05b-base` (Quarry harness, 113 paired items): -16.8 pp [-23.9, -10.6], significant at 95%.
- Fine-tuning inside Quarry (`few_shot`): `whetstone-sql` vs `qwen05b-base` (Quarry harness, 113 paired items): -23.0 pp [-31.0, -15.9], significant at 95%.
- Gap to a hosted model (`baseline`): `whetstone-sql` vs `gemini-3.5-flash-lite` (Quarry harness, 113 paired items): -68.1 pp [-76.1, -59.3], significant at 95%.
- Gap to a hosted model (`baseline`): `whetstone-sql` vs `groq-gpt-oss-120b` (Quarry harness, 113 paired items): -71.7 pp [-79.6, -63.7], significant at 95%.
- Repair loop (`qwen05b-base`): `baseline` vs `no_repair` (Quarry harness, 113 paired items): -0.9 pp [-2.7, +0.0], **not significant** (the CI includes 0: no evidence of a difference).
- Schema retrieval (`qwen05b-base`): `baseline` vs `no_retrieval` (Quarry harness, 113 paired items): +3.5 pp [-2.7, +9.7], **not significant** (the CI includes 0: no evidence of a difference).
- Few-shot demos inside Quarry (`qwen05b-base`): `few_shot` vs `baseline` (Quarry harness, 113 paired items): +2.7 pp [-2.7, +8.8], **not significant** (the CI includes 0: no evidence of a difference).
- Repair loop (`whetstone-sql`): `baseline` vs `no_repair` (Quarry harness, 113 paired items): +0.0 pp [+0.0, +0.0], **not significant** (the CI includes 0: no evidence of a difference).
- Schema retrieval (`whetstone-sql`): `baseline` vs `no_retrieval` (Quarry harness, 113 paired items): +0.0 pp [+0.0, +0.0], **not significant** (the CI includes 0: no evidence of a difference).
- Few-shot demos inside Quarry (`whetstone-sql`): `few_shot` vs `baseline` (Quarry harness, 113 paired items): +0.0 pp [+0.0, +0.0], **not significant** (the CI includes 0: no evidence of a difference).
- Base + Quarry agent (retrieval + repair): 7 of 90 misses are JSON-protocol failures (`understand_json` + `sql_json`): the model broke Quarry's structured-output protocol before any SQL was judged, a format failure rather than wrong SQL.
- Base + Quarry agent (retrieval + repair): 9 of 90 misses stopped at the agent's triage step (`needs_clarification`): the model called the question unanswerable, so no SQL was generated or judged.
- Fine-tuned + Quarry agent (retrieval + repair): 113 of 113 misses stopped at the agent's triage step (`needs_clarification`): the model called the question unanswerable, so no SQL was generated or judged.
- `qwen05b-base` / `few_shot`: 1 of 87 misses are JSON-protocol failures (`understand_json` + `sql_json`): the model broke Quarry's structured-output protocol before any SQL was judged, a format failure rather than wrong SQL.
- `qwen05b-base` / `few_shot`: 9 of 87 misses stopped at the agent's triage step (`needs_clarification`): the model called the question unanswerable, so no SQL was generated or judged.
- `qwen05b-base` / `no_repair`: 7 of 89 misses are JSON-protocol failures (`understand_json` + `sql_json`): the model broke Quarry's structured-output protocol before any SQL was judged, a format failure rather than wrong SQL.
- `qwen05b-base` / `no_repair`: 9 of 89 misses stopped at the agent's triage step (`needs_clarification`): the model called the question unanswerable, so no SQL was generated or judged.
- `qwen05b-base` / `no_retrieval`: 11 of 94 misses are JSON-protocol failures (`understand_json` + `sql_json`): the model broke Quarry's structured-output protocol before any SQL was judged, a format failure rather than wrong SQL.
- `qwen05b-base` / `no_retrieval`: 9 of 94 misses stopped at the agent's triage step (`needs_clarification`): the model called the question unanswerable, so no SQL was generated or judged.
- `whetstone-sql` / `few_shot`: 113 of 113 misses stopped at the agent's triage step (`needs_clarification`): the model called the question unanswerable, so no SQL was generated or judged.
- `whetstone-sql` / `no_repair`: 113 of 113 misses stopped at the agent's triage step (`needs_clarification`): the model called the question unanswerable, so no SQL was generated or judged.
- `whetstone-sql` / `no_retrieval`: 113 of 113 misses stopped at the agent's triage step (`needs_clarification`): the model called the question unanswerable, so no SQL was generated or judged.
- Rows from the Whetstone harness and rows from the Quarry harness are different measurements (prompt, schema input, validator; docs/EVALUATION.md): no row of one is compared with a row of the other, and latency units differ (batched generation vs end-to-end agent).

**Inside Quarry: models x agent variants** (Quarry's harness; misses by the agent stage that lost them, `whetstone.assay_export.stage`).

| Model | Variant | Items | EX % [CI] | Valid SQL % [CI] | Wrong result | JSON protocol | Blocked / failed | Other misses | Latency | Tokens / item |
|---|---|---|---|---|---|---|---|---|---|---|
| gemini-3.5-flash-lite | baseline | 113 | 68.1 [59.3, 77.0] | 99.1 [96.5, 100.0] | 35 | 0 | 1 | 0 | p50 18053 / p95 24884 ms per question (agent) | 1501 (API $0.0000 total) |
| groq-gpt-oss-120b | baseline | 113 | 71.7 [63.7, 79.6] | 94.7 [90.3, 98.2] | 26 | 0 | 0 | 6 | p50 12948 / p95 19510 ms per question (agent) | 2071 (API $0.0000 total) |
| qwen05b-base | baseline | 113 | 20.4 [13.3, 28.3] | 45.1 [36.3, 54.9] | 28 | 7 | 46 | 9 | p50 1442 / p95 8546 ms per question (agent) | 1998 (API $0.0000 total) |
| qwen05b-base | no_repair | 113 | 21.2 [14.2, 29.2] | 45.1 [36.3, 54.9] | 27 | 7 | 46 | 9 | p50 819 / p95 8699 ms per question (agent) | 1112 (API $0.0000 total) |
| qwen05b-base | no_retrieval | 113 | 16.8 [9.7, 24.8] | 31.9 [23.9, 41.6] | 17 | 11 | 57 | 9 | p50 1696 / p95 8912 ms per question (agent) | 2845 (API $0.0000 total) |
| qwen05b-base | few_shot | 113 | 23.0 [15.9, 31.0] | 54.0 [45.1, 62.8] | 35 | 1 | 42 | 9 | p50 1154 / p95 3115 ms per question (agent) | 2257 (API $0.0000 total) |
| whetstone-sql | baseline | 113 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0 | 0 | 0 | 113 | p50 348 / p95 594 ms per question (agent) | 402 (API $0.0000 total) |
| whetstone-sql | no_repair | 113 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0 | 0 | 0 | 113 | p50 354 / p95 549 ms per question (agent) | 403 (API $0.0000 total) |
| whetstone-sql | no_retrieval | 113 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0 | 0 | 0 | 113 | p50 348 / p95 554 ms per question (agent) | 403 (API $0.0000 total) |
| whetstone-sql | few_shot | 113 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0 | 0 | 0 | 113 | p50 354 / p95 558 ms per question (agent) | 403 (API $0.0000 total) |

**Assay's own paired comparisons** (cross-check with Assay's statistics engine):

- `results/assay/compare_gemini-3.5-flash-lite__vs__quarry-baseline-whetstone-sql.md`
- `results/assay/compare_groq-gpt-oss-120b__vs__quarry-baseline-whetstone-sql.md`
- `results/assay/compare_quarry-baseline-qwen05b-base__vs__quarry-baseline-whetstone-sql.md`
- `results/assay/compare_quarry-few_shot-qwen05b-base__vs__quarry-few_shot-whetstone-sql.md`
- `results/assay/compare_quarry-no_repair-qwen05b-base__vs__quarry-no_repair-whetstone-sql.md`
- `results/assay/compare_quarry-no_repair-whetstone-sql__vs__quarry-baseline-whetstone-sql.md`
- `results/assay/compare_whetstone-zero_shot-base__vs__whetstone-zero_shot-lora-qwen05b.md`
- `results/assay/compare_whetstone-zero_shot-lora-qwen05b__vs__quarry-baseline-whetstone-sql.md`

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

![Execution accuracy with CIs](figures/accuracy.png)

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

**By difficulty** (Quarry labels).

| Eval set | System | easy | medium | hard |
|---|---|---|---|---|
| quarry_gold | zero_shot | 41.7 [25.0, 58.3] (n=36) | 5.3 [0.0, 13.2] (n=38) | 0.0 [0.0, 0.0] (n=26) |
| quarry_gold | few_shot | 61.1 [48.1, 74.1] (n=36) | 4.4 [0.0, 10.5] (n=38) | 0.0 [0.0, 0.0] (n=26) |
| quarry_gold | lora-qwen05b | 75.0 [61.1, 88.9] (n=36) | 18.4 [7.9, 31.6] (n=38) | 3.8 [0.0, 11.5] (n=26) |
| quarry_gold | qlora-qwen05b | 75.0 [61.1, 88.9] (n=36) | 18.4 [7.9, 31.6] (n=38) | 0.0 [0.0, 0.0] (n=26) |

| Eval set | System | easy | medium | hard |
|---|---|---|---|---|
| quarry_adapted | zero_shot | 0.0 [0.0, 0.0] (n=2) | 0.0 [0.0, 0.0] (n=6) | 0.0 [0.0, 0.0] (n=5) |
| quarry_adapted | few_shot | 33.3 [33.3, 33.3] (n=2) | 0.0 [0.0, 0.0] (n=6) | 0.0 [0.0, 0.0] (n=5) |
| quarry_adapted | lora-qwen05b | 100.0 [100.0, 100.0] (n=2) | 16.7 [0.0, 50.0] (n=6) | 0.0 [0.0, 0.0] (n=5) |
| quarry_adapted | qlora-qwen05b | 100.0 [100.0, 100.0] (n=2) | 16.7 [0.0, 50.0] (n=6) | 0.0 [0.0, 0.0] (n=5) |

![Execution accuracy by difficulty](figures/by_difficulty.png)

**Training runs** (from `train_metrics.json`).

| Run | Method | Steps | Runtime (min) | Peak GPU mem (GB) | GPU | Final train loss | Best eval loss |
|---|---|---|---|---|---|---|---|
| lora-qwen05b | lora | 497 | 20.9 | 7.97 | Tesla T4 | 0.1060 | 0.1887 (step 497) |
| qlora-qwen05b | qlora | 497 | 38.0 | 1.74 | Tesla T4 | 0.1067 | 0.1973 (step 497) |

![Training and eval loss curves](figures/training_curves.png)

**Hyperparameter sweeps** (one factor at a time; EX % mean ± sample std over training seeds; each run's item-level CI is in its metrics file. A gap smaller than the seed std is not evidence of a difference).

Sweep `t10`

| Axis | Value | Train records | spider_val EX % | quarry_gold EX % | Final eval loss |
|---|---|---|---|---|---|
| rank | 8 | 4000 | 52.9 ± 1.8 (3 seeds) | - | 0.2003 |
| rank | 16 | 4000 | 55.7 ± 1.9 (3 seeds) | 32.3 ± 2.3 (3 seeds) | 0.1941 |
| rank | 32 | 4000 | 59.3 ± 0.5 (3 seeds) | - | 0.1885 |
| learning_rate | 0.0001 | 4000 | 51.7 ± 1.3 (3 seeds) | - | 0.2007 |
| learning_rate | 0.0002 | 4000 | 55.7 ± 1.9 (3 seeds) | 32.3 ± 2.3 (3 seeds) | 0.1941 |
| learning_rate | 0.0004 | 4000 | 59.3 ± 0.7 (3 seeds) | - | 0.1881 |
| data_mix | mixed | 4000 | 55.7 ± 1.9 (3 seeds) | 32.3 ± 2.3 (3 seeds) | 0.1941 |
| data_mix | benchmark | 4000 | 56.3 ± 1.2 (3 seeds) | 16.3 ± 1.5 (3 seeds) | 0.1910 |
| data_mix | domain | 405 | 43.8 ± 1.3 (3 seeds) | 35.3 ± 2.3 (3 seeds) | 1.4523 |
| train_size | 1000 | 1000 | 49.7 ± 1.5 (3 seeds) | - | 0.2716 |
| train_size | 2000 | 2000 | 54.2 ± 1.5 (3 seeds) | - | 0.2104 |
| train_size | 4000 | 4000 | 55.7 ± 1.9 (3 seeds) | 32.3 ± 2.3 (3 seeds) | 0.1941 |

Paired difference against the default point (same items and seeds; the CI resamples items only, not training seeds, and is not corrected for the number of comparisons)

| Axis | Value - default | Eval set | Seeds | Items | Δ EX pp [CI] | Significant |
|---|---|---|---|---|---|---|
| rank | 8 - 16 | spider_val | 3 | 400 | -2.8 [-4.5, -1.0] | yes |
| rank | 32 - 16 | spider_val | 3 | 400 | +3.7 [+1.6, +5.8] | yes |
| learning_rate | 0.0001 - 0.0002 | spider_val | 3 | 400 | -3.9 [-6.0, -1.9] | yes |
| learning_rate | 0.0004 - 0.0002 | spider_val | 3 | 400 | +3.7 [+1.8, +5.6] | yes |
| data_mix | benchmark - mixed | spider_val | 3 | 400 | +0.7 [-1.5, +2.8] | no (CI includes 0) |
| data_mix | benchmark - mixed | quarry_gold | 3 | 100 | -16.0 [-24.3, -9.0] | yes |
| data_mix | domain - mixed | spider_val | 3 | 400 | -11.9 [-16.2, -7.5] | yes |
| data_mix | domain - mixed | quarry_gold | 3 | 100 | +3.0 [-2.0, +8.0] | no (CI includes 0) |
| train_size | 1000 - 4000 | spider_val | 3 | 400 | -6.0 [-9.2, -2.5] | yes |
| train_size | 2000 - 4000 | spider_val | 3 | 400 | -1.4 [-3.8, +0.8] | no (CI includes 0) |

![Sweep t10](figures/sweep_t10.png)

### Error analysis and checks (T11)

**Failure taxonomy** (rule-based labels from predicted vs gold SQL and the execution error, docs/EVALUATION.md; primary label per failed item, summed over seeds).

| Eval set | System | Failures / scored | syntax_error | hallucinated_schema | wrong_join | aggregation | date_logic | filter | projection | ordering_limit | execution_error | other |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| quarry_gold | zero_shot | 83 / 100 | 4 (5%) | 37 (45%) | 19 (23%) | 11 (13%) | 5 (6%) | 3 (4%) | 2 (2%) | 0 (0%) | 0 (0%) | 2 (2%) |
| quarry_gold | few_shot | 229 / 300 | 5 (2%) | 97 (42%) | 43 (19%) | 46 (20%) | 12 (5%) | 15 (7%) | 1 (0%) | 5 (2%) | 0 (0%) | 5 (2%) |
| quarry_gold | lora-qwen05b | 65 / 100 | 5 (8%) | 11 (17%) | 20 (31%) | 15 (23%) | 3 (5%) | 9 (14%) | 0 (0%) | 1 (2%) | 0 (0%) | 1 (2%) |
| quarry_gold | qlora-qwen05b | 66 / 100 | 4 (6%) | 13 (20%) | 17 (26%) | 15 (23%) | 2 (3%) | 12 (18%) | 0 (0%) | 2 (3%) | 0 (0%) | 1 (2%) |
| quarry_adapted | zero_shot | 13 / 13 | 0 (0%) | 10 (77%) | 2 (15%) | 0 (0%) | 1 (8%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) |
| quarry_adapted | few_shot | 37 / 39 | 1 (3%) | 18 (49%) | 11 (30%) | 1 (3%) | 1 (3%) | 2 (5%) | 0 (0%) | 3 (8%) | 0 (0%) | 0 (0%) |
| quarry_adapted | lora-qwen05b | 10 / 13 | 0 (0%) | 3 (30%) | 4 (40%) | 0 (0%) | 0 (0%) | 1 (10%) | 0 (0%) | 2 (20%) | 0 (0%) | 0 (0%) |
| quarry_adapted | qlora-qwen05b | 10 / 13 | 0 (0%) | 4 (40%) | 3 (30%) | 2 (20%) | 0 (0%) | 1 (10%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) |
| spider_dev | zero_shot | 579 / 1034 | 2 (0%) | 387 (67%) | 108 (19%) | 32 (6%) | 1 (0%) | 29 (5%) | 6 (1%) | 3 (1%) | 2 (0%) | 9 (2%) |
| spider_dev | few_shot | 1684 / 3102 | 30 (2%) | 941 (56%) | 409 (24%) | 125 (7%) | 0 (0%) | 101 (6%) | 14 (1%) | 7 (0%) | 7 (0%) | 50 (3%) |
| spider_dev | lora-qwen05b | 438 / 1034 | 4 (1%) | 252 (58%) | 87 (20%) | 36 (8%) | 0 (0%) | 32 (7%) | 7 (2%) | 6 (1%) | 0 (0%) | 14 (3%) |
| spider_dev | qlora-qwen05b | 466 / 1034 | 2 (0%) | 275 (59%) | 104 (22%) | 29 (6%) | 0 (0%) | 30 (6%) | 9 (2%) | 5 (1%) | 0 (0%) | 12 (3%) |

![Failure taxonomy](figures/error_taxonomy.png)

**Overfitting diagnosis** (eval-loss curves; rule in docs/EVALUATION.md).

| Run | Eval points | Best eval loss | Final eval loss | Rise from best | Final eval - train loss | Verdict |
|---|---|---|---|---|---|---|
| lora-qwen05b | 5 | 0.1887 (step 497) | 0.1887 (step 497) | +0.0% | 0.0826 | still_improving |
| qlora-qwen05b | 5 | 0.1973 (step 497) | 0.1973 (step 497) | +0.0% | 0.0906 | still_improving |
| t10/r16-lr0.0001-mixed-n4000-s1 | 3 | 0.1998 (step 250) | 0.1998 (step 250) | +0.0% | 0.0598 | still_improving |
| t10/r16-lr0.0001-mixed-n4000-s2 | 3 | 0.2016 (step 250) | 0.2016 (step 250) | +0.0% | 0.0183 | still_improving |
| t10/r16-lr0.0001-mixed-n4000-s3 | 3 | 0.2008 (step 250) | 0.2008 (step 250) | +0.0% | 0.0396 | still_improving |
| t10/r16-lr0.0002-benchmark-n4000-s1 | 3 | 0.1936 (step 250) | 0.1936 (step 250) | +0.0% | 0.0622 | still_improving |
| t10/r16-lr0.0002-benchmark-n4000-s2 | 3 | 0.1896 (step 250) | 0.1896 (step 250) | +0.0% | 0.0494 | still_improving |
| t10/r16-lr0.0002-benchmark-n4000-s3 | 3 | 0.1897 (step 200) | 0.1897 (step 250) | +0.0% | 0.0499 | plateau |
| t10/r16-lr0.0002-domain-n4000-s1 | 3 | 1.3470 (step 100) | 1.4736 (step 250) | +9.4% | 1.4734 | overfitting |
| t10/r16-lr0.0002-domain-n4000-s2 | 3 | 1.4403 (step 100) | 1.5218 (step 250) | +5.7% | 1.5217 | overfitting |
| t10/r16-lr0.0002-domain-n4000-s3 | 3 | 1.2694 (step 100) | 1.3614 (step 250) | +7.2% | 1.3613 | overfitting |
| t10/r16-lr0.0002-mixed-n1000-s1 | 3 | 0.2211 (step 100) | 0.2731 (step 250) | +23.5% | 0.2353 | overfitting |
| t10/r16-lr0.0002-mixed-n1000-s2 | 3 | 0.2250 (step 100) | 0.2718 (step 250) | +20.8% | 0.2315 | overfitting |
| t10/r16-lr0.0002-mixed-n1000-s3 | 3 | 0.2258 (step 100) | 0.2700 (step 250) | +19.6% | 0.2266 | overfitting |
| t10/r16-lr0.0002-mixed-n2000-s1 | 3 | 0.2065 (step 200) | 0.2089 (step 250) | +1.2% | 0.1045 | plateau |
| t10/r16-lr0.0002-mixed-n2000-s2 | 3 | 0.2103 (step 100) | 0.2134 (step 250) | +1.5% | 0.1203 | plateau |
| t10/r16-lr0.0002-mixed-n2000-s3 | 3 | 0.2089 (step 250) | 0.2089 (step 250) | +0.0% | 0.1317 | still_improving |
| t10/r16-lr0.0002-mixed-n4000-s1 | 3 | 0.1937 (step 250) | 0.1937 (step 250) | +0.0% | 0.0704 | still_improving |
| t10/r16-lr0.0002-mixed-n4000-s2 | 3 | 0.1943 (step 250) | 0.1943 (step 250) | +0.0% | 0.0286 | still_improving |
| t10/r16-lr0.0002-mixed-n4000-s3 | 3 | 0.1944 (step 250) | 0.1944 (step 250) | +0.0% | 0.0534 | still_improving |
| t10/r16-lr0.0004-mixed-n4000-s1 | 3 | 0.1873 (step 250) | 0.1873 (step 250) | +0.0% | 0.0766 | still_improving |
| t10/r16-lr0.0004-mixed-n4000-s2 | 3 | 0.1880 (step 250) | 0.1880 (step 250) | +0.0% | 0.0397 | still_improving |
| t10/r16-lr0.0004-mixed-n4000-s3 | 3 | 0.1891 (step 250) | 0.1891 (step 250) | +0.0% | 0.0646 | still_improving |
| t10/r32-lr0.0002-mixed-n4000-s1 | 3 | 0.1865 (step 250) | 0.1865 (step 250) | +0.0% | 0.0749 | still_improving |
| t10/r32-lr0.0002-mixed-n4000-s2 | 3 | 0.1899 (step 250) | 0.1899 (step 250) | +0.0% | 0.0390 | still_improving |
| t10/r32-lr0.0002-mixed-n4000-s3 | 3 | 0.1891 (step 250) | 0.1891 (step 250) | +0.0% | 0.0632 | still_improving |
| t10/r8-lr0.0002-mixed-n4000-s1 | 3 | 0.1990 (step 250) | 0.1990 (step 250) | +0.0% | 0.0640 | still_improving |
| t10/r8-lr0.0002-mixed-n4000-s2 | 3 | 0.2007 (step 250) | 0.2007 (step 250) | +0.0% | 0.0239 | still_improving |
| t10/r8-lr0.0002-mixed-n4000-s3 | 3 | 0.2011 (step 250) | 0.2011 (step 250) | +0.0% | 0.0467 | still_improving |

**Leakage audit** (eval items with a training match; skeleton = same SQL template with other literals, informational).

| Audit | Train records | Eval items | Question exact | Question fuzzy | SQL exact | SQL skeleton | Shared DBs | Verdict |
|---|---|---|---|---|---|---|---|---|
| quarry | 405 | 113 | 0 | 0 | 0 | 1 | quarry_ecommerce (by design) | clean |
| spider | 8219 | 1034 | 0 | 0 | 6 | 6 | none | leak_found |

**Catastrophic-forgetting check** (short general questions, data/general_check.json; paired bootstrap vs the base model).

| Model | Accuracy % [CI] | Diff vs base (pp) [CI] | Significant |
|---|---|---|---|
| Qwen/Qwen2.5-Coder-0.5B-Instruct | 70.0 [55.0, 82.5] | (base) |  |
| outputs/lora-qwen05b/adapter | 67.5 [52.5, 82.5] | -2.5 [-12.5, 7.5] | no |
| outputs/qlora-qwen05b/adapter | 60.0 [42.5, 75.0] | -10.0 [-22.5, 0.0] | no |
<!-- report:full:end -->

### What the sweeps show (T10)

27 runs: 9 settings x training seeds 1-3, 250 steps each. Every number is from the generated
sweep tables above; differences are paired against the default point (rank 16, learning rate 2e-4,
mixed data, 4000 records) on the 400 `spider_val` items.

- **Two settings beat the default on the selection set**: rank 32 (+3.7 pp [+1.6, +5.8]) and
  learning rate 4e-4 (+3.7 pp [+1.8, +5.6]). Each is better than the default in all three seeds
  (rank 32: +2.2, +3.0, +5.8 pp; 4e-4: +2.2, +4.0, +4.8 pp). Both are the largest value tried, so
  the sweep does not show where the gain stops, and they were not tried together, so nothing here
  says whether the two gains add up.
- **Less capacity or a lower rate is worse**: rank 8 (-2.8 pp [-4.5, -1.0]) and 1e-4 (-3.9 pp
  [-6.0, -1.9]).
- **Data size**: 1000 records lose 6.0 pp [-9.2, -2.5] at the same number of steps. 2000 against
  4000 is **not significant** (-1.4 pp [-3.8, +0.8]).
- **Data mix, on `spider_val`**: Spider only against mixed is **not significant** (+0.7 pp [-1.5,
  +2.8]); domain only is worse (-11.9 pp [-16.2, -7.5]).
- **Data mix, on Quarry gold** (ablation only, 100 items, never used to select): without the domain
  data EX drops by 16.0 pp [-24.3, -9.0]. Domain only against mixed is **not significant** (+3.0
  pp [-2.0, +8.0]). The domain pool has 405 records, so that point also changes the data size and
  repeats each record about 10 times.

How far this goes: the CIs resample items, not training seeds (three per point), and are not
corrected for the 10 comparisons in the table. The runs are shorter than the main one (250 against
497 steps), so a gain here is a reason to test a setting in the full run, not a measured
improvement of the published model.

### GGUF export and parity (T12)

Merged fp16 `lora-qwen05b` (transformers, greedy) vs its GGUF served by Ollama (temperature 0)
on the same 100 seeded Spider dev prompts (RUNBOOK 3.5; table generated by
`whetstone.model_card` from `results/export/lora-qwen05b/parity_*.json`). `raw` sends the
prompt rendered by the HF chat template; `chat` goes through the Modelfile template.

| GGUF | Mode | Items | Same SQL % | Same result % | EX HF % | EX GGUF % | EX diff (GGUF - HF) |
|---|---|---|---|---|---|---|---|
| `whetstone-sql-q4_k_m.gguf` | chat | 100 | 47.0 [37.0, 57.0] | 66.0 [56.0, 75.0] | 52.0 [43.0, 62.0] | 50.0 [40.0, 60.0] | -2.0 [-8.0, 4.0] |
| `whetstone-sql-q4_k_m.gguf` | raw | 100 | 47.0 [37.0, 57.0] | 66.0 [56.0, 75.0] | 52.0 [43.0, 62.0] | 50.0 [40.0, 60.0] | -2.0 [-8.0, 4.0] |
| `whetstone-sql-q8_0.gguf` | raw | 100 | 75.0 [65.0, 84.0] | 84.0 [76.0, 91.0] | 52.0 [43.0, 62.0] | 53.0 [43.0, 63.0] | 1.0 [-3.0, 5.0] |

Both EX differences have CIs that include 0: no significant accuracy change from conversion and
quantization on this sample, although Q4_K_M changes the SQL text of about half the prompts
(Q8_0 a quarter). `chat` and `raw` produce the same 100 SQL strings for Q4_K_M, so the Modelfile
template matches the HF chat template. With 100 items only differences of a few points are
detectable.

## 3. Fine-tuning vs RAG vs prompting (T14)

**Short answer:** for a 0.5B model that writes SQL directly, fine-tuning beats prompting. Inside
Quarry's agent the same fine-tuned model is unusable as it is: it never reaches the SQL step. For
the base model, neither the repair loop nor schema retrieval shows a significant gain.

Every number below is quoted from the generated tables in section 2 or the files named; one
training seed (42) per fine-tuned run, one repetition per Quarry run.

- **Prompting** (main comparison, "Prompting: few-shot vs zero-shot", Whetstone harness, 113
  paired items, few-shot over seeds 1-3): +6.5 pp [+2.7, +10.9], significant at 95%. By eval set,
  Quarry gold gains +6.7 pp [+2.3, +12.0] (100 items, significant), while Quarry adapted (+5.1 pp
  [+0.0, +12.8], 13 items) and Spider dev (+1.7 pp [-0.6, +4.0], 1034 items) show **no significant
  difference**.
- **Fine-tuning vs prompting** (main comparison, Whetstone harness, 113 paired items): fine-tuned
  `lora-qwen05b` vs base zero-shot +18.6 pp [+11.5, +27.4] and vs base few-shot +12.1 pp [+6.2,
  +19.5], both significant at 95%. EX goes from 15.0% [8.8, 22.1] (zero-shot) and 21.5% [15.0,
  29.2] (few-shot) to 33.6% [24.8, 43.4]; valid SQL from 41.6% to 76.1% [68.1, 83.2]. On Spider dev
  (unseen databases) LoRA vs zero-shot is +13.6 pp [+10.5, +16.3] and QLoRA vs zero-shot +10.9 pp
  [+7.8, +13.6] (1034 items, both significant). On Quarry adapted (13 items) both adapters show
  +23.1 pp [+0.0, +46.2]: **not significant**.
- **LoRA vs QLoRA**: on Quarry gold 35.0% [26.0, 46.0] vs 34.0% [25.0, 44.0], on Spider dev 57.6%
  [54.4, 60.7] vs 54.9% [51.8, 57.9]. No paired LoRA-vs-QLoRA test is generated, so no difference
  is claimed. From the training table: QLoRA peaked at 1.74 GB of GPU memory vs 7.97 GB for LoRA,
  and took 38.0 vs 20.9 min on a T4 (497 steps each).
- **Retrieval + repair, base model** (Quarry harness, 113 paired items): the full agent reaches
  20.4% [13.3, 28.3]. The repair loop (-0.9 pp [-2.7, +0.0]), schema retrieval (+3.5 pp [-2.7,
  +9.7]) and Quarry's few-shot demos (+2.7 pp [-2.7, +8.8]) show **no significant difference**.
  Quarry's report gives a repair success of 0.0% for every variant with repairs
  (`results/quarry/qwen05b-base/ablations.md`).
- **Fine-tuning inside the agent** (Quarry harness, 113 paired items): `whetstone-sql` scores 0.0%
  in all four variants, against 20.4% for the base model in `baseline` (-20.4 pp [-27.4, -13.3],
  significant at 95%). **This is not an SQL-accuracy result.** All 113 items stop at the agent's
  first step, a triage prompt that returns JSON (`needs_clarification`): the model marks every
  question as unanswerable, so it never writes SQL, and retrieval, repair and few-shot examples
  never run. It returned valid JSON; the wrong part is the decision. On the 9 items where the base
  model also stops there, both models read the same number of input tokens, so the prompt and
  template are the same. The model was trained only to reply with bare SQL, and the result is
  consistent with losing the triage task, but no experiment here isolates the cause.
- **Gap to hosted models** (Quarry harness, 113 paired items): -68.1 pp [-76.1, -59.3] vs Gemini
  `gemini-3.5-flash-lite` and -71.7 pp [-79.6, -63.7] vs Groq `gpt-oss-120b`, both significant.
  The same triage failure explains all of it, so it does not measure the gap in SQL quality.
- **Cost**: base zero-shot 0.38 s/item, few-shot 0.51 s/item, fine-tuned 0.68 s/item (batched
  generation on a T4, Whetstone harness); fine-tuning adds 20.9 min of T4 training for LoRA.

Caveats: one training seed, so seed variance of the fine-tuned runs is not measured; `q034` is an
in-template eval item for the fine-tuned model (leakage audit); Quarry's eval set runs on the
training database by design, so Spider dev is the only unseen-database measure.

How each part of the question is answered, and by which measurement:

1. **Prompting** (zero-shot vs few-shot, same base model): Whetstone harness, "Prompting: few-shot
   vs zero-shot".
2. **Fine-tuning vs prompting**: Whetstone harness, "fine-tuned vs base zero-shot" and "fine-tuned
   vs base few-shot" (the fine-tuned model is prompted in its training format, zero-shot).
3. **Retrieval + repair (RAG-style agent)**: Quarry harness only. Its contribution is the repair
   loop (`baseline` vs `no_repair`) and schema retrieval (`baseline` vs `no_retrieval`) for each
   model; there is no paired test of a Quarry row against a Whetstone row (different prompts,
   schema input and validator).
4. **Fine-tuning inside the agent**: Quarry harness, "Fine-tuning inside Quarry (`baseline`)".
   Read the stage findings first: if the fine-tuned model's misses are mostly
   `needs_clarification`, `understand_json` or `sql_json`, it failed Quarry's agent protocol (it was trained
   on bare SQL), which is an integration gap, not an SQL-accuracy result.
5. **Cost of each option**: latency, tokens, training GPU time, serving footprint and complexity
   columns; latency is comparable only within one harness.
6. **Gap to hosted models**: Quarry harness, "Gap to a hosted model (`baseline`)": the
   fine-tuned model inside Quarry's agent vs Quarry's own Groq and Gemini runs on the same items
   (reference rows, `results/quarry/REFERENCE.md`). Same agent and embedder, but an earlier
   Quarry commit and API latency, so only EX is compared.

Rules for the final wording: a gap whose CI includes 0 is written as "no significant difference",
never as a win; seeds and the number of paired items are quoted with each gap; known confounds
are restated (base GGUF quantized by Qwen, not by our llama.cpp pin; Whetstone prompts omit the
`evidence` hint on 6 adapted items; one repetition per Quarry run).

## 4. Failure analysis

How failures are analysed (`whetstone.analysis`, rules in docs/EVALUATION.md, "Error analysis"):

- **Failure taxonomy**: every failed item gets a primary label from its predicted vs gold SQL
  (sqlglot AST diff) and the execution error: missing, syntax_error, hallucinated_schema,
  wrong_join, aggregation, date_logic, filter, projection, ordering_limit, execution_error, other.
  Labels are heuristics that name a difference, not a proven cause; per-item labels are kept in
  `results/analysis/taxonomy.json` for manual review. Produced by RUNBOOK 3.4. Results
  ("Failure taxonomy" table): on Quarry gold, `hallucinated_schema` is the largest label of the
  base model (37 of 83 failures zero-shot, 45%; 97 of 229 few-shot, 42%) and drops to 11 of 65
  (17%) for LoRA and 13 of 66 (20%) for QLoRA, whose failures are mostly semantic: LoRA
  `wrong_join` 31%, `aggregation` 23%, `filter` 14%. `syntax_error` stays at 4-5 items per 100 for
  every system and `execution_error` at 0. On Spider dev, `hallucinated_schema` remains the
  largest label for every system (67% zero-shot, 56% few-shot, 58% LoRA, 59% QLoRA), while LoRA's
  failures fall from 579 to 438 of 1034. Quarry adapted has 13 items, too few to read shares.
- **Agent stage of each miss** (Quarry runs): the stage that lost the item
  (`whetstone.assay_export.stage`), in the "Inside Quarry" grid. It separates SQL errors from
  failures of Quarry's JSON protocol. RUNBOOK 3.6. Results (`baseline`): the base model loses 46
  of its 90 misses to blocked or failing SQL, 28 to wrong results, 9 at triage and 7 to invalid
  JSON. The fine-tuned model loses all 113 at triage, in every variant.
- **Overfitting**: eval-loss curve rule (final eval loss >= 5% above its minimum while train
  loss keeps falling). RUNBOOK 3.4. Both runs are `still_improving` ("Overfitting diagnosis"
  table): the lowest eval loss is the last of 5 eval points (step 497; LoRA 0.1887, QLoRA
  0.1973), with a final eval - train gap of 0.0826 and 0.0906. No sign of overfitting within the
  training budget; whether longer training would help is not measured. In the sweeps (3 eval points
  per run) the rule flags all 6 runs with the fewest records: 1000 mixed records and domain only
  (405), in all three seeds. The other 21 are `still_improving` (18) or `plateau` (3). The eval loss
  is Spider's, so for domain only it shows the loss of fit to Spider, not to Quarry's questions.
- **Catastrophic forgetting**: 40 general questions (`data/general_check.json`), adapter vs base,
  paired bootstrap. With 40 items only large drops are detectable: a CI that includes 0 means "no
  evidence of forgetting", not "no forgetting". RUNBOOK 3.4. Results ("Catastrophic-forgetting
  check" table): base 70.0% [55.0, 82.5], LoRA 67.5% (difference -2.5 pp [-12.5, 7.5]), QLoRA
  60.0% (-10.0 pp [-22.5, 0.0]). Neither difference is significant: no evidence of forgetting
  for either adapter. QLoRA's interval ends exactly at 0, so a real drop of that size cannot be
  ruled out with 40 items. This check did not predict the triage failure inside Quarry (section 3):
  40 general questions do not test following a new system prompt. Every reply marked wrong (17 questions with at least one miss) was read
  by hand and is wrong (e.g. "Sydney" for Canberra), so the lenient matching did not hide errors.
- **Leakage audit**: the only committed result. Quarry's 405 training records vs its 113 eval
  items: 0 exact or fuzzy question matches, 0 exact SQL matches, 1 SQL-skeleton overlap (`q034`,
  the same template as training items with other dates; informational, not a leak by the rules,
  but `q034` is in-template for the fine-tuned model). The shared database is expected by design
  (docs/DATA.md). Spider audit (RUNBOOK 3.4; 8219 training-split records vs 1034 dev items): 0
  exact or fuzzy question matches and no shared database, but 6 exact SQL matches (dev ids 187,
  188, 259, 260, 509, 510), so the rule's verdict is `leak_found`. They are three paraphrase pairs
  whose base-model prediction, which matches the gold result, is a one-table
  `SELECT COUNT(*) FROM <table>` (`airlines`, `employee`, `Courses`): the same generic query text
  on a training database with a table of the same name, not a leaked question or database. They
  can affect at most 6 of 1034 Spider dev items (0.6%); Quarry's eval set is not involved.

What the committed files already show (generated "By difficulty" and "Execution accuracy" tables):

- **Difficulty** (Quarry gold, Quarry's labels; easy n=36, medium n=38, hard n=26): base
  zero-shot 41.7% / 5.3% / 0.0%, few-shot 61.1% / 4.4% / 0.0%, LoRA 75.0% / 18.4% / 3.8%, QLoRA
  75.0% / 18.4% / 0.0%. Hard items stay at 0.0-3.8% EX for every system, and the medium CIs of
  the adapters ([7.9, 31.6]) are wide: the gains in section 3 come from easy and medium questions.
- **Invalid SQL**: on the 113 Quarry items, valid SQL rises from 41.6% [32.7, 50.4] (base
  zero-shot) to 76.1% [68.1, 83.2] (LoRA), yet LoRA's EX is 33.6%: most of its valid queries
  still return a wrong result. The taxonomy above shows those wrong results are mostly semantic
  (`wrong_join`, `aggregation`, `filter`), not schema or syntax errors.

Answered so far: on Quarry, fine-tuning moves failures from `hallucinated_schema` to semantic
labels (`wrong_join`, `aggregation`, `filter`); on Spider dev's unseen databases, schema
hallucination stays the main failure. Inside Quarry, the base model's repairs rescued no item
(repair success 0.0%), and the fine-tuned model never produced SQL to repair.

## 5. Limitations

- **Sweeps**: one factor at a time, so interactions (e.g. rank with learning rate) are not
  measured; 250 steps, three seeds, 10 uncorrected comparisons, and the best rank and learning rate
  are at the edge of the values tried. The published model does not use them.
- **Small data**: 405 domain records from 40 templates, plus Spider train. Template coverage
  bounds what the model sees on Quarry's schema; `q034` is one known in-template eval item.
- **Small eval sets**: 113 Quarry items give wide bootstrap CIs; small differences will not be
  significant, and "not significant" is not "equal".
- **In-domain eval**: Quarry's eval set runs on the training database (by design). It measures
  adaptation to unseen questions on a known schema; generalization to unseen databases is Spider
  dev only.
- **Few seeds**: one training seed for the main runs (seed 42), three per sweep point, one
  repetition per Quarry run; seed variance of the main fine-tuned run is not measured.
- **Free GPUs**: T4-class, 16 GB, session limits (RUNBOOK, "Free-tier limits"): 0.5B model, 1024
  tokens, one epoch, fp16, short sweeps of 250 steps, untuned DPO learning rate. Larger models
  and longer schedules are out of scope.
- **Two harnesses**: Whetstone and Quarry differ in prompts, schema input and validity checks, so
  their rows are never tested against each other; latency is measured on different hardware.
- **Cloud-only inference**: no model runs on the maintainer's machine (as in Quarry and Assay).
  Quarry runs use the hash embedder (`fake-hash-v1`), so only BM25 ranks tables for every model,
  and latency is measured on a cloud GPU VM, not on a laptop CPU.
- **Known confounds**: the base GGUF is quantized by Qwen, the fine-tuned one by our llama.cpp
  pin; Whetstone prompts omit the `evidence` hint on 6 adapted items; Whetstone counts no tokens.
- **Fine-tuned SQL inside Quarry is not measured**: the triage step rejects every question, so the
  Quarry rows say nothing about how good its SQL would be with Quarry's prompts. The bootstrap CI
  [0.0, 0.0] of a 0 of 113 result is degenerate and understates the uncertainty.
- **Heuristic labels**: failure labels and the forgetting check are rule-based and can mislabel
  equivalent or partially correct answers.
- **Dialects**: training mixes SQLite (Spider) and PostgreSQL (Quarry); no other
  dialects are evaluated.

## 6. Reproducibility

- **Environment**: Python 3.12, `uv sync` from the committed `uv.lock`; CPU tests with
  `uv run pytest` (tiny random models, no GPU, no downloads of real weights).
- **GPU runs**: docs/RUNBOOK.md, one section per stage: 3.1 baselines, 3.2 LoRA/QLoRA, 3.3
  sweeps, 3.4 error analysis and checks, 3.5 export/GGUF/parity/Hub, 3.6 Quarry and Assay, 3.7
  demo, 3.8 DPO. Every run is resumable from checkpoints (RUNBOOK 6) and configs are validated
  by Pydantic (unknown keys are errors).
- **Determinism**: seeds in the configs and CLI flags; bootstrap with a private RNG (seed 0);
  greedy decoding for zero-shot and Quarry runs; Quarry's demo DB is generated deterministically.
- **Provenance**: every result JSON is written by `whetstone.metadata.write_result` with the git
  SHA, dirty flag, config hash, seed, Python/platform and library versions. Result files are
  never edited by hand.
- **Regenerating this report**: commit the `results/` files from the runs, then
  `uv run python -m whetstone.report` (CPU) rewrites `docs/figures/` and the generated blocks of
  this file and README.md.
- **Artifacts**: weights are never committed; the adapter, GGUF files and model card go to the
  Hugging Face Hub (RUNBOOK 3.5), the demo to a Space (RUNBOOK 3.7,
  not deployed yet).

## 7. Traceability: every number and its file

Numbers in this report come only from the files below. Configuration values (ranks, learning
rates, seeds, steps) are quoted from the config files named in section 1.

| Result | Source file(s) | Produced by | Committed |
|---|---|---|---|
| Leakage audit, Quarry (405 records, 113 items, 1 skeleton overlap) | `results/analysis/leakage_quarry.json` | `whetstone.analysis leakage` | yes |
| Quarry eval set size (113 items) | `data/external/quarry/text_to_sql_{gold,adapted}.json` | copied from Quarry | yes |
| Baselines EX / valid SQL, paired differences | `results/baselines/*.json` | RUNBOOK 3.1 | yes |
| LoRA / QLoRA EX, training runs, loss curves | `results/train/<run>/` | RUNBOOK 3.2 | yes |
| Sweeps (27 runs) | `results/sweeps/t10/` | RUNBOOK 3.3 (`notebooks/colab_sweeps.ipynb`) | yes |
| Taxonomy, overfitting, forgetting, Spider leakage | `results/analysis/*.json` | RUNBOOK 3.4 | yes |
| GGUF parity (`lora-qwen05b`, Q8_0 and Q4_K_M, 100 Spider dev items) | `results/export/lora-qwen05b/parity_*.json` | RUNBOOK 3.5 | yes |
| Reference runs inside Quarry: Groq `openai/gpt-oss-120b`, Gemini `gemini-3.5-flash-lite` (113 items each) | `results/quarry/{groq-gpt-oss-120b,gemini-3.5-flash-lite}/baseline/`, `results/assay/assay_results_{groq-gpt-oss-120b,gemini-3.5-flash-lite}.json` | Quarry's own harness (its T22), copied unchanged (`results/quarry/REFERENCE.md`) | yes |
| Quarry runs of the base and fine-tuned model, grid, Assay comparisons | `results/quarry/{qwen05b-base,whetstone-sql}*/`, `results/assay/` | RUNBOOK 3.6 (`notebooks/colab_quarry.ipynb`) | yes |
| DPO vs SFT | `results/train/dpo-qwen05b/` | RUNBOOK 3.8 | no |

When a row changes to "yes", re-run `uv run python -m whetstone.report`, update the status note
at the top, and write the prose of sections 3 and 4 from the generated tables only.
