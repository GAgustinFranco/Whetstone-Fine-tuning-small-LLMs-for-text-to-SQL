### Main comparison (T14): prompting vs retrieval + repair vs fine-tuning

Quarry's eval items (gold + adapted). EX and valid SQL: mean over seeds or repetitions, percentile bootstrap CI over items. Each row is scored by its own harness; compare rows only within one harness (docs/EVALUATION.md, "Main comparison").

| System | Harness | Items | Seeds / reps | EX % [CI] | Valid SQL % [CI] | Latency | Tokens / item | GPU cost | Serving footprint | Complexity |
|---|---|---|---|---|---|---|---|---|---|---|
| Base, zero-shot | Whetstone | 113 | 1 | 15.0 [8.8, 22.1] | 41.6 [32.7, 50.4] | 0.38 s/item (batched) | not measured | none | transformers, unquantized (Qwen/Qwen2.5-Coder-0.5B-Instruct) | lowest: one prompt template |
| Base, few-shot (3 demos) | Whetstone | 113 | 3 | 21.5 [15.0, 29.2] | 50.7 [43.4, 58.7] | 0.51 s/item (batched) | not measured | none | transformers, unquantized (Qwen/Qwen2.5-Coder-0.5B-Instruct) | low: + demo pool and leakage filter |
| Base + Quarry agent (retrieval + repair) | Quarry | 113 | 1 | 20.4 [13.3, 28.3] | 45.1 [36.3, 54.9] | p50 1442 / p95 8546 ms per question (agent) | 1998 (API $0.0000 total) | none | ollama `qwen05b-base-quarry` + embedder `fake-hash-v1`, PostgreSQL | high: Quarry agent (retriever + embedder, JSON protocol, validator, repair loop) |
| Fine-tuned `lora-qwen05b`, zero-shot | Whetstone | 113 | 1 | 33.6 [24.8, 43.4] | 76.1 [68.1, 83.2] | 0.68 s/item (batched) | not measured | training: 20.9 min on Tesla T4 peak 7.97 GB (`lora-qwen05b`) | transformers, unquantized (outputs/lora-qwen05b/adapter) | medium: data pipeline, GPU training, adapter/GGUF export |
| Fine-tuned + Quarry agent (retrieval + repair) | Quarry | 113 | 1 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | p50 348 / p95 594 ms per question (agent) | 402 (API $0.0000 total) | training: 20.9 min on Tesla T4 peak 7.97 GB (`lora-qwen05b`) | ollama `whetstone-sql-quarry` + embedder `fake-hash-v1`, PostgreSQL | highest: training pipeline + Quarry agent |

![Main comparison by harness](comparison.png)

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

![Execution accuracy with CIs](accuracy.png)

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

![Execution accuracy by difficulty](by_difficulty.png)

**Training runs** (from `train_metrics.json`).

| Run | Method | Steps | Runtime (min) | Peak GPU mem (GB) | GPU | Final train loss | Best eval loss |
|---|---|---|---|---|---|---|---|
| lora-qwen05b | lora | 497 | 20.9 | 7.97 | Tesla T4 | 0.1060 | 0.1887 (step 497) |
| qlora-qwen05b | qlora | 497 | 38.0 | 1.74 | Tesla T4 | 0.1067 | 0.1973 (step 497) |

![Training and eval loss curves](training_curves.png)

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

![Sweep t10](sweep_t10.png)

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

![Failure taxonomy](error_taxonomy.png)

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
