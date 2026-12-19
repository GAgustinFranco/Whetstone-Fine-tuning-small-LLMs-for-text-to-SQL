### Main comparison (T14): prompting vs retrieval + repair vs fine-tuning

Quarry's eval items (gold + adapted). EX and valid SQL: mean over seeds or repetitions, percentile bootstrap CI over items. Each row is scored by its own harness; compare rows only within one harness (docs/EVALUATION.md, "Main comparison").

| System | Harness | Items | Seeds / reps | EX % [CI] | Valid SQL % [CI] | Latency | Tokens / item | GPU cost | Serving footprint | Complexity |
|---|---|---|---|---|---|---|---|---|---|---|
| Base, zero-shot | Whetstone | 113 | 1 | 15.0 [8.8, 22.1] | 41.6 [32.7, 50.4] | 0.38 s/item (batched) | not measured | none | transformers, unquantized (Qwen/Qwen2.5-Coder-0.5B-Instruct) | lowest: one prompt template |
| Base, few-shot (3 demos) | Whetstone | 113 | 3 | 21.5 [15.0, 29.2] | 50.7 [43.4, 58.7] | 0.51 s/item (batched) | not measured | none | transformers, unquantized (Qwen/Qwen2.5-Coder-0.5B-Instruct) | low: + demo pool and leakage filter |
| Base + Quarry agent (retrieval + repair) | Quarry | - | - | not run yet | - | - | - | - | none | - | high: Quarry agent (retriever + embedder, JSON protocol, validator, repair loop) |
| Fine-tuned `lora-qwen05b`, zero-shot | Whetstone | 113 | 1 | 33.6 [24.8, 43.4] | 76.1 [68.1, 83.2] | 0.68 s/item (batched) | not measured | training: 20.9 min on Tesla T4 peak 7.97 GB (`lora-qwen05b`) | transformers, unquantized (outputs/lora-qwen05b/adapter) | medium: data pipeline, GPU training, adapter/GGUF export |
| Fine-tuned + Quarry agent (retrieval + repair) | Quarry | - | - | not run yet | - | - | - | - | training: 20.9 min on Tesla T4 peak 7.97 GB (`lora-qwen05b`) | - | highest: training pipeline + Quarry agent |

Not run yet (expected files): `results/quarry/qwen05b-base/baseline/execution_accuracy.json`, `results/quarry/whetstone-sql/baseline/execution_accuracy.json`

![Main comparison by harness](comparison.png)

**Paired differences** (same harness, same items; a CI that includes 0 means the gap is not significant).

| Question | Harness | Paired items | Δ EX pp [CI] | CI level | Significant |
|---|---|---|---|---|---|
| Prompting: few-shot vs zero-shot | Whetstone | 113 | +6.5 [+2.7, +10.9] | 95% | yes |
| Fine-tuning: fine-tuned vs base zero-shot | Whetstone | 113 | +18.6 [+11.5, +27.4] | 95% | yes |
| Fine-tuning vs prompting: fine-tuned vs base few-shot | Whetstone | 113 | +12.1 [+6.2, +19.5] | 95% | yes |

**Findings** (generated from the tables above).

- Prompting: few-shot vs zero-shot (Whetstone harness, 113 paired items): +6.5 pp [+2.7, +10.9], significant at 95%.
- Fine-tuning: fine-tuned vs base zero-shot (Whetstone harness, 113 paired items): +18.6 pp [+11.5, +27.4], significant at 95%.
- Fine-tuning vs prompting: fine-tuned vs base few-shot (Whetstone harness, 113 paired items): +12.1 pp [+6.2, +19.5], significant at 95%.
- Rows from the Whetstone harness and rows from the Quarry harness are different measurements (prompt, schema input, validator; docs/EVALUATION.md): no row of one is compared with a row of the other, and latency units differ (batched generation vs end-to-end agent).

**Inside Quarry: models x agent variants** (Quarry's harness; misses by the agent stage that lost them, `whetstone.assay_export.stage`).

| Model | Variant | Items | EX % [CI] | Valid SQL % [CI] | Wrong result | JSON protocol | Blocked / failed | Other misses | Latency | Tokens / item |
|---|---|---|---|---|---|---|---|---|---|---|
| gemini-3.5-flash-lite | baseline | 113 | 68.1 [59.3, 77.0] | 99.1 [96.5, 100.0] | 35 | 0 | 1 | 0 | p50 18053 / p95 24884 ms per question (agent) | 1501 (API $0.0000 total) |
| groq-gpt-oss-120b | baseline | 113 | 71.7 [63.7, 79.6] | 94.7 [90.3, 98.2] | 26 | 0 | 0 | 6 | p50 12948 / p95 19510 ms per question (agent) | 2071 (API $0.0000 total) |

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
