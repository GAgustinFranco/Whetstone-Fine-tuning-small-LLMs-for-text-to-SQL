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

**Findings** (generated from the tables above).

- Rows from the Whetstone harness and rows from the Quarry harness are different measurements (prompt, schema input, validator; docs/EVALUATION.md): no row of one is compared with a row of the other, and latency units differ (batched generation vs end-to-end agent).

**Inside Quarry: models x agent variants** (Quarry's harness; misses by the agent stage that lost them, `whetstone.assay_export.stage`).

| Model | Variant | Items | EX % [CI] | Valid SQL % [CI] | Wrong result | JSON protocol | Blocked / failed | Other misses | Latency | Tokens / item |
|---|---|---|---|---|---|---|---|---|---|---|
| gemini-3.5-flash-lite | baseline | 113 | 68.1 [59.3, 77.0] | 99.1 [96.5, 100.0] | 35 | 0 | 1 | 0 | p50 18053 / p95 24884 ms per question (agent) | 1501 (API $0.0000 total) |
| groq-gpt-oss-120b | baseline | 113 | 71.7 [63.7, 79.6] | 94.7 [90.3, 98.2] | 26 | 0 | 0 | 6 | p50 12948 / p95 19510 ms per question (agent) | 2071 (API $0.0000 total) |

### Error analysis and checks (T11)

**Leakage audit** (eval items with a training match; skeleton = same SQL template with other literals, informational).

| Audit | Train records | Eval items | Question exact | Question fuzzy | SQL exact | SQL skeleton | Shared DBs | Verdict |
|---|---|---|---|---|---|---|---|---|
| quarry | 405 | 113 | 0 | 0 | 0 | 1 | quarry_ecommerce (by design) | clean |
