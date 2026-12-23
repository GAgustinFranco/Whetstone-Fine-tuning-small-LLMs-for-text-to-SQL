# Ablations

- Model: `ollama` / `whetstone-sql-quarry` · embedder `fake-hash-v1`
- Datasets: text_to_sql_gold.json, text_to_sql_adapted.json (113 items)
- Deltas are against `baseline` · generated 2026-12-23T16:48:45+00:00

| Variant | Exec. accuracy | Δ acc. | Valid SQL | Repair success | Blocked | Schema recall | Input tok / item | Δ input tok | Output tok / item | Cost (USD) | Latency p50 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 0.0% | +0.0 pp | 0.0% | — | 0.0% | — | 352 | +0.0% | 50 | 0.0000 | 348 |
| `no_retrieval` | 0.0% | +0.0 pp | 0.0% | — | 0.0% | — | 352 | +0.0% | 50 | 0.0000 | 348 |
| `no_repair` | 0.0% | +0.0 pp | 0.0% | — | 0.0% | — | 352 | +0.0% | 50 | 0.0000 | 354 |
| `few_shot` | 0.0% | +0.0 pp | 0.0% | — | 0.0% | — | 352 | +0.0% | 50 | 0.0000 | 354 |

Variants:

- `baseline`: hybrid retrieval, up to 3 repairs, zero-shot.
- `no_retrieval`: full schema in every prompt.
- `no_repair`: first rejected or failing SQL ends the run.
- `few_shot`: 3 demo-DB examples in the prompt.
