# Ablations

- Model: `ollama` / `qwen05b-base-quarry` · embedder `fake-hash-v1`
- Datasets: text_to_sql_gold.json, text_to_sql_adapted.json (113 items)
- Deltas are against `baseline` · generated 2026-12-23T17:06:47+00:00

| Variant | Exec. accuracy | Δ acc. | Valid SQL | Repair success | Blocked | Schema recall | Input tok / item | Δ input tok | Output tok / item | Cost (USD) | Latency p50 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 20.4% | +0.0 pp | 45.1% | 0.0% | 3.5% | 95.1% | 1712 | +0.0% | 286 | 0.0000 | 1442 |
| `no_retrieval` | 16.8% | -3.5 pp | 31.9% | 0.0% | 6.2% | 100.0% | 2517 | +47.0% | 328 | 0.0000 | 1696 |
| `no_repair` | 21.2% | +0.9 pp | 45.1% | — | 2.7% | 95.1% | 937 | -45.3% | 175 | 0.0000 | 819 |
| `few_shot` | 23.0% | +2.7 pp | 54.0% | 0.0% | 1.8% | 95.1% | 1984 | +15.9% | 272 | 0.0000 | 1154 |

Variants:

- `baseline`: hybrid retrieval, up to 3 repairs, zero-shot.
- `no_retrieval`: full schema in every prompt.
- `no_repair`: first rejected or failing SQL ends the run.
- `few_shot`: 3 demo-DB examples in the prompt.
