# Execution accuracy

- Model: `fake` / `fake-llm-v1 (oracle)`
- Datasets: text_to_sql_gold.json, text_to_sql_adapted.json (113 items)
- Max repairs: 3 · generated 2026-12-23T16:41:58+00:00

| Difficulty | Items | Exec. accuracy | Valid SQL | Repair success | Blocked | Latency p50 / p95 (ms) | Tokens / item | Cost (USD) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| easy | 38 | 100.0% | 100.0% | — | 0.0% | 34 / 56 | 605 | 0.0000 |
| medium | 44 | 100.0% | 100.0% | — | 0.0% | 68 / 91 | 672 | 0.0000 |
| hard | 31 | 100.0% | 100.0% | — | 0.0% | 47 / 84 | 721 | 0.0000 |
| **all** | 113 | 100.0% | 100.0% | — | 0.0% | 48 / 87 | 663 | 0.0000 |

Outcomes: answered: 113.

## Misses (0)

None.
