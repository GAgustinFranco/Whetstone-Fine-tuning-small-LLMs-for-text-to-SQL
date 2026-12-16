# Data sources and licenses

Licenses were checked on the official pages listed below on **2026-12-16**. Re-check before any
release (T12 model card) and update the date. Status: **used** = approved for this project,
**excluded** = not used, **pending** = unclear, escalated to the maintainer, not used until decided.

## Base models

| Model | License | Link | Status | Notes |
|---|---|---|---|---|
| Qwen2.5-Coder-0.5B-Instruct | Apache-2.0 (LICENSE file checked) | [HF](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct) | **used** (default) | 0.49B params; fits a free T4 easily. |
| Qwen2.5-Coder-1.5B-Instruct | Apache-2.0 | [HF](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct) | **used** (scale-up option) | 1.54B params; same tokenizer/chat template. |
| Qwen2.5-Coder-3B-Instruct | `qwen-research` (custom) | [HF](https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct) | excluded | Not Apache like its siblings; terms restrict use. |
| Qwen3-1.7B | Apache-2.0 | [HF](https://huggingface.co/Qwen/Qwen3-1.7B) | excluded (for now) | General model with thinking mode; not code-tuned. |
| SmolLM2-1.7B-Instruct | Apache-2.0 | [HF](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct) | excluded (for now) | Not code-tuned. |
| Llama-3.2-1B-Instruct | Llama 3.2 Community License | [HF](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct) | excluded | Gated; naming ("Llama" prefix) and AUP obligations on derivatives. |

## Datasets

| Dataset | License | Link | Status | Notes |
|---|---|---|---|---|
| Spider 1.0 | CC BY-SA 4.0 | [site](https://yale-lily.github.io/spider), [HF](https://huggingface.co/datasets/xlangai/spider) | **used** | 200 SQLite DBs, 10,181 questions. Train on `train_spider.json` (+ `train_others.json`); `dev.json` / `test.json` and their DBs are evaluation-only. |
| BIRD | CC BY-SA 4.0 (since 2024-04-27) plus "research and healthy application only" wording | [site](https://bird-bench.github.io/) | pending | Wording conflicts with the plain CC license; train.zip is ~8.9 GB (too big for the zero-spend setup). |
| b-mc2/sql-create-context | tagged CC BY-4.0 | [HF](https://huggingface.co/datasets/b-mc2/sql-create-context) | pending | Built from WikiSQL and Spider (CC BY-SA 4.0): the BY tag does not reconcile with the share-alike source. No databases, so SQL is not executable. |
| gretelai/synthetic_text_to_sql | Apache-2.0 | [HF](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql) | excluded (for now) | Synthetic, no databases (not executable); ~0.1% rows flagged for possible PII. |
| Quarry schema + eval set | maintainer's own project | Quarry repo | T04 | Copied by the maintainer into `data/external/`; eval set is used only for the contamination check and evaluation. |

## Chosen combination and adapter license

Qwen2.5-Coder-0.5B-Instruct (Apache-2.0) fine-tuned on Spider train (CC BY-SA 4.0) plus our own
Quarry-domain synthetic data (T04). Publishing the LoRA adapter is allowed by both licenses.
Because it is unsettled whether trained weights are an "adaptation" of the data under CC BY-SA,
the adapter is released conservatively under **CC BY-SA 4.0** with attribution to Spider (Yu et
al., 2018) and a pointer to the Apache-2.0 base model. The model card (T12) repeats this.

## Download

```bash
uv run python -m whetstone.download spider   # -> data/raw/spider/spider_data/ (~206 MB, git-ignored)
```

Only sources marked **used** are registered in `src/whetstone/download.py`.

## Schema serialization (prompt format)

All stages render schemas with `whetstone.schema.serialize_schema`: one `CREATE TABLE` per table,
in declaration order, upper-cased types, `PRIMARY KEY` / `FOREIGN KEY` as table constraints,
identifiers quoted only when needed, tables separated by a blank line. Example:

```sql
CREATE TABLE orders (
  order_id INT,
  customer_id INT,
  PRIMARY KEY (order_id),
  FOREIGN KEY (customer_id) REFERENCES customers (id)
);
```

`schema_from_sqlite` builds this from a SQLite file (Spider); a PostgreSQL reader is added with
the Quarry data (T04).
