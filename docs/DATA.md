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
| Quarry schema, data generator + eval set | maintainer's own project; `text_to_sql_adapted.json` CC BY-SA 4.0 (Spider/BIRD patterns, attribution in Quarry's `evals/README.md`) | Quarry repo | **used** | Copied unchanged into `data/external/quarry/` (see below). The eval set is never trained on: disjointness check and evaluation only. |

## Training libraries (T08)

Checked on PyPI on 2026-12-16; versions are pinned in `uv.lock`.

| Library | Version | License | Notes |
|---|---|---|---|
| peft | 0.22.0 | Apache-2.0 | LoRA adapters, `prepare_model_for_kbit_training` |
| trl | 1.20.0 | Apache-2.0 | `SFTTrainer`, and `DPOTrainer` for T16 (license re-checked in the installed wheel metadata on 2026-12-17); pulls in accelerate (Apache-2.0) |
| datasets | 5.2.0 | Apache-2.0 | in-memory `Dataset` for the trainer |
| bitsandbytes | 0.51.0 | MIT | QLoRA 4-bit only; installed on Linux only, never used by CPU tests |

Reporting (T09): matplotlib 3.11.2, Matplotlib License (PSF-based, permissive; checked on PyPI
on 2026-12-16). Figures only, Agg backend; pulls in pillow, numpy, kiwisolver and friends.

Error analysis (T11): sqlglot 30.41.0, MIT (checked on PyPI on 2026-12-17), SQL parsing only.
`data/general_check.json` (forgetting check) is authored for this project: 40 short questions
with factual answers, no third-party source, released with the repository.

Export and serving (T12), checked on GitHub/PyPI on 2026-12-17. None is a project dependency
(nothing added to `pyproject.toml`); they run on the GPU VM or the maintainer's machine only.

| Tool | Version | License | Use |
|---|---|---|---|
| llama.cpp (`convert_hf_to_gguf.py`, `llama-quantize`) | tag `v1.2.0` (2026-12-16) | MIT | HF -> GGUF f16, Q8_0, Q4_K_M; cloned at the pinned tag |
| gguf-py (`gguf`, inside llama.cpp) | 0.19.0 | MIT | GGUF writer used by the converter, in its own venv |
| Ollama | v0.40.23 (latest on 2026-12-17) | MIT | serves the GGUF (parity check, local use, Quarry) |
| [Qwen2.5-Coder-0.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF) | `qwen2.5-coder-0.5b-instruct-q4_k_m.gguf` | Apache-2.0 (Hub metadata + LICENSE file, checked 2026-12-17) | T13 only: the base model in Ollama for Quarry's harness; downloaded on the GPU VM (RUNBOOK 3.6), never redistributed |

The GGUF files are the merged model, so they contain the base model's weights: they are
published with the adapter's CC BY-SA 4.0 terms plus a copy of Qwen's Apache-2.0 LICENSE
(`gguf/LICENSE-Qwen2.5-Coder-0.5B-Instruct` in the Hub repo), which Apache-2.0 section 4(a)
requires when redistributing the weights.

Demo (T15), checked on PyPI on 2026-12-17: Gradio 6.34.0 (Apache-2.0; project dependency, pinned
in `uv.lock` and as the Space's `sdk_version`) and `spaces` 0.53.0 (Apache-2.0; Space-only,
listed in `space/requirements.txt`, not a project dependency). The Space pins torch 2.13.0, the
newest version ZeroGPU lists (checked 2026-12-23), not the 2.15.0 of `uv.lock`. The Space bundles only Whetstone
code, `examples.json` (questions and gold SQL from Quarry's eval set, model outputs and metrics
from our evaluation files) and loads the base model (Apache-2.0) and the adapter (CC BY-SA 4.0)
from the Hub at startup; it is released under CC BY-SA 4.0. The repository itself has no LICENSE
file yet: the Space's `license` field covers the bundled data and adapter terms.

## Chosen combination and adapter license

Qwen2.5-Coder-0.5B-Instruct (Apache-2.0) fine-tuned on Spider train (CC BY-SA 4.0) plus our own
Quarry-domain synthetic data (T04). Publishing the LoRA adapter is allowed by both licenses.
Because it is unsettled whether trained weights are an "adaptation" of the data under CC BY-SA,
the adapter is released conservatively under **CC BY-SA 4.0** with attribution to Spider (Yu et
al., 2018) and a pointer to the Apache-2.0 base model. The model card (`whetstone.model_card`,
T12) repeats this.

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

`schema_from_sqlite` builds this from a SQLite file (Spider); `whetstone.quarry_db.introspect_schema`
builds it from PostgreSQL catalogs (Quarry; only the 7 tables Quarry's agent may read).

## Quarry domain data (T04)

Files in `data/external/quarry/`, copied unchanged from the Quarry repo at commit `f0f06df`
(`apps/api/src/quarry_api/analytics/{schema.sql,generate.py}`,
`apps/api/evals/{text_to_sql_gold.json,text_to_sql_adapted.json}`). `generate.py` is Quarry's
deterministic, standard-library-only data generator (`SEED = 42`), so the seeded DB is identical
in both projects (fingerprint `c725ba0d...`, printed by the seed command).

```bash
docker compose up -d                                   # demo DB (POSTGRES_PORT if 5433 is taken)
uv run python -m whetstone.quarry_db [--db-url URL]    # schema + data, one transaction
uv run python -m whetstone.quarry_domain [--db-url URL] # -> data/processed/quarry/ (git-ignored)
```

- **Templates** (`whetstone.quarry_domain.TEMPLATES`): 40 question/SQL templates (14 easy,
  14 medium, 12 hard) with Quarry's difficulty and category definitions. Slot values come only
  from Quarry's files (`generate.py` constants, `schema.sql` CHECK lists, data date range);
  thresholds and N are generation parameters. Revenue follows Quarry's definition.
- **Validation**: every SQL runs on the demo DB in a read-only UTC session; an error stops the run
  (template bug), empty results are dropped. Then the same number of items per difficulty.
- **Disjointness**: a candidate is dropped if its question matches a Quarry eval question exactly
  or fuzzily (word-set Jaccard >= 0.8, `whetstone.contamination`) or its SQL equals an eval SQL
  (whitespace/case-normalized). `tests/test_quarry_domain.py` checks every candidate.
- **Paraphrasing** (optional, `quarry.paraphrase_model`): one rewrite per item from a local Ollama
  model, kept only if it keeps every slot value and passes the same disjointness check.
- **Caveat**: Quarry's eval set runs on this same database. Results on it measure in-domain
  adaptation to unseen questions, not generalization to unseen databases (that is Spider dev).

Run on 2026-12-16 (`data/processed/quarry/stats.json`, no paraphrasing): 616 candidates,
0 removed as contaminated, 616/616 executed without error, 27 empty results dropped,
405 kept = 135 easy / 135 medium / 135 hard (hard is the smallest pool), 542-740 tokens per
record under the Qwen2.5-Coder chat template.

Leakage audit (T11, `results/analysis/leakage_quarry.json`, run locally on 2026-12-17 on the
files above): 405 training records vs 113 eval items (gold + adapted): 0 question exact, 0
question fuzzy, 0 SQL exact; shared database `quarry_ecommerce` by design; 1 SQL-skeleton
overlap (`q034`: orders per channel in a date range, the same template as training items with
other periods). Not a leak by the rules above, but `q034` is in-template for the model.

## Preference pairs (T16)

`uv run python -m whetstone.preference pairs` (RUNBOOK 3.8) writes git-ignored files to
`data/processed/preference/`: `<split>_candidates.jsonl` (sampled SQL and its execution status),
`<split>_pairs.jsonl` (prompt, chosen, rejected) and `<split>_stats.json`.

- **Sources**: only the training records above (Spider train split, held-out Spider training DBs
  for `val`, T04 Quarry-domain data) and their own databases. Candidates are generated by the
  T08 SFT adapter (Qwen2.5-Coder-0.5B-Instruct, Apache-2.0), so the pairs inherit the Spider
  license (CC BY-SA 4.0) and Quarry's data terms like the SFT data; they are not redistributed.
- **Contamination**: every prompt is checked against Spider dev/test (questions and databases)
  and Quarry's eval questions (exact and fuzzy, `whetstone.contamination`); any hit stops the run.
  The same caveat as T04 applies: the Quarry-domain DB is also the DB of Quarry's eval set.
- **Labels** come from execution only: a candidate is correct when `whetstone.evaluate`'s
  comparison says its result equals the gold result. No human or model judge.
