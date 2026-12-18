# Evaluation harness (T05)

`whetstone.evaluate` scores predicted SQL by execution against gold SQL, on SQLite (Spider dev,
`<database-dir>/<db_id>/<db_id>.sqlite`) or PostgreSQL (Quarry's demo DB, eval sets in
`data/external/quarry/`). Usage is in the module docstring; predictions are JSONL lines
`{"id": "<item id>", "sql": "<predicted SQL>"}`, one file per seed (`--run SEED FILE`).
Spider items get their list index as id.

## Execution

- Every query runs read-only (SQLite `mode=ro`; PostgreSQL `BEGIN READ ONLY` + `ROLLBACK`) with a
  per-query timeout (`--timeout`, default 30 s). SQLite accepts one statement per query.
- Gold SQL runs once per item. A gold query that fails is reported as `gold_error` and excluded
  from every rate (`n_gold_errors` says how many).
- A prediction is fetched up to the gold row count + 1: a longer result is a `mismatch`.

## Item statuses and metrics

| status | meaning | valid SQL | correct |
|---|---|---|---|
| `match` | executes and the result equals the gold's | yes | yes |
| `mismatch` | executes, result differs (`reason` says how) | yes | no |
| `invalid_sql` | error or timeout (`reason` has the first line) | no | no |
| `missing` | no or empty prediction for this id | no | no |
| `gold_error` | gold failed; excluded | – | – |

- **Execution accuracy (EX)** = correct / scored items. **Valid-SQL rate** = valid / scored.
- Breakdowns by `difficulty` and `category` (Quarry format; Spider items are `unknown`).
- **CIs**: percentile bootstrap over items (`--bootstrap-samples` 1000, `--confidence` 0.95,
  `--bootstrap-seed` 0, private RNG so results are reproducible).
- **Multi-seed aggregate**: mean, sample std, min and max of the per-seed rates; its CI
  bootstraps items over their per-item mean across seeds. Overlapping CIs or a CI that includes
  the other model's mean means the difference is not significant at this sample size.

## Result comparison rules (same as Quarry)

Reimplemented in `whetstone.compare` from Quarry's `apps/api/evals/README.md`; edge cases are
tested in `tests/test_compare.py`.

- Column names are ignored (aliases do not matter), but the column count must equal the gold's:
  an extra column is a miss. Columns may come in another order: predicted columns are paired
  with the gold column holding the same values.
- Rows are a multiset (order-insensitive, duplicates count) unless `order_matters`; then row
  order must match too. Spider items set `order_matters` when the gold SQL has `ORDER BY`.
- Numbers (int, float, Decimal) match within 0.01 absolute or 1e-6 relative tolerance. A ratio
  and a percentage (0.25 vs 25) differ; booleans are not numbers.
- Timestamps are compared in UTC; a naive timestamp is taken as UTC and a date as midnight.
- Strings match after stripping surrounding spaces (case-sensitive); NULL matches only NULL.
- A truncated result never matches.

## Error analysis (T11, `whetstone.analysis`)

**Failure taxonomy.** Every failed item (status `mismatch`, `invalid_sql` or `missing`) gets
labels from comparing its predicted SQL with the gold SQL (sqlglot ASTs in the eval engine's
dialect; identifiers lowercased, table qualifiers and aliases ignored) and from the execution
error. Labels, in priority order (the first one that applies is the item's primary label):

| Label | Rule |
|---|---|
| missing | no prediction |
| syntax_error | sqlglot cannot parse it, or the engine reports a syntax error |
| hallucinated_schema | engine error: unknown column or table |
| wrong_join | different set of tables, or number/kinds of joins |
| aggregation | different aggregate functions (incl. DISTINCT), GROUP BY columns or HAVING count |
| date_logic | different date/time functions, intervals, temporal casts or date literals |
| filter | different WHERE columns or non-date literal values |
| projection | different number of selected expressions or their columns |
| ordering_limit | different ORDER BY expressions or LIMIT |
| execution_error | any other engine error (types, ambiguity, timeout) |
| other | none of the above (e.g. DISTINCT on the projection, NULL handling) |

These are heuristics: two queries can differ structurally and still be equivalent (that item
would have matched), and a label names a difference, not proof of the cause. Counts are summed
over seeds; per-item labels are kept in `results/analysis/taxonomy.json` for manual review.

**Overfitting diagnosis.** From `log_history`: `overfitting` when the final eval loss is at
least 5% above its minimum while the train loss kept falling after that minimum;
`still_improving` when the minimum is the last eval point; `plateau` otherwise;
`no_eval_curve` with fewer than two eval points.

**Leakage audit.** Re-checks training records against eval items independently of the data
pipelines: question exact / fuzzy (word-set Jaccard >= 0.8), SQL exact (whitespace/case
normalized), shared databases (a leak unless declared expected, as for Quarry-domain data on
Quarry's database), and SQL skeleton (literals replaced by `?`; informational, not a leak).

**Forgetting check.** 40 short general questions (`data/general_check.json`: arithmetic, facts,
language, Python, units), greedy replies, correct when an expected answer appears as a whole
phrase of the normalized reply. Each adapter is compared with the base model by a paired
bootstrap over items; with 40 items only large drops are detectable, so a CI that includes 0
means "no evidence of forgetting", not "no forgetting".

## Quarry harness and Assay (T13, `whetstone.assay_export`)

**What is official.** The model's accuracy *inside Quarry* is whatever Quarry's own harness
(`quarry_api.evals.harness`, or `ablations` for agent variants) reports with
`LLM_PROVIDER=ollama`; Quarry's own `quarry_api.evals.assay results` exports it for Assay, and
Quarry's `evals/assay_compare.py` compares two exports with Assay's statistics engine
(`app.services.stats.summarize` / `compare`, paired bootstrap per case). Whetstone never re-scores
those runs. Procedure: RUNBOOK 3.6. Read from Quarry `main` and Assay `main` on 2026-12-17.

**Where it runs (T19, cloud-only inference).** As in Quarry and Assay, no model runs on the
maintainer's machine. Ollama, both GGUF models and Quarry's two PostgreSQL databases run on a
Colab/Kaggle GPU VM; only file conversion and statistics run locally. Schema retrieval uses
Quarry's hash embedder (`fake-hash-v1`) for every model, so only BM25 ranks tables (Quarry's
docs/CASE_STUDY.md documents what that costs). Latency is measured on the VM's GPU.

**Reference rows.** Quarry's own free-tier runs (Groq `openai/gpt-oss-120b`, Gemini
`gemini-3.5-flash-lite`, same 113 items, same agent and embedder) are copied unchanged into
`results/quarry/<model>/baseline/` with their provenance in `results/quarry/REFERENCE.md`.
`whetstone.report` shows every extra model folder in the Quarry grid and pairs it with the
fine-tuned model's `baseline` run ("Gap to a hosted model"), same harness and items. Caveats:
their Quarry commit is not recorded, and their latency comes from the providers' APIs.

**`results`**: Whetstone metrics files -> `results/assay/assay_results_<label>.json` in Quarry's
`quarry-assay-results/v1` format, so a Whetstone prompt (zero-shot, few-shot, fine-tuned format,
scored by Whetstone's harness) pairs case by case with a Quarry agent run: the models x prompts
grid. Item ids are Quarry's, so `quarry_gold` + `quarry_adapted` together are Quarry's 113 cases.
Each seed is a repetition; one record per item with the check `execution_match`
(`passed` = status `match`); misses stay `completed` with a failed check, as in Quarry's export,
so `checks_pass_rate` = execution accuracy. Gold errors are left out and listed. Additions to
Quarry's format: `run.prompt`, `run.seeds`, `run.gold_errors_excluded`, `run.unmeasured`, and
`null` for `input_tokens`, `output_tokens`, `latency_ms`, `cost_usd` (batched generation has no
per-item values; they are not made up).

**`breakdown`**: Quarry harness reports of one configuration -> `results/quarry/<label>/breakdown.json`.
Quarry's agent asks the LLM for JSON at every step (an `Understanding` object, then a `SqlDraft`;
Ollama's `format: json`, one re-ask on invalid JSON), while Whetstone's model was trained to reply
with bare SQL. Each item gets the stage that lost it: `correct`, `wrong_result` (answered, result
differs), `understand_json` / `sql_json` (no valid JSON after the re-ask), `needs_clarification`,
`blocked` (validator), `failed` (execution or repairs exhausted), `provider_transient` (408/429/5xx,
transport), `provider_error`, `other`. Accuracy is recomputed from Quarry's `correct` flags, checked
against the report's own value (the run aborts if they differ), with Whetstone's bootstrap CI.

**Duplicated evaluation logic, stated honestly.** Whetstone keeps its own harness (T05) because
it must score bare model outputs on the GPU VM, without Quarry's stack, for training, model
selection and Spider. The two harnesses overlap and can disagree:

| Piece | Quarry | Whetstone | Effect |
|---|---|---|---|
| Result comparison | `evals/compare.py` (reference) | `whetstone.compare`, reimplemented from Quarry's rules | Same rules today; a change in Quarry is not picked up automatically (no shared package, Quarry is not a dependency). |
| What runs | The agent's final SQL after Quarry's validator (SELECT only, table allow-list, injected `LIMIT max_rows+1`) | The raw prediction, read-only, capped at the gold's row count | A query Quarry would block can match in Whetstone. |
| Question text | Adds `Evidence: ...` to the 6 `text_to_sql_adapted` items that have it | Question only (evidence not read) | Those 6 items are harder in Whetstone's harness: a known gap, not fixed here. |
| Schema in the prompt | Retrieved: top 2 tables + FK neighbours, after an `understand` rewrite | The serialized schema (docs/DATA.md), no rewrite | Different inputs, so different numbers by design. |
| CIs | Assay: bootstrap of per-case means (its resamples and seed) | `bootstrap_ci` (1000 samples, seed 0, percentile) | Can differ in the last digit; every CI is reported with its source. |

So a Whetstone number and a Quarry number for the same model are different measurements, not a
replication; only pairs measured by the same harness are compared as "model A vs model B".

**Proposed change in Quarry** (the user applies it; verified 2026-12-17 on synthetic files with
Assay's own `app.services.stats`: without it the Whetstone exports fail with
`TypeError: float() argument must be ... not 'NoneType'`). In `apps/api/evals/assay_compare.py`:

```diff
@@ def metric_values(export: dict[str, Any]) -> dict[str, dict[str, list[float]]]:
         if result["checks_passed"] is not None:
             values["checks_pass_rate"][key].append(1.0 if result["checks_passed"] else 0.0)
-        values["latency_ms"][key].append(float(result["latency_ms"]))
-        values["cost_usd"][key].append(float(result["cost_usd"]))
+        for name in ("latency_ms", "cost_usd"):
+            if result[name] is not None:  # null: not measured (e.g. Whetstone's batched runs)
+                values[name][key].append(float(result[name]))
     return values
```

**Proposed change in Assay** (not made here; it needs a migration in Assay, so it belongs to an
Assay task). Assay can only score outputs it generates (`Run.target` is `llm` or `rag`), so these
runs reach Assay's statistics engine through `assay_compare.py` but not its database or UI. Quarry's
`apps/api/evals/README.md` ("Gap in Assay") already proposes `POST /projects/{id}/runs/import`
with a new `RunTarget.EXTERNAL`. Text to add to that proposal (issue or PR description in Assay):

> Accept `quarry-assay-results/v1` files from Quarry and Whetstone. Map each result's `key` to a
> case of the chosen dataset version (reject unknown keys), store a completed run with
> `target = "external"`, `provider`/`model` from `run`, and `run.prompt` (when present) as the
> prompt label. `input_tokens`, `output_tokens`, `latency_ms` and `cost_usd` may be `null`
> (not measured): store the column default but exclude them from metrics, as for missing judge
> scores. Store `checks` as given, so metrics, compare and the CI gate work unchanged; Assay
> needs no SQL execution check, because execution matching stays in the system under test.

## Main comparison (T14, `whetstone.report`)

Five configurations of the same base model on Quarry's eval items (`text_to_sql_gold` +
`text_to_sql_adapted`, 113 items), generated into docs/REPORT.md and docs/figures/comparison.png
by `uv run python -m whetstone.report` (RUNBOOK 3.6 step 6):

| Configuration | Harness | Source file(s) |
|---|---|---|
| Base, zero-shot | Whetstone | `results/baselines/quarry_{gold,adapted}_zero_shot.json` |
| Base, few-shot (3 demos) | Whetstone | `results/baselines/quarry_{gold,adapted}_few_shot.json` |
| Base + Quarry agent | Quarry | `results/quarry/qwen05b-base/baseline/execution_accuracy.json` |
| Fine-tuned, zero-shot | Whetstone | `results/train/<run>/quarry_{gold,adapted}.json` |
| Fine-tuned + Quarry agent | Quarry | `results/quarry/whetstone-sql/baseline/execution_accuracy.json` |

A row stays "not run yet" until all its files exist (gold and adapted together, so every
Whetstone row has the same items as the Quarry rows). Names are flags of `whetstone.report`
(`--finetuned-run`, `--quarry-base`, `--quarry-finetuned`).

- **EX and valid SQL**: per-item mean over seeds (Whetstone) or repetitions (Quarry), mean and
  percentile bootstrap CI over items (each file's bootstrap settings; Quarry files: 1000 samples,
  95%, seed 0). Valid SQL is each harness's own definition: executed without a DB error
  (Whetstone) or passed Quarry's validator and executed (Quarry).
- **Paired differences** only within one harness, on shared item ids: few-shot vs zero-shot,
  fine-tuned vs zero-shot, fine-tuned vs few-shot (Whetstone); fine-tuned vs base per Quarry
  variant, and per model the repair loop (`baseline` vs `no_repair`), schema retrieval
  (`baseline` vs `no_retrieval`) and Quarry's demos (`few_shot` vs `baseline`). There is no
  Quarry variant without both retrieval and repair, so "RAG vs bare prompting" is answered by
  those ablations, not by comparing a Quarry row with a Whetstone row. Assay's own comparisons
  (`results/assay/compare_*.md`) are listed as a cross-check (its resamples and seed).
- **Latency**: Whetstone: batched generation seconds per item on the eval machine, from each
  predictions `.meta.json` (`generation_seconds / n_items`, summed over seeds); Quarry: p50 / p95
  end-to-end agent time per question (every LLM call, retrieval, validation, repairs) from its
  report. Different hardware and units: never compared across harnesses.
- **Tokens / cost**: Quarry's recorded tokens per item and API cost (Ollama: 0). Whetstone does not
  count tokens: "not measured". **GPU cost**: the fine-tuned run's `train_metrics.json` (runtime,
  GPU, peak memory); inference GPU time is the latency above.
- **Serving footprint**: from the files (Whetstone: unquantized transformers + the model id in
  `.meta.json`; Quarry: provider, Ollama model and embedder from the report meta). **Complexity**
  is a fixed description of the moving parts each configuration needs, not a measurement.
- **Findings** are generated sentences from the paired table (significant or "not significant")
  and from Quarry's stage counts (share of misses that are JSON-protocol failures); the written
  answer in docs/REPORT.md may only restate them.

## Result JSON (schema_version 1)

Written through `whetstone.metadata.write_result`; validated by `EvalResult` (pydantic).

```text
metadata        run metadata (git sha, config_hash of `settings`, seed = bootstrap seed, ...)
schema_version  1
settings        eval_file, engine, bootstrap_samples, confidence, bootstrap_seed, timeout_s
n_items         items in the eval file
runs[]          one per seed:
  seed, source (predictions file), n_scored, n_gold_errors
  execution_accuracy, valid_sql_rate          {value, ci_low, ci_high}
  by_difficulty, by_category                  {<group>: {n, execution_accuracy}}
  items[]                                     {id, difficulty, category, status, reason,
                                               predicted_sql}
aggregate
  seeds
  execution_accuracy, valid_sql_rate          {n, mean, std, min, max, ci_low, ci_high} | null
  by_difficulty, by_category                  {<group>: same shape, EX only}
```

Adding a field is a minor change; renaming or removing one bumps `schema_version`.
