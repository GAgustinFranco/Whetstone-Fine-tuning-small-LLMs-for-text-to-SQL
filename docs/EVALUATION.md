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
