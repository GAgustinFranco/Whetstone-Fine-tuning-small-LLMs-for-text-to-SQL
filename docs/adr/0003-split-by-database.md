# ADR 0003: Split by database and check every eval set for contamination

- Status: accepted (T03, T04, T11)
- Date: 2026-12-18

## Context

Text-to-SQL benchmarks reuse each database for many questions. A random split by question puts
the same schema, and often near-identical questions, in both training and evaluation, so the model
can memorize table and column names and the score overstates generalization. Quarry's eval set is
a special case: the domain data is generated on Quarry's own database on purpose, to adapt the
model to that schema.

## Decision

- Spider training questions are split 90/10 **by database** into train and validation
  (`configs/base.yaml`, `split`), with a fixed seed (tested to be deterministic). Spider
  `dev.json` / `test.json` and their databases are evaluation-only.
- Training records whose question matches an eval question, exactly or fuzzily (word-set
  Jaccard >= 0.8), are dropped when the training files are built (`whetstone.contamination`).
  A separate leakage audit (`whetstone.analysis`) then checks the finished files against every
  eval set: question exact/fuzzy, SQL exact, SQL skeleton and shared databases. Preference pairs
  (DPO) raise an error on any eval hit.
- The Quarry case is declared, not hidden: same database by design, so it measures in-domain
  adaptation to unseen questions. Generalization to unseen databases is measured on Spider dev.
- Model selection never uses an eval set: sweeps select on Spider's held-out training databases.

## Consequences

- Spider dev scores measure unseen schemas; Quarry scores measure a known schema. The report keeps
  the two readings apart.
- The committed Quarry leakage audit (`results/analysis/leakage_quarry.json`) is the evidence:
  no question or SQL exact match. One SQL-skeleton match is reported as informational.
- A by-database split gives a less balanced validation set (a few large databases) than a random
  one. The validation set only drives the eval-loss curve, so that is acceptable.
