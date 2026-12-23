# Assay comparison of Quarry runs

- Baseline: `quarry-no_repair-whetstone-sql` (ollama / whetstone-sql-quarry, 113 cases x 1 reps)
- Candidate: `quarry-baseline-whetstone-sql` (ollama / whetstone-sql-quarry, 113 cases x 1 reps)
- `checks_pass_rate` = execution accuracy (check `execution_match`); 95% bootstrap CIs.

| Metric | Baseline (CI) | Candidate (CI) | Diff (CI), paired | Significant |
|---|---|---|---|---|
| checks_pass_rate | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | +0.000 [+0.000, +0.000] (n=113) | no |
| latency_ms | 378.400 [357.847, 400.056] | 2220.033 [362.871, 5915.947] | +1841.633 [-6.135, +5530.332] (n=113) | no |
| cost_usd | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | +0.000 [+0.000, +0.000] (n=113) | no |
