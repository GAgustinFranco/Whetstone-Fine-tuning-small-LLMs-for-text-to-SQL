# Assay comparison of Quarry runs

- Baseline: `quarry-no_repair-qwen05b-base` (ollama / qwen05b-base-quarry, 113 cases x 1 reps)
- Candidate: `quarry-no_repair-whetstone-sql` (ollama / whetstone-sql-quarry, 113 cases x 1 reps)
- `checks_pass_rate` = execution accuracy (check `execution_match`); 95% bootstrap CIs.

| Metric | Baseline (CI) | Candidate (CI) | Diff (CI), paired | Significant |
|---|---|---|---|---|
| checks_pass_rate | 0.212 [0.142, 0.292] | 0.000 [0.000, 0.000] | -0.212 [-0.292, -0.142] (n=113) | yes |
| latency_ms | 1383.922 [1051.104, 1775.666] | 378.400 [357.847, 400.056] | -1005.522 [-1399.714, -674.227] (n=113) | yes |
| cost_usd | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | +0.000 [+0.000, +0.000] (n=113) | no |
