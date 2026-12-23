# Assay comparison of Quarry runs

- Baseline: `quarry-few_shot-qwen05b-base` (ollama / qwen05b-base-quarry, 113 cases x 1 reps)
- Candidate: `quarry-few_shot-whetstone-sql` (ollama / whetstone-sql-quarry, 113 cases x 1 reps)
- `checks_pass_rate` = execution accuracy (check `execution_match`); 95% bootstrap CIs.

| Metric | Baseline (CI) | Candidate (CI) | Diff (CI), paired | Significant |
|---|---|---|---|---|
| checks_pass_rate | 0.230 [0.159, 0.310] | 0.000 [0.000, 0.000] | -0.230 [-0.310, -0.159] (n=113) | yes |
| latency_ms | 1420.619 [1225.971, 1641.516] | 377.226 [357.087, 399.116] | -1043.393 [-1257.679, -853.987] (n=113) | yes |
| cost_usd | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | +0.000 [+0.000, +0.000] (n=113) | no |
