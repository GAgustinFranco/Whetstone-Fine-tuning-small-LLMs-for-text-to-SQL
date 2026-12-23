# Assay comparison of Quarry runs

- Baseline: `quarry-baseline-qwen05b-base` (ollama / qwen05b-base-quarry, 113 cases x 1 reps)
- Candidate: `quarry-baseline-whetstone-sql` (ollama / whetstone-sql-quarry, 113 cases x 1 reps)
- `checks_pass_rate` = execution accuracy (check `execution_match`); 95% bootstrap CIs.

| Metric | Baseline (CI) | Candidate (CI) | Diff (CI), paired | Significant |
|---|---|---|---|---|
| checks_pass_rate | 0.204 [0.133, 0.283] | 0.000 [0.000, 0.000] | -0.204 [-0.283, -0.133] (n=113) | yes |
| latency_ms | 1892.264 [1547.934, 2280.713] | 2220.033 [362.871, 5915.947] | +327.769 [-1804.347, +4216.793] (n=113) | no |
| cost_usd | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | +0.000 [+0.000, +0.000] (n=113) | no |
