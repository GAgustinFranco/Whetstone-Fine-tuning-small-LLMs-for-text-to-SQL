# Assay comparison of Quarry runs

- Baseline: `groq-gpt-oss-120b` (groq / openai/gpt-oss-120b, 113 cases x 1 reps)
- Candidate: `quarry-baseline-whetstone-sql` (ollama / whetstone-sql-quarry, 113 cases x 1 reps)
- `checks_pass_rate` = execution accuracy (check `execution_match`); 95% bootstrap CIs.

| Metric | Baseline (CI) | Candidate (CI) | Diff (CI), paired | Significant |
|---|---|---|---|---|
| checks_pass_rate | 0.717 [0.628, 0.796] | 0.000 [0.000, 0.000] | -0.717 [-0.796, -0.628] (n=113) | yes |
| latency_ms | 12634.126 [11818.543, 13461.778] | 2220.033 [362.871, 5915.947] | -10414.093 [-12954.600, -6088.760] (n=113) | yes |
| cost_usd | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | +0.000 [+0.000, +0.000] (n=113) | no |
