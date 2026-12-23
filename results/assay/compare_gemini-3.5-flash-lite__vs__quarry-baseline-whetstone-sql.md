# Assay comparison of Quarry runs

- Baseline: `gemini-3.5-flash-lite` (gemini / gemini-3.5-flash-lite, 113 cases x 1 reps)
- Candidate: `quarry-baseline-whetstone-sql` (ollama / whetstone-sql-quarry, 113 cases x 1 reps)
- `checks_pass_rate` = execution accuracy (check `execution_match`); 95% bootstrap CIs.

| Metric | Baseline (CI) | Candidate (CI) | Diff (CI), paired | Significant |
|---|---|---|---|---|
| checks_pass_rate | 0.681 [0.593, 0.761] | 0.000 [0.000, 0.000] | -0.681 [-0.761, -0.593] (n=113) | yes |
| latency_ms | 19013.087 [18450.543, 19635.847] | 2220.033 [362.871, 5915.947] | -16793.054 [-19150.891, -12636.334] (n=113) | yes |
| cost_usd | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | +0.000 [+0.000, +0.000] (n=113) | no |
