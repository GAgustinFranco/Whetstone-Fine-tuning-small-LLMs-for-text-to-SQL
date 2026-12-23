# Assay comparison of Quarry runs

- Baseline: `whetstone-zero_shot-base` (whetstone / Qwen/Qwen2.5-Coder-0.5B-Instruct, 113 cases x 1 reps)
- Candidate: `whetstone-zero_shot-lora-qwen05b` (whetstone / Qwen/Qwen2.5-Coder-0.5B-Instruct+lora-qwen05b, 113 cases x 1 reps)
- `checks_pass_rate` = execution accuracy (check `execution_match`); 95% bootstrap CIs.

| Metric | Baseline (CI) | Candidate (CI) | Diff (CI), paired | Significant |
|---|---|---|---|---|
| checks_pass_rate | 0.150 [0.088, 0.221] | 0.336 [0.248, 0.425] | +0.186 [+0.106, +0.265] (n=113) | yes |
| latency_ms | — | — | — | — |
| cost_usd | — | — | — | — |
