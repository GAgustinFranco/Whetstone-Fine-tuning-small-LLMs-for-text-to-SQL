# Reference runs: Quarry's own cloud free-tier runs

These files were copied unchanged from the Quarry repository (local reports of its T22 case
study, `apps/api/evals/reports/`, git-ignored there), so the comparison can show the fine-tuned
0.5B model next to the hosted models Quarry uses. Whetstone did not run, re-score or edit them.

| File here | Quarry source | Model | Generated (UTC) | SHA-256 (prefix) |
|---|---|---|---|---|
| `groq-gpt-oss-120b/baseline/execution_accuracy.json` | `reports/t22/groq-gpt-oss-120b/execution_accuracy.json` | Groq `openai/gpt-oss-120b` | 2026-12-13 18:50 | `2d801131850c7f69` |
| `gemini-3.5-flash-lite/baseline/execution_accuracy.json` | `reports/t22/gemini-3.5-flash-lite/execution_accuracy.json` | Gemini `gemini-3.5-flash-lite` | 2026-12-13 19:10 | `6acf3e3be8efc7f1` |
| `../assay/assay_results_groq-gpt-oss-120b.json` | `reports/assay_results_groq-gpt-oss-120b.json` | same run, Assay format | exported 19:13 | `e779c3701e594b89` |
| `../assay/assay_results_gemini-3.5-flash-lite.json` | `reports/assay_results_gemini-3.5-flash-lite.json` | same run, Assay format | exported 19:13 | `31e6bdd980e4acf5` |

Setup of these runs (from the reports' `meta` and Quarry's docs/CASE_STUDY.md): Quarry's
production agent (`baseline`: retrieval + up to 3 repairs), all 113 items of
`text_to_sql_gold` + `text_to_sql_adapted`, one repetition, free tiers (zero spend), and the
deterministic hash embedder `fake-hash-v1`. Whetstone's own Quarry runs (RUNBOOK 3.6) use the
same embedder so that schema retrieval is identical.

Caveats: the reports do not record Quarry's git commit; Whetstone's runs use a later Quarry
checkout, whose prompts may differ. Latency was measured through the providers' APIs, not on the
GPU VM of RUNBOOK 3.6, so latency is not comparable across these rows.
