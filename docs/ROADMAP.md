# Whetstone Roadmap

Legend: **[core]** required · **[opt]** only if time remains · **[GPU]** needs a run by the
maintainer on Colab/Kaggle (Claude Code writes code, configs and the runbook; it never trains and
never invents metrics).

Each session: "Execute Txx per docs/ROADMAP.md" on branch `feat/<id>-<slug>`.

---

- [x] **T00 [core] Scaffold**
  - Goal: project skeleton, compose, CI, CLAUDE.md, roadmap, learning log, finish-task.sh.
  - Done when: `uv sync && uv run ruff check . && uv run mypy && uv run pytest` pass locally and in
    CI; docker-compose.yml defines one PostgreSQL service; CLAUDE.md < 60 lines; .gitignore excludes
    weights/checkpoints/data caches/.env but not docs/figures/*.png.

- [x] **T01 [core] Config and reproducibility**
  - Goal: Pydantic YAML configs, fixed seeds, deterministic splits, run metadata (git SHA, library
    versions, config hash) saved with every result; docs/RUNBOOK.md for Colab and Kaggle (clone,
    install, run, save outputs, push adapter to the Hub, session limits, resuming).
  - Done when: configs load and validate from YAML with tests; same seed gives identical splits
    (tested); every result writer embeds run metadata; RUNBOOK covers both platforms with
    currently verified free-tier limits.

- [x] **T02 [core] Data sources and licenses**
  - Goal: research and verify current licenses of candidate datasets (e.g. Spider, BIRD,
    sql-create-context) and base models (small instruct/coder models); docs/DATA.md; download
    scripts; one schema-to-prompt serialization format (CREATE TABLE style).
  - Done when: docs/DATA.md lists each source with license, link and verification date, and the
    chosen model+data combination allows publishing the adapter; download scripts work; schema
    serializer is tested. Any unclear license is escalated to the maintainer before use.

- [x] **T03 [core] Benchmark training data pipeline**
  - Goal: normalize to (schema + question -> SQL) with the base model's chat template, deduplicate,
    length-filter, split by database, contamination check (exact and fuzzy) against an exclusion
    file of evaluation questions.
  - Done when: pipeline CLI produces train/val files; tests prove no database appears in two
    splits and contaminated questions are removed; a stats summary (counts, lengths) is written.

- [x] **T04 [core] Domain data for the Quarry e-commerce schema**
  - Goal: maintainer copies Quarry's schema/seed script and evaluation set into data/external/
    (never invented). Generate synthetic question/SQL pairs with templates plus paraphrasing by a
    local Ollama model; every SQL validated by execution against the demo DB; balanced difficulty.
  - Done when: 100% of generated SQL executes on the compose DB; difficulty distribution reported;
    a test proves strict disjointness from Quarry's evaluation set (exact and fuzzy).

- [x] **T05 [core] Standalone evaluation harness**
  - Goal: execution accuracy on SQLite and PostgreSQL, valid-SQL rate, per-difficulty and
    per-category breakdown, bootstrap CIs, multi-seed aggregation, JSON output. Same result-set
    comparison rules as Quarry (order-insensitive, tolerant of column aliases and types), documented.
  - Done when: tested end-to-end with a fake model on both engines; comparison rules documented
    with unit tests for edge cases; JSON schema of results is stable and documented.

- [x] **T06 [core][GPU] Inference and baselines**
  - Goal: batched generation module, zero-shot and few-shot baselines with prompt templates; CLI
    to run a model on an evaluation set; runbook cells.
  - Done when: CPU smoke test with a tiny model passes; runbook has exact cells; the maintainer has
    run the baselines and the metrics JSON files are committed.
  - Status: code, tests and runbook cells (RUNBOOK 3.1) done; `results/baselines/` comes from the
    maintainer's GPU run.

- [x] **T07 [core] PyTorch fundamentals**
  - Goal: hand-written training loop on a tiny model (dataset, DataLoader, completion-only loss
    masking, gradient accumulation, mixed precision, LR scheduler, checkpointing). Planned as
    maintainer-written; at the maintainer's request Claude also wrote the training step, to be
    studied once the project is complete.
  - Done when: tests for masking, accumulation and checkpoint resume pass.

- [x] **T08 [core][GPU] LoRA/QLoRA training with PEFT + TRL**
  - Goal: config-driven script, resumable checkpoints, logging, evaluation of the saved adapter
    with T05; runbook updated.
  - Done when: CPU smoke test with a tiny-random model trains a few steps, saves and resumes; a
    real run by the maintainer fits a free session and its logs/metrics are committed.

- [x] **T09 [core] Results reporting**
  - Goal: scripts reading the maintainer's metrics JSON files to produce markdown tables and PNG
    figures (training curves, accuracy with CIs, per-difficulty breakdown) in docs/figures/.
  - Done when: figures and tables regenerate with one command from real metrics files; tests use
    clearly labeled synthetic fixtures only; nothing is fabricated.

- [x] **T10 [core][GPU] Experiments**
  - Goal: sweeps over LoRA rank, learning rate, data mix (benchmark only / domain only / mixed) and
    dataset size; resumable sweep runner; multiple seeds.
  - Done when: sweep runner skips completed runs and resumes; the maintainer's sweep results are
    committed and summarized by T09 scripts.
  - Status: runner, configs, tests, runbook (RUNBOOK 3.3) and `notebooks/colab_sweeps.ipynb`
    done; the 27 GPU runs are committed (`results/sweeps/t10/`) and summarized in docs/REPORT.md,
    section 2. The published adapter still uses the defaults.

- [x] **T11 [core] Error analysis and checks**
  - Goal: failure taxonomy (wrong joins, aggregation, date logic, hallucinated columns),
    overfitting diagnosis from curves, catastrophic-forgetting sanity check on a small
    general-capability set, leakage audit.
  - Done when: taxonomy counts are produced from real predictions; forgetting check and leakage
    audit results are documented.

- [x] **T12 [core][GPU] Export, serving and model card**
  - Goal: merge adapter, convert and quantize to GGUF (llama.cpp), Ollama Modelfile, parity check
    (merged HF vs GGUF on a sample), publish adapter to the HF Hub, instructions to use it in Quarry.
  - Done when: the GGUF runs in Ollama; parity results are recorded; the COMPLETE model card is on
    the Hub: summary and intended use, base model and license, training data and licenses,
    procedure and hyperparameters, main comparison table, 2-3 figures from docs/figures/, eval
    methodology and CIs, limitations and out-of-scope use, how to run (transformers and Ollama),
    links to the Space (after T15), repo, Quarry and Assay.
  - Status: code (`whetstone.export`, `whetstone.model_card`), `ollama/Modelfile`, tests and
    runbook (RUNBOOK 3.5) done. Run 2026-12-20 (`notebooks/colab_export.ipynb`): adapter and
    Q8_0/Q4_K_M GGUF on the Hub, parity in `results/export/lora-qwen05b/`; the card is
    published; a re-upload with the 3.6 limitation and the Space link (after T15) remain.

- [x] **T13 [core] Integration with Quarry and Assay**
  - Goal: run Quarry's execution-accuracy harness with the fine-tuned model via Ollama; export
    results in a format Assay imports for a models x prompts comparison.
  - Done when: official numbers come from Quarry's harness and appear in Assay; any change needed
    in those projects is documented as a minimal proposed change; duplicated eval logic is
    documented honestly.
  - Status: code (`whetstone.assay_export`), tests, runbook (RUNBOOK 3.6) and docs (EVALUATION.md:
    official numbers, duplicated logic, proposed Quarry diff and Assay import text) done; Quarry
    reports, exports and Assay comparisons committed (`results/quarry/`, `results/assay/`,
    `notebooks/colab_quarry.ipynb`). Import into Assay's database/UI waits on the proposed Assay
    change.

- [x] **T14 [core] The main comparison**
  - Goal: base zero-shot vs few-shot vs retrieval + repair loop (Quarry) vs fine-tuned vs
    fine-tuned + retrieval + repair loop.
  - Done when: table with accuracy (CIs), valid-SQL rate, latency, token/GPU cost, hardware
    footprint and engineering complexity, plus the comparison figure in docs/figures/; a written
    answer to "fine-tuning vs RAG vs prompting" grounded in the data, flagging non-significant gaps.
  - Status: done with RUNBOOK 3.6 (table, figure and answer in docs/REPORT.md, section 3). The
    fine-tuned model fails at Quarry's triage step, so its SQL inside the agent is not measured.

- [x] **T15 [core] Demo on Hugging Face Spaces**
  - Goal: Gradio app (also runnable locally) comparing base vs fine-tuned side by side, with
    precomputed examples so it works when the model is slow or the Space is asleep.
  - Done when: current free Spaces limits are verified and documented; the Space is live; its link
    is in the model card and README.
  - Status: code (`whetstone.demo` build/serve, `space/` template), tests and limits
    (verified 2026-12-23, RUNBOOK 3.7) done; the Space folder is built and checked locally. Free accounts host
    Gradio Spaces only on ZeroGPU, so the Space targets ZeroGPU. Not deployed yet: the HF account passes the 30-day rule from 2027-01-18. Deploy, README link and the model card
    re-upload with `--space-url` remain (RUNBOOK 3.7, steps 4-7).

- [x] **T16 [opt] Preference tuning with execution feedback**
  - Goal: build preference pairs (executes correctly vs not) and try DPO; compare with SFT.
  - Done when: DPO vs SFT results with CIs are reported, or the attempt is documented as dropped.
  - Status: code (`whetstone.preference` pairs/train, `configs/dpo.yaml`), tests, the report's
    "DPO vs SFT" paired-CI table and the runbook (RUNBOOK 3.8, with a budget check and a
    documented "dropped" path) are done. Pairs, DPO training and the numbers come from the
    maintainer's GPU run; no DPO result exists yet.

- [x] **T17 [core] Case study and report**
  - Goal: docs/REPORT.md with method, results (embedded figures and tables from docs/figures/),
    failure analysis, honest limitations (small data, free GPUs, few seeds), reproducibility.
  - Done when: every number in the report traces to a committed metrics file.
  - Status: narrative (method, results guide, failure-analysis method, limitations,
    reproducibility) and a traceability table (result -> file -> RUNBOOK section -> committed?)
    done around the generated block. Only the Quarry leakage audit is committed; the prose of
    sections 3 and 4 waits on the maintainer's GPU runs (RUNBOOK 3.1-3.8).

- [x] **T18 [core] Release and cross-links**
  - Goal: polished README (problem, pipeline diagram, one-command CPU test setup, embedded figures
    and main table, links to Space and model card, decisions, limitations, next steps, honest use
    of Claude Code); "Part of a portfolio" section (Assay measures, Quarry uses the model,
    Whetstone improves it); final model card check; 3-4 ADRs (LoRA vs full fine-tuning,
    fine-tuning vs retrieval, split by database, GGUF/Ollama serving); 60-second video script;
    resume bullets.
  - Done when: all of the above are committed, and the exact "Part of a portfolio" text for the
    Assay and Quarry READMEs is delivered in chat for the maintainer to apply.
  - Status: README rewritten (pipeline diagram, one-command CPU setup, generated summary block,
    decisions, limitations, next steps, use of Claude Code, portfolio section); ADRs in
    docs/adr/; video script and resume bullets in docs/PRESENTATION.md; model card generator
    checked (`--strict` blocks publishing until results exist). HF user `GAgustinFranco` set in
    README, RUNBOOK and docstrings. Code released under MIT (LICENSE).

- [x] **T19 [core] Cloud-only runs**
  - Goal: as in Quarry and Assay, no model runs on the maintainer's machine. Move the Quarry runs
    (RUNBOOK 3.6) to a Colab/Kaggle VM, use Quarry's hash embedder, keep the demo's live tab on
    ZeroGPU only, and add Quarry's own hosted-model runs as reference rows.
  - Done when: RUNBOOK 3.6 runs every model call on the VM; 3.5/3.7 local steps load no model
    (or are marked optional); the report pairs the fine-tuned model with the reference runs;
    ADR 0005; provenance of the copied files documented.
  - Status: done (code, tests, docs, `results/quarry/REFERENCE.md`, and the Quarry grid of the base
    and fine-tuned models from RUNBOOK 3.6).

## Demo UI (UI-1 to UI-6)

Design work on the Gradio demo (`src/whetstone/demo.py`, `demo.css`, `space/`), one task per session
and branch (`feat/ui-N-slug`, from an updated `main`). It stays Gradio (free ZeroGPU Spaces host
nothing else); every number comes from the metrics files, with its CI and the sampling note.

- [x] **UI-1 Design system and page structure**: theme, stylesheet, header, navigation, footer
- [x] **UI-2 Results view**: metrics with 95% CIs and outcome counts as visuals
- [x] **UI-3 Examples explorer**: pick an example, compare SQL and verdicts, deep links
- [x] **UI-4 Live view**: form, loading, error, quota and disabled states
- [x] **UI-5 Motion**: restrained, interruptible, reduced-motion aware
- [x] **UI-6 Mobile, accessibility, layout shift**: final audit, fixes and README screenshots

Direction: a blade on a whetstone. Slate surfaces and the temper colours of steel; the one bold
element is the wedge under the header (blunt at the base model, ground to an edge at the fine-tuned
one), which is also the colour key. Everything else is flat: hairlines, no shadows or gradients.

| Token | Light | Dark | Use |
|---|---|---|---|
| `--ws-base` (straw) | `#8a6116` | `#d9ae5f` | base model only; `.ws-is-base` |
| `--ws-tuned` (blue) | `#2858a6` | `#8bb1e8` | fine-tuned model, links, focus; `.ws-is-tuned` |
| `--ws-sql-keyword` / `--ws-sql-value` | `#6b4a9e` / `#2f6b57` | `#c2a8ec` / `#8cc9b0` | SQL |
| `--ws-mark` | `#66757d` | `#a3b0b6` | counts that belong to no single model |
| `--ws-error` | `#b3261e` | `#f58c82` | invalid field and its message |
| page / surface | `#eff2f3` / `#ffffff` | `#182025` / `#212b31` | theme neutrals |
| text / muted text | `#1b2328` / `#4f5d65` | `#e7ebed` / `#a3b0b6` | theme |

- Type: Chakra Petch 700 for headings only, IBM Plex Sans 400/700 for text, IBM Plex Mono for SQL
  and paths. Text 16px, h1 32-52px, h2 24px, lede 18px, footer 14px; measure 70ch.
- Space: `--ws-gap` 16px, `--ws-section` 40px, page 1120px; radii 2-6px; touch targets 44px.
- Colours, fonts and radii go in `demo_theme()`, layout in `demo.css`; both reach Gradio 6 through
  `launch_options()`. Write CSS selectors without `.gradio-container`:
  Gradio adds it, and inside `@media` a repeated prefix matches nothing. It also splits on the comma of `:is(a, b)`:
  write such lists out.
- Results (`results_html`): charts drawn inside tables, so every value is also text; interval plots
  on one 0-100% axis, outcome bars in `--ws-mark` with two squares (filled = that model was right).
- Examples (`explorer_html`): native radio buttons grouped by outcome, switched by CSS with no server
  call; example beside the list, or under its question below 860px. SQL wraps, never scrolls
  (`sql_html`, reusable). Verdicts are words from `VERDICTS`. Links: `?example=ID`, `?view=live`.
- Live (`live_*` functions): form beside the answers, stacked below 860px. Empty, waiting and answered
  states share the explorer's panels, never with a verdict. Field errors use Gradio's `validator`
  (before any GPU time); failures replace the answers with a notice (`LIVE_ERRORS`, keyed by the
  class names in `spaces`) and keep the form. With no model there is a reason instead of a form.
- Motion (CSS only, `transform`/`opacity`): press feedback on the generate and copy buttons
  (`scale(0.97)`, 160ms `--ws-ease-out`, pointer only) and, while waiting, a stroke along the bare
  edge of each live panel (`.ws-waiting`, 1.6s linear loop; the answer gets the full edge). Reduced
  motion: no press scale, the edge fades instead of moving. Numbers, charts, tabs, examples and
  arriving answers change at once; Gradio's tab underline growth and call-start fade are off.
- Loading: `HEAD` preloads the fonts and loads the heading font outside the theme (Gradio draws nothing
  until the theme's stylesheets arrive), with a metric-matched fallback in `demo.css`. Headings live in
  the `gr.HTML` of their content, never in `gr.Markdown`, which loads later and pushes the page. Only
  the loading sign shows until the view has its content.
- Accessibility: `PAGE_JS` keeps `<html lang="en">`; `LIVE_JS` announces `data-status`, sets
  `aria-invalid` and focuses the first invalid field. Hover styles sit behind `(hover: hover)`, fields
  are 16px on touch, and forced colours have their own block at the end of `demo.css`.
