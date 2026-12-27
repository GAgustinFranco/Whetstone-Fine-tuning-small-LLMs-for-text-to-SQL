# Learning Log

One entry per task (max 6 lines): key ML/Python concepts, one design trade-off, and one likely
interview question with a short answer.

## T00 — Scaffold
- Concepts: uv projects and lockfiles (`uv.lock`) for reproducible envs; src layout; CPU-only CI.
- Trade-off: ML deps are not installed yet; each task adds what it needs, keeping CI fast and
  avoiding a multi-GB torch install before it is used.
- Q: Why keep weights out of git? A: They are large binaries that bloat history forever; the HF
  Hub versions them properly, while the repo keeps configs and small metrics for reproducibility.

## T01 — Config and reproducibility
- Concepts: strict frozen Pydantic configs from YAML; seeding Python/NumPy/PyTorch; group
  (database-level) splits with a private seeded RNG; run metadata (git SHA, config hash, versions).
- Trade-off: one generic `RunConfig` now instead of per-stage configs; stages extend it later.
- Q: Why split by database? A: Questions on the same DB share schema and SQL patterns; a random
  row split leaks them into eval and inflates accuracy on "unseen" databases.

## T02 — Data sources and licenses
- Concepts: license tags vs. license files; share-alike (CC BY-SA) vs. attribution-only; derived
  datasets inherit source terms; one deterministic CREATE TABLE schema format via SQLite PRAGMAs.
- Trade-off: only Spider (clear license, executable DBs) for now; BIRD and sql-create-context wait.
- Q: Can you publish an adapter trained on CC BY-SA data? A: Yes; since weights-as-adaptation is
  unsettled, release it under CC BY-SA with attribution, and keep base-model terms (Apache-2.0).

## T03 — Benchmark training data pipeline
- Concepts: conversational prompt/completion records (TRL applies the base model's chat template);
  token-length filtering under that template; dedup; exact + fuzzy (word-set Jaccard) decontamination.
- Trade-off: brute-force fuzzy matching (~25 s at Spider scale) instead of MinHash/LSH: simple, exact.
- Q: Why store messages instead of rendered text? A: Files stay model-agnostic; switching base model
  only changes the tokenizer/template, and completion-only loss masking comes from the format.

## T04 — Quarry domain data
- Concepts: template-based synthetic data with slot values taken from the source schema/generator;
  execution validation (read-only session); difficulty balancing; question + SQL decontamination.
- Trade-off: templates give 100% executable, exact SQL but limited linguistic variety; optional
  LLM paraphrases add variety only when they keep every literal and pass the same leak check.
- Q: Isn't training on the eval database leakage? A: Question-level disjointness is enforced, but
  the score is then in-domain adaptation; cross-database generalization is measured on Spider dev.

## T05 — Evaluation harness
- Concepts: execution accuracy vs exact match; result-set equivalence (multiset rows, column
  pairing, numeric tolerance, UTC timestamps); percentile bootstrap CIs; seed vs item variance.
- Trade-off: "valid SQL" = executes without error (stricter and engine-true) instead of parsing.
- Q: Why bootstrap over items, not only report std over seeds? A: Seeds capture training noise;
  the eval set is a sample of questions, so item resampling gives the CI that decides significance.

## T06 — Inference and baselines
- Concepts: left padding for batched decoder-only generation; greedy decoding; chat-template
  rendering; few-shot demonstrations as prior chat turns; SQL extraction from free-form replies.
- Trade-off: static few-shot (same seeded demos for every item) over retrieved demos: simpler and
  leak-checkable; seeds then measure sensitivity to demo choice, since greedy decoding is fixed.
- Q: Why pad on the left? A: Generation continues from the last position; right padding would put
  pad tokens between the prompt and the new tokens of shorter rows.

## T07 — PyTorch fundamentals
- Concepts: completion-only masking (-100 labels); next-token shift; token-weighted gradient
  accumulation; autocast + GradScaler (fp16) vs bf16; warmup + cosine LambdaLR; full-state resume.
- Trade-off: hand-written loop on a tiny model (every step visible and tested) instead of a trainer.
- Q: Why divide by the window's token count, not average micro-batch means? A: Micro-batches hold
  different numbers of target tokens; only a global token mean equals the full-batch gradient.

## T08 — LoRA/QLoRA with PEFT + TRL
- Concepts: LoRA (W + (alpha/r)·BA, base frozen); QLoRA (NF4 4-bit base, double quant, fp16
  compute, fp32 adapters); SFTTrainer prompt/completion masking; Trainer resume (optimizer, RNG).
- Trade-off: SFTTrainer over the T07 loop: less code and battle-tested resume, at the cost of
  version churn (transformers 5 renamed warmup_ratio/gradient_checkpointing); pinned in uv.lock.
- Q: Why keep adapters in fp32 with an fp16 base? A: The fp16 grad scaler cannot unscale fp16
  params safely; tiny LoRA updates would underflow. Only frozen weights are half precision.

## T09 — Results reporting
- Concepts: percentile bootstrap CI; paired bootstrap of per-item differences; seed std vs item
  CI; generated markdown blocks between markers; headless matplotlib (`Figure`, Agg, no pyplot).
- Trade-off: paired difference vs zero-shot instead of eyeballing overlapping CIs: one more table,
  but overlapping CIs can hide a significant paired gap (shared items cancel item difficulty).
- Q: Why can two overlapping CIs still mean a significant difference? A: Each CI includes item
  sampling noise that is shared by both systems; pairing by item removes it and narrows the CI.

## T10 — Experiments (sweeps)
- Concepts: one-factor-at-a-time sweeps; fixed compute budget (same steps for every run);
  idempotent, resumable runners (skip by output files); selection set vs test set; seed variance.
- Trade-off: OFAT (9 points x 3 seeds) instead of a full grid (81 x 3): fits free GPUs, but it
  misses interactions (e.g. the best LR may depend on the rank).
- Q: Why select hyperparameters on Spider val, not on Quarry's eval set? A: Choosing on the test
  set leaks it into the model choice and inflates the reported score; the test set is scored once.

## T11 — Error analysis and checks
- Concepts: AST-based failure taxonomy (sqlglot) with priority labels; eval-loss minimum vs final
  as an overfitting signal; catastrophic forgetting; leakage audit (exact/fuzzy/SQL/skeleton/DB).
- Trade-off: rule-based labels over an LLM judge: reproducible and free, but they name a
  structural difference, not the cause, and miss semantically equivalent rewrites.
- Q: Why audit leakage again after filtering in the pipeline? A: An independent check catches
  pipeline bugs and template-level overlap (same SQL skeleton) that exact filters let through.

## T12 — Export, serving and model card
- Concepts: LoRA merge (W + BA·alpha/r, done in fp32); GGUF + k-quants (Q8_0, Q4_K_M); Ollama
  Modelfile (ChatML template, system prompt, greedy); parity raw vs chat; model card from files.
- Trade-off: Q4_K_M stores ~4.5-5 bits per weight instead of 16, but may flip near-tie tokens;
  ship it only if the paired EX difference vs the merged model is not significant (Q8_0 as backup).
- Q: Why test parity in raw and chat mode? A: Raw isolates quantization error; chat also tests the
  serving template, a common silent bug that changes outputs without touching the weights.

## T13 — Integration with Quarry and Assay
- Concepts: one source of truth per number (Quarry's harness for the agent); interchange format
  (`quarry-assay-results/v1`) keyed by item id so runs pair case by case; null = not measured.
- Trade-off: keeping Whetstone's own harness duplicates Quarry's comparison rules (drift risk), but
  it scores bare model outputs on a GPU VM without Quarry's stack; documented, never mixed.
- Q: Why split Quarry's misses by stage? A: A model trained for bare SQL can fail the agent's JSON
  protocol; that is an integration failure, not lower SQL accuracy, and needs a different fix.

## T14 — The main comparison
- Concepts: paired bootstrap on per-item differences; comparisons only within one harness;
  ablations (no_repair, no_retrieval) isolate each agent component; cost axes beyond accuracy.
- Trade-off: two harnesses give two views of one model (bare vs agent) but no valid paired test
  between them, so "RAG vs fine-tuning" is answered via same-harness ablations, not across rows.
- Q: Why not just compare the agent row with the fine-tuned row? A: Different prompts, schema input
  and validator change the measurement itself; the gap would mix method and harness effects.

## T15 — Demo on Hugging Face Spaces
- Concepts: one base model + unmerged LoRA, `disable_adapter()` for the base column (half the RAM);
  ZeroGPU (GPU per call via `@spaces.GPU`); precomputed fallback; seeded per-outcome sampling.
- Trade-off: ZeroGPU is free but quota-limited and cold-starts; CPU Basic needs a paid plan to
  create a Gradio Space, so the precomputed tab carries the demo when quota runs out.
- Q: How do you avoid a cherry-picked demo? A: Sample a fixed number per outcome with a seed and
  show the true counts of every outcome and the CIs next to the examples.


## T16 — Preference tuning with execution feedback (DPO)
- Concepts: DPO (sigmoid loss on log-ratio margins vs a frozen reference, beta = KL strength);
  on-policy pairs from SFT samples labelled by execution; reference = frozen copy of the adapter.
- Trade-off: pairs need a mixed prompt (some right, some wrong samples), so easy and hopeless
  prompts are wasted GPU time; more samples per prompt yield more pairs but cost linearly more.
- Q: Why not just do more SFT on the correct samples? A: SFT only pushes up good outputs; DPO
  also pushes down the model's own typical mistakes (wrong joins, invalid SQL) relative to SFT.

## T17 — Case study and report
- Concepts: traceability (every number -> committed file -> command that made it); generated vs
  hand-written sections; limitations as part of the result (in-domain eval, few seeds, small n).
- Trade-off: writing the conclusions only after the data delays the story, but avoids prose that
  quietly drifts from the tables when the numbers arrive.
- Q: How do you keep a report honest? A: Generate tables from metrics files, quote only gaps
  whose paired CI excludes 0, and list every confound and unmeasured quantity next to the result.

## T18 — Release and cross-links
- Concepts: ADRs (context, decision, consequences) to make trade-offs reviewable; README as an
  index into generated results; placeholders over invented numbers in pitches and resumes.
- Trade-off: releasing before GPU results gives a complete, honest repo now, but the README and
  pitch carry "no results yet" slots until the runs are committed.
- Q: Why write ADRs for a solo project? A: They show why an option was rejected (full FT, random
  split), which is what reviewers ask, and they keep later changes consistent with the decisions.

## T19 — Cloud-only runs
- Concepts: hosted APIs serve only their own models, so a custom adapter needs your own (free)
  GPU VM; reference rows from another project's runs, with provenance (source, date, hash).
- Trade-off: the hash embedder keeps retrieval identical to Quarry's published runs, at the cost
  of BM25-only retrieval for every model.
- Q: Can you compare your model with runs you did not make? A: Only on the same items, harness
  and agent, with the differences (code version, latency source) stated next to the result.

## Results integration — Colab notebook
- Concepts: idempotent stages (skip when the last result file of a stage exists) make
  "Run all" safe to repeat; per-stage zips downloaded to the PC outlive the VM.
- Trade-off: no Drive access (privacy) means an interrupted stage restarts from zero.
- Q: How do you make a long job survive preemption? A: Persist checkpoints and finished outputs
  off the VM, mark completion atomically (write the marker last), and resume by skipping done work.

## Results integration — first GPU results (RUNBOOK 3.1-3.2)
- Concepts: OOM fix keeping the effective batch (micro-batch 4 x accumulation 4 = 8 x 2); paired
  bootstrap on the same items; a CI touching 0 is "not significant", even with a +23 pp mean.
- Trade-off: QLoRA cut peak memory (1.74 vs 7.97 GB) but took longer (38.0 vs 20.9 min) on a T4.
- Q: Few-shot helped on Quarry gold but not on Spider dev; why report both? A: Significance depends
  on set and size; quoting only the favourable set would overstate prompting.

## Results integration — error analysis and checks (RUNBOOK 3.4)
- Concepts: rule-based failure labels from an AST diff; "still_improving" = best eval loss at the
  last point; forgetting via a paired bootstrap on 40 general questions, replies read by hand.
- Trade-off: an exact-SQL leakage rule is strict and cheap but flags generic `SELECT COUNT(*)`
  queries (6 Spider dev items) that are not leaked questions; kept the rule, explained the hits.
- Q: QLoRA's forgetting CI is [-22.5, 0.0]; did it forget? A: Not significant at 95%: no evidence
  of forgetting, but 40 items cannot rule out a drop of that size; more items would.

## Results integration — export, GGUF and parity (RUNBOOK 3.5)
- Concepts: merge LoRA into fp16 weights, llama.cpp GGUF conversion + Q8_0/Q4_K_M quantization,
  parity = same prompts through HF vs Ollama, judged on the paired EX difference and its CI.
- Trade-off: Q4_K_M is 25% smaller than Q8_0 (398 vs 531 MB) but changes 53% of SQL strings vs 25%.
- Q: Q4_K_M rewrites half the queries; is it worse? A: EX diff -2.0 pp [-8.0, 4.0] includes 0:
  no significant change on 100 items; greedy decoding flips near-tie tokens without hurting EX.

## Results integration — Quarry's harness and Assay (RUNBOOK 3.6)
- Concepts: narrow fine-tuning can break other instructions; per-stage failure breakdown; an oracle
  run (113/113) to validate a harness before trusting a surprising score.
- Trade-off: training on bare SQL is simple and gains +18.6 pp alone, but an agent also needs triage.
- Q: The fine-tuned model scores 0% in the agent; is its SQL worse? A: Unknown: all 113 items stop
  at triage, no SQL was written. Train on the agent's prompts or route only the SQL step to it.

## Results integration — Space pre-deploy checks (RUNBOOK 3.7)
- Concepts: ZeroGPU emulates CUDA at startup by patching torch when `spaces` is imported, so that
  import must come before the model load; platform limits (torch <= 2.13, 60-character description).
- Trade-off: the Space pins an older torch than `uv.lock`: supported by ZeroGPU, but one more
  environment to test (the demo tests also pass with the Space's exact pins).
- Q: How do you test a GPU Space without a GPU? A: Real pins, a tiny model, live mode off, Hub validator.

## Results integration — sweep pre-flight (RUNBOOK 3.3)
- Concepts: runs that share a process share GPU state (reset the peak counter, free the old model);
  paired bootstrap against the default point; pin one commit for a sweep that spans several days.
- Trade-off: one seed per Colab session gives a usable partial sweep early, but needs 3 sessions.
- Q: A sweep CI resamples items; what does it miss? A: Training-seed variance (only 3 seeds) and
  multiple comparisons: with 8 values tested, one "significant" gap can be luck.

## Results integration — sweep results (RUNBOOK 3.3)
- Concepts: paired differences per seed (same sign in all three) next to the CI; a best value at the
  edge of the grid means the optimum may lie outside it; ablation set vs selection set.
- Trade-off: report the better settings without retraining at once: cheap and honest, but the
  published model stays on the defaults.
- Q: Rank 32 won the sweep; is the final model better with it? A: Unknown: short runs, one factor at
  a time, uncorrected comparisons. It needs a full-length run scored once on the test sets.

## Demo UI — design system and page structure (UI-1)
- Concepts: design tokens with one meaning per colour (straw = base, blue = fine-tuned); theme for
  components vs CSS for layout; font subsets: a file can load and still lack the letters you need.
- Trade-off: the heading font comes from Google Fonts (one external request) to avoid a binary in git.
- Q: The page looked fine but the heading font was wrong; how was it found? A: `document.fonts` said
  "loaded", but the bundled file had no Latin glyphs; a test now checks the bundled fonts' cmap.

## Demo UI — results view (UI-2)
- Concepts: dot + interval plots show an estimate with its CI on one shared axis (bars hide the
  uncertainty); a chart inside a table keeps every number as text for screen readers.
- Trade-off: static HTML/CSS with no tooltips or JavaScript, since every value is already printed.
- Q: Two 95% CIs overlap; is the gap not significant? A: Not necessarily: on the same items, test the
  paired difference; overlap of separate CIs ignores the pairing and is too conservative.

## Demo UI — examples explorer (UI-3)
- Concepts: native radio buttons + CSS `:has()` give keyboard use and instant switching with no server
  call; execution accuracy compares results, so SQL that looks different can still be correct.
- Trade-off: a small regex SQL highlighter instead of sqlglot, which the Space does not install.
- Q: Why did `position: sticky` do nothing? A: An ancestor with `overflow: hidden` becomes its scroll
  container; `overflow: clip` clips the same way without creating one.

## Demo UI — live view (UI-4)
- Concepts: every state (off, empty, invalid, waiting, answered, failed) designed in one frame; validate
  before spending GPU quota; map typed errors to a next step and never show raw exceptions.
- Trade-off: a lock with an instant waiting state hides the queue position that Gradio's queue shows.
- Q: Why must live calls not overlap? A: The base answer comes from switching the LoRA adapter off on the
  shared model; a parallel call could run its "fine-tuned" pass without the adapter.

## Demo UI — motion (UI-5)
- Concepts: animate only with a purpose (feedback, state); transitions reverse from the current value,
  keyframes restart, so keyframes are for loops; `transform`/`opacity` skip layout and paint.
- Trade-off: no fade on arriving answers: it would replay each time the tab is reopened and delay reading.
- Q: What should `prefers-reduced-motion` do to a loading sign? A: Remove the movement, not the
  information: here a stroke that travels becomes an edge that fades in place.

## Demo UI — mobile, accessibility and layout shift (UI-6)
- Concepts: measure layout shift on a slow, cold load, then watch the film (the API also counts shifts
  nobody sees); a live region must exist before its text changes, or screen readers stay silent.
- Trade-off: the page shows only the loading sign until its content is there, instead of drawing in pieces.
- Q: How do you stop a web font from moving the page? A: Preload it, and give the fallback the same
  metrics (`size-adjust`, `ascent-override`) computed from the font files, so a late swap changes nothing.
