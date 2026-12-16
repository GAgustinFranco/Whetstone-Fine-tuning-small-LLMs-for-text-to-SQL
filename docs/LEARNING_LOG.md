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
