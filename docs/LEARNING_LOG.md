# Learning Log

One entry per task (max 6 lines): key ML/Python concepts, one design trade-off, and one likely
interview question with a short answer.

## T00 — Scaffold
- Concepts: uv projects and lockfiles (`uv.lock`) for reproducible envs; src layout; CPU-only CI.
- Trade-off: ML deps are not installed yet; each task adds what it needs, keeping CI fast and
  avoiding a multi-GB torch install before it is used.
- Q: Why keep weights out of git? A: They are large binaries that bloat history forever; the HF
  Hub versions them properly, while the repo keeps configs and small metrics for reproducibility.
