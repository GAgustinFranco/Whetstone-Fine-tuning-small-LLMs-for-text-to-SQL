# Whetstone

> Sharpening small open LLMs for text-to-SQL

Whetstone fine-tunes a small open-source LLM with LoRA/QLoRA to generate PostgreSQL queries and
compares it, with confidence intervals, against zero-shot prompting, few-shot prompting and a
retrieval + repair-loop agent.

**Status:** work in progress. See [docs/ROADMAP.md](docs/ROADMAP.md).

## Quick start (CPU)

```bash
uv sync
uv run pytest
```
