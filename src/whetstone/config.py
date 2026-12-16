"""Pydantic configs loaded from YAML.

Every config is strict (unknown keys are errors) and immutable, so a typo in a YAML file fails
loudly instead of silently falling back to a default.
"""

from pathlib import Path
from typing import Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    """Base for all configs: forbid unknown keys and freeze instances."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class SplitConfig(StrictModel):
    """Fractions for a database-level train/val/test split."""

    train: float = Field(default=0.8, ge=0.0, le=1.0)
    val: float = Field(default=0.1, ge=0.0, le=1.0)
    test: float = Field(default=0.1, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _fractions_sum_to_one(self) -> Self:
        total = self.train + self.val + self.test
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"split fractions must sum to 1.0, got {total:.6f}")
        return self


class ModelConfig(StrictModel):
    """Base model to fine-tune or evaluate."""

    name: str = Field(min_length=1, description="Hugging Face Hub model id")
    max_seq_length: int = Field(default=1024, gt=0)


class DataConfig(StrictModel):
    """Training-data pipeline (T03): Spider-format sources -> chat-format train/val JSONL."""

    spider_dir: Path = Path("data/raw/spider/spider_data")
    # Training files only; Spider dev/test are evaluation-only and belong in exclude_files.
    train_files: tuple[str, ...] = ("train_spider.json", "train_others.json")
    database_dir: str = "database"
    exclude_files: tuple[Path, ...] = ()
    fuzzy_threshold: float = Field(default=0.8, gt=0.0, le=1.0)
    output_dir: Path = Path("data/processed/spider")


class QuarryDataConfig(StrictModel):
    """Domain data on Quarry's e-commerce schema (T04): templates validated on the demo DB."""

    # Copied by the maintainer from the Quarry repo (schema.sql, generate.py, eval sets).
    external_dir: Path = Path("data/external/quarry")
    # Quarry's evaluation sets: never trained on, used for the disjointness check only.
    eval_files: tuple[Path, ...] = (
        Path("data/external/quarry/text_to_sql_gold.json"),
        Path("data/external/quarry/text_to_sql_adapted.json"),
    )
    # Demo DB from docker-compose.yml (local, throwaway credentials). Override with --db-url.
    db_url: str = "postgresql://whetstone:whetstone@localhost:5433/ecommerce"
    per_difficulty: int = Field(default=300, gt=0)
    fuzzy_threshold: float = Field(default=0.8, gt=0.0, le=1.0)
    # Optional paraphrasing by a local Ollama model; None disables it.
    paraphrase_model: str | None = None
    ollama_url: str = "http://localhost:11434"
    output_dir: Path = Path("data/processed/quarry")


class RunConfig(StrictModel):
    """Top-level config shared by every pipeline stage."""

    run_name: str = Field(min_length=1)
    seed: int = Field(default=42, ge=0)
    output_dir: Path = Path("outputs")
    model: ModelConfig
    split: SplitConfig = SplitConfig()
    data: DataConfig = DataConfig()
    quarry: QuarryDataConfig = QuarryDataConfig()


def load_config[ConfigT: BaseModel](path: str | Path, model: type[ConfigT]) -> ConfigT:
    """Load a YAML file and validate it against ``model``."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: top level of a config must be a mapping")
    return model.model_validate(raw)
