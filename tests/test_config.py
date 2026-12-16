from pathlib import Path

import pytest
from pydantic import ValidationError

from whetstone.config import RunConfig, SplitConfig, load_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_base_config_loads() -> None:
    config = load_config(REPO_ROOT / "configs" / "base.yaml", RunConfig)
    assert config.run_name == "base"
    assert config.seed == 42
    assert config.model.max_seq_length > 0


def test_defaults_are_applied(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    path.write_text("run_name: r\nmodel:\n  name: some/model\n", encoding="utf-8")
    config = load_config(path, RunConfig)
    assert config.seed == 42
    assert config.split == SplitConfig()


def test_unknown_key_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    path.write_text("run_name: r\nsed: 1\nmodel:\n  name: m\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(path, RunConfig)


def test_split_fractions_must_sum_to_one() -> None:
    with pytest.raises(ValidationError, match=r"sum to 1\.0"):
        SplitConfig(train=0.8, val=0.1, test=0.2)


def test_non_mapping_yaml_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    path.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_config(path, RunConfig)
