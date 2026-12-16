import json
from pathlib import Path

import pytest

from whetstone.config import ModelConfig, RunConfig
from whetstone.metadata import collect_metadata, config_hash, write_result


def _config(seed: int = 42) -> RunConfig:
    return RunConfig(run_name="t", seed=seed, model=ModelConfig(name="some/model"))


def test_config_hash_is_stable_and_sensitive() -> None:
    assert config_hash(_config()) == config_hash(_config())
    assert config_hash(_config()) != config_hash(_config(seed=1))
    assert len(config_hash(_config())) == 64


def test_write_result_embeds_metadata(tmp_path: Path) -> None:
    config = _config()
    meta = collect_metadata(config, seed=config.seed)
    out = write_result(tmp_path / "sub" / "metrics.json", {"accuracy": None}, meta)

    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["accuracy"] is None
    md = payload["metadata"]
    assert md["config_hash"] == config_hash(config)
    assert md["seed"] == 42
    assert md["packages"]["pydantic"] is not None
    for key in ("git_sha", "git_dirty", "python_version", "platform", "created_at"):
        assert key in md


def test_write_result_rejects_metadata_key(tmp_path: Path) -> None:
    meta = collect_metadata(_config(), seed=42)
    with pytest.raises(ValueError, match="metadata"):
        write_result(tmp_path / "x.json", {"metadata": 1}, meta)
