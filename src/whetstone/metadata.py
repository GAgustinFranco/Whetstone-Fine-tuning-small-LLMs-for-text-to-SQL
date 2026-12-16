"""Run metadata embedded in every result file, and the single JSON result writer."""

import hashlib
import json
import platform
import subprocess
from datetime import UTC, datetime
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

from pydantic import BaseModel

import whetstone

TRACKED_PACKAGES = (
    "torch",
    "transformers",
    "datasets",
    "peft",
    "trl",
    "accelerate",
    "bitsandbytes",
    "sqlglot",
    "pydantic",
)


class RunMetadata(BaseModel):
    """Everything needed to trace a result back to code, config and environment."""

    whetstone_version: str
    git_sha: str | None
    git_dirty: bool | None
    config_hash: str
    seed: int
    python_version: str
    platform: str
    packages: dict[str, str | None]
    created_at: str


def config_hash(config: BaseModel) -> str:
    """SHA-256 of the config's canonical JSON (sorted keys), independent of YAML formatting."""
    canonical = json.dumps(config.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], capture_output=True, text=True, check=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


def _package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in TRACKED_PACKAGES:
        try:
            versions[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def collect_metadata(config: BaseModel, seed: int) -> RunMetadata:
    """Collect run metadata for ``config``; git fields are None outside a git checkout."""
    status = _git("status", "--porcelain")
    return RunMetadata(
        whetstone_version=whetstone.__version__,
        git_sha=_git("rev-parse", "HEAD"),
        git_dirty=None if status is None else bool(status),
        config_hash=config_hash(config),
        seed=seed,
        python_version=platform.python_version(),
        platform=platform.platform(),
        packages=_package_versions(),
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )


def write_result(path: str | Path, result: dict[str, Any], run_metadata: RunMetadata) -> Path:
    """Write ``result`` as JSON with run metadata and return the path.

    All result files (metrics, predictions summaries, stats) must go through this function so
    that every number in the repo can be traced to a commit, config and environment.
    """
    if "metadata" in result:
        raise ValueError("result must not define a top-level 'metadata' key")
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"metadata": run_metadata.model_dump(mode="json"), **result}
    out.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return out
