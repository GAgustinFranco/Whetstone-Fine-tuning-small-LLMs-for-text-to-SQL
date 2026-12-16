"""Download raw datasets into data/raw/ (git-ignored).

Usage: ``uv run python -m whetstone.download spider [--dest data/raw]``

Only sources whose license was verified in docs/DATA.md are registered here. Adding a source
requires a DATA.md entry first.
"""

import argparse
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Source:
    name: str
    url: str
    license: str
    # Path (relative to the extraction dir) whose presence means the download is complete.
    marker: str


SOURCES: dict[str, Source] = {
    "spider": Source(
        name="spider",
        # Official Spider 1.0 release linked from https://yale-lily.github.io/spider
        # (spider_data.zip, ~206 MB: train/dev JSON, tables.json and SQLite databases).
        url=(
            "https://drive.usercontent.google.com/download"
            "?id=1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J&export=download&confirm=t"
        ),
        license="CC BY-SA 4.0",
        marker="spider_data/tables.json",
    ),
}


def download_and_extract(source: Source, dest: Path, *, force: bool = False) -> Path:
    """Download ``source`` as a zip into ``dest/<name>/`` and extract it. Idempotent."""
    target = dest / source.name
    if (target / source.marker).exists() and not force:
        print(f"{source.name}: already present at {target}")
        return target
    target.mkdir(parents=True, exist_ok=True)
    archive = target / f"{source.name}.zip"
    partial = archive.with_suffix(".zip.part")
    print(f"{source.name}: downloading ({source.license}) ...")
    with urllib.request.urlopen(source.url) as resp, partial.open("wb") as out:
        shutil.copyfileobj(resp, out)
    partial.replace(archive)
    if not zipfile.is_zipfile(archive):
        raise RuntimeError(f"{source.name}: downloaded file is not a zip archive: {archive}")
    with zipfile.ZipFile(archive) as zf:
        # ZipFile.extractall strips absolute paths and ".." components (no zip-slip).
        zf.extractall(target)
    archive.unlink()
    if not (target / source.marker).exists():
        raise RuntimeError(f"{source.name}: expected {source.marker} after extraction")
    print(f"{source.name}: extracted to {target}")
    return target


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("sources", nargs="+", choices=sorted(SOURCES))
    parser.add_argument("--dest", type=Path, default=Path("data/raw"))
    parser.add_argument("--force", action="store_true", help="re-download even if present")
    args = parser.parse_args(argv)
    for name in args.sources:
        download_and_extract(SOURCES[name], args.dest, force=args.force)


if __name__ == "__main__":
    main()
