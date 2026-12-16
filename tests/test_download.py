import zipfile
from pathlib import Path

import pytest

from whetstone.download import SOURCES, Source, download_and_extract, main


def _zip_source(tmp_path: Path, members: dict[str, str]) -> Source:
    archive = tmp_path / "remote.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for name, text in members.items():
            zf.writestr(name, text)
    return Source(name="toy", url=archive.resolve().as_uri(), license="CC0", marker="toy/a.json")


def test_download_extracts_and_is_idempotent(tmp_path: Path) -> None:
    source = _zip_source(tmp_path, {"toy/a.json": "{}", "toy/db/x.sqlite": ""})
    dest = tmp_path / "raw"
    target = download_and_extract(source, dest)
    assert (target / "toy/a.json").read_text() == "{}"
    assert not list(target.glob("*.zip*"))
    (tmp_path / "remote.zip").unlink()  # a second call must not touch the network/URL
    assert download_and_extract(source, dest) == target


def test_download_fails_when_marker_missing(tmp_path: Path) -> None:
    source = _zip_source(tmp_path, {"other/file.txt": "x"})
    with pytest.raises(RuntimeError, match=r"expected toy/a\.json"):
        download_and_extract(source, tmp_path / "raw")


def test_download_rejects_non_zip(tmp_path: Path) -> None:
    page = tmp_path / "page.html"
    page.write_text("<html>quota exceeded</html>")
    source = Source(name="toy", url=page.resolve().as_uri(), license="CC0", marker="toy/a.json")
    with pytest.raises(RuntimeError, match="not a zip"):
        download_and_extract(source, tmp_path / "raw")


def test_cli_rejects_unregistered_source() -> None:
    with pytest.raises(SystemExit):
        main(["bird"])
    assert set(SOURCES) == {"spider"}
