"""Where the published files come from and where they are kept."""

from __future__ import annotations

from pathlib import Path

import pytest

from scalar.utils import download


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Empty folder for the files, and a stand-in for Hugging Face."""

    def one_file(repository: str, file: str, revision: str, local_dir: Path) -> None:
        assert (repository, revision) == (download.REPOSITORY, download.REVISION)
        (local_dir / file).parent.mkdir(parents=True, exist_ok=True)
        (local_dir / file).touch(exist_ok=False)

    def folder(
        repository: str, revision: str, allow_patterns: str, local_dir: Path
    ) -> None:
        for file in ("config.yaml", "model.safetensors"):
            one_file(repository, allow_patterns.replace("*", file), revision, local_dir)

    monkeypatch.setenv("SCALAR_HOME", str(tmp_path))
    monkeypatch.setattr(download, "hf_hub_download", one_file)
    monkeypatch.setattr(download, "snapshot_download", folder)
    return tmp_path


def test_published_files_are_downloaded_once(home: Path) -> None:
    for _ in range(2):
        for name in download.MODELS:
            folder = download.download_model(name)
            assert folder == home / "models" / name
            assert (folder / "config.yaml").is_file()
            assert (folder / "model.safetensors").is_file()
        for file in download.TABLES:
            assert download.download_data(file) == home / "data" / file
            assert (home / "data" / file).is_file()


def test_unpublished_files_are_only_used_from_the_folder(home: Path) -> None:
    table, model = home / "data" / "slab_units.parquet", home / "models" / "vae"
    with pytest.raises(FileNotFoundError, match=str(table)):
        download.download_data(table.name)
    with pytest.raises(ValueError, match="'vae' is not one of the published models"):
        download.download_model(model.name)
    for path in (table, model / "config.yaml", model / "model.safetensors"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    assert download.download_data(table.name) == table
    assert download.download_model(model.name) == model
