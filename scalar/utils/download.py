"""Download of the published models and tables from Hugging Face.

The files are kept in the folders `models` and `data` of `~/.cache/scalar`, or of the
folder that the environment variable SCALAR_HOME names.
"""

from __future__ import annotations

import os
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

REPOSITORY = "yjunho/SCALAR"
# Version of the published files that belongs to this version of the code.
REVISION = "v1.0.0"
MODELS = (
    "base",
    "stability_tuned",
    "reaction_tuned_her",
    "reaction_tuned_orr2e",
    "reaction_tuned_oer",
    "reaction_tuned_orr4e",
)
TABLES = ("bulks.parquet", "phases_lemat.parquet", "phases_mp_alexandria.parquet")


def download_model(name: str) -> Path:
    """Download a published model unless it is there already.

    Args:
        name: Name of the model, such as "stability_tuned".

    Returns:
        Folder of the model.

    Raises:
        ValueError: If the model is neither there nor published.
    """
    folder = _home() / "models" / name
    files = [folder / file for file in ("config.yaml", "model.safetensors")]
    if not all(file.is_file() for file in files):
        if name not in MODELS:
            raise ValueError(
                f"{name!r} is not one of the published models {', '.join(MODELS)}. "
                "Give the folder of a model that you trained."
            )
        snapshot_download(
            REPOSITORY,
            revision=REVISION,
            allow_patterns=f"{name}/*",
            local_dir=folder.parent,
        )
    return folder


def download_data(file: str) -> Path:
    """Download a published table unless it is there already.

    Args:
        file: Name of the table, such as "bulks.parquet".

    Returns:
        Path of the table on this computer.

    Raises:
        FileNotFoundError: If the table is neither there nor published.
    """
    path = _home() / "data" / file
    if not path.is_file():
        if file not in TABLES:
            raise FileNotFoundError(
                f"{file} is not on Hugging Face. The README explains how to request "
                f"it. Save it as {path}, or give the path of a table of your own."
            )
        hf_hub_download(
            REPOSITORY, f"data/{file}", revision=REVISION, local_dir=_home()
        )
    return path


def _home() -> Path:
    return Path(os.environ.get("SCALAR_HOME", "~/.cache/scalar")).expanduser()
