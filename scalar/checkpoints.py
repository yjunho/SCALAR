"""Saving and loading of trained models.

A saved model is a folder with two files. `config.yaml` holds the kind of the model and
its constructor arguments, and `model.safetensors` holds its weights.
"""

from __future__ import annotations

from pathlib import Path

import torch
import yaml
from lightning import LightningModule
from safetensors.torch import load_file, save_file

from scalar.models.diffusion.module import LatentDiffusion
from scalar.models.surrogate.module import Surrogate
from scalar.models.vae.module import VAE
from scalar.utils.download import download_model

KINDS = {"vae": VAE, "diffusion": LatentDiffusion, "surrogate": Surrogate}


def save_model(model: VAE | LatentDiffusion | Surrogate, folder: str | Path) -> None:
    """Save a model without the state of its training.

    Args:
        model: The model.
        folder: Folder for the two files. It is created if necessary.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    kind = next(name for name, cls in KINDS.items() if type(model) is cls)
    config = {"kind": kind, **model.hparams}
    (folder / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    save_file(model.state_dict(), folder / "model.safetensors")


def load_model(
    source: str | Path, device: str | torch.device | None = None
) -> LightningModule:
    """Load a saved model.

    Args:
        source: Folder of the model, such as the folder of a training run, or the name
            of a model in `~/.cache/scalar/models`. A published model is downloaded the
            first time.
        device: Device of the model. By default a GPU is used if there is one.

    Returns:
        The model in evaluation mode.

    Raises:
        FileNotFoundError: The folder does not hold a model.
    """
    folder = Path(source)
    if not (folder / "config.yaml").is_file():
        if len(folder.parts) > 1:
            raise FileNotFoundError(f"There is no trained model in {folder}.")
        folder = download_model(str(source))
    config = yaml.safe_load((folder / "config.yaml").read_text())
    model = KINDS[config.pop("kind")](**config)
    model.load_state_dict(load_file(folder / "model.safetensors"))
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return model.to(device).eval()
