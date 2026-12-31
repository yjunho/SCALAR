"""Command that trains the variational autoencoder."""

from __future__ import annotations

import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from lightning import seed_everything
from omegaconf import DictConfig, OmegaConf

from scalar.data.datamodule import SlabUnitDataModule
from scalar.models.vae.module import VAE
from scalar.training import train


@hydra.main(version_base=None, config_path="../config", config_name="train_vae")
def main(cfg: DictConfig) -> None:
    """Train an autoencoder with the settings from the command line."""
    settings = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    seed_everything(cfg.seed, workers=True)
    data = SlabUnitDataModule(**settings["data"])
    model = VAE(**settings["model"], optimizer=settings["optimizer"])
    folder = HydraConfig.get().runtime.output_dir
    train(model, data, folder, settings["trainer"], instantiate(cfg.logger), cfg.keep)


if __name__ == "__main__":
    main()
