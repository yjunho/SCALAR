"""Command that trains the diffusion model or fine-tunes it for a reaction."""

from __future__ import annotations

from typing import Any

import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from lightning import seed_everything
from omegaconf import DictConfig, OmegaConf

from scalar.checkpoints import load_model
from scalar.data.datamodule import SlabUnitDataModule
from scalar.models.diffusion.module import LatentDiffusion, latent_std
from scalar.training import train


@hydra.main(version_base=None, config_path="../config", config_name="train_diffusion")
def main(cfg: DictConfig) -> None:
    """Train a diffusion model with the settings from the command line."""
    settings = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    seed_everything(cfg.seed, workers=True)
    data = SlabUnitDataModule(
        labels=["space_group", "beah", "seah", "gmae"],
        seed=cfg.seed,
        **settings["data"],
    )
    if cfg.init_from is None:
        model = _new_model(settings, data)
    else:
        model = load_model(cfg.init_from, device="cpu")
        model.optimizer_settings = settings["optimizer"]
    train(
        model,
        data,
        HydraConfig.get().runtime.output_dir,
        settings["trainer"],
        instantiate(cfg.logger),
        cfg.keep,
        cfg.ema_decay,
    )


def _new_model(settings: dict[str, Any], data: SlabUnitDataModule) -> LatentDiffusion:
    arguments = settings["model"]
    vae = load_model(settings["vae"], device="cpu")
    if arguments["latent_std"] is None:
        data.setup()
        vae.to("cuda" if torch.cuda.is_available() else "cpu")
        arguments["latent_std"] = latent_std(vae, data.train_dataloader())
    if arguments["target_statistics"] is None:
        data.setup()
        arguments["target_statistics"] = {
            label: data.label_statistics(label) for label in ("beah", "seah", "gmae")
        }
    # The initial weights must not depend on whether the statistics were computed.
    seed_everything(settings["seed"], workers=True)
    model = LatentDiffusion(
        vae=dict(vae.hparams), optimizer=settings["optimizer"], **arguments
    )
    model.vae.load_state_dict(vae.state_dict())
    return model


if __name__ == "__main__":
    main()
