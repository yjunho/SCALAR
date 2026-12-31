"""Training of all models."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from lightning import Trainer
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import Logger
from tqdm import tqdm

from scalar.checkpoints import save_model
from scalar.data.datamodule import SlabUnitDataModule
from scalar.generation import draw_num_atoms
from scalar.models.diffusion.module import LatentDiffusion
from scalar.models.diffusion.noise import RandomNoise
from scalar.models.rl.grpo import GRPO
from scalar.models.rl.rewards.total import TotalReward
from scalar.models.surrogate.module import Surrogate
from scalar.models.vae.module import VAE
from scalar.utils.ema import EMA


def train(
    model: VAE | LatentDiffusion | Surrogate,
    data: SlabUnitDataModule,
    folder: str | Path,
    settings: Mapping[str, Any],
    logger: Logger,
    keep: str = "best",
    ema_decay: float | None = None,
) -> None:
    """Train a model and save it.

    An interrupted training continues if the folder already holds its checkpoints.

    Args:
        model: The model.
        data: The batches.
        folder: Folder for the checkpoints and for the trained model.
        settings: Arguments of `lightning.Trainer`.
        logger: Receives the training curves.
        keep: Weights that become the trained model, "best" for those with the lowest
            validation loss or "last" for those after the last epoch.
        ema_decay: Decay of an exponential moving average, which then takes the place of
            the weights in the validation and in the trained model.
    """
    checkpoints = Path(folder).absolute() / "checkpoints"
    callbacks = [LearningRateMonitor(logging_interval="step")]
    if keep == "best":
        callbacks.append(
            ModelCheckpoint(
                checkpoints, "best", monitor="val/loss", enable_version_counter=False
            )
        )
    # The last checkpoint is saved after the best one because it stores the lowest loss.
    callbacks.append(ModelCheckpoint(checkpoints, "last", enable_version_counter=False))
    if ema_decay is not None:
        callbacks.append(EMA(ema_decay))
    trainer = Trainer(
        logger=logger, callbacks=callbacks, default_root_dir=folder, **settings
    )
    last = checkpoints / "last.ckpt"
    trainer.fit(model.train(), data, ckpt_path=last if last.is_file() else None)
    if trainer.is_global_zero:
        checkpoint = torch.load(checkpoints / f"{keep}.ckpt", map_location="cpu")
        average = checkpoint["callbacks"].get("EMA", {}).get("average", {})
        model.load_state_dict({**checkpoint["state_dict"], **average})
        save_model(model, folder)


def train_rl(
    grpo: GRPO,
    reward: TotalReward,
    folder: str | Path,
    logger: Logger,
    num_loops: int,
    num_groups: int,
    save_every: int,
    seed: int,
) -> None:
    """Tune a diffusion model by reinforcement learning and save it.

    An interrupted training continues if the folder already holds its checkpoint.

    Args:
        grpo: Trainer of the diffusion model.
        reward: Reward of the generated slab units.
        folder: Folder for the checkpoint and for the trained model.
        logger: Receives the training curves.
        num_loops: Number of loops. Each one generates slab units, rewards them and
            updates the model.
        num_groups: Number of groups of slab units per loop.
        save_every: Number of loops after which the checkpoint and a copy of the model
            are saved.
        seed: Seed of the random numbers.
    """
    folder = Path(folder)
    checkpoint = folder / "checkpoints" / "last.ckpt"
    streams = {
        "num_atoms": torch.Generator().manual_seed(seed),
        "noise": torch.Generator(grpo.policy.device).manual_seed(seed),
    }
    first_loop = 0
    if checkpoint.is_file():
        state = torch.load(checkpoint, map_location="cpu")
        first_loop = state["loop"]
        grpo.load_state_dict(state["grpo"])
        for name, stream in streams.items():
            stream.set_state(state["streams"][name])
    loops = range(first_loop, num_loops)
    for loop in tqdm(loops, initial=first_loop, total=num_loops):
        num_atoms = draw_num_atoms(num_groups, streams["num_atoms"])
        rollout = grpo.rollout(
            num_atoms.repeat_interleave(grpo.group_size), RandomNoise(streams["noise"])
        )
        rewards, statistics = reward(rollout.slab_units, loop)
        statistics |= grpo.update(rollout, rewards)
        logger.log_metrics(statistics, loop)
        logger.save()
        if (loop + 1) % save_every == 0:
            save_model(grpo.policy, folder / f"loop_{loop + 1:06d}")
            state = {
                "loop": loop + 1,
                "grpo": grpo.state_dict(),
                "streams": {name: s.get_state() for name, s in streams.items()},
            }
            checkpoint.parent.mkdir(exist_ok=True)
            unfinished = checkpoint.with_suffix(".tmp")
            torch.save(state, unfinished)
            unfinished.replace(checkpoint)
    save_model(grpo.policy, folder)
