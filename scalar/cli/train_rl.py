"""Command that tunes the diffusion model by reinforcement learning."""

from __future__ import annotations

import random
from collections.abc import Callable, Iterable, Sequence
from functools import partial
from typing import Any

import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from scalar.checkpoints import load_model
from scalar.data.dataset import SlabUnitTable
from scalar.data.slab_units import SlabUnits
from scalar.evaluation.adsorption.pool import SearchPool
from scalar.evaluation.energy.convex_hull import ConvexHull
from scalar.evaluation.energy.dispersion import sevennet_d3
from scalar.evaluation.energy.sevennet import energy_function, weights_file
from scalar.evaluation.metrics.novelty import KnownBulks
from scalar.models.rl.grpo import GRPO
from scalar.models.rl.rewards.creativity import Creativity
from scalar.models.rl.rewards.diversity import (
    Diversity,
    composition_vectors,
    structure_vectors,
)
from scalar.models.rl.rewards.overpotential import Overpotential, RelaxedOverpotential
from scalar.models.rl.rewards.stability import BulkStability, SurfaceStability
from scalar.models.rl.rewards.total import RewardTerm, TotalReward
from scalar.models.surrogate.sevennet_features import SevenNetFeaturizer
from scalar.models.vae.module import VAE
from scalar.training import train_rl
from scalar.utils.download import download_data
from scalar.utils.parallel import gpu_indices, process_pool

MAX_REFERENCES = 50_000
BATCH_SIZE = 4096


@hydra.main(version_base=None, config_path="../config", config_name="train_rl")
def main(cfg: DictConfig) -> None:
    """Tune a diffusion model with the settings from the command line."""
    settings = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    settings["sevennet"] = weights_file(cfg.sevennet)
    settings["gpus"] = gpu_indices(cfg.gpus)
    policy = load_model(cfg.init_from)
    grpo = GRPO(policy, load_model(cfg.anchor), **settings["grpo"])
    with process_pool(cfg.workers) as pool:
        train_rl(
            grpo,
            _total_reward(settings, policy.vae, pool.map),
            HydraConfig.get().runtime.output_dir,
            instantiate(cfg.logger),
            cfg.num_loops,
            cfg.num_groups,
            cfg.save_every,
            cfg.seed,
        )


def _total_reward(
    settings: dict[str, Any], vae: VAE, map_function: Callable[..., Iterable]
) -> TotalReward:
    weights = settings["weights"]
    reference = _reference_set(settings)
    terms = {
        name: _reward_term(name, settings, vae, reference, map_function)
        for name in weights
    }
    featurizer = None
    if {"surface_stability", "overpotential"} & set(weights):
        featurizer = SevenNetFeaturizer(settings["sevennet"], vae.device)
    return TotalReward(terms, weights, featurizer)


def _reference_set(settings: dict[str, Any]) -> list[SlabUnits]:
    """Draw the slab units with which the diversity terms compare, in batches."""
    name = settings["reference_set"]
    if name is None:
        return []
    table = SlabUnitTable(settings["data"] or download_data("slab_units.parquet"))
    if name == "train":
        rows = table.rows("split", "train")
    else:
        rows = table.finetuning_rows(name)
    if len(rows) > MAX_REFERENCES:
        rows = rows[random.Random(0).sample(range(len(rows)), MAX_REFERENCES)]
    return [table.batch(part) for part in rows.split(BATCH_SIZE)]


def _reward_term(
    name: str,
    settings: dict[str, Any],
    vae: VAE,
    reference: Sequence[SlabUnits],
    map_function: Callable[..., Iterable],
) -> RewardTerm:
    sevennet, gpus = settings["sevennet"], settings["gpus"]
    if name == "creativity":
        path = settings["known_bulks"] or download_data("bulks.parquet")
        return Creativity(KnownBulks(path), map_function)
    if name == "bulk_stability":
        path = settings["phases"] or download_data("phases_mp_alexandria.parquet")
        hull = ConvexHull(path, map_function)
        energies = energy_function(sevennet, "mpa", gpus)
        return BulkStability(energies, hull, map_function)
    if name == "surface_stability":
        surrogate = load_model(settings["surrogate_gamma_ref"])
        energies = energy_function(sevennet, "oc20", gpus)
        return SurfaceStability(energies, surrogate, map_function)
    if name in ("composition_diversity", "structure_diversity"):
        vectors = {
            "composition_diversity": composition_vectors,
            "structure_diversity": structure_vectors,
        }
        embed = partial(vectors[name], vae)
        if not reference:
            return Diversity(embed)
        return Diversity(
            embed, torch.cat([embed(batch.to(vae.device)) for batch in reference])
        )
    if name == "overpotential":
        surrogate = load_model(settings["surrogate_gmae"])
        return Overpotential(settings["reaction"], surrogate)
    if name == "relaxed_overpotential":
        device = "cuda" if gpus else "cpu"
        calculator = partial(sevennet_d3, sevennet, device, compiled=bool(gpus))
        pool = SearchPool(calculator, gpus, settings["workers_per_gpu"])
        return RelaxedOverpotential(
            settings["reaction"], pool, settings["configurations"]
        )
    raise ValueError(f"There is no reward term with the name {name!r}.")


if __name__ == "__main__":
    main()
