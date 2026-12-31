"""Command that generates slab units with a trained diffusion model."""

from __future__ import annotations

import os
from collections.abc import Iterable
from io import StringIO
from pathlib import Path

import ase.io
import hydra
from ase import Atoms
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from scalar.checkpoints import load_model
from scalar.generation import generate


@hydra.main(version_base=None, config_path="../config", config_name="generate")
def main(cfg: DictConfig) -> None:
    """Generate slab units and write them to `structures.extxyz`."""
    settings = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    folder = os.path.relpath(HydraConfig.get().runtime.output_dir)
    path = Path(folder) / "structures.extxyz"
    if path.exists():
        raise FileExistsError(f"{path} exists already. Choose another output folder.")
    targets = {
        name: value for name, value in settings["target"].items() if value is not None
    }
    slab_units = generate(
        load_model(cfg.model),
        cfg.n_samples,
        targets,
        cfg.guidance_scale,
        cfg.seed,
        cfg.num_atoms,
        num_steps=cfg.num_steps,
        stochasticity=cfg.stochasticity,
        batch_size=cfg.batch_size,
    )
    _write(path, slab_units)
    print(f"Wrote {len(slab_units)} slab units to {path}.")
    if len(slab_units) < cfg.n_samples:
        print(f"Left out {cfg.n_samples - len(slab_units)} with an impossible cell.")


def _write(path: Path, slab_units: Iterable[Atoms]) -> None:
    """Write slab units with all digits of their coordinates.

    ASE rounds coordinates to eight decimals. On symmetric surfaces, this is enough to
    change the initial configurations of an adsorption search.
    """
    with path.open("w") as file:
        for slab_unit in slab_units:
            rounded = StringIO()
            ase.io.write(rounded, slab_unit, "extxyz", columns=["symbols", "positions"])
            lines = rounded.getvalue().splitlines()[:2]
            positions = slab_unit.positions.tolist()
            for symbol, (x, y, z) in zip(slab_unit.symbols, positions, strict=True):
                lines.append(f"{symbol} {x} {y} {z}")
            file.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
