"""The commands, from their settings to the files that they write."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import ase.io
import numpy as np
import pyarrow.csv
import pyarrow.parquet as pq
import pytest
import torch
from ase.calculators.emt import EMT
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from pymatgen.core import Structure
from safetensors.torch import load_file

import scalar
from scalar.checkpoints import load_model, save_model
from scalar.evaluation.energy.sevennet import EnergyFunction
from scalar.evaluation.surface.bulk_to_slab_unit import cut_bulk
from scalar.generation import generate
from scalar.models.diffusion.module import LatentDiffusion

CONFIG = Path(scalar.__file__).parent / "config"
EXPERIMENTS = sorted(
    path.relative_to(CONFIG / "experiment").with_suffix("").as_posix()
    for path in (CONFIG / "experiment").rglob("*.yaml")
)
COMMANDS = {
    "vae": "train_vae",
    "base": "train_diffusion",
    "finetune": "train_diffusion",
    "surrogate_gamma_ref": "train_surrogate",
    "surrogate_gmae": "train_surrogate",
}
SMALL = ["model.width=16", "model.num_heads=2", "model.num_layers=1"]


def run(command: str, *arguments: object) -> None:
    """Run a command with the arguments that a user would type."""
    main = importlib.import_module(f"scalar.cli.{command}").main
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sys, "argv", [command, *map(str, arguments)])
        main()


def short_training(table: Path, output: Path) -> list[str]:
    """List the arguments for two epochs with small batches on the CPU."""
    return [
        f"output={output}",
        f"data.path={table}",
        "data.batch_size=8",
        "data.num_workers=0",
        "data.pin_memory=false",
        "trainer.devices=1",
        "trainer.max_epochs=2",
        "+trainer.accelerator=cpu",
        "optimizer.warmup_steps=1",
    ]


def emt(sevennet: str, device: str, compiled: bool = False) -> EMT:
    """Take the place of SevenNet with dispersion corrections."""
    return EMT()


@pytest.mark.parametrize("experiment", EXPERIMENTS)
def test_only_the_reaction_and_the_features_are_left_to_the_user(
    experiment: str,
) -> None:
    command = COMMANDS.get(experiment, "train_rl")
    arguments = [f"experiment={experiment}", "++reaction=oer", "~logger"]
    with initialize_config_dir(str(CONFIG), version_base=None):
        settings = compose(command, arguments)
    assert OmegaConf.missing_keys(settings) <= {"data.features"}


def test_training_from_the_autoencoder_to_a_fine_tuned_model(
    table_path: Path, tmp_path: Path
) -> None:
    folders = [tmp_path / name for name in ("vae", "base", "finetuned")]
    vae, base, finetuned = folders
    run("train_vae", *short_training(table_path, vae), *SMALL)
    computed = ["model.latent_std=null", "model.target_statistics=null"]
    run(
        "train_diffusion",
        f"vae={vae}",
        *short_training(table_path, base),
        *SMALL,
        *computed,
    )
    run(
        "train_diffusion",
        "experiment=finetune",
        "reaction=oer",
        f"init_from={base}",
        *short_training(table_path, finetuned),
    )
    first, second = load_model(base), load_model(finetuned)
    assert first.hparams == second.hparams
    for name, weights in first.vae.state_dict().items():
        assert torch.equal(weights, second.vae.state_dict()[name])
    assert not torch.equal(
        first.denoiser.output.linear.weight, second.denoiser.output.linear.weight
    )


def test_surrogate_is_trained_on_stored_features(
    table_path: Path, tmp_path: Path
) -> None:
    num_atoms = sum(map(len, pq.read_table(table_path)["atomic_numbers"].to_pylist()))
    features = np.random.default_rng(0).normal(size=(num_atoms, 128))
    np.save(tmp_path / "features.npy", features.astype(np.float16))
    run(
        "train_surrogate",
        "experiment=surrogate_gmae",
        f"data.features={tmp_path / 'features.npy'}",
        *short_training(table_path, tmp_path / "surrogate"),
        *SMALL,
        "model.mean=null",
    )
    assert load_model(tmp_path / "surrogate").target == "gmae"


def test_generation_writes_slab_units_with_their_targets(
    diffusion: LatentDiffusion, tmp_path: Path
) -> None:
    save_model(diffusion, tmp_path / "model")
    arguments = [
        f"model={tmp_path / 'model'}",
        f"output={tmp_path / 'generated'}",
        "n_samples=6",
        "num_steps=10",
        "target.O=1.5",
    ]
    run("generate", *arguments)
    slab_units = ase.io.read(tmp_path / "generated" / "structures.extxyz", ":")
    assert 0 < len(slab_units) <= 6
    assert all(slab_unit.info["target_O"] == 1.5 for slab_unit in slab_units)
    # Rounded coordinates would change the results of adsorption searches.
    generated = generate(diffusion, 6, {"O": 1.5}, num_steps=10)
    for written, exact in zip(slab_units, generated, strict=True):
        assert written == exact
        assert np.array_equal(written.positions, exact.positions)
        assert np.array_equal(written.cell, exact.cell)
    with pytest.raises(SystemExit):
        run("generate", *arguments)
    run("generate", "--multirun", *arguments, "seed=0,1")
    first, second = (
        ase.io.read(tmp_path / "generated" / job / "structures.extxyz", ":")
        for job in ("0", "1")
    )
    assert first == slab_units
    assert second != slab_units


def test_interrupted_reinforcement_learning_continues(
    diffusion: LatentDiffusion, table_path: Path, tmp_path: Path
) -> None:
    save_model(diffusion, tmp_path / "model")
    (tmp_path / "sevennet.pth").touch()

    def tune(output: Path, num_loops: int) -> dict[str, torch.Tensor]:
        run(
            "train_rl",
            "~experiment",
            "+name=test",
            f"output={output}",
            f"init_from={tmp_path / 'model'}",
            f"data={table_path}",
            f"sevennet={tmp_path / 'sevennet.pth'}",
            "weights={composition_diversity: 1.0, structure_diversity: 0.5}",
            "reference_set=train",
            f"num_loops={num_loops}",
            "num_groups=2",
            "grpo.group_size=8",
            "grpo.num_steps=5",
            "save_every=1",
        )
        return load_file(output / "model.safetensors")

    complete = tune(tmp_path / "complete", 3)
    interrupted = tune(tmp_path / "interrupted", 2)
    continued = tune(tmp_path / "interrupted", 3)
    assert (tmp_path / "complete" / "loop_000002" / "model.safetensors").exists()
    assert any(not torch.equal(complete[name], interrupted[name]) for name in complete)
    assert all(torch.equal(complete[name], continued[name]) for name in complete)


def test_evaluation_continues_without_repeating_searches(
    alloy: Structure,
    platinum: Structure,
    known_bulks: Path,
    phases: Path,
    emt_energies: EnergyFunction,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    slab_units = cut_bulk(platinum, (1, 1, 1)) + cut_bulk(alloy, (1, 1, 1))
    for slab_unit in slab_units:
        slab_unit.info["target_H"] = 3.5
    ase.io.write(tmp_path / "structures.extxyz", slab_units)
    (tmp_path / "sevennet.pth").touch()
    monkeypatch.setattr(
        "scalar.evaluation.pipeline.energy_function", lambda *_: emt_energies
    )
    monkeypatch.setattr("scalar.cli.evaluate.sevennet_d3", emt)
    output = tmp_path / "evaluated"
    arguments = [
        f"input={tmp_path / 'structures.extxyz'}",
        f"output={output}",
        f"sevennet={tmp_path / 'sevennet.pth'}",
        f"phases={phases}",
        f"known_bulks={known_bulks}",
        "configurations.H=[1,1]",
        "workers=1",
        "workers_per_gpu=1",
    ]
    run("evaluate", *arguments)
    stability = pyarrow.csv.read_csv(output / "results.csv").to_pydict()
    assert stability["novel"] == [True, False]
    assert stability["unique"] == [True, True]
    assert stability["surface_composition"] == ["Pt", "AuCu3"]
    assert stability["min_gcn"] == pytest.approx([7.5, 7.5])
    assert "gmae_H" not in stability
    run("evaluate", *arguments, "adsorbates=H")
    names = ("results.csv", "adsorption.csv", "adsorbed.extxyz")
    results, searches, relaxed = ((output / name).read_text() for name in names)
    header, first, _ = searches.splitlines(keepends=True)
    assert "overpotential_her" in results.splitlines()[0]
    assert len(ase.io.read(output / "adsorbed.extxyz", ":")) == 2
    # Interruptions can leave structures without their rows and an empty file.
    for rows, structures in (
        (searches, relaxed),
        (header + first, relaxed),
        (header, ""),
    ):
        (output / "adsorption.csv").write_text(rows)
        (output / "adsorbed.extxyz").write_text(structures)
        run("evaluate", *arguments, "adsorbates=[H]")
        assert [(output / name).read_text() for name in names] == [
            results,
            searches,
            relaxed,
        ]


def test_evaluation_refuses_unsuitable_input(
    platinum: Structure,
    known_bulks: Path,
    phases: Path,
    emt_energies: EnergyFunction,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    slab_unit = cut_bulk(platinum, (1, 1, 1))[0]
    path = tmp_path / "structures.extxyz"
    ase.io.write(path, slab_unit)
    (tmp_path / "sevennet.pth").touch()
    monkeypatch.setattr(
        "scalar.evaluation.pipeline.energy_function", lambda *_: emt_energies
    )
    arguments = [
        f"input={path}",
        f"output={tmp_path / 'evaluated'}",
        f"sevennet={tmp_path / 'sevennet.pth'}",
        f"phases={phases}",
        f"known_bulks={known_bulks}",
        "workers=1",
    ]
    with pytest.raises(SystemExit):
        run("evaluate", *arguments, "adsorbates=[Oh]")
    assert "have to be among H, O, OH, OOH" in capsys.readouterr().err
    ase.io.write(tmp_path / "structures.cif", slab_unit)
    with pytest.raises(SystemExit):
        run("evaluate", *arguments, f"input={tmp_path / 'structures.cif'}")
    assert "CIF" in capsys.readouterr().err
    run("evaluate", *arguments)
    assert "Warning" not in capsys.readouterr().out
    with pytest.raises(SystemExit):
        run("evaluate", *arguments, "seed=1")
    assert "other settings" in capsys.readouterr().err
    # The formula stays the same.
    slab_unit.set_cell(slab_unit.cell * 1.1, scale_atoms=True)
    ase.io.write(path, slab_unit)
    with pytest.raises(SystemExit):
        run("evaluate", *arguments)
    assert "another input" in capsys.readouterr().err
    slab_unit.set_cell(slab_unit.cell * [[1], [1], [9]])
    ase.io.write(path, slab_unit)
    run("evaluate", *arguments, f"output={tmp_path / 'vacuum'}")
    assert "must not contain vacuum" in capsys.readouterr().out
