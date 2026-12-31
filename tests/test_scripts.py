"""The scripts, from their arguments to the files that they write."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from scalar.data.slab_units import ADSORBATES
from scalar.evaluation.energy.electrochemistry import overpotential
from scalar.evaluation.pipeline import MAX_BEAH, MAX_SEAH

SCRIPTS = Path(__file__).parents[1] / "scripts"


def run(script: str, *arguments: object) -> str:
    """Run a script with the arguments that a user would type."""
    command = [sys.executable, str(SCRIPTS / script), *map(str, arguments)]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout


def test_feature_script_starts() -> None:
    script = "extract_surrogate_features.py"
    assert run(script, "--help").startswith("usage:")


def test_phase_table_holds_the_lowest_reliable_energies(tmp_path: Path) -> None:
    def entry(name: str, species: list[str], energy: float, **changes: object) -> dict:
        forces = [[0.0, 0.0, 0.01]] * len(species)
        return {
            "immutable_id": name,
            "nsites": len(species),
            "species_at_sites": species,
            "energy": energy,
            "forces": forces,
        } | changes

    entries = [
        entry("mp-1", ["Pt", "Co"], -10.0),
        # The same composition with a lower energy per atom.
        entry("agm-1", ["Co", "Pt", "Co", "Pt"], -22.0),
        entry("mp-2", ["Co", "Pt"], -30.0, forces=[[0.0, 0.0, 0.06], [0.0] * 3]),
        entry("mp-3", ["Co", "Pt"], -30.0, nsites=1),
        entry("oqmd-1", ["Pt", "Bi"], -30.0),
        entry("agm-2", ["Pt", "Bi"], -9.0, forces=None),
        entry("oqmd-2", ["Pt"], -6.0),
        entry("mp-4", ["Pt", "Pt"], -11.0),
    ]
    (tmp_path / "source").mkdir()
    for part, rows in enumerate((entries[:3], entries[3:])):
        pq.write_table(
            pa.Table.from_pylist(rows), tmp_path / "source" / f"part_{part}.parquet"
        )
    output = tmp_path / "phases.parquet"
    run(
        "build_phase_table.py",
        output,
        f"--source={tmp_path / 'source'}",
        "--workers=2",
    )
    assert pq.read_table(output).to_pylist() == [
        {"chemical_system": system, "formula": formula, "energy": energy, "id": name}
        for system, formula, energy, name in (
            ("Bi-Pt", "Bi1Pt1", -9.0, "agm-2"),
            ("Co-Pt", "Co2Pt2", -22.0, "agm-1"),
            ("Pt", "Pt1", -6.0, "oqmd-2"),
        )
    ]


@pytest.mark.parametrize(
    ("arguments", "fraction"), [((), 0.05), (("--fraction=0.6",), 0.6)]
)
def test_fine_tuning_sets_hold_stable_slab_units_with_low_overpotentials(
    table_path: Path, tmp_path: Path, arguments: tuple[str, ...], fraction: float
) -> None:
    table = pq.read_table(table_path)
    # Each criterion leaves out other slab units.
    for remainder, name in enumerate(("beah", "seah")):
        energies = np.where(np.arange(len(table)) % 4 == remainder, 0.2, 0.0)
        table = table.drop_columns([name]).append_column(name, [energies])
    # Of slab units that occur twice only the first is selected.
    pq.write_table(pa.concat_tables([table, table]), tmp_path / "table.parquet")
    output = tmp_path / "selected.parquet"
    run(
        "select_finetuning_sets.py",
        output,
        f"--table={tmp_path / 'table.parquet'}",
        *arguments,
    )
    labels = {name: table[name].to_numpy() for name in ("beah", "seah")}
    gmae = np.stack([table[f"gmae_{x}"].to_numpy() for x in ADSORBATES], axis=1)
    selected = pq.read_table(output)
    for reaction in ("her", "orr2e", "oer", "orr4e"):
        eta = overpotential(reaction, torch.from_numpy(gmae)).numpy()
        expected = eta <= np.nanquantile([*eta, *eta], fraction)
        expected &= (labels["beah"] < MAX_BEAH) & (labels["seah"] < MAX_SEAH)
        assert expected.any()
        chosen = selected[f"finetuning_{reaction}"].to_numpy()
        assert chosen.tolist() == [*expected, *np.zeros_like(expected)]
