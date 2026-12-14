from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from opendenovo.poses import pose_energy, pose_to_mol
from opendenovo.reporting.html import (
    docking_affinity,
    export_triaged_csv,
    export_triaged_sdf,
    generate_html_report,
)
from opendenovo.triage.filters import TriagedMolecule

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
_TYPES = {"C": "C", "N": "N", "O": "OA", "Cl": "Cl", "F": "F"}


def _embedded(smiles: str, seed: int = 7) -> Chem.Mol:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=seed)
    return mol


def _pdbqt_model(mol: Chem.Mol, energy: float, shift: float = 0.0) -> str:
    """Format a molecule like a Uni-Dock PDBQT model (no bond orders, polar H as HD)."""
    conf = mol.GetConformer()
    lines = ["MODEL 1", f"REMARK VINA RESULT:   {energy:.3f}      0.000      0.000"]
    for atom in mol.GetAtoms():
        symbol = atom.GetSymbol()
        if symbol == "H":
            ad = "HD" if atom.GetNeighbors()[0].GetSymbol() in "NO" else "H"
        elif symbol == "C":
            ad = "A" if atom.GetIsAromatic() else "C"
        else:
            ad = _TYPES[symbol]
        p = conf.GetAtomPosition(atom.GetIdx())
        lines.append(
            f"ATOM  {atom.GetIdx() + 1:5d} {symbol:<2s}   UNL     1    "
            f"{p.x + shift:8.3f}{p.y:8.3f}{p.z:8.3f}  0.00  0.00    +0.000 {ad:<2s}"
        )
    lines.append("ENDMDL")
    return "\n".join(lines) + "\n"


@pytest.fixture
def pose_file(tmp_path: Path) -> tuple[Path, Chem.Mol]:
    mol = _embedded(ASPIRIN)
    path = tmp_path / "pose.pdbqt"
    # Second model is worse and shifted: only the first model may be used.
    path.write_text(
        _pdbqt_model(mol, -8.5).replace("ENDMDL\n", "ENDMDL\n")
        + _pdbqt_model(mol, -7.0, shift=50.0).replace("MODEL 1", "MODEL 2")
    )
    return path, mol


def test_pose_to_mol_restores_bond_orders_and_keeps_docked_coordinates(
    pose_file: tuple[Path, Chem.Mol],
) -> None:
    path, original = pose_file
    mol = pose_to_mol(path, ASPIRIN)
    assert mol is not None
    heavy = Chem.RemoveHs(mol)
    assert Chem.MolToSmiles(heavy) == Chem.MolToSmiles(Chem.MolFromSmiles(ASPIRIN))
    assert sum(b.GetIsAromatic() for b in heavy.GetBonds()) == 6
    assert any(b.GetBondTypeAsDouble() == 2.0 for b in heavy.GetBonds())  # C=O
    # Hydrogens were rebuilt; heavy-atom coordinates are the docked ones (model 1).
    assert mol.GetNumAtoms() == original.GetNumAtoms()
    src = original.GetConformer().GetPositions()
    got = mol.GetConformer().GetPositions()
    heavy_idx = [a.GetIdx() for a in original.GetAtoms() if a.GetAtomicNum() > 1]
    assert np.allclose(got[: len(heavy_idx)], src[heavy_idx], atol=1e-2)


def test_pose_energy_reads_best_model_for_pdbqt_and_sdf(
    pose_file: tuple[Path, Chem.Mol], tmp_path: Path
) -> None:
    path, mol = pose_file
    assert pose_energy(path) == -8.5
    sdf = tmp_path / "p.sdf"
    mol.SetProp("minimizedAffinity", "-9.25")
    writer = Chem.SDWriter(str(sdf))
    writer.write(mol)
    writer.close()
    assert pose_energy(sdf) == -9.25
    assert pose_energy(None) is None and pose_energy(tmp_path / "none.pdbqt") is None
    assert pose_energy(tmp_path / "x.txt") is None
    loaded = pose_to_mol(sdf, ASPIRIN)
    assert loaded is not None and loaded.GetNumConformers() == 1


@pytest.mark.parametrize(
    "smiles",
    ["CCO", "c1ccccc1", ASPIRIN + "C", "not_a_smiles"],  # Wrong molecule.
)
def test_pose_that_does_not_match_the_smiles_is_rejected(
    pose_file: tuple[Path, Chem.Mol], smiles: str
) -> None:
    assert pose_to_mol(pose_file[0], smiles) is None


def test_missing_empty_and_unmappable_poses_return_none(tmp_path: Path) -> None:
    assert pose_to_mol(None, "CCO") is None
    assert pose_to_mol(tmp_path / "missing.pdbqt", "CCO") is None
    empty = tmp_path / "e.pdbqt"
    empty.write_text("REMARK nothing\n")
    assert pose_to_mol(empty, "CCO") is None
    metal = tmp_path / "m.pdbqt"
    metal.write_text(
        "MODEL 1\nATOM      1 Zn   UNL     1       0.000   0.000   0.000"
        "  0.00  0.00    +0.000 Zn\nENDMDL\n"
    )
    assert pose_to_mol(metal, "[Zn]") is None
    assert pose_to_mol(tmp_path / "pose.mol2", "CCO") is None


def _rec(smiles: str, pose: Path | None, components: dict[str, float] | None = None):
    rec = TriagedMolecule(smiles, smiles, "", raw_score=0.7, qed=0.5, sa_score=2.0)
    rec.pose_path = str(pose) if pose else None
    rec.component_scores = components or {}
    rec.passed_all = True
    return rec


def test_docking_affinity_prefers_scored_value_then_pose_file(
    pose_file: tuple[Path, Chem.Mol],
) -> None:
    path, _ = pose_file
    assert docking_affinity(_rec(ASPIRIN, path, {"unidock_raw": -11.1})) == -11.1
    assert docking_affinity(_rec(ASPIRIN, path)) == -8.5
    assert docking_affinity(_rec(ASPIRIN, None)) is None


def test_sdf_export_uses_docked_pose_and_labels_fallbacks(
    pose_file: tuple[Path, Chem.Mol], tmp_path: Path
) -> None:
    path, original = pose_file
    records = [_rec(ASPIRIN, path, {"unidock_raw": -8.5}), _rec("CCCCO", None)]
    out = tmp_path / "hits.sdf"
    assert export_triaged_sdf(records, out) == 2
    mols = list(Chem.SDMolSupplier(str(out), removeHs=False))
    docked, embedded = mols
    assert docked.GetProp("Pose_Source") == "docked"
    assert docked.GetProp("Docking_Affinity_kcal_mol") == "-8.500"
    first_heavy = original.GetConformer().GetAtomPosition(0)
    assert np.allclose(
        list(docked.GetConformer().GetAtomPosition(0)),
        [first_heavy.x, first_heavy.y, first_heavy.z],
        atol=1e-2,
    )
    assert embedded.GetProp("Pose_Source") == "embedded"
    assert not embedded.HasProp("Docking_Affinity_kcal_mol")


def test_hits_csv_has_docking_affinity_and_pose_path(
    pose_file: tuple[Path, Chem.Mol], tmp_path: Path
) -> None:
    path, _ = pose_file
    out = tmp_path / "hits.csv"
    export_triaged_csv(
        [_rec(ASPIRIN, path, {"unidock_raw": -8.5}), _rec("CCCCO", None)], out
    )
    rows = list(csv.DictReader(out.open()))
    assert rows[0]["docking_affinity"] == "-8.5" and rows[0]["pose_path"] == str(path)
    assert rows[1]["docking_affinity"] == "" and rows[1]["pose_path"] == ""


def test_report_shows_docking_energy_badge(
    pose_file: tuple[Path, Chem.Mol], tmp_path: Path
) -> None:
    path, _ = pose_file
    out = generate_html_report(
        [_rec(ASPIRIN, path, {"unidock_raw": -8.5})],
        {"project_name": "t"},
        tmp_path / "r.html",
    )
    assert "Dock -8.5 kcal/mol" in out.read_text()
