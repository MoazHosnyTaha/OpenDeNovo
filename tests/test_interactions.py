"""Geometric protein-ligand interactions on small hand-built systems."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from opendenovo.interactions import (
    ProteinAtom,
    analyze_pose,
    pocket_residues,
    read_protein,
    summarize,
)


def _ligand(smiles: str) -> Chem.Mol:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=7)
    return mol


def _atom(
    name: str, resname: str, resnum: int, xyz: np.ndarray, element: str | None = None
) -> ProteinAtom:
    return ProteinAtom(
        name, resname, "A", resnum, element or name[0], np.asarray(xyz, dtype=float)
    )


def _away(mol: Chem.Mol, idx: int, distance: float) -> np.ndarray:
    """A point ``distance`` from atom ``idx``, on the side away from the molecule."""
    pos = np.array(mol.GetConformer().GetPositions())
    direction = pos[idx] - pos.mean(axis=0)
    return pos[idx] + direction / np.linalg.norm(direction) * distance


def _hexagon(
    centre: np.ndarray, normal: np.ndarray, radius: float = 1.4
) -> list[np.ndarray]:
    u = np.cross(normal, [1.0, 0.0, 0.0])
    if np.linalg.norm(u) < 0.1:
        u = np.cross(normal, [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    return [
        centre + radius * (np.cos(t) * u + np.sin(t) * v)
        for t in np.linspace(0, 2 * np.pi, 7)[:-1]
    ]


def _ring_plane(mol: Chem.Mol) -> tuple[np.ndarray, np.ndarray]:
    ring = list(mol.GetRingInfo().AtomRings()[0])
    pts = np.array(mol.GetConformer().GetPositions())[ring]
    centre = pts.mean(axis=0)
    return centre, np.linalg.svd(pts - centre)[2][2]


def _kinds(found: list) -> set[str]:
    return {i.kind for i in found}


def test_ligand_donor_to_protein_acceptor_is_a_hydrogen_bond() -> None:
    mol = _ligand("Oc1ccccc1")
    oxygen = next(a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "O")
    found = analyze_pose(mol, [_atom("OD1", "ASP", 86, _away(mol, oxygen, 2.8), "O")])
    (bond,) = [i for i in found if i.kind == "hbond"]
    assert bond.residue == "ASP86A" and 2.7 < bond.distance < 2.9
    assert "ligand donor" in bond.detail


def test_protein_donor_to_ligand_acceptor_is_a_hydrogen_bond() -> None:
    mol = _ligand("CC(=O)C")
    oxygen = next(a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "O")
    found = analyze_pose(mol, [_atom("OG", "SER", 12, _away(mol, oxygen, 2.9), "O")])
    (bond,) = [i for i in found if i.kind == "hbond"]
    assert "protein donor" in bond.detail
    # Two acceptors do not bond with each other.
    assert not [
        i
        for i in analyze_pose(
            mol, [_atom("OD1", "ASP", 1, _away(mol, oxygen, 2.9), "O")]
        )
        if i.kind == "hbond"
    ]


def test_hydrophobic_contact_counts_once_per_residue() -> None:
    mol = _ligand("Cc1ccccc1")
    methyl = next(
        a.GetIdx()
        for a in mol.GetAtoms()
        if a.GetSymbol() == "C" and not a.GetIsAromatic()
    )
    base = _away(mol, methyl, 3.7)
    protein = [
        _atom("CD1", "LEU", 5, base, "C"),
        _atom("CD2", "LEU", 5, base + [0.5, 0.0, 0.0], "C"),
        _atom("CB", "LEU", 5, base + [0.0, 0.5, 0.0], "C"),
    ]
    found = [i for i in analyze_pose(mol, protein) if i.kind == "hydrophobic"]
    assert len(found) == 1 and found[0].residue == "LEU5A" and found[0].distance < 4.0


def test_parallel_and_t_shaped_pi_stacking() -> None:
    mol = _ligand("c1ccccc1")
    centre, normal = _ring_plane(mol)
    names = ("CG", "CD1", "CD2", "CE1", "CE2", "CZ")

    parallel = [
        _atom(n, "PHE", 7, p, "C")
        for n, p in zip(names, _hexagon(centre + normal * 3.8, normal), strict=True)
    ]
    (stack,) = [i for i in analyze_pose(mol, parallel) if i.kind == "pi_stack"]
    assert "parallel" in stack.detail and 3.7 < stack.distance < 3.9

    # A ring standing perpendicular above the ligand ring: T-shaped.
    side = np.cross(normal, [1.0, 0.0, 0.0])
    side /= np.linalg.norm(side)
    tee = [
        _atom(n, "TYR", 9, p, "C")
        for n, p in zip(names, _hexagon(centre + normal * 5.0, side), strict=True)
    ]
    (stack,) = [i for i in analyze_pose(mol, tee) if i.kind == "pi_stack"]
    assert stack.detail == "T-shaped"

    far = [
        _atom(n, "PHE", 7, p, "C")
        for n, p in zip(names, _hexagon(centre + normal * 7.0, normal), strict=True)
    ]
    assert "pi_stack" not in _kinds(analyze_pose(mol, far))


def test_salt_bridge_needs_opposite_charges() -> None:
    acid = _ligand("CC(=O)[O-]")
    oxygen = next(a.GetIdx() for a in acid.GetAtoms() if a.GetFormalCharge() == -1)
    lysine = [_atom("NZ", "LYS", 30, _away(acid, oxygen, 3.0), "N")]
    found = analyze_pose(acid, lysine)
    assert {"salt_bridge", "hbond"} <= _kinds(found) or "salt_bridge" in _kinds(found)
    assert next(i for i in found if i.kind == "salt_bridge").residue == "LYS30A"

    aspartate = [_atom("OD1", "ASP", 31, _away(acid, oxygen, 3.0), "O")]
    assert "salt_bridge" not in _kinds(analyze_pose(acid, aspartate))  # Like charges.

    amine = _ligand("C[NH3+]")
    nitrogen = next(a.GetIdx() for a in amine.GetAtoms() if a.GetFormalCharge() == 1)
    glutamate = [_atom("OE2", "GLU", 40, _away(amine, nitrogen, 2.9), "O")]
    assert "salt_bridge" in _kinds(analyze_pose(amine, glutamate))


def test_nothing_is_reported_beyond_the_cutoffs_or_without_a_pose() -> None:
    mol = _ligand("Oc1ccccc1")
    oxygen = next(a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "O")
    assert (
        analyze_pose(mol, [_atom("OD1", "ASP", 1, _away(mol, oxygen, 5.0), "O")]) == []
    )
    assert analyze_pose(mol, []) == []
    assert (
        analyze_pose(
            Chem.MolFromSmiles("CCO"), [_atom("OD1", "ASP", 1, [0, 0, 0], "O")]
        )
        == []
    )


def test_summary_and_pocket_residues() -> None:
    mol = _ligand("CC(=O)[O-]")
    oxygen = next(a.GetIdx() for a in mol.GetAtoms() if a.GetFormalCharge() == -1)
    protein = [
        _atom("NZ", "LYS", 30, _away(mol, oxygen, 3.0), "N"),
        _atom("CA", "GLY", 99, _away(mol, oxygen, 30.0), "C"),
    ]
    counts = summarize(analyze_pose(mol, protein))
    assert counts["salt_bridge"] == 1 and set(counts) == {
        "hbond",
        "hydrophobic",
        "pi_stack",
        "salt_bridge",
    }
    assert pocket_residues(mol, protein) == [("A", 30, "LYS")]


def test_read_protein_handles_pdb_and_pdbqt(tmp_path: Path) -> None:
    pdb = tmp_path / "p.pdb"
    pdb.write_text(
        "ATOM      1  N   ALA A  10      11.104  13.207   9.500  1.00 20.00           N\n"
        "ATOM      2  CA  ALA A  10      12.104  13.207   9.500  1.00 20.00           C\n"
        "ATOM      3  H   ALA A  10      10.104  13.207   9.500  1.00 20.00           H\n"
        "HETATM    4  O   HOH A 200       1.000   1.000   1.000  1.00 20.00           O\n"
        "ATOM      5  OG  SER B  11       2.000   2.000   2.000  1.00 20.00           O\n",
        encoding="utf-8",
    )
    atoms = read_protein(pdb)
    assert [(a.name, a.residue, a.element) for a in atoms] == [
        ("N", "ALA10A", "N"),
        ("CA", "ALA10A", "C"),
        ("OG", "SER11B", "O"),
    ]
    pdbqt = tmp_path / "p.pdbqt"
    pdbqt.write_text(
        "ATOM      1  N   ALA A  10      11.104  13.207   9.500  1.00  0.00    -0.350 NA\n"
        "ATOM      2  HN  ALA A  10      10.104  13.207   9.500  1.00  0.00     0.163 HD\n"
        "ATOM      3  CZ  PHE A  11       2.000   2.000   2.000  1.00  0.00     0.000 A \n"
        "ATOM      4  OD1 ASP A  12       3.000   3.000   3.000  1.00  0.00    -0.500 OA\n",
        encoding="utf-8",
    )
    assert [(a.name, a.element) for a in read_protein(pdbqt)] == [
        ("N", "N"),
        ("CZ", "C"),
        ("OD1", "O"),
    ]
