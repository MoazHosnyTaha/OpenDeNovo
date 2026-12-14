"""Everything a 3D viewer needs for one docked ligand (UI-free).

:func:`build_scene` collects the protein, the docked pose, the co-crystal ligand and
the interactions (see :mod:`opendenovo.interactions`) into one JSON-friendly dict;
:func:`viewer_html` turns it into a self-contained page (3Dmol.js is bundled, no
network needed) that can be shown in a web view or saved as an interactive figure.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml
from rdkit import Chem, rdBase

from opendenovo.interactions import (
    KIND_LABELS,
    ProteinAtom,
    analyze_pose,
    pocket_residues,
    read_protein,
    summarize,
)
from opendenovo.poses import pose_energy, pose_to_mol
from opendenovo.scoring.sbdd import find_pose

ASSETS = Path(__file__).resolve().parent.parent / "assets"
_FULL_PROTEIN_ATOMS = 8000
_CROP_RADIUS = 20.0


class SceneUnavailable(Exception):
    """The run lacks a receptor or pose, so nothing can be shown in 3D."""


def find_receptor(folder: str | Path) -> Path | None:
    """The protein structure a run docked into (cleaned PDB preferred)."""
    folder = Path(folder)
    candidates: list[str] = []
    manifest = folder / "campaign.json"
    if manifest.is_file():
        try:
            target = (
                json.loads(manifest.read_text(encoding="utf-8")).get("target") or {}
            )
            candidates += [target.get("receptor_pdb"), target.get("receptor_pdbqt")]
        except (OSError, ValueError):
            pass
    config = folder / "config.yaml"
    if config.is_file():
        try:
            data = yaml.safe_load(config.read_text(encoding="utf-8")) or {}
            candidates.append((data.get("sbdd") or {}).get("receptor_path"))
        except (OSError, yaml.YAMLError):
            pass
    for name in candidates:
        if name:
            for path in (Path(name), folder / name):
                if path.is_file():
                    return path
    return None


def _cocrystal_block(folder: Path) -> str | None:
    manifest = folder / "campaign.json"
    try:
        target = json.loads(manifest.read_text(encoding="utf-8")).get("target") or {}
    except (OSError, ValueError):
        return None
    ref = target.get("reference_sdf")
    if not ref:
        return None
    for path in (Path(ref), folder / ref):
        if path.is_file():
            with rdBase.BlockLogs():
                for mol in Chem.SDMolSupplier(str(path), removeHs=False):
                    if mol is not None:
                        return Chem.MolToMolBlock(mol)
    return None


def _receptor_text(
    path: Path, atoms: list[ProteinAtom], ligand: Chem.Mol
) -> tuple[str, str]:
    """The receptor as text for the viewer, cropped around the ligand if huge."""
    fmt = "pdbqt" if path.suffix.lower() == ".pdbqt" else "pdb"
    text = path.read_text(encoding="utf-8", errors="ignore")
    if len(atoms) <= _FULL_PROTEIN_ATOMS:
        return text, fmt
    import numpy as np

    coords = np.array(ligand.GetConformer().GetPositions())
    near = {
        (a.chain, a.resnum)
        for a in atoms
        if np.linalg.norm(coords - a.xyz, axis=1).min() <= _CROP_RADIUS
    }
    kept = [
        line
        for line in text.splitlines()
        if line.startswith("ATOM") and (line[21:22].strip(), int(line[22:26])) in near
    ]
    return "\n".join(kept) + "\nEND\n", fmt


def build_scene(
    folder: str | Path, smiles: str, pose_path: str | Path | None = None
) -> dict[str, Any]:
    """The 3D scene of one hit of the run in ``folder``."""
    folder = Path(folder)
    receptor = find_receptor(folder)
    if receptor is None:
        raise SceneUnavailable("This run has no protein structure (ligand-based run?).")
    pose = Path(pose_path) if pose_path and Path(pose_path).is_file() else None
    if pose is None:
        pose = find_pose(folder / "docked_poses", smiles)
    if pose is None:
        raise SceneUnavailable("The docked pose of this molecule was not kept.")
    ligand = pose_to_mol(pose, smiles)
    if ligand is None:
        raise SceneUnavailable("The docked pose could not be read.")
    atoms = read_protein(receptor)
    interactions = analyze_pose(ligand, atoms)
    text, fmt = _receptor_text(receptor, atoms, ligand)
    return {
        "smiles": smiles,
        "energy": pose_energy(pose),
        "receptor": text,
        "receptor_format": fmt,
        "ligand": Chem.MolToMolBlock(ligand),
        "cocrystal": _cocrystal_block(folder),
        "interactions": [i.to_dict() for i in interactions],
        "pocket": [
            [chain or "A", num, name]
            for chain, num, name in pocket_residues(ligand, atoms)
        ],
        "summary": summarize(interactions),
        "kind_labels": KIND_LABELS,
    }


def _template() -> str:
    return (ASSETS / "viewer.html").read_text(encoding="utf-8")


def viewer_html(
    scene: dict[str, Any] | None = None, inline_library: bool = False
) -> str:
    """The viewer page; with ``inline_library`` it needs no other file."""
    lib = (
        "<script>" + (ASSETS / "3Dmol-min.js").read_text(encoding="utf-8") + "</script>"
        if inline_library
        else '<script src="3Dmol-min.js"></script>'
    )
    startup = (
        "setScene(" + json.dumps(scene).replace("</", "<\\/") + ");" if scene else ""
    )
    return _template().replace("%%LIB%%", lib).replace("%%SCENE%%", startup)


def save_interactive_html(scene: dict[str, Any], path: str | Path) -> Path:
    """A self-contained interactive page for a paper's supplement or a colleague."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(viewer_html(scene, inline_library=True), encoding="utf-8")
    return out


__all__ = [
    "ASSETS",
    "SceneUnavailable",
    "build_scene",
    "find_receptor",
    "save_interactive_html",
    "viewer_html",
]
