"""Read docked poses (Uni-Dock PDBQT / GNINA SDF) back into RDKit molecules."""

from __future__ import annotations

from pathlib import Path

from rdkit import Chem, rdBase
from rdkit.Chem import AllChem

from opendenovo.scoring.sbdd import parse_pdbqt_affinity, parse_sdf_affinity

# AutoDock atom types -> chemical element. Hydrogens are dropped: the pose keeps the
# docked heavy-atom coordinates and hydrogens are rebuilt on them afterwards.
_AD_TYPE_ELEMENT = {
    "A": "C",
    "C": "C",
    "N": "N",
    "NA": "N",
    "NS": "N",
    "O": "O",
    "OA": "O",
    "OS": "O",
    "S": "S",
    "SA": "S",
    "P": "P",
    "F": "F",
    "CL": "Cl",
    "BR": "Br",
    "I": "I",
    "B": "B",
    "SI": "Si",
    "SE": "Se",
}
_HYDROGEN_TYPES = {"H", "HD", "HS"}


def pose_energy(path: str | Path | None) -> float | None:
    """Best docking energy (kcal/mol) stored in a Uni-Dock or GNINA pose file."""
    if not path:
        return None
    p = Path(path)
    if p.suffix.lower() == ".pdbqt":
        return parse_pdbqt_affinity(p)
    if p.suffix.lower() == ".sdf":
        return parse_sdf_affinity(p)
    return None


def _first_pdbqt_model_as_pdb(path: Path) -> str | None:
    """First (best) PDBQT model as a heavy-atom PDB block with element symbols."""
    lines: list[str] = []
    in_model = False
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        tag = raw[:6].strip()
        if tag == "MODEL":
            if in_model:
                break
            in_model = True
        elif tag == "ENDMDL":
            break
        elif tag in ("ATOM", "HETATM"):
            ad_type = raw[77:].strip().upper() or raw[12:16].strip().upper()
            if ad_type in _HYDROGEN_TYPES:
                continue
            element = _AD_TYPE_ELEMENT.get(ad_type)
            if element is None:
                return None  # Unknown type (e.g. a metal): cannot be mapped safely.
            try:
                x, y, z = (float(raw[s:e]) for s, e in ((30, 38), (38, 46), (46, 54)))
            except ValueError:
                return None
            serial = len(lines) + 1
            name = f"{element}{serial}"[:4]
            lines.append(
                f"HETATM{serial:5d} {name:<4s} LIG A   1    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {element:>2s}"
            )
    if not lines:
        return None
    return "\n".join(lines) + "\nEND\n"


def pose_to_mol(pose_path: str | Path | None, smiles: str) -> Chem.Mol | None:
    """Docked pose as an RDKit molecule with bond orders and hydrogens.

    PDBQT carries coordinates but no bond orders, so the molecule's own SMILES is
    used as the template (the heavy-atom graph is identical to what was docked).
    Returns None when the file is missing or cannot be matched to ``smiles``.
    """
    if not pose_path:
        return None
    path = Path(pose_path)
    if not path.is_file():
        return None

    with rdBase.BlockLogs():
        if path.suffix.lower() == ".sdf":
            for mol in Chem.SDMolSupplier(str(path), removeHs=False, sanitize=False):
                if mol is not None:
                    return mol
            return None
        if path.suffix.lower() != ".pdbqt":
            return None

        block = _first_pdbqt_model_as_pdb(path)
        template = Chem.MolFromSmiles(smiles)
        if block is None or template is None:
            return None
        raw = Chem.MolFromPDBBlock(
            block, sanitize=False, removeHs=False, proximityBonding=True
        )
        if raw is None or raw.GetNumAtoms() != template.GetNumHeavyAtoms():
            return None
        try:
            mol = AllChem.AssignBondOrdersFromTemplate(template, raw)
            Chem.SanitizeMol(mol)
            Chem.AssignStereochemistryFrom3D(mol)
            return Chem.AddHs(mol, addCoords=True)
        except (ValueError, Chem.rdchem.MolSanitizeException):
            return None
