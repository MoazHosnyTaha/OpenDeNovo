"""Protein-ligand interactions of a docked pose, from geometry alone.

Detects hydrogen bonds, hydrophobic contacts, pi-stacking and salt bridges between a
ligand (an RDKit molecule with 3D coordinates) and a protein structure (PDB or
PDBQT). Distance and angle thresholds follow common practice (as in PLIP/Arpeggio)
and are listed in :data:`THRESHOLDS`.

This is a transparent geometric check, not a physics calculation: hydrogens of the
protein are not needed, hydrogen bonds are judged by heavy-atom distance, and water
and metal ions are ignored.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rdkit import Chem, RDConfig
from rdkit.Chem import ChemicalFeatures

#: Cut-offs in angstroms (angles in degrees).
THRESHOLDS = {
    "hbond": 3.5,
    "hydrophobic": 4.0,
    "pi_stack": 5.5,
    "pi_parallel_angle": 30.0,
    "pi_t_angle": 60.0,
    "pi_parallel_offset": 2.5,
    "salt_bridge": 4.0,
}

KINDS = ("hbond", "hydrophobic", "pi_stack", "salt_bridge")
KIND_LABELS = {
    "hbond": "Hydrogen bond",
    "hydrophobic": "Hydrophobic contact",
    "pi_stack": "π-stacking",
    "salt_bridge": "Salt bridge",
}

_AD_ELEMENT = {"A": "C", "OA": "O", "NA": "N", "SA": "S", "HD": "H", "HS": "H"}


@dataclass(slots=True)
class ProteinAtom:
    name: str
    resname: str
    chain: str
    resnum: int
    element: str
    xyz: np.ndarray

    @property
    def residue(self) -> str:
        return f"{self.resname}{self.resnum}{self.chain}".strip()


@dataclass(slots=True)
class Interaction:
    kind: str
    residue: str  # e.g. "ASP86A"
    resname: str
    resnum: int
    chain: str
    ligand_point: tuple[float, float, float]
    protein_point: tuple[float, float, float]
    distance: float
    detail: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "residue": self.residue,
            "resname": self.resname,
            "resnum": self.resnum,
            "chain": self.chain,
            "a": list(self.ligand_point),
            "b": list(self.protein_point),
            "distance": round(self.distance, 2),
            "detail": self.detail,
        }


# ----------------------------------------------------------------------- reading
def read_protein(path: str | Path) -> list[ProteinAtom]:
    """Heavy atoms of the protein (no water, no ligands) from a PDB or PDBQT file."""
    atoms: list[ProteinAtom] = []
    for line in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.startswith("ATOM"):
            continue
        try:
            xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            resnum = int(line[22:26])
        except ValueError:
            continue
        name = line[12:16].strip()
        raw = (line[76:78].strip() if len(line) >= 78 else "") or (
            line[77:79].strip() if len(line) >= 79 else ""
        )
        if path and str(path).lower().endswith(".pdbqt"):
            ad = line[77:].strip()
            element = _AD_ELEMENT.get(
                ad, ad[:1].upper() + ad[1:2].lower() if ad else ""
            )
        else:
            element = raw.capitalize() or "".join(c for c in name if c.isalpha())[:1]
        if element == "H" or element == "D":
            continue
        atoms.append(
            ProteinAtom(
                name=name,
                resname=line[17:20].strip(),
                chain=line[21:22].strip(),
                resnum=resnum,
                element=element,
                xyz=xyz,
            )
        )
    return atoms


# ------------------------------------------------------------- residue knowledge
_BACKBONE_DONOR = "N"  # Not for PRO.
_DONORS: dict[str, set[str]] = {
    "ARG": {"NE", "NH1", "NH2"},
    "ASN": {"ND2"},
    "GLN": {"NE2"},
    "HIS": {"ND1", "NE2"},
    "LYS": {"NZ"},
    "SER": {"OG"},
    "THR": {"OG1"},
    "TRP": {"NE1"},
    "TYR": {"OH"},
}
_ACCEPTORS: dict[str, set[str]] = {
    "ASP": {"OD1", "OD2"},
    "GLU": {"OE1", "OE2"},
    "ASN": {"OD1"},
    "GLN": {"OE1"},
    "HIS": {"ND1", "NE2"},
    "SER": {"OG"},
    "THR": {"OG1"},
    "TYR": {"OH"},
}
_HYDROPHOBIC: dict[str, set[str]] = {
    "ALA": {"CB"},
    "VAL": {"CB", "CG1", "CG2"},
    "LEU": {"CB", "CG", "CD1", "CD2"},
    "ILE": {"CB", "CG1", "CG2", "CD1"},
    "MET": {"CB", "CG", "CE"},
    "PRO": {"CB", "CG", "CD"},
    "CYS": {"CB"},
    "PHE": {"CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"},
    "TYR": {"CB", "CG", "CD1", "CD2", "CE1", "CE2"},
    "TRP": {"CB", "CG", "CD1", "CD2", "CE2", "CE3", "CZ2", "CZ3", "CH2"},
    "LYS": {"CB", "CG", "CD"},
    "ARG": {"CB", "CG"},
}
_RINGS: dict[str, list[tuple[str, ...]]] = {
    "PHE": [("CG", "CD1", "CD2", "CE1", "CE2", "CZ")],
    "TYR": [("CG", "CD1", "CD2", "CE1", "CE2", "CZ")],
    "TRP": [
        ("CG", "CD1", "NE1", "CE2", "CD2"),
        ("CD2", "CE2", "CZ2", "CH2", "CZ3", "CE3"),
    ],
    "HIS": [("CG", "ND1", "CD2", "CE1", "NE2")],
}
_POSITIVE: dict[str, set[str]] = {"LYS": {"NZ"}, "ARG": {"NE", "NH1", "NH2"}}
_NEGATIVE: dict[str, set[str]] = {"ASP": {"OD1", "OD2"}, "GLU": {"OE1", "OE2"}}

_FACTORY: ChemicalFeatures.MolChemicalFeatureFactory | None = None


def _factory() -> ChemicalFeatures.MolChemicalFeatureFactory:
    global _FACTORY
    if _FACTORY is None:
        _FACTORY = ChemicalFeatures.BuildFeatureFactory(
            str(Path(RDConfig.RDDataDir) / "BaseFeatures.fdef")
        )
    return _FACTORY


def _is_donor(atom: ProteinAtom) -> bool:
    if atom.name == _BACKBONE_DONOR:
        return atom.resname != "PRO"
    return atom.name in _DONORS.get(atom.resname, ())


def _is_acceptor(atom: ProteinAtom) -> bool:
    return atom.name in ("O", "OXT") or atom.name in _ACCEPTORS.get(atom.resname, ())


def _plane(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    centre = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - centre)
    return centre, vt[2]


def _xyz(p: np.ndarray) -> tuple[float, float, float]:
    return (round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3))


# ---------------------------------------------------------------------- analysis
def _prepared(ligand: Chem.Mol) -> Chem.Mol:
    """A copy with rings, aromaticity and valences known (poses may be unsanitized)."""
    mol = Chem.Mol(ligand)
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        mol.UpdatePropertyCache(strict=False)
        Chem.GetSymmSSSR(mol)
        Chem.SetAromaticity(mol)
    return mol


def analyze_pose(
    ligand: Chem.Mol, protein: list[ProteinAtom], conf_id: int = -1
) -> list[Interaction]:
    """All interactions between ``ligand`` (3D) and ``protein``, nearest first."""
    if not protein or ligand.GetNumConformers() == 0:
        return []
    ligand = _prepared(ligand)
    coords = np.array(ligand.GetConformer(conf_id).GetPositions())
    pxyz = np.array([a.xyz for a in protein])

    def near(idx: int, cutoff: float) -> np.ndarray:
        return np.where(np.linalg.norm(pxyz - coords[idx], axis=1) <= cutoff)[0]

    found: list[Interaction] = []

    def add(
        kind: str, lig: np.ndarray, atom: np.ndarray, prot: ProteinAtom, detail: str
    ) -> None:
        found.append(
            Interaction(
                kind,
                prot.residue,
                prot.resname,
                prot.resnum,
                prot.chain,
                _xyz(lig),
                _xyz(atom),
                float(np.linalg.norm(lig - atom)),
                detail,
            )
        )

    # -- hydrogen bonds: ligand donor <-> protein acceptor and the reverse.
    donors, acceptors = set(), set()
    for feat in _factory().GetFeaturesForMol(ligand):
        if feat.GetFamily() == "Donor":
            donors.update(feat.GetAtomIds())
        elif feat.GetFamily() == "Acceptor":
            acceptors.update(feat.GetAtomIds())
    seen_pairs: set[tuple[int, int]] = set()
    for idx in sorted(donors | acceptors):
        for j in near(idx, THRESHOLDS["hbond"]):
            atom = protein[j]
            if atom.element not in ("N", "O"):
                continue
            role = None
            if idx in donors and _is_acceptor(atom):
                role = "ligand donor → protein acceptor"
            elif idx in acceptors and _is_donor(atom):
                role = "protein donor → ligand acceptor"
            if role and (idx, int(j)) not in seen_pairs:
                seen_pairs.add((idx, int(j)))
                add("hbond", coords[idx], atom.xyz, atom, f"{role} ({atom.name})")

    # -- hydrophobic contacts: one per residue (the closest pair).
    apolar = [
        a.GetIdx()
        for a in ligand.GetAtoms()
        if a.GetAtomicNum() == 6
        and all(n.GetAtomicNum() in (1, 6) for n in a.GetNeighbors())
    ]
    closest: dict[str, tuple[float, int, int]] = {}
    for idx in apolar:
        for j in near(idx, THRESHOLDS["hydrophobic"]):
            atom = protein[j]
            if atom.element == "C" and atom.name in _HYDROPHOBIC.get(atom.resname, ()):
                d = float(np.linalg.norm(coords[idx] - atom.xyz))
                if atom.residue not in closest or d < closest[atom.residue][0]:
                    closest[atom.residue] = (d, idx, int(j))
    for _d, idx, j in closest.values():
        add(
            "hydrophobic", coords[idx], protein[j].xyz, protein[j], f"{protein[j].name}"
        )

    # -- pi-stacking: ligand aromatic rings vs PHE/TYR/TRP/HIS rings.
    index = {(a.resnum, a.chain, a.resname, a.name): a for a in protein}
    ring_atoms = [
        r
        for r in ligand.GetRingInfo().AtomRings()
        if all(ligand.GetAtomWithIdx(i).GetIsAromatic() for i in r)
    ]
    residues = {(a.resnum, a.chain, a.resname) for a in protein if a.resname in _RINGS}
    for ring in ring_atoms:
        lig_centre, lig_normal = _plane(coords[list(ring)])
        for resnum, chain, resname in residues:
            for names in _RINGS[resname]:
                members = [index.get((resnum, chain, resname, n)) for n in names]
                if any(m is None for m in members):
                    continue
                pts = np.array([m.xyz for m in members if m is not None])
                centre, normal = _plane(pts)
                dist = float(np.linalg.norm(lig_centre - centre))
                if dist > THRESHOLDS["pi_stack"]:
                    continue
                angle = float(
                    np.degrees(
                        np.arccos(min(1.0, abs(float(np.dot(lig_normal, normal)))))
                    )
                )
                offset = float(
                    np.linalg.norm(
                        (centre - lig_centre)
                        - np.dot(centre - lig_centre, lig_normal) * lig_normal
                    )
                )
                if (
                    angle <= THRESHOLDS["pi_parallel_angle"]
                    and offset <= THRESHOLDS["pi_parallel_offset"]
                ):
                    detail = f"parallel, offset {offset:.1f} Å"
                elif angle >= THRESHOLDS["pi_t_angle"]:
                    detail = "T-shaped"
                else:
                    continue
                first = members[0]
                assert first is not None
                add("pi_stack", lig_centre, centre, first, detail)

    # -- salt bridges: formally charged ligand atoms vs charged side chains.
    for atom in ligand.GetAtoms():
        charge = atom.GetFormalCharge()
        if charge == 0 or atom.GetAtomicNum() not in (7, 8, 15, 16):
            continue
        table = _NEGATIVE if charge > 0 else _POSITIVE
        best: dict[str, tuple[float, int]] = {}
        for j in near(atom.GetIdx(), THRESHOLDS["salt_bridge"]):
            p = protein[j]
            if p.name in table.get(p.resname, ()):
                d = float(np.linalg.norm(coords[atom.GetIdx()] - p.xyz))
                if p.residue not in best or d < best[p.residue][0]:
                    best[p.residue] = (d, int(j))
        for _d, j in best.values():
            add(
                "salt_bridge",
                coords[atom.GetIdx()],
                protein[j].xyz,
                protein[j],
                "charge pair",
            )

    return sorted(found, key=lambda i: (KINDS.index(i.kind), i.distance))


def summarize(interactions: Iterable[Interaction]) -> dict[str, int]:
    """Number of interactions per kind (all kinds present, zeros included)."""
    counts = Counter(i.kind for i in interactions)
    return {k: counts.get(k, 0) for k in KINDS}


def pocket_residues(
    ligand: Chem.Mol, protein: list[ProteinAtom], cutoff: float = 5.0
) -> list[tuple[str, int, str]]:
    """(chain, number, name) of residues within ``cutoff`` Å of the ligand."""
    if ligand.GetNumConformers() == 0 or not protein:
        return []
    coords = np.array(ligand.GetConformer().GetPositions())
    pxyz = np.array([a.xyz for a in protein])
    d = np.linalg.norm(pxyz[:, None, :] - coords[None, :, :], axis=2).min(axis=1)
    keep = {
        (a.chain, a.resnum, a.resname)
        for a, dist in zip(protein, d, strict=True)
        if dist <= cutoff
    }
    return sorted(keep, key=lambda r: (r[0], r[1]))


__all__ = [
    "KINDS",
    "KIND_LABELS",
    "THRESHOLDS",
    "Interaction",
    "ProteinAtom",
    "analyze_pose",
    "pocket_residues",
    "read_protein",
    "summarize",
]
