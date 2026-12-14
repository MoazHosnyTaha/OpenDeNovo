"""Offline PDB analysis: binding-site detection, receptor cleaning, box sizing.

Everything here works on PDB *text* and local tools only (no network), so it is fast,
deterministic and unit-testable. Network lookups (template SMILES, UniProt, ChEMBL)
live in :mod:`opendenovo.structure.rcsb` and are injected by the caller.
"""

from __future__ import annotations

import re
import shutil
import tempfile
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem
from scipy.spatial import cKDTree

from opendenovo._proc import run_command

PDB_ID_RE = re.compile(r"^[0-9][A-Za-z0-9]{3}$")

# Crystallization additives, buffers, ions, glycans and lipids that are never the
# pharmacological ligand. HOH/ions are dropped from the receptor as well.
EXCLUDED_HET: frozenset[str] = frozenset(
    {
        "HOH",
        "WAT",
        "DOD",
        "H2O",
        "SO4",
        "PO4",
        "GOL",
        "EDO",
        "PEG",
        "PGE",
        "PG4",
        "PGO",
        "P6G",
        "1PE",
        "2PE",
        "12P",
        "MPD",
        "DMS",
        "DMSO",
        "ACT",
        "ACY",
        "ACE",
        "FMT",
        "TRS",
        "EPE",
        "MES",
        "BME",
        "DTT",
        "DTV",
        "CIT",
        "TLA",
        "BCT",
        "CAC",
        "IMD",
        "NO3",
        "SCN",
        "AZI",
        "NH4",
        "FLC",
        "MLI",
        "OXL",
        "TAR",
        "SIN",
        "MLA",
        "PO3",
        "PI",
        "2HP",
        "IPA",
        "IPH",
        "EOH",
        "MOH",
        "BU3",
        "BUD",
        "15P",
        "PE4",
        "PEU",
        "CL",
        "BR",
        "IOD",
        "NA",
        "K",
        "MG",
        "CA",
        "ZN",
        "MN",
        "FE",
        "FE2",
        "CU",
        "CU1",
        "NI",
        "CO",
        "CD",
        "HG",
        "SR",
        "CS",
        "LI",
        "RB",
        "BA",
        "PB",
        "TL",
        "PT",
        "AU",
        "AG",
        "AL",
        "GA",
        "XE",
        "F",
        "YB",
        "NAG",
        "NDG",
        "BMA",
        "MAN",
        "FUC",
        "GAL",
        "GLC",
        "BGC",
        "SIA",
        "NGA",
        "A2G",
        "LAT",
        "MAL",
        "SUC",
        "TRE",
        "BOG",
        "LDA",
        "LMT",
        "DDM",
        "OLC",
        "PLM",
        "MYR",
        "OCT",
        "STE",
        "OLA",
        "CLR",
        "PEE",
        "POPC",
    }
)

# Natural cofactors: legitimate ligands but rarely the *drug* site, so they are only
# selected when nothing else binds the protein or when the user names them.
COFACTORS: frozenset[str] = frozenset(
    {
        "HEM",
        "HEC",
        "HEA",
        "HEB",
        "FAD",
        "FMN",
        "NAD",
        "NAP",
        "NDP",
        "NAI",
        "COA",
        "PLP",
        "TPP",
        "PQQ",
        "SF4",
        "FES",
    }
)

WATER_NAMES = frozenset({"HOH", "WAT", "DOD", "H2O"})
# Metals near the pocket are reported; Vina-family scoring cannot model them.
_METALS: frozenset[str] = frozenset(
    {
        "ZN",
        "MG",
        "MN",
        "FE",
        "FE2",
        "CU",
        "CU1",
        "NI",
        "CO",
        "CD",
        "HG",
        "CA",
        "K",
        "NA",
    }
)
_HYDROGENS = frozenset({"H", "D"})


class StructureError(ValueError):
    """Raised for unusable PDB input (bad ID, no ligand, ligand not found, ...)."""


def normalize_pdb_id(value: str) -> str:
    """Validate and upper-case a 4-character PDB identifier."""
    pdb_id = str(value).strip().upper()
    if not PDB_ID_RE.match(pdb_id):
        raise StructureError(
            f"'{value}' is not a valid PDB ID (expected 4 characters such as 1AQ1)."
        )
    return pdb_id


@dataclass(slots=True)
class PdbAtom:
    record: str
    serial: int
    name: str
    altloc: str
    resname: str
    chain: str
    resseq: int
    icode: str
    xyz: tuple[float, float, float]
    element: str
    line: str

    @property
    def is_hydrogen(self) -> bool:
        return self.element in _HYDROGENS


def parse_pdb(text: str) -> list[PdbAtom]:
    """Parse ATOM/HETATM records of the first model (NMR ensembles use model 1)."""
    atoms: list[PdbAtom] = []
    for raw in text.splitlines():
        if raw.startswith("ENDMDL"):
            break
        if not (raw.startswith("ATOM") or raw.startswith("HETATM")):
            continue
        line = raw.ljust(80)
        try:
            xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
            resseq = int(line[22:26])
            serial = int(line[6:11])
        except ValueError:
            continue
        name = line[12:16].strip()
        element = line[76:78].strip().upper()
        if not element:
            stripped = re.sub(r"[^A-Za-z]", "", name)
            element = stripped[:1].upper()
        atoms.append(
            PdbAtom(
                record=line[0:6].strip(),
                serial=serial,
                name=name,
                altloc=line[16].strip(),
                resname=line[17:20].strip().upper(),
                chain=line[21].strip() or "A",
                resseq=resseq,
                icode=line[26].strip(),
                xyz=xyz,
                element=element,
                line=raw,
            )
        )
    return atoms


def _is_protein_atom(atom: PdbAtom) -> bool:
    return atom.record == "ATOM" or atom.resname == "MSE"


@dataclass(slots=True)
class LigandSite:
    """A candidate small-molecule binding site observed in the crystal structure."""

    resname: str
    chain: str
    resseq: int
    icode: str
    heavy_atoms: int
    contacts: int
    centroid: tuple[float, float, float]
    extent: tuple[float, float, float]
    is_cofactor: bool
    score: float
    atom_indices: list[int] = field(default_factory=list, repr=False)

    @property
    def key(self) -> str:
        return f"{self.resname}:{self.chain}:{self.resseq}{self.icode}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "resname": self.resname,
            "chain": self.chain,
            "resseq": self.resseq,
            "heavy_atoms": self.heavy_atoms,
            "protein_contacts": self.contacts,
            "centroid": [round(v, 3) for v in self.centroid],
            "extent": [round(v, 3) for v in self.extent],
            "is_cofactor": self.is_cofactor,
            "score": round(self.score, 3),
        }


def find_ligand_sites(
    atoms: Sequence[PdbAtom],
    min_heavy_atoms: int = 6,
    contact_cutoff: float = 4.5,
    min_contacts: int = 8,
) -> list[LigandSite]:
    """Rank HETATM groups by how deeply they engage the protein.

    Ranking uses the number of protein heavy atoms within ``contact_cutoff`` of the
    ligand (a pocket-engagement measure) rather than raw atom count, so a large
    surface-bound detergent or a glycan loses to a smaller, buried inhibitor.
    Cofactors are down-weighted rather than discarded.
    """
    protein_idx = [
        i for i, a in enumerate(atoms) if _is_protein_atom(a) and not a.is_hydrogen
    ]
    if not protein_idx:
        return []
    tree = cKDTree(np.array([atoms[i].xyz for i in protein_idx]))

    groups: dict[tuple[str, str, int, str], list[int]] = defaultdict(list)
    for i, atom in enumerate(atoms):
        if atom.record != "HETATM" or atom.resname == "MSE":
            continue
        if atom.resname in EXCLUDED_HET or atom.is_hydrogen:
            continue
        if atom.altloc not in ("", "A"):
            continue
        groups[(atom.resname, atom.chain, atom.resseq, atom.icode)].append(i)

    sites: list[LigandSite] = []
    for (resname, chain, resseq, icode), idx in groups.items():
        if len(idx) < min_heavy_atoms:
            continue
        coords = np.array([atoms[i].xyz for i in idx])
        near = tree.query_ball_point(coords, r=contact_cutoff)
        contacts = len({j for hits in near for j in hits})
        if contacts < min_contacts:
            continue
        cofactor = resname in COFACTORS
        score = (contacts + 0.2 * len(idx)) * (0.25 if cofactor else 1.0)
        centroid = coords.mean(axis=0)
        extent = coords.max(axis=0) - coords.min(axis=0)
        sites.append(
            LigandSite(
                resname=resname,
                chain=chain,
                resseq=resseq,
                icode=icode,
                heavy_atoms=len(idx),
                contacts=contacts,
                centroid=(float(centroid[0]), float(centroid[1]), float(centroid[2])),
                extent=(float(extent[0]), float(extent[1]), float(extent[2])),
                is_cofactor=cofactor,
                score=float(score),
                atom_indices=idx,
            )
        )
    sites.sort(key=lambda s: s.score, reverse=True)
    return sites


def select_ligand_site(
    sites: Sequence[LigandSite],
    ligand: str | None = None,
    chain: str | None = None,
) -> LigandSite:
    """Pick the binding site: an explicit ``RES[:CHAIN[:SEQ]]`` spec or the best one."""
    if not sites:
        raise StructureError(
            "No drug-like co-crystallized ligand found in this structure. Provide the "
            "binding-site center manually or choose a holo structure."
        )
    pool = list(sites)
    if chain:
        pool = [s for s in pool if s.chain == chain]
    if ligand:
        parts = ligand.strip().upper().split(":")
        wanted = [
            s
            for s in pool
            if s.resname == parts[0]
            and (len(parts) < 2 or not parts[1] or s.chain == parts[1])
            and (len(parts) < 3 or not parts[2] or f"{s.resseq}{s.icode}" == parts[2])
        ]
        if not wanted:
            avail = ", ".join(s.key for s in sites)
            raise StructureError(
                f"Ligand '{ligand}' not found among binding sites. Available: {avail}."
            )
        return wanted[0]
    if not pool:
        raise StructureError(f"No ligand binding site found on chain '{chain}'.")
    non_cofactor = [s for s in pool if not s.is_cofactor]
    ranked = non_cofactor or pool
    best = ranked[0]
    # Symmetric copies (homo-oligomers) score almost identically; pick the first
    # chain so the choice is reproducible rather than decided by crystal noise.
    twins = [
        s for s in ranked if s.resname == best.resname and s.score >= 0.85 * best.score
    ]
    return min(twins, key=lambda s: (s.chain, s.resseq, s.icode))


def compute_box(
    site: LigandSite,
    padding: float = 6.0,
    min_size: float = 18.0,
    max_size: float = 32.0,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Return (center, size) in Angstroms enclosing the ligand plus padding."""
    size = tuple(
        float(np.clip(round(e + 2.0 * padding, 1), min_size, max_size))
        for e in site.extent
    )
    center = tuple(round(c, 3) for c in site.centroid)
    return center, size  # type: ignore[return-value]


def select_chains(
    atoms: Sequence[PdbAtom],
    site: LigandSite,
    chain: str | None = None,
    interface_cutoff: float = 6.0,
    min_interface_atoms: int = 10,
) -> list[str]:
    """Chains forming the pocket: the ligand chain plus any chain lining it."""
    present = sorted({a.chain for a in atoms if _is_protein_atom(a)})
    if chain:
        if chain not in present:
            raise StructureError(
                f"Chain '{chain}' has no protein atoms. Chains present: {present}."
            )
        return [chain]
    chosen = [site.chain] if site.chain in present else []
    ligand_xyz = np.array([atoms[i].xyz for i in site.atom_indices])
    for ch in present:
        if ch in chosen:
            continue
        coords = np.array(
            [a.xyz for a in atoms if _is_protein_atom(a) and a.chain == ch]
        )
        if coords.size == 0:
            continue
        hits = cKDTree(coords).query_ball_point(ligand_xyz, r=interface_cutoff)
        if len({j for h in hits for j in h}) >= min_interface_atoms:
            chosen.append(ch)
    return chosen or present[:1]


def write_receptor_pdb(
    atoms: Sequence[PdbAtom],
    chains: Iterable[str],
    out_path: Path,
    site: LigandSite | None = None,
) -> dict[str, Any]:
    """Write a clean protein-only PDB; returns counts and warnings.

    Removes waters, ligands, hydrogens and alternate locations (keeps ``A``); converts
    selenomethionine to methionine. Reports metals near the pocket since Vina-family
    scoring ignores them.
    """
    keep = set(chains)
    lines: list[str] = []
    n_atoms = 0
    residues: set[tuple[str, int, str]] = set()
    mse = 0
    last_chain: str | None = None
    for atom in atoms:
        if atom.chain not in keep or not _is_protein_atom(atom) or atom.is_hydrogen:
            continue
        if atom.altloc not in ("", "A"):
            continue
        if last_chain is not None and atom.chain != last_chain:
            lines.append("TER\n")
        last_chain = atom.chain
        line = atom.line.ljust(80)
        line = line[:16] + " " + line[17:]
        if atom.resname == "MSE":
            mse += 1
            name = "SD" if atom.name == "SE" else atom.name
            element = "S" if atom.element == "SE" else atom.element
            line = (
                "ATOM  " + line[6:12] + f" {name:<3}" + line[16:17] + "MET" + line[20:]
            )
            line = line[:76] + f"{element:>2}" + line[78:]
        lines.append(line.rstrip() + "\n")
        n_atoms += 1
        residues.add((atom.chain, atom.resseq, atom.icode))
    lines.append("TER\nEND\n")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(lines), encoding="utf-8")

    warnings: list[str] = []
    if mse:
        warnings.append(f"Converted {mse} selenomethionine atoms to methionine.")
    if site is not None:
        near = _metals_near_site(atoms, site)
        if near:
            warnings.append(
                f"Metal ions near the pocket were removed ({', '.join(sorted(near))}); "
                "docking scores ignore metal coordination."
            )
    return {"atoms": n_atoms, "residues": len(residues), "warnings": warnings}


def _metals_near_site(
    atoms: Sequence[PdbAtom], site: LigandSite, cutoff: float = 6.0
) -> set[str]:
    ligand_xyz = np.array([atoms[i].xyz for i in site.atom_indices])
    tree = cKDTree(ligand_xyz)
    found: set[str] = set()
    for atom in atoms:
        if atom.record == "HETATM" and atom.resname in _METALS:
            dist, _ = tree.query(atom.xyz)
            if dist <= cutoff:
                found.add(atom.resname)
    return found


def find_obabel(preferred: str = "obabel") -> str | None:
    """Locate Open Babel on PATH (or next to the running interpreter)."""
    import sys

    found = shutil.which(preferred)
    if found:
        return found
    sibling = Path(sys.executable).parent / preferred
    return str(sibling) if sibling.is_file() else None


def convert_receptor_to_pdbqt(
    receptor_pdb: Path,
    receptor_pdbqt: Path,
    obabel_executable: str = "obabel",
    ph: float = 7.4,
    timeout: int = 300,
) -> bool:
    """Protonate at ``ph`` and write a rigid-receptor PDBQT with Open Babel."""
    obabel = find_obabel(obabel_executable)
    if obabel is None:
        return False
    proc = run_command(
        [
            obabel,
            str(receptor_pdb),
            "-O",
            str(receptor_pdbqt),
            "-xr",
            "-h",
            "-p",
            f"{ph:.1f}",
        ],
        timeout=timeout,
        label="Open Babel receptor conversion",
    )
    if proc.returncode != 0 or not receptor_pdbqt.is_file():
        return False
    return any(
        line.startswith(("ATOM", "HETATM"))
        for line in receptor_pdbqt.read_text(errors="ignore").splitlines()
    )


def ligand_to_mol(
    atoms: Sequence[PdbAtom],
    site: LigandSite,
    template_smiles: str | None = None,
    obabel_executable: str = "obabel",
) -> tuple[Chem.Mol | None, str]:
    """Rebuild the bound ligand with correct bond orders, keeping crystal coordinates.

    PDB HETATM records carry no bond orders. Preferred route: assign them from the
    chemical-component SMILES. Fallback: Open Babel's geometric perception.
    Returns ``(mol_with_hydrogens | None, method)``.
    """
    block = "".join(
        atoms[i].line.rstrip() + "\n"
        for i in site.atom_indices
        if atoms[i].altloc in ("", "A")
    )
    raw = Chem.MolFromPDBBlock(
        block, sanitize=False, removeHs=False, proximityBonding=True
    )
    if raw is None:
        return None, "failed"

    if template_smiles:
        template = Chem.MolFromSmiles(template_smiles)
        if template is not None:
            try:
                with rdBase.BlockLogs():  # Symmetric templates match several ways.
                    mol = AllChem.AssignBondOrdersFromTemplate(template, raw)
                    Chem.SanitizeMol(mol)
                mol = Chem.AddHs(mol, addCoords=True)
                mol.SetProp("_Name", site.resname)
                return mol, "template"
            except (ValueError, Chem.rdchem.MolSanitizeException):
                pass  # Template/heavy-atom mismatch (e.g. missing atoms): fall through.

    obabel = find_obabel(obabel_executable)
    if obabel is not None:
        with tempfile.TemporaryDirectory(prefix="opendenovo_lig_") as tmp:
            src = Path(tmp) / "lig.pdb"
            dst = Path(tmp) / "lig.sdf"
            src.write_text(block + "END\n", encoding="utf-8")
            proc = run_command(
                [obabel, str(src), "-O", str(dst), "-h"], timeout=60, label="Open Babel"
            )
            if proc.returncode == 0 and dst.is_file():
                mol = next(iter(Chem.SDMolSupplier(str(dst), removeHs=False)), None)
                if mol is not None:
                    mol.SetProp("_Name", site.resname)
                    return mol, "openbabel"
    return None, "failed"


@dataclass(slots=True)
class PreparedTarget:
    """Docking- and ligand-based-ready inputs derived from one structure."""

    pdb_id: str
    source: str
    chains: list[str]
    ligand: dict[str, Any]
    box_center: tuple[float, float, float]
    box_size: tuple[float, float, float]
    receptor_pdb: Path
    receptor_pdbqt: Path | None
    reference_sdf: Path | None
    reference_smiles: str | None
    reference_method: str
    candidate_sites: list[dict[str, Any]]
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pdb_id": self.pdb_id,
            "source": self.source,
            "chains": self.chains,
            "ligand": self.ligand,
            "box_center": list(self.box_center),
            "box_size": list(self.box_size),
            "receptor_pdb": str(self.receptor_pdb),
            "receptor_pdbqt": str(self.receptor_pdbqt) if self.receptor_pdbqt else None,
            "reference_sdf": str(self.reference_sdf) if self.reference_sdf else None,
            "reference_smiles": self.reference_smiles,
            "reference_method": self.reference_method,
            "candidate_sites": self.candidate_sites,
            "warnings": list(self.warnings),
        }


def prepare_target(
    pdb_text: str,
    out_dir: Path,
    pdb_id: str,
    source: str = "local",
    chain: str | None = None,
    ligand: str | None = None,
    box_padding: float = 6.0,
    ph: float = 7.4,
    template_smiles: dict[str, str] | None = None,
    obabel_executable: str = "obabel",
) -> PreparedTarget:
    """Full offline target preparation from PDB text.

    ``template_smiles`` maps chemical-component IDs (e.g. ``STU``) to SMILES used to
    restore the co-crystallized ligand's bond orders.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    atoms = parse_pdb(pdb_text)
    if not any(_is_protein_atom(a) for a in atoms):
        raise StructureError(f"{pdb_id}: no protein atoms found in structure.")

    sites = find_ligand_sites(atoms)
    site = select_ligand_site(sites, ligand=ligand, chain=chain)
    chains = select_chains(atoms, site, chain=chain)
    center, size = compute_box(site, padding=box_padding)

    warnings: list[str] = []
    if site.is_cofactor:
        warnings.append(
            f"Only a cofactor ({site.resname}) binds the protein; the pocket may not "
            "be the intended drug site."
        )
    if len(sites) > 1:
        others = sorted({s.resname for s in sites if s.resname != site.resname})
        if others:
            warnings.append(
                f"Selected binding site {site.key}; other ligands present: "
                f"{', '.join(others)}. Choose a different one with --ligand."
            )

    receptor_pdb = out_dir / "receptor_clean.pdb"
    stats = write_receptor_pdb(atoms, chains, receptor_pdb, site=site)
    warnings.extend(stats["warnings"])

    receptor_pdbqt: Path | None = out_dir / "receptor_prepared.pdbqt"
    assert receptor_pdbqt is not None
    if not convert_receptor_to_pdbqt(
        receptor_pdb, receptor_pdbqt, obabel_executable=obabel_executable, ph=ph
    ):
        receptor_pdbqt = None
        warnings.append(
            "Open Babel not available or failed: no receptor PDBQT was produced, so "
            "structure-based docking is disabled."
        )

    template = (template_smiles or {}).get(site.resname)
    mol, method = ligand_to_mol(
        atoms, site, template_smiles=template, obabel_executable=obabel_executable
    )
    reference_sdf: Path | None = None
    reference_smiles: str | None = None
    if mol is not None:
        reference_sdf = out_dir / "cocrystal_ligand.sdf"
        writer = Chem.SDWriter(str(reference_sdf))
        writer.write(mol)
        writer.close()
        reference_smiles = Chem.MolToSmiles(Chem.RemoveHs(mol))
        if method != "template":
            warnings.append(
                f"Ligand bond orders were perceived geometrically ({method}); no "
                "chemical-component template was available."
            )
    else:
        warnings.append(
            f"Could not rebuild co-crystallized ligand {site.resname} as a molecule."
        )

    return PreparedTarget(
        pdb_id=pdb_id,
        source=source,
        chains=chains,
        ligand=site.to_dict(),
        box_center=center,
        box_size=size,
        receptor_pdb=receptor_pdb,
        receptor_pdbqt=receptor_pdbqt,
        reference_sdf=reference_sdf,
        reference_smiles=reference_smiles,
        reference_method=method,
        candidate_sites=[s.to_dict() for s in sites],
        warnings=warnings,
    )
