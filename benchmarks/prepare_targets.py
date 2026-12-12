"""Prepare public RCSB benchmark targets (PARP-1, COX-2, CDK2) for OpenDeNovo."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import urllib.request
from collections import defaultdict
from pathlib import Path

import yaml
from rdkit import Chem
from rdkit.Chem import AllChem

TARGETS = {
    "parp1": {"pdb_id": "5DS3", "chain": "A"},
    "cox2": {"pdb_id": "3LN1", "chain": "A"},
    "cdk2": {"pdb_id": "1AQ1", "chain": "A"},
}

_SOLVENTS_AND_IONS = {
    "HOH",
    "WAT",
    "SO4",
    "PO4",
    "GOL",
    "EDO",
    "DMS",
    "DMSO",
    "PEG",
    "MPD",
    "ACT",
    "CL",
    "NA",
    "MG",
    "ZN",
    "CA",
    "K",
    "FE",
    "MN",
    "CU",
    "BOG",
    "NAG",
    "HEM",
}


def _embed_reference_sdf(smi_path: Path, sdf_path: Path, seed: int = 42) -> int:
    writer = Chem.SDWriter(str(sdf_path))
    count = 0
    for line in smi_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split()
        mol = Chem.MolFromSmiles(parts[0])
        if mol is None:
            continue
        mol_3d = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = seed
        params.useSmallRingTorsions = True
        if AllChem.EmbedMolecule(mol_3d, params) != 0:
            params.useRandomCoords = True
            if AllChem.EmbedMolecule(mol_3d, params) != 0:
                continue
        if AllChem.MMFFHasAllMoleculeParams(mol_3d):
            AllChem.MMFFOptimizeMolecule(mol_3d, mmffVariant="MMFF94s", maxIters=200)
        if len(parts) > 1:
            mol_3d.SetProp("_Name", parts[1])
        writer.write(mol_3d)
        count += 1
    writer.close()
    return count


def _download_pdb(pdb_id: str, dest: Path) -> Path:
    url = f"https://files.rcsb.org/download/{pdb_id.upper()}.pdb"
    urllib.request.urlretrieve(url, dest)
    return dest


def _extract_receptor_and_center(
    pdb_path: Path,
    receptor_pdb: Path,
    chain_id: str,
) -> tuple[float, float, float]:
    """Strip waters/ligands from chain A and compute largest ligand centroid."""
    atom_lines: list[str] = []
    het_coords: dict[tuple[str, str], list[tuple[float, float, float]]] = defaultdict(
        list
    )

    for line in pdb_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("ATOM") and line[21:22].strip() == chain_id:
            atom_lines.append(line + "\n")
        elif line.startswith("HETATM") and line[21:22].strip() == chain_id:
            resname = line[17:20].strip().upper()
            resseq = line[22:26].strip()
            if resname in _SOLVENTS_AND_IONS:
                continue
            try:
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except ValueError:
                continue
            het_coords[(resname, resseq)].append((x, y, z))

    receptor_pdb.write_text("".join(atom_lines) + "END\n", encoding="utf-8")
    if not het_coords:
        raise ValueError(f"No co-crystallized organic ligand found in {pdb_path.name}.")

    best_key = max(het_coords, key=lambda k: len(het_coords[k]))
    coords = het_coords[best_key]
    cx = round(sum(c[0] for c in coords) / len(coords), 3)
    cy = round(sum(c[1] for c in coords) / len(coords), 3)
    cz = round(sum(c[2] for c in coords) / len(coords), 3)
    print(
        f"  Detected co-crystallized ligand {best_key[0]}:{best_key[1]} "
        f"({len(coords)} atoms) -> box_center=({cx}, {cy}, {cz})"
    )
    return cx, cy, cz


def _convert_receptor_pdbqt(receptor_pdb: Path, receptor_pdbqt: Path) -> bool:
    obabel = shutil.which("obabel")
    if obabel is None:
        return False
    proc = subprocess.run(
        [obabel, str(receptor_pdb), "-O", str(receptor_pdbqt), "-xr"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0 and receptor_pdbqt.is_file()


def _patch_box_center(yaml_path: Path, center: tuple[float, float, float]) -> None:
    if not yaml_path.is_file():
        return
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and isinstance(data.get("sbdd"), dict):
        data["sbdd"]["box_center"] = [float(c) for c in center]
        yaml_path.write_text(
            yaml.safe_dump(data, sort_keys=False),
            encoding="utf-8",
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Prepare OpenDeNovo public benchmark targets."
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Skip RCSB downloads; only embed curated known_actives.smi to 3D SDF.",
    )
    args = parser.parse_args()

    targets_root = Path(__file__).resolve().parent / "targets"
    for name, info in TARGETS.items():
        t_dir = targets_root / name
        smi_path = t_dir / "known_actives.smi"
        sdf_path = t_dir / "known_actives.sdf"
        n_ligs = _embed_reference_sdf(smi_path, sdf_path)
        print(
            f"[{name.upper()}] Embedded {n_ligs} reference actives -> {sdf_path.name}"
        )

        if args.offline:
            continue

        raw_pdb = t_dir / f"{info['pdb_id']}.pdb"
        rec_pdb = t_dir / "receptor_clean.pdb"
        rec_pdbqt = t_dir / "receptor_prepared.pdbqt"
        _download_pdb(info["pdb_id"], raw_pdb)
        center = _extract_receptor_and_center(raw_pdb, rec_pdb, info["chain"])
        ok_pdbqt = _convert_receptor_pdbqt(rec_pdb, rec_pdbqt)
        if ok_pdbqt:
            print(f"  Converted receptor -> {rec_pdbqt.name}")
        else:
            print("  Open Babel not found; install obabel to create PDBQT receptor.")

        for cfg_name in ("sbdd.yaml", "hybrid.yaml"):
            _patch_box_center(t_dir / cfg_name, center)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
