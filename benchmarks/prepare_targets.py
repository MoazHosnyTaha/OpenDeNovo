"""Prepare public RCSB benchmark targets (PARP-1, COX-2, CDK2) for OpenDeNovo.

Thin wrapper over :mod:`opendenovo.structure`, the same code path used by
``opendenovo auto``, so benchmark receptors and boxes are produced exactly like
those of an automatic campaign (pocket-engagement ligand ranking, padded box,
protonated PDBQT).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml
from rdkit import Chem
from rdkit.Chem import AllChem

from opendenovo.structure.prepare import (
    PreparedTarget,
    find_ligand_sites,
    parse_pdb,
    prepare_target,
    select_ligand_site,
)
from opendenovo.structure.rcsb import (
    LookupFailed,
    fetch_ligand_smiles,
    fetch_pdb_text,
)

TARGETS = {
    "parp1": {"pdb_id": "5DS3", "chain": "A"},
    "cox2": {"pdb_id": "3LN1", "chain": "A"},
    "cdk2": {"pdb_id": "1AQ1", "chain": "A"},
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


def _patch_box(yaml_path: Path, target: PreparedTarget) -> None:
    if not yaml_path.is_file():
        return
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and isinstance(data.get("sbdd"), dict):
        data["sbdd"]["box_center"] = [float(c) for c in target.box_center]
        data["sbdd"]["box_size"] = [float(c) for c in target.box_size]
        yaml_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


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
        n_ligs = _embed_reference_sdf(
            t_dir / "known_actives.smi", t_dir / "known_actives.sdf"
        )
        print(f"[{name.upper()}] Embedded {n_ligs} reference actives")
        if args.offline:
            continue

        pdb_id = info["pdb_id"]
        pdb_text, source = fetch_pdb_text(pdb_id, cache_dir=t_dir)
        site = select_ligand_site(
            find_ligand_sites(parse_pdb(pdb_text)), chain=info["chain"]
        )
        templates: dict[str, str] = {}
        try:  # Template SMILES give the co-crystal ligand correct bond orders.
            templates[site.resname] = fetch_ligand_smiles(site.resname)
        except LookupFailed:
            print(f"  note: no RCSB template for {site.resname} (offline?)")
        target = prepare_target(
            pdb_text,
            t_dir,
            pdb_id=pdb_id,
            source=source,
            chain=info["chain"],
            ligand=site.resname,
            template_smiles=templates,
        )
        print(
            f"  Ligand {target.ligand['key']} -> box_center={target.box_center} "
            f"box_size={target.box_size}; PDBQT: "
            f"{'ok' if target.receptor_pdbqt else 'MISSING (install Open Babel)'}"
        )
        for warning in target.warnings:
            print(f"  note: {warning}")
        for cfg_name in ("sbdd.yaml", "hybrid.yaml"):
            _patch_box(t_dir / cfg_name, target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
