"""Command-line interface for OpenDeNovo."""

from __future__ import annotations

import argparse
from pathlib import Path

from rdkit import Chem

from opendenovo.config import load_config
from opendenovo.prep.molecule import MoleculePreparer


def _cmd_validate_config(config_path: Path) -> int:
    cfg = load_config(config_path)
    print(
        f"[OK] Validated '{cfg.project_name}' | mode={cfg.mode.value} | "
        f"scorers={[s.name for s in cfg.scoring]}"
    )
    return 0


def _cmd_prep_ligands(smiles_file: Path, config_path: Path, out_sdf: Path) -> int:
    cfg = load_config(config_path)
    preparer = MoleculePreparer(cfg.prep)

    smiles_list = [
        line.strip().split()[0]
        for line in smiles_file.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    results = preparer.prepare_batch(smiles_list)

    out_sdf.parent.mkdir(parents=True, exist_ok=True)
    writer = Chem.SDWriter(str(out_sdf))
    written = 0
    for rec in results:
        if rec.passed:
            for mol in rec.mols_3d:
                writer.write(mol)
                written += 1
    writer.close()

    passed = sum(1 for r in results if r.passed)
    print(
        f"Processed {len(results)} molecules: {passed} passed, "
        f"{written} 3D states saved to {out_sdf}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="opendenovo",
        description="Unified open-source de novo drug design CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser(
        "validate-config", help="Validate a master YAML configuration."
    )
    p_val.add_argument("config", type=Path, help="Path to YAML config file.")

    p_prep = sub.add_parser(
        "prep-ligands", help="Standardize, protonate, and embed SMILES to SDF."
    )
    p_prep.add_argument("smiles_file", type=Path, help="Input .smi file.")
    p_prep.add_argument(
        "--config", type=Path, required=True, help="Master YAML config file."
    )
    p_prep.add_argument("--out", type=Path, required=True, help="Output 3D SDF path.")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "validate-config":
        return _cmd_validate_config(args.config)
    if args.command == "prep-ligands":
        return _cmd_prep_ligands(args.smiles_file, args.config, args.out)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
