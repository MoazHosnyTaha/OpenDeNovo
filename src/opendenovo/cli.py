"""Command-line interface for OpenDeNovo."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

from rdkit import Chem

from opendenovo.benchmarking import BenchmarkRunner, load_benchmark_suite
from opendenovo.config import load_config
from opendenovo.pipeline import PipelineRunner, build_composite_scorer
from opendenovo.prep.molecule import MoleculePreparer
from opendenovo.triage import TriageRunner


def _read_smiles_file(smiles_file: Path) -> list[str]:
    return [
        line.strip().split()[0]
        for line in smiles_file.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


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

    smiles_list = _read_smiles_file(smiles_file)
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


def _cmd_score(smiles_file: Path, config_path: Path, out_csv: Path) -> int:
    cfg = load_config(config_path)
    scorer = build_composite_scorer(cfg)
    smiles_list = _read_smiles_file(smiles_file)
    result = scorer.score(smiles_list)

    comp_map = result.metadata.get("components", {})
    comp_names = sorted(comp_map)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["smiles", "composite_score", *comp_names]
        )
        writer.writeheader()
        for idx, smi in enumerate(smiles_list):
            row = {
                "smiles": smi,
                "composite_score": round(float(result.normalized_scores[idx]), 6),
            }
            for name in comp_names:
                row[name] = round(float(comp_map[name].normalized_scores[idx]), 6)
            writer.writerow(row)

    print(f"Scored {len(smiles_list)} molecules -> {out_csv}")
    return 0


def _cmd_run(config_path: Path) -> int:
    cfg = load_config(config_path)
    summary = PipelineRunner(cfg).run()
    print(
        f"[DONE] '{summary.project_name}' ({summary.mode}) | "
        f"unique={summary.unique_count} | scaffolds={summary.unique_scaffolds} | "
        f"best={summary.best_score:.4f} | IntDiv={summary.internal_diversity:.4f}"
    )
    return 0


def _cmd_triage(
    molecules_csv: Path,
    config_path: Path,
    poses_dir: Path | None,
    out_dir: Path | None,
) -> int:
    cfg = load_config(config_path)
    runner = TriageRunner(cfg, poses_dir=poses_dir)
    summary, _ = runner.run(molecules_csv=molecules_csv, output_dir=out_dir)
    print(
        f"[TRIAGE] '{summary.project_name}' | unique={summary.unique_input_count} | "
        f"stage1={summary.stage1_passed_count} | pareto1={summary.pareto_front1_count}"
        f" | final={summary.final_passed_count} | report={summary.html_report_path}"
    )
    return 0


def _cmd_benchmark(suite_path: Path, out_dir: Path | None) -> int:
    suite = load_benchmark_suite(suite_path)
    runner = BenchmarkRunner(suite, base_dir=suite_path.resolve().parent)
    result = runner.run(output_dir=out_dir)
    print(
        f"[BENCHMARK] '{result['suite_name']}' | runs={result['num_runs']} | "
        f"table={result['markdown_table_path']} | figures={len(result['figure_paths'])}"
    )
    return 0


def _cmd_reinvent_score(config_path: Path) -> int:
    """REINVENT 4 ExternalProcess stdin->stdout JSON scoring bridge."""
    cfg = load_config(config_path)
    scorer = build_composite_scorer(cfg)
    smiles_list = [line.strip() for line in sys.stdin if line.strip()]
    result = scorer.score(smiles_list)
    payload_body: dict[str, list[object]] = {
        "predictions": [float(v) for v in result.normalized_scores.tolist()],
        "opendenovo_smiles": smiles_list,
    }
    comp_map = result.metadata.get("components", {})
    for name, comp_res in sorted(comp_map.items()):
        payload_body[f"{name}_norm"] = [
            float(v) for v in comp_res.normalized_scores.tolist()
        ]
        payload_body[f"{name}_raw"] = [
            float(v) if math.isfinite(float(v)) else ""
            for v in comp_res.raw_scores.tolist()
        ]
    payload = {"version": 1, "payload": payload_body}
    print(json.dumps(payload))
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

    p_score = sub.add_parser(
        "score", help="Score a SMILES list with the configured CompositeScorer."
    )
    p_score.add_argument("smiles_file", type=Path, help="Input .smi file.")
    p_score.add_argument(
        "--config", type=Path, required=True, help="Master YAML config file."
    )
    p_score.add_argument("--out", type=Path, required=True, help="Output CSV path.")

    p_run = sub.add_parser(
        "run", help="Run automated SBDD, LBDD, or Hybrid de novo generation."
    )
    p_run.add_argument("config", type=Path, help="Master YAML config file.")

    p_triage = sub.add_parser(
        "triage",
        help="Run Stages 1-4 post-processing triage, retrosynthesis, and HTML report.",
    )
    p_triage.add_argument(
        "molecules_csv", type=Path, help="Input generated_molecules.csv file."
    )
    p_triage.add_argument(
        "--config", type=Path, required=True, help="Master YAML config file."
    )
    p_triage.add_argument(
        "--poses-dir", type=Path, default=None, help="Optional docked poses directory."
    )
    p_triage.add_argument(
        "--out-dir", type=Path, default=None, help="Output triage directory."
    )

    p_bench = sub.add_parser(
        "benchmark",
        help="Run multi-target SBDD vs. LBDD vs. Hybrid manuscript benchmark suite.",
    )
    p_bench.add_argument("suite", type=Path, help="Path to benchmark suite YAML file.")
    p_bench.add_argument(
        "--out-dir", type=Path, default=None, help="Optional output directory override."
    )

    p_r4 = sub.add_parser(
        "reinvent-score",
        help="REINVENT 4 ExternalProcess JSON bridge reading SMILES from stdin.",
    )
    p_r4.add_argument(
        "--config", type=Path, required=True, help="Master YAML config file."
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "validate-config":
        return _cmd_validate_config(args.config)
    if args.command == "prep-ligands":
        return _cmd_prep_ligands(args.smiles_file, args.config, args.out)
    if args.command == "score":
        return _cmd_score(args.smiles_file, args.config, args.out)
    if args.command == "run":
        return _cmd_run(args.config)
    if args.command == "triage":
        return _cmd_triage(
            args.molecules_csv, args.config, args.poses_dir, args.out_dir
        )
    if args.command == "benchmark":
        return _cmd_benchmark(args.suite, args.out_dir)
    if args.command == "reinvent-score":
        return _cmd_reinvent_score(args.config)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
