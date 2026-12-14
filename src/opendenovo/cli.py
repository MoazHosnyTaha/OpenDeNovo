"""Command-line interface for OpenDeNovo."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

from pydantic import ValidationError
from rdkit import Chem

from opendenovo import __version__
from opendenovo.automation import (
    PRESETS,
    AutoDesigner,
    AutoError,
    AutoRequest,
    ProgressEvent,
    detect_capabilities,
    inspect_structure,
)
from opendenovo.benchmarking import BenchmarkRunner, load_benchmark_suite
from opendenovo.config import load_config
from opendenovo.interactive import InteractiveWizard
from opendenovo.pipeline import PipelineRunner, build_composite_scorer
from opendenovo.prep.molecule import MoleculePreparer
from opendenovo.progress import CampaignCancelled
from opendenovo.structure.prepare import StructureError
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


def _cmd_wizard() -> int:
    return InteractiveWizard().run()


def _cmd_gui(config: Path | None) -> int:
    try:
        from opendenovo.gui import main as gui_main
    except ImportError:
        print(
            "The desktop app needs PySide6. Install it with:\n"
            "    pip install 'opendenovo[gui]'",
            file=sys.stderr,
        )
        return 1
    return gui_main([str(config)] if config else [])


def _cmd_auto(args: argparse.Namespace) -> int:
    """PDB ID (or file) in, triaged hits out. ``--json`` streams machine events."""
    if args.list_sites:
        info = inspect_structure(
            args.pdb, cache_dir=args.cache_dir, offline=args.offline
        )
        if args.json:
            print(json.dumps({"type": "structure", **info}))
        else:
            print(f"{info['pdb_id']}  {info['title']}")
            print(f"chains: {', '.join(info['chains'])}")
            for site in info["sites"]:
                star = " *" if site["key"] == info["recommended_site"] else ""
                print(
                    f"  {site['key']:<14} heavy={site['heavy_atoms']:<3} "
                    f"contacts={site['protein_contacts']:<4}"
                    f"{' cofactor' if site['is_cofactor'] else ''}{star}"
                )
            if not info["sites"]:
                print("  (no drug-like ligand found)")
        return 0

    request = AutoRequest(
        pdb=args.pdb,
        output_dir=args.out,
        chain=args.chain,
        ligand=args.ligand,
        mode=args.mode,
        preset=args.preset,
        device=args.device,
        engine=args.engine,
        seed=args.seed,
        run_triage=not args.no_triage,
        use_chembl=not args.no_chembl,
        offline=args.offline,
        box_padding=args.box_padding,
        ph=args.ph,
        n_steps=args.steps,
        batch_size=args.batch,
        n_jobs=args.jobs,
        prior_model=args.prior_model,
        cache_dir=args.cache_dir,
    )

    def on_event(event: ProgressEvent) -> None:
        if args.json:
            print(json.dumps({"type": "event", **event.to_dict()}), flush=True)
            return
        mark = {"warning": "!", "error": "x", "skipped": "-"}.get(event.status, ">")
        if event.status in {"start", "done", "warning", "error", "skipped"} or (
            event.stage.value == "generation" and event.fraction is not None
        ):
            print(
                f"[{event.overall * 100:5.1f}%] {mark} {event.stage.value}: "
                f"{event.message}",
                flush=True,
            )

    designer = AutoDesigner(request, on_event=on_event)
    result = designer.plan_only() if args.plan_only else designer.run()
    if args.json:
        print(json.dumps({"type": "result", **result.model_dump(mode="json")}))
        return 0

    print()
    print(f"Campaign {result.status}: {result.output_dir}")
    for d in result.decisions:
        print(f"  {d.name:<20} {d.value}  ({d.reason})")
    if result.generation:
        g = result.generation
        print(
            f"  generated {g['unique_molecules']} unique molecules, "
            f"best score {g['best_score']:.3f}, IntDiv {g['internal_diversity']:.3f}"
        )
    if result.triage:
        print(f"  {result.triage['final_passed']} hits passed all triage filters")
    if result.report_html:
        print(f"  report: {result.report_html}")
    if result.top_hits_csv:
        print(f"  hits:   {result.top_hits_csv}")
    return 0


def _cmd_doctor() -> int:
    """Show which tools/hardware were detected and what each unlocks."""
    caps = detect_capabilities()
    rows = [
        ("GPU (CUDA)", caps.gpu_name or None, "GPU engines, REINVENT 4"),
        ("Uni-Dock", caps.unidock, "structure-based docking"),
        ("Open Babel", caps.obabel, "receptor PDBQT preparation"),
        ("GNINA", caps.gnina, "CNN re-scoring in triage"),
        ("PLIP", caps.plip, "interaction profiling in triage"),
        ("AiZynthFinder", caps.aizynthcli, "retrosynthesis in triage"),
        ("REINVENT 4", caps.reinvent, "RL generator"),
        ("REINVENT prior", caps.reinvent_prior, "required by REINVENT 4"),
        ("ROSHAMBO", "installed" if caps.roshambo else None, "GPU shape scoring"),
    ]
    for name, found, unlocks in rows:
        status = f"OK   {found}" if found else "--   not found"
        print(f"{name:<16} {status}  [{unlocks}]")
    modes = ["lbdd"] + (["sbdd", "hybrid"] if caps.can_dock else [])
    print(f"\nAvailable modes: {', '.join(modes)}")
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
    parser.add_argument(
        "--version", action="version", version=f"opendenovo {__version__}"
    )
    parser.add_argument(
        "--debug", action="store_true", help="Show full tracebacks on errors."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_auto = sub.add_parser(
        "auto",
        help="Fully automatic campaign from a PDB ID (or local .pdb file).",
        description="Download the structure, find the binding site, prepare the "
        "receptor, fetch known actives, choose settings, generate and triage.",
    )
    p_auto.add_argument("pdb", help="PDB ID (e.g. 1AQ1) or path to a .pdb file.")
    p_auto.add_argument("--out", type=Path, default=None, help="Output directory.")
    p_auto.add_argument("--chain", default=None, help="Receptor chain (default auto).")
    p_auto.add_argument(
        "--ligand", default=None, help="Binding-site ligand RES[:CHAIN[:SEQ]]."
    )
    p_auto.add_argument(
        "--mode", choices=["auto", "sbdd", "lbdd", "hybrid"], default="auto"
    )
    p_auto.add_argument(
        "--preset",
        choices=list(PRESETS),
        default="standard",
        help="Effort: "
        + "; ".join(f"{k} = {v.description}" for k, v in PRESETS.items()),
    )
    p_auto.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p_auto.add_argument(
        "--engine", choices=["auto", "genetic_brics", "reinvent4"], default="auto"
    )
    p_auto.add_argument("--seed", type=int, default=42)
    p_auto.add_argument(
        "--steps", type=int, default=None, help="Override preset steps."
    )
    p_auto.add_argument("--batch", type=int, default=None, help="Override batch size.")
    p_auto.add_argument("--jobs", type=int, default=4, help="CPU worker processes.")
    p_auto.add_argument("--box-padding", type=float, default=6.0)
    p_auto.add_argument("--ph", type=float, default=7.4)
    p_auto.add_argument("--prior-model", type=Path, default=None)
    p_auto.add_argument("--cache-dir", type=Path, default=None)
    p_auto.add_argument("--no-triage", action="store_true")
    p_auto.add_argument("--no-chembl", action="store_true")
    p_auto.add_argument("--offline", action="store_true", help="No network access.")
    p_auto.add_argument(
        "--plan-only", action="store_true", help="Prepare and plan, do not generate."
    )
    p_auto.add_argument(
        "--list-sites", action="store_true", help="List ligand binding sites and exit."
    )
    p_auto.add_argument(
        "--json", action="store_true", help="Emit JSON-lines events (for GUIs)."
    )

    p_gui = sub.add_parser(
        "gui", help="Open the desktop app (needs: pip install 'opendenovo[gui]')."
    )
    p_gui.add_argument(
        "config", nargs="?", type=Path, help="Optional configuration to open."
    )
    sub.add_parser(
        "doctor", help="Report detected tools/hardware and what they unlock."
    )

    sub.add_parser(
        "wizard",
        aliases=["interactive"],
        help="Launch the colorful interactive configuration & execution wizard.",
    )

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
    try:
        return _dispatch(args)
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130
    except CampaignCancelled:
        print("Campaign cancelled.", file=sys.stderr)
        return 130
    except (
        StructureError,
        AutoError,
        FileNotFoundError,
        ValidationError,
        ValueError,
        RuntimeError,
    ) as exc:
        if args.debug:
            raise
        message = str(exc).strip().splitlines()
        print(
            f"error: {message[0] if message else type(exc).__name__}", file=sys.stderr
        )
        if isinstance(exc, ValidationError):
            for err in exc.errors():
                loc = ".".join(str(part) for part in err["loc"])
                print(f"  - {loc}: {err['msg']}", file=sys.stderr)
        return 2


def _dispatch(args: argparse.Namespace) -> int:
    if args.command == "auto":
        return _cmd_auto(args)
    if args.command == "gui":
        return _cmd_gui(args.config)
    if args.command == "doctor":
        return _cmd_doctor()
    if args.command in {"wizard", "interactive"}:
        return _cmd_wizard()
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
