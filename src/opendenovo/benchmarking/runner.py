"""Automated multi-target, multi-mode benchmark suite orchestrator."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field

from opendenovo.benchmarking.figures import generate_benchmark_figures
from opendenovo.benchmarking.metrics import (
    BenchmarkRow,
    compute_novel_scaffolds,
    export_benchmark_csv,
    export_manuscript_latex_table,
    export_manuscript_markdown_table,
    extract_unidock_affinities,
    load_reference_scaffolds,
)
from opendenovo.config import DesignMode, PipelineConfig, load_config
from opendenovo.pipeline import PipelineRunner
from opendenovo.triage import TriageRunner


class BenchmarkTargetSpec(BaseModel):
    """Benchmark specification for one biological target across design modes."""

    model_config = ConfigDict(extra="forbid")

    name: str
    pdb_id: str | None = None
    reference_actives_path: Path | None = None
    modes: dict[DesignMode, Path] = Field(min_length=1)


class BenchmarkSuiteConfig(BaseModel):
    """Master suite configuration comparing SBDD, LBDD, and Hybrid across targets."""

    model_config = ConfigDict(extra="forbid")

    suite_name: str = "opendenovo_benchmark_suite"
    output_dir: Path = Path("outputs/benchmarks")
    seeds: list[int] = Field(default_factory=lambda: [42], min_length=1)
    run_triage: bool = True
    generate_figures: bool = True
    override_n_steps: int | None = Field(default=None, ge=1)
    override_batch_size: int | None = Field(default=None, ge=1)
    targets: list[BenchmarkTargetSpec] = Field(min_length=1)


def load_benchmark_suite(path: str | Path) -> BenchmarkSuiteConfig:
    """Load and validate a benchmark suite YAML file."""
    suite_path = Path(path)
    if not suite_path.is_file():
        raise FileNotFoundError(f"Benchmark suite file not found: {suite_path}")
    with suite_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError("Benchmark suite YAML must map to a dictionary at root.")
    return BenchmarkSuiteConfig.model_validate(raw)


def _resolve_path(base_dir: Path, raw_path: Path) -> Path:
    return raw_path if raw_path.is_absolute() else (base_dir / raw_path).resolve()


def _resolve_pipeline_paths(cfg: PipelineConfig, cfg_dir: Path) -> PipelineConfig:
    """Resolve relative receptor/ligand/dataset paths inside a target YAML config."""
    updated = cfg.model_copy(deep=True)
    if updated.sbdd is not None:
        updated.sbdd.receptor_path = _resolve_path(cfg_dir, updated.sbdd.receptor_path)
    if updated.lbdd is not None:
        updated.lbdd.reference_ligands_path = _resolve_path(
            cfg_dir, updated.lbdd.reference_ligands_path
        )
        if updated.lbdd.qsar_dataset_path is not None:
            updated.lbdd.qsar_dataset_path = _resolve_path(
                cfg_dir, updated.lbdd.qsar_dataset_path
            )
    if updated.generator.prior_model is not None:
        updated.generator.prior_model = _resolve_path(
            cfg_dir, updated.generator.prior_model
        )
    if updated.generator.input_smiles_path is not None:
        updated.generator.input_smiles_path = _resolve_path(
            cfg_dir, updated.generator.input_smiles_path
        )
    if updated.triage.aizynth_config_path is not None:
        updated.triage.aizynth_config_path = _resolve_path(
            cfg_dir, updated.triage.aizynth_config_path
        )
    return updated


class BenchmarkRunner:
    """Executes all (target, mode, seed) runs and builds manuscript deliverables."""

    def __init__(
        self,
        suite: BenchmarkSuiteConfig,
        base_dir: Path | None = None,
    ) -> None:
        self.suite = suite
        self.base_dir = (base_dir or Path.cwd()).resolve()

    def _run_single(
        self,
        target: BenchmarkTargetSpec,
        mode: DesignMode,
        cfg_path: Path,
        seed: int,
        run_out_dir: Path,
        ref_scaffolds: set[str],
    ) -> BenchmarkRow:
        raw_cfg = load_config(cfg_path)
        cfg = _resolve_pipeline_paths(raw_cfg, cfg_path.parent)
        cfg.random_seed = seed
        cfg.prep.random_seed = seed
        cfg.output_dir = run_out_dir
        if self.suite.override_n_steps is not None:
            cfg.generator.n_steps = self.suite.override_n_steps
        if self.suite.override_batch_size is not None:
            cfg.generator.batch_size = self.suite.override_batch_size

        poses_dir = run_out_dir / "docked_poses"
        for comp in cfg.scoring:
            if comp.name.lower() == "unidock":
                comp.params.setdefault("keep_poses_dir", str(poses_dir))

        t0 = time.perf_counter()
        gen_summary = PipelineRunner(cfg).run()
        gen_sec = time.perf_counter() - t0

        molecules_csv = Path(gen_summary.molecules_csv)
        best_uni, mean_uni = extract_unidock_affinities(molecules_csv)

        triage_sec = 0.0
        stage1_passed = 0
        pareto1 = 0
        mean_qed = 0.0
        mean_sa = 0.0
        mean_gnina_aff: float | None = None
        mean_gnina_cnn: float | None = None
        retro_rate: float | None = None
        unique_smiles_for_novelty: list[str] = []

        if self.suite.run_triage:
            t1 = time.perf_counter()
            triage_summary, triaged = TriageRunner(
                cfg, poses_dir=poses_dir if poses_dir.is_dir() else None
            ).run(molecules_csv=molecules_csv, output_dir=run_out_dir / "triage")
            triage_sec = time.perf_counter() - t1

            stage1_passed = triage_summary.stage1_passed_count
            pareto1 = triage_summary.pareto_front1_count
            mean_qed = triage_summary.mean_qed
            mean_sa = triage_summary.mean_sa_score
            retro_rate = triage_summary.retrosynthesis_solved_rate
            unique_smiles_for_novelty = [r.canonical_smiles for r in triaged]

            gnina_affs = [
                r.gnina_affinity for r in triaged if r.gnina_affinity is not None
            ]
            gnina_cnns = [
                r.gnina_cnn_score for r in triaged if r.gnina_cnn_score is not None
            ]
            if gnina_affs:
                mean_gnina_aff = round(float(np.mean(gnina_affs)), 3)
            if gnina_cnns:
                mean_gnina_cnn = round(float(np.mean(gnina_cnns)), 4)

        uniq_scaf, novel_scaf, novel_rate = compute_novel_scaffolds(
            unique_smiles_for_novelty, ref_scaffolds
        )
        if uniq_scaf == 0:
            uniq_scaf = gen_summary.unique_scaffolds

        total_sec = round(gen_sec + triage_sec, 3)
        throughput = (
            round(gen_summary.total_generated / total_sec, 3) if total_sec > 0 else 0.0
        )
        stage1_rate = (
            round(stage1_passed / gen_summary.unique_count, 4)
            if gen_summary.unique_count > 0
            else 0.0
        )

        return BenchmarkRow(
            target=target.name,
            mode=mode.value,
            generator_engine=cfg.generator.engine,
            seed=seed,
            total_generated=gen_summary.total_generated,
            valid_count=gen_summary.valid_count,
            unique_count=gen_summary.unique_count,
            validity=gen_summary.validity,
            uniqueness=gen_summary.uniqueness,
            internal_diversity=gen_summary.internal_diversity,
            unique_scaffolds=uniq_scaf,
            novel_scaffolds=novel_scaf,
            novel_scaffold_rate=novel_rate,
            stage1_passed_count=stage1_passed,
            stage1_pass_rate=stage1_rate,
            pareto_front1_count=pareto1,
            mean_qed=mean_qed,
            mean_sa_score=mean_sa,
            best_composite_score=gen_summary.best_score,
            mean_top10_score=gen_summary.mean_top10_score,
            best_unidock_affinity=best_uni,
            mean_unidock_affinity=mean_uni,
            mean_gnina_affinity=mean_gnina_aff,
            mean_gnina_cnn_score=mean_gnina_cnn,
            aizynth_solved_rate=retro_rate,
            generation_seconds=round(gen_sec, 3),
            triage_seconds=round(triage_sec, 3),
            total_runtime_seconds=total_sec,
            molecules_per_second=throughput,
        )

    def run(self, output_dir: Path | None = None) -> dict[str, Any]:
        """Run full suite and export CSV, JSON, Markdown, LaTeX, and figures."""
        out_dir = (
            output_dir.resolve()
            if output_dir is not None
            else _resolve_path(self.base_dir, self.suite.output_dir)
        )
        out_dir.mkdir(parents=True, exist_ok=True)

        rows: list[BenchmarkRow] = []
        for target in self.suite.targets:
            ref_path = (
                _resolve_path(self.base_dir, target.reference_actives_path)
                if target.reference_actives_path is not None
                else None
            )
            ref_scaffolds = load_reference_scaffolds(ref_path)

            for mode, raw_cfg_path in target.modes.items():
                cfg_path = _resolve_path(self.base_dir, raw_cfg_path)
                for seed in self.suite.seeds:
                    run_out = (
                        out_dir / "runs" / target.name / mode.value / f"seed_{seed}"
                    )
                    row = self._run_single(
                        target=target,
                        mode=mode,
                        cfg_path=cfg_path,
                        seed=seed,
                        run_out_dir=run_out,
                        ref_scaffolds=ref_scaffolds,
                    )
                    rows.append(row)

        csv_path = export_benchmark_csv(rows, out_dir / "benchmark_results.csv")
        json_path = out_dir / "benchmark_results.json"
        json_path.write_text(
            json.dumps([asdict(r) for r in rows], indent=2) + "\n",
            encoding="utf-8",
        )
        md_path = export_manuscript_markdown_table(
            rows, out_dir / "manuscript_table.md"
        )
        tex_path = export_manuscript_latex_table(rows, out_dir / "manuscript_table.tex")

        fig_paths: list[Path] = []
        if self.suite.generate_figures:
            fig_paths = generate_benchmark_figures(rows, out_dir / "figures")

        return {
            "suite_name": self.suite.suite_name,
            "num_runs": len(rows),
            "rows": rows,
            "csv_path": str(csv_path),
            "json_path": str(json_path),
            "markdown_table_path": str(md_path),
            "latex_table_path": str(tex_path),
            "figure_paths": [str(p) for p in fig_paths],
        }
