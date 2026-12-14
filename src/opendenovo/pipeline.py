"""Master Phase 2 orchestrator uniting SBDD, LBDD, and Hybrid generation."""

from __future__ import annotations

import csv
import json
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from opendenovo.config import (
    MoleculePrepConfig,
    PipelineConfig,
    ScorerComponentConfig,
)
from opendenovo.generators import GenerationRecord, build_generator
from opendenovo.generators.checkpoint import CheckpointStore
from opendenovo.progress import StepCallback
from opendenovo.scoring import CompositeScorer, ScorerRegistry


@dataclass(slots=True)
class RunSummary:
    """Quantitative benchmark metrics exported at the end of every run."""

    project_name: str
    mode: str
    generator_engine: str
    total_generated: int
    valid_count: int
    unique_count: int
    unique_scaffolds: int
    validity: float
    uniqueness: float
    internal_diversity: float
    best_score: float
    mean_top10_score: float
    elapsed_seconds: float
    molecules_csv: str


def compute_internal_diversity(
    smiles_list: Sequence[str],
    max_sample: int = 200,
) -> float:
    """Compute IntDiv1 = 1 - mean pairwise Morgan Tanimoto similarity."""
    fp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = []
    for smi in smiles_list[:max_sample]:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            fps.append(fp_gen.GetFingerprint(mol))
    n = len(fps)
    if n < 2:
        return 0.0
    sims: list[float] = []
    for i in range(n - 1):
        sims.extend(DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1 :]))
    return float(1.0 - np.mean(sims)) if sims else 0.0


def _docking_prep_config(config: PipelineConfig) -> MoleculePrepConfig:
    """Carry the user's protonation/embedding settings into the docking scorer.

    Property filters (PAINS, MW, logP) are deliberately relaxed: rejecting a molecule
    inside the scorer would just turn it into a NaN reward, and drug-likeness is
    already handled by the QED component and the triage funnel.
    """
    return config.prep.model_copy(
        update={
            "generate_3d": True,
            "max_variants": 1,
            "filter_pains": False,
            "mw_range": (50.0, 1200.0),
            "logp_range": (-5.0, 10.0),
        }
    )


#: Sub-directory of ``output_dir`` where docking poses are kept for triage.
DOCKED_POSES_DIRNAME = "docked_poses"


def build_composite_scorer(config: PipelineConfig) -> CompositeScorer:
    """Build CompositeScorer while injecting mode-level SBDD/LBDD paths."""
    enriched_components: list[tuple[Any, float]] = []
    for comp in config.scoring:
        params = dict(comp.params)
        key = comp.name.lower()

        # Honor lbdd.shape_engine: a "roshambo" component runs the pure-RDKit scorer
        # when the user selected the rdkit_shape engine.
        if (
            key == "roshambo"
            and config.lbdd is not None
            and config.lbdd.shape_engine == "rdkit_shape"
        ):
            key = "rdkit_shape"

        if key == "unidock" and config.sbdd is not None:
            # Keep each docked pose (named per molecule) so triage can rescore the
            # real pose rather than an arbitrary conformer.
            params.setdefault(
                "keep_poses_dir", str(config.output_dir / DOCKED_POSES_DIRNAME)
            )
            params.setdefault("receptor_path", config.sbdd.receptor_path)
            params.setdefault("box_center", config.sbdd.box_center)
            params.setdefault("box_size", config.sbdd.box_size)
            params.setdefault("scoring_function", config.sbdd.scoring_function)
            params.setdefault("search_mode", config.sbdd.search_mode)
            params.setdefault("exhaustiveness", config.sbdd.exhaustiveness)
            params.setdefault("num_modes", config.sbdd.num_modes)
            params.setdefault("unidock_executable", config.sbdd.unidock_executable)
            params.setdefault("obabel_executable", config.sbdd.obabel_executable)
            params.setdefault("timeout_seconds", config.sbdd.docking_timeout_seconds)
            params.setdefault("n_jobs", config.n_jobs)
            params.setdefault("prep_config", _docking_prep_config(config))

        if key in {"roshambo", "rdkit_shape", "scaffold_novelty"} and config.lbdd:
            params.setdefault(
                "reference_ligands_path", config.lbdd.reference_ligands_path
            )
            if key == "roshambo":
                params.setdefault("device", config.device)
                params.setdefault("use_color", config.lbdd.use_pharmacophore)
            if key == "rdkit_shape" and not config.lbdd.use_pharmacophore:
                params.setdefault("pharmacophore_weight", 0.0)
            params.setdefault("random_seed", config.random_seed)

        if key == "qsar" and config.lbdd is not None:
            if config.lbdd.qsar_dataset_path is not None:
                params.setdefault("dataset_path", config.lbdd.qsar_dataset_path)
            params.setdefault("random_seed", config.random_seed)

        enriched_cfg = ScorerComponentConfig(
            name=key,
            weight=comp.weight,
            transform=comp.transform,
            low=comp.low,
            high=comp.high,
            params=params,
        )
        enriched_components.append((ScorerRegistry.build(enriched_cfg), comp.weight))

    return CompositeScorer(enriched_components, aggregation=config.aggregation)


class PipelineRunner:
    """Executes SBDD, LBDD, or Hybrid de novo design end-to-end."""

    def __init__(
        self,
        config: PipelineConfig,
        on_step: StepCallback | None = None,
        resume: bool = False,
    ) -> None:
        self.config = config
        self.on_step = on_step
        self.resume = resume

    def run(self) -> RunSummary:
        start = time.perf_counter()
        out_dir = self.config.output_dir
        out_dir.mkdir(parents=True, exist_ok=True)

        scorer = build_composite_scorer(self.config)
        generator = build_generator(self.config)
        csv_path = out_dir / "generated_molecules.csv"
        try:
            records = generator.run(
                scorer=scorer,
                output_dir=out_dir,
                on_step=self.on_step,
                resume=self.resume,
            )
        except Exception:
            # Stopped or failed part-way: keep what was scored so it can be inspected
            # (and continued) instead of losing it.
            partial = CheckpointStore(out_dir).load_records()
            if partial:
                self._export_records(partial, csv_path)
            raise

        self._export_records(records, csv_path)

        summary = self._summarize(records, csv_path, time.perf_counter() - start)
        summary_path = out_dir / "run_summary.json"
        summary_path.write_text(
            json.dumps(asdict(summary), indent=2) + "\n",
            encoding="utf-8",
        )
        return summary

    @staticmethod
    def _export_records(records: Sequence[GenerationRecord], csv_path: Path) -> None:
        comp_names = sorted(
            {k for rec in records for k in rec.component_scores},
        )
        fieldnames = [
            "step",
            "smiles",
            "canonical_smiles",
            "scaffold",
            "raw_score",
            "penalized_score",
            *comp_names,
        ]
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for rec in sorted(records, key=lambda r: r.raw_score, reverse=True):
                row: dict[str, Any] = {
                    "step": rec.step,
                    "smiles": rec.smiles,
                    "canonical_smiles": rec.canonical_smiles,
                    "scaffold": rec.scaffold,
                    "raw_score": round(rec.raw_score, 6),
                    "penalized_score": round(rec.penalized_score, 6),
                }
                for name in comp_names:
                    # A component that produced no value (e.g. a failed docking has no
                    # ``unidock_raw``) must stay empty; writing 0.0 would be read back
                    # as a real measurement (0 kcal/mol) by the benchmark metrics.
                    value = rec.component_scores.get(name)
                    row[name] = "" if value is None else round(value, 6)
                writer.writerow(row)

    def _summarize(
        self,
        records: Sequence[GenerationRecord],
        csv_path: Path,
        elapsed: float,
    ) -> RunSummary:
        total = len(records)
        valid = [r for r in records if r.canonical_smiles]
        best_by_smi: dict[str, GenerationRecord] = {}
        for rec in valid:
            prev = best_by_smi.get(rec.canonical_smiles)
            if prev is None or rec.raw_score > prev.raw_score:
                best_by_smi[rec.canonical_smiles] = rec

        unique_records = sorted(
            best_by_smi.values(), key=lambda r: r.raw_score, reverse=True
        )
        unique_smiles = [r.canonical_smiles for r in unique_records]
        unique_scaffolds = {r.scaffold for r in unique_records if r.scaffold}
        top_scores = [r.raw_score for r in unique_records[:10]]

        return RunSummary(
            project_name=self.config.project_name,
            mode=self.config.mode.value,
            generator_engine=self.config.generator.engine,
            total_generated=total,
            valid_count=len(valid),
            unique_count=len(unique_records),
            unique_scaffolds=len(unique_scaffolds),
            validity=round(len(valid) / total, 4) if total else 0.0,
            uniqueness=round(len(unique_records) / len(valid), 4) if valid else 0.0,
            internal_diversity=round(compute_internal_diversity(unique_smiles), 4),
            best_score=round(top_scores[0], 4) if top_scores else 0.0,
            mean_top10_score=round(float(np.mean(top_scores)), 4)
            if top_scores
            else 0.0,
            elapsed_seconds=round(elapsed, 3),
            molecules_csv=str(csv_path),
        )
