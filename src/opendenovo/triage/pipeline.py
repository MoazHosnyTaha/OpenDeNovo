"""Master Phase 3 TriageRunner uniting Stages 1-4."""

from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from opendenovo.config import PipelineConfig
from opendenovo.pipeline import DOCKED_POSES_DIRNAME
from opendenovo.reporting.html import (
    export_triaged_csv,
    export_triaged_sdf,
    generate_html_report,
)
from opendenovo.triage.filters import Stage1Filter, TriagedMolecule
from opendenovo.triage.rescoring import (
    GninaRescorer,
    PlipInteractionFilter,
    attach_poses,
)
from opendenovo.triage.retrosynthesis import AiZynthFinderRunner


@dataclass(slots=True)
class TriageSummary:
    """Quantitative funnel summary written to triage_summary.json."""

    project_name: str
    mode: str
    input_rows: int
    unique_input_count: int
    stage1_passed_count: int
    pareto_front1_count: int
    gnina_passed_count: int | None
    plip_passed_count: int | None
    retrosynthesis_solved_rate: float | None
    final_passed_count: int
    mean_qed: float
    mean_sa_score: float
    sdf_exported_count: int
    elapsed_seconds: float
    csv_path: str
    sdf_path: str | None
    html_report_path: str | None


class TriageRunner:
    """Orchestrates Stage 1 filters, Stage 2 GNINA/PLIP, Stage 3 retro, Stage 4 HTML."""

    def __init__(
        self,
        config: PipelineConfig,
        poses_dir: Path | None = None,
    ) -> None:
        self.config = config
        if poses_dir is None:
            # Default location used by build_composite_scorer during generation.
            default = config.output_dir / DOCKED_POSES_DIRNAME
            poses_dir = default if default.is_dir() else None
        self.poses_dir = poses_dir

    @staticmethod
    def _load_molecules_csv(csv_path: Path) -> list[dict[str, str]]:
        if not csv_path.is_file():
            raise FileNotFoundError(f"Molecules CSV not found: {csv_path}")
        with csv_path.open("r", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    def run(
        self,
        molecules_csv: Path,
        output_dir: Path | None = None,
    ) -> tuple[TriageSummary, list[TriagedMolecule]]:
        """Execute all configured triage stages and export report artifacts."""
        start = time.perf_counter()
        out_dir = output_dir or (self.config.output_dir / "triage")
        out_dir.mkdir(parents=True, exist_ok=True)

        rows = self._load_molecules_csv(molecules_csv)
        stage1 = Stage1Filter(self.config.triage)
        records = stage1.evaluate(rows)
        attach_poses(records, self.poses_dir)  # Needed by GNINA, PLIP and the report.

        gnina_passed: int | None = None
        if self.config.triage.run_gnina:
            if self.config.sbdd is None:
                raise ValueError("triage.run_gnina=True requires an 'sbdd' block.")
            gnina = GninaRescorer(
                sbdd_config=self.config.sbdd,
                triage_config=self.config.triage,
                poses_dir=self.poses_dir,
                random_seed=self.config.random_seed,
            )
            gnina.rescore(records, output_poses_dir=out_dir / "gnina_poses")
            gnina_passed = sum(1 for r in records if r.passed_gnina is True)

        plip_passed: int | None = None
        if self.config.triage.run_plip:
            if self.config.sbdd is None:
                raise ValueError("triage.run_plip=True requires an 'sbdd' block.")
            plip = PlipInteractionFilter(
                sbdd_config=self.config.sbdd,
                triage_config=self.config.triage,
            )
            plip.filter_interactions(records)
            plip_passed = sum(1 for r in records if r.passed_plip is True)

        retro_rate: float | None = None
        if self.config.triage.run_retrosynthesis:
            retro = AiZynthFinderRunner(self.config.triage)
            retro_rate = retro.evaluate(records)

        records.sort(
            key=lambda r: (
                not r.passed_all,
                r.pareto_rank if r.pareto_rank is not None else 999999,
                -r.raw_score,
            )
        )

        csv_out = out_dir / "triaged_hits.csv"
        export_triaged_csv(records, csv_out)

        sdf_out_str: str | None = None
        sdf_count = 0
        if self.config.triage.export_sdf:
            sdf_out = out_dir / "triaged_hits.sdf"
            sdf_count = export_triaged_sdf(
                records,
                sdf_out,
                top_k=self.config.triage.top_k_report,
                random_seed=self.config.random_seed,
            )
            sdf_out_str = str(sdf_out)

        passing = [r for r in records if r.passed_all]
        mean_qed = (
            round(float(np.mean([r.qed for r in passing])), 4) if passing else 0.0
        )
        mean_sa = (
            round(float(np.mean([r.sa_score for r in passing])), 4) if passing else 0.0
        )

        summary = TriageSummary(
            project_name=self.config.project_name,
            mode=self.config.mode.value,
            input_rows=len(rows),
            unique_input_count=len(records),
            stage1_passed_count=sum(1 for r in records if r.passed_stage1),
            pareto_front1_count=sum(1 for r in records if r.pareto_rank == 1),
            gnina_passed_count=gnina_passed,
            plip_passed_count=plip_passed,
            retrosynthesis_solved_rate=retro_rate,
            final_passed_count=len(passing),
            mean_qed=mean_qed,
            mean_sa_score=mean_sa,
            sdf_exported_count=sdf_count,
            elapsed_seconds=round(time.perf_counter() - start, 3),
            csv_path=str(csv_out),
            sdf_path=sdf_out_str,
            html_report_path=None,
        )

        if self.config.triage.generate_html_report:
            html_path = generate_html_report(
                records=records,
                summary=asdict(summary),
                out_html=out_dir / "triage_report.html",
                top_k=self.config.triage.top_k_report,
            )
            summary.html_report_path = str(html_path)

        summary_path = out_dir / "triage_summary.json"
        summary_path.write_text(
            json.dumps(asdict(summary), indent=2) + "\n",
            encoding="utf-8",
        )
        return summary, records
