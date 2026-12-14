"""Generation and triage stages shared by ``auto`` campaigns and config-driven runs."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from opendenovo.automation.events import Stage
from opendenovo.automation.models import CampaignResult
from opendenovo.config import PipelineConfig
from opendenovo.generators.checkpoint import CheckpointStore
from opendenovo.pipeline import PipelineRunner
from opendenovo.progress import CancelToken
from opendenovo.triage import TriageRunner

#: ``emit(stage, status, message, fraction=None, **data)``
Emit = Callable[..., None]


def run_generation_stage(
    cfg: PipelineConfig,
    result: CampaignResult,
    emit: Emit,
    cancel: CancelToken,
    resume: bool = False,
) -> Path:
    """Generate and score molecules; returns the path of the molecules CSV.

    With ``resume`` the run continues from the checkpoint in the output folder (and
    may be asked for more steps than before).
    """
    total_steps = cfg.generator.n_steps
    if resume:
        status = CheckpointStore(cfg.output_dir).status()
        done = status.steps_done if status is not None else 0
        emit(
            Stage.GENERATION,
            "start",
            f"Resuming from step {done} of {total_steps} ({cfg.generator.engine})",
            min(1.0, done / total_steps),
            step=done,
            total=total_steps,
        )
    else:
        emit(
            Stage.GENERATION, "start", f"Generating molecules ({cfg.generator.engine})"
        )

    def on_step(step: int, total: int) -> None:
        emit(
            Stage.GENERATION,
            "progress",
            f"Step {step}/{total}",
            step / total,
            step=step,
            total=total,
        )
        cancel.raise_if_cancelled()

    summary = PipelineRunner(cfg, on_step=on_step, resume=resume).run()
    result.generation = {
        "total_generated": summary.total_generated,
        "unique_molecules": summary.unique_count,
        "unique_scaffolds": summary.unique_scaffolds,
        "validity": summary.validity,
        "uniqueness": summary.uniqueness,
        "internal_diversity": summary.internal_diversity,
        "best_score": summary.best_score,
        "mean_top10_score": summary.mean_top10_score,
        "molecules_csv": summary.molecules_csv,
    }
    emit(
        Stage.GENERATION,
        "done",
        f"{summary.unique_count} unique molecules, best score {summary.best_score:.3f}",
        1.0,
        summary=result.generation,
    )
    return Path(summary.molecules_csv)


def run_triage_stage(
    cfg: PipelineConfig,
    result: CampaignResult,
    emit: Emit,
    molecules_csv: Path,
    out_dir: Path,
) -> None:
    """Filter, rank and report hits; fills ``result.triage`` and the report paths."""
    emit(Stage.TRIAGE, "start", "Filtering and ranking hits")
    summary, _ = TriageRunner(cfg).run(molecules_csv=molecules_csv, output_dir=out_dir)
    result.triage = {
        "stage1_passed": summary.stage1_passed_count,
        "pareto_front1": summary.pareto_front1_count,
        "final_passed": summary.final_passed_count,
        "mean_qed": summary.mean_qed,
        "mean_sa_score": summary.mean_sa_score,
        "gnina_passed": summary.gnina_passed_count,
        "plip_passed": summary.plip_passed_count,
    }
    result.report_html = summary.html_report_path
    result.top_hits_csv = summary.csv_path
    emit(
        Stage.TRIAGE,
        "done",
        f"{summary.final_passed_count} hits passed all filters",
        1.0,
        summary=result.triage,
    )


__all__ = ["Emit", "run_generation_stage", "run_triage_stage"]
