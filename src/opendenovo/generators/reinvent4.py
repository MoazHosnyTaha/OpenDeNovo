"""REINVENT 4 staged-learning bridge via ExternalProcess scoring protocol."""

from __future__ import annotations

import csv
import shutil
import sys
from pathlib import Path

from opendenovo._proc import run_command
from opendenovo.config import PipelineConfig, save_config
from opendenovo.generators.base import (
    BaseGenerator,
    GenerationRecord,
    extract_murcko_scaffold,
)
from opendenovo.progress import StepCallback
from opendenovo.scoring.base import CompositeScorer

_MODE_TO_PRIOR = {
    "denovo": "priors/reinvent.prior",
    "libinvent": "priors/libinvent.prior",
    "linkinvent": "priors/linkinvent.prior",
}


class Reinvent4Generator(BaseGenerator):
    """Builds REINVENT 4 TOML configs wired to OpenDeNovo's ExternalProcess scorer."""

    def __init__(self, config: PipelineConfig, write_toml_only: bool = False) -> None:
        self.config = config
        self.write_toml_only = write_toml_only

    def render_toml(
        self,
        resolved_config_yaml: Path,
        output_dir: Path,
    ) -> str:
        """Render a REINVENT 4 staged_learning TOML calling reinvent-score."""
        gen = self.config.generator
        prior = (
            str(gen.prior_model)
            if gen.prior_model is not None
            else _MODE_TO_PRIOR[gen.generation_mode]
        )
        prefix = str((output_dir / "reinvent4_run").resolve())
        summary_csv = str((output_dir / "reinvent4_staged_learning.csv").resolve())
        executable = sys.executable
        args = (
            f"-m opendenovo.cli reinvent-score "
            f"--config {resolved_config_yaml.resolve()}"
        )

        smiles_line = ""
        if gen.generation_mode in {"libinvent", "linkinvent"}:
            smi_path = (
                str(gen.input_smiles_path.resolve())
                if gen.input_smiles_path is not None
                else "scaffolds_or_warheads.smi"
            )
            smiles_line = f'smiles_file = "{smi_path}"\n'

        return (
            'run_type = "staged_learning"\n'
            f'device = "{self.config.device}"\n'
            f'tb_logdir = "{(output_dir / "tb_logs").resolve()}"\n\n'
            "[parameters]\n"
            f'summary_csv_prefix = "{prefix}"\n'
            "use_checkpoint = false\n"
            "purge_memories = false\n"
            f'prior_file = "{prior}"\n'
            f'agent_file = "{prior}"\n'
            f"{smiles_line}"
            f"batch_size = {gen.batch_size}\n"
            "unique_sequences = true\n"
            "randomize_smiles = true\n\n"
            "[learning_strategy]\n"
            'type = "dap"\n'
            "sigma = 128\n"
            f"rate = {gen.learning_rate}\n\n"
            "[diversity_filter]\n"
            'type = "IdenticalMurckoScaffold"\n'
            f"bucket_size = {gen.scaffold_memory_limit}\n"
            "minscore = 0.4\n\n"
            "[[stage]]\n"
            f'chkpt_file = "{(output_dir / "agent_stage1.chkpt").resolve()}"\n'
            'termination = "simple"\n'
            "max_score = 0.95\n"
            f"min_steps = {max(1, gen.n_steps // 4)}\n"
            f"max_steps = {gen.n_steps}\n\n"
            "[stage.scoring]\n"
            'type = "arithmetic_mean"\n\n'
            "[[stage.scoring.component]]\n"
            "[stage.scoring.component.ExternalProcess]\n"
            "[[stage.scoring.component.ExternalProcess.endpoint]]\n"
            'name = "OpenDeNovoComposite"\n'
            "weight = 1.0\n"
            f'params.executable = "{executable}"\n'
            f'params.args = "{args}"\n'
            'params.property = "predictions"\n'
            f"# Expected CSV export: {summary_csv}\n"
        )

    @staticmethod
    def parse_reinvent_csv(csv_path: Path) -> list[GenerationRecord]:
        """Parse REINVENT 4 staged-learning CSV rows into GenerationRecords."""
        if not csv_path.is_file():
            return []
        records: list[GenerationRecord] = []
        with csv_path.open("r", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                smi = (row.get("SMILES") or "").strip()
                if not smi:
                    continue
                step = int(float(row.get("step", "0") or 0))
                score = float(row.get("Score", "0.0") or 0.0)
                records.append(
                    GenerationRecord(
                        step=step,
                        smiles=smi,
                        canonical_smiles=smi,
                        scaffold=extract_murcko_scaffold(smi),
                        raw_score=score,
                        penalized_score=score,
                        component_scores={"opendenovo_composite": score},
                    )
                )
        return records

    def run(
        self,
        scorer: CompositeScorer,
        output_dir: Path,
        on_step: StepCallback | None = None,
    ) -> list[GenerationRecord]:
        # REINVENT 4 scores live through ``opendenovo reinvent-score`` in its own
        # process and exposes no per-step hook, so ``on_step`` is not invoked.
        del scorer, on_step
        output_dir.mkdir(parents=True, exist_ok=True)
        resolved_yaml = output_dir / "opendenovo_resolved.yaml"
        save_config(self.config, resolved_yaml)

        toml_path = output_dir / "reinvent4_staged_learning.toml"
        toml_path.write_text(
            self.render_toml(resolved_yaml, output_dir),
            encoding="utf-8",
        )
        if self.write_toml_only:
            return []

        reinvent_bin = shutil.which(self.config.generator.reinvent_executable)
        if reinvent_bin is None:
            raise FileNotFoundError(
                f"REINVENT 4 executable '{self.config.generator.reinvent_executable}' "
                f"not found in PATH. Generated ready-to-run TOML at: {toml_path}"
            )

        log_path = output_dir / "reinvent4.log"
        proc = run_command(
            [reinvent_bin, "-l", str(log_path), str(toml_path)],
            timeout=self.config.generator.timeout_seconds,
            label="REINVENT 4",
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"REINVENT 4 failed (exit {proc.returncode}): {proc.stderr.strip()}"
            )

        csv_matches = sorted(output_dir.glob("reinvent4_run_*.csv"))
        if not csv_matches:
            return []
        return self.parse_reinvent_csv(csv_matches[-1])
