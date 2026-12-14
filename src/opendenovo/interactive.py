"""Colorful interactive Rich CLI wizard for OpenDeNovo."""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any, get_args

import yaml
from pydantic import BaseModel, ValidationError
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from opendenovo import __version__
from opendenovo.automation import PRESETS, AutoDesigner, AutoRequest, ProgressEvent
from opendenovo.benchmarking import (
    BenchmarkRunner,
    BenchmarkSuiteConfig,
    BenchmarkTargetSpec,
)
from opendenovo.config import (
    DesignMode,
    GeneratorConfig,
    LBDDConfig,
    PipelineConfig,
    save_config,
)
from opendenovo.pipeline import PipelineRunner
from opendenovo.progress import CampaignCancelled
from opendenovo.triage import TriageRunner

BANNER = r"""
   ____                   ____       _   __
  / __ \____  ___  ____  / __ \___  / | / /___ _   ______
 / / / / __ \/ _ \/ __ \/ / / / _ \/  |/ / __ \ | / / __ \
/ /_/ / /_/ /  __/ / / / /_/ /  __/ /|  / /_/ / |/ / /_/ /
\____/ .___/\___/_/ /_/_____/\___/_/ |_/\____/|___/\____/
    /_/   Interactive De Novo Drug Design Studio
"""


def _detect_binary(name: str, fallback: str = "") -> str:
    found = shutil.which(name)
    return found if found else fallback


def _choices_from_schema(
    model: type[BaseModel], field_name: str, descriptions: dict[str, str]
) -> list[tuple[str, str]]:
    """Menu options taken from the config schema itself, so they cannot drift."""
    options = get_args(model.model_fields[field_name].annotation)
    return [(str(o), descriptions.get(str(o), "")) for o in options]


_GEN_MODE_DESC = {
    "denovo": "De novo scaffold generation from scratch",
    "libinvent": "R-group decoration on a fixed core",
    "linkinvent": "Fragment linking between warheads",
}
_SHAPE_ENGINE_DESC = {
    "roshambo": "ROSHAMBO GPU shape (with automatic RDKit fallback)",
    "rdkit_shape": "Pure-RDKit Open3DAlign + pharmacophore Tanimoto",
}
_MIN_WEIGHT = 0.01  # Schema requires weight > 0.


class WizardAborted(Exception):
    """The user quit (Ctrl-C / end of input) before the wizard finished."""


class InteractiveWizard:
    """Guided, colorful terminal wizard with parameter explanations & tips."""

    def __init__(
        self,
        console: Console | None = None,
        input_fn: Callable[[str], str] | None = None,
    ) -> None:
        self.console = console or Console()
        self._input_fn = input_fn
        # Previous answers, reused as defaults when a section has to be re-asked.
        self._memory: dict[str, Any] = {}

    def _raw_input(self, prompt_label: str) -> str:
        try:
            if self._input_fn is not None:
                return self._input_fn(prompt_label)
            return self.console.input(prompt_label)
        except (EOFError, KeyboardInterrupt, StopIteration) as exc:
            raise WizardAborted from exc

    def _remember(self, name: str, value: Any) -> Any:
        self._memory[name] = value
        return value

    def _section(self, step_num: int, title: str, subtitle: str) -> None:
        self.console.print()
        self.console.print(
            Rule(
                f"[bold cyan]Step {step_num}: {title}[/bold cyan]",
                style="bright_blue",
            )
        )
        self.console.print(f"[dim]{subtitle}[/dim]\n")

    def _explain(
        self,
        name: str,
        explanation: str,
        recommendation: str,
    ) -> None:
        self.console.print(f"[bold magenta]▸ {name}[/bold magenta]")
        self.console.print(f"  [white]{explanation}[/white]")
        self.console.print(
            f"  [bold green]★ Recommended:[/bold green] [green]{recommendation}[/green]"
        )

    def ask_str(
        self,
        name: str,
        explanation: str,
        recommendation: str,
        default: str = "",
        allow_empty: bool = False,
    ) -> str:
        self._explain(name, explanation, recommendation)
        default = self._memory.get(name, default)
        hint = f"[cyan][{default}][/cyan] " if default else ""
        while True:
            prompt = f"  [bold yellow]→ Enter {name}[/bold yellow] {hint}: "
            raw = self._raw_input(prompt)
            val = raw.strip() or default
            if val or allow_empty:
                self.console.print()
                return self._remember(name, val)
            self.console.print("  [bold red]✗ Value cannot be empty.[/bold red]")

    def ask_choice(
        self,
        name: str,
        explanation: str,
        recommendation: str,
        choices: list[tuple[str, str]],
        default: str,
    ) -> str:
        self._explain(name, explanation, recommendation)
        default = self._memory.get(name, default)
        table = Table(box=box.SIMPLE, show_header=False, padding=(0, 1))
        table.add_column("Option", style="bold cyan", no_wrap=True)
        table.add_column("Description", style="white")
        valid_keys = [k for k, _ in choices]
        for idx, (key, desc) in enumerate(choices, start=1):
            marker = " [bold green](default)[/bold green]" if key == default else ""
            table.add_row(f"{idx}. {key}", f"{desc}{marker}")
        self.console.print(table)

        while True:
            raw = self._raw_input(
                f"  [bold yellow]→ Choose {name}[/bold yellow] "
                f"[cyan][{default}][/cyan]: "
            ).strip()
            if not raw:
                self.console.print()
                return self._remember(name, default)
            if raw.isdigit():
                pos = int(raw) - 1
                if 0 <= pos < len(valid_keys):
                    self.console.print()
                    return self._remember(name, valid_keys[pos])
            if raw.lower() in valid_keys:
                self.console.print()
                return self._remember(name, raw.lower())
            self.console.print(
                f"  [bold red]✗ Invalid choice.[/bold red] "
                f"Pick 1-{len(valid_keys)} or one of {valid_keys}."
            )

    def ask_bool(
        self,
        name: str,
        explanation: str,
        recommendation: str,
        default: bool = True,
    ) -> bool:
        self._explain(name, explanation, recommendation)
        default = self._memory.get(name, default)
        hint = "Y/n" if default else "y/N"
        while True:
            raw = (
                self._raw_input(
                    f"  [bold yellow]→ Enable {name}?[/bold yellow] "
                    f"[cyan][{hint}][/cyan]: "
                )
                .strip()
                .lower()
            )
            if not raw:
                self.console.print()
                return self._remember(name, default)
            if raw in {"y", "yes", "true", "1"}:
                self.console.print()
                return self._remember(name, True)
            if raw in {"n", "no", "false", "0"}:
                self.console.print()
                return self._remember(name, False)
            self.console.print("  [bold red]✗ Please enter y or n.[/bold red]")

    def ask_int(
        self,
        name: str,
        explanation: str,
        recommendation: str,
        default: int,
        min_val: int | None = None,
        max_val: int | None = None,
    ) -> int:
        self._explain(name, explanation, recommendation)
        default = self._memory.get(name, default)
        while True:
            raw = self._raw_input(
                f"  [bold yellow]→ Enter {name}[/bold yellow] "
                f"[cyan][{default}][/cyan]: "
            ).strip()
            if not raw:
                self.console.print()
                return self._remember(name, default)
            try:
                val = int(raw)
            except ValueError:
                self.console.print("  [bold red]✗ Enter a valid integer.[/bold red]")
                continue
            if min_val is not None and val < min_val:
                self.console.print(f"  [bold red]✗ Must be >= {min_val}.[/bold red]")
                continue
            if max_val is not None and val > max_val:
                self.console.print(f"  [bold red]✗ Must be <= {max_val}.[/bold red]")
                continue
            self.console.print()
            return self._remember(name, val)

    def ask_float(
        self,
        name: str,
        explanation: str,
        recommendation: str,
        default: float,
        min_val: float | None = None,
        max_val: float | None = None,
    ) -> float:
        self._explain(name, explanation, recommendation)
        default = self._memory.get(name, default)
        while True:
            raw = self._raw_input(
                f"  [bold yellow]→ Enter {name}[/bold yellow] "
                f"[cyan][{default}][/cyan]: "
            ).strip()
            if not raw:
                self.console.print()
                return self._remember(name, default)
            try:
                val = float(raw)
            except ValueError:
                self.console.print("  [bold red]✗ Enter a valid number.[/bold red]")
                continue
            if min_val is not None and val < min_val:
                self.console.print(f"  [bold red]✗ Must be >= {min_val}.[/bold red]")
                continue
            if max_val is not None and val > max_val:
                self.console.print(f"  [bold red]✗ Must be <= {max_val}.[/bold red]")
                continue
            self.console.print()
            return self._remember(name, val)

    def ask_vec3(
        self,
        name: str,
        explanation: str,
        recommendation: str,
        default: tuple[float, float, float],
    ) -> tuple[float, float, float]:
        self._explain(name, explanation, recommendation)
        default = self._memory.get(name, default)
        def_str = f"{default[0]}, {default[1]}, {default[2]}"
        while True:
            raw = self._raw_input(
                f"  [bold yellow]→ Enter {name} (x, y, z)[/bold yellow] "
                f"[cyan][{def_str}][/cyan]: "
            ).strip()
            if not raw:
                self.console.print()
                return self._remember(name, default)
            parts = [p.strip() for p in raw.replace(" ", ",").split(",") if p.strip()]
            if len(parts) == 3:
                try:
                    vec = (float(parts[0]), float(parts[1]), float(parts[2]))
                    self.console.print()
                    return self._remember(name, vec)
                except ValueError:
                    pass
            self.console.print(
                "  [bold red]✗ Enter 3 numbers separated by commas "
                "(e.g. -2.5, 39.7, 14.1).[/bold red]"
            )

    def ask_executable(
        self,
        name: str,
        explanation: str,
        recommendation: str,
        binary: str,
    ) -> str:
        """Ask for an executable and say honestly whether it exists."""
        detected = _detect_binary(binary, "")
        value = self.ask_str(
            name, explanation, recommendation, default=detected or binary
        )
        if shutil.which(value):
            self.console.print(f"  [green]✔ found: {shutil.which(value)}[/green]\n")
        else:
            self.console.print(
                f"  [bold yellow]⚠ '{value}' was not found on PATH. The run will fail "
                "unless it is installed before you launch.[/bold yellow]\n"
            )
        return value

    def ask_path(
        self,
        name: str,
        explanation: str,
        recommendation: str,
        default: str,
    ) -> str:
        """Ask for an input file path and warn (without blocking) if it is missing."""
        value = self.ask_str(name, explanation, recommendation, default=default)
        if not Path(value).expanduser().exists():
            self.console.print(
                f"  [bold yellow]⚠ '{value}' does not exist yet. Create it before "
                "running.[/bold yellow]\n"
            )
        return value

    def show_banner(self) -> None:
        banner_text = Text(BANNER, style="bold cyan")
        self.console.print(
            Panel(
                banner_text,
                border_style="bright_magenta",
                title=f"[bold]v{__version__}[/bold]",
                subtitle=(
                    "[bold green]SBDD • LBDD • Hybrid • Triage • "
                    "Benchmarking[/bold green]"
                ),
            )
        )

    def _build_single_pipeline_config(self) -> PipelineConfig:
        # Step 1: Project & Hardware
        self._section(
            1,
            "Project & Compute Settings",
            "Define your campaign name, design paradigm, and hardware resources.",
        )
        project_name = self.ask_str(
            "project_name",
            "Unique identifier used for output folders, logs, and HTML reports.",
            "Use target + mode, e.g. 'parp1_hybrid_run'.",
            default="opendenovo_campaign",
        )
        output_dir = self.ask_str(
            "output_dir",
            "Directory where generated molecules, poses, triage CSVs, and HTML "
            "reports are written.",
            f"outputs/{project_name}",
            default=f"outputs/{project_name}",
        )
        mode_str = self.ask_choice(
            "mode",
            "Controls which scoring engines drive de novo optimization.",
            "Use 'hybrid' when you have both a crystal structure and known actives; "
            "'sbdd' for receptor-only; 'lbdd' for ligand-only.",
            choices=[
                ("sbdd", "Structure-Based Drug Design (Uni-Dock 3D docking)"),
                ("lbdd", "Ligand-Based Drug Design (3D shape/pharmacophore + QSAR)"),
                ("hybrid", "Combined SBDD + LBDD multi-parameter optimization"),
            ],
            default="hybrid",
        )
        mode = DesignMode(mode_str)
        device = self.ask_choice(
            "device",
            "Compute backend for REINVENT 4, Uni-Dock, and GNINA.",
            "Use 'cuda' on NVIDIA GPUs (10-50x faster); 'cpu' for lightweight demos.",
            choices=[
                ("cuda", "NVIDIA GPU acceleration (recommended for production)"),
                ("cpu", "CPU-only execution (portable, no GPU required)"),
            ],
            default="cuda",
        )
        n_jobs = self.ask_int(
            "n_jobs",
            "Number of CPU worker threads for RDKit conformer embedding and triage.",
            "4-8 threads on laptops/workstations.",
            default=8,
            min_val=1,
            max_val=128,
        )
        random_seed = self.ask_int(
            "random_seed",
            "Global RNG seed for reproducible sampling, embedding, and splits.",
            "42 (or run 3 seeds like 42, 137, 2026 for publications).",
            default=42,
            min_val=0,
        )

        # Step 2: Ligand Preparation
        self._section(
            2,
            "Ligand Preparation (RDKit + Dimorphite-DL)",
            "Standardization, physiological protonation, and 3D ETKDGv3 embedding.",
        )
        ph_min = self.ask_float(
            "ph_min",
            "Lower pH bound for Dimorphite-DL protonation state enumeration.",
            "6.4 (physiological window 6.4 - 8.4 centered at pH 7.4).",
            default=6.4,
            min_val=0.0,
            max_val=14.0,
        )
        ph_max = self.ask_float(
            "ph_max",
            "Upper pH bound for Dimorphite-DL protonation state enumeration.",
            "8.4 (physiological window around pH 7.4).",
            default=8.4,
            min_val=ph_min,
            max_val=14.0,
        )

        # Step 3: Generator Engine
        self._section(
            3,
            "Generative Engine",
            "Choose between REINVENT 4 reinforcement learning or RDKit BRICS GA.",
        )
        engine = self.ask_choice(
            "generator.engine",
            "Algorithm that proposes novel molecules at every optimization step.",
            "Use 'reinvent4' for GPU manuscript campaigns; 'genetic_brics' for "
            "zero-weights CPU testing.",
            choices=[
                ("reinvent4", "REINVENT 4 RL prior + ExternalProcess bridge (GPU)"),
                ("genetic_brics", "Pure-RDKit evolutionary BRICS fragment GA (CPU)"),
            ],
            default="reinvent4" if device == "cuda" else "genetic_brics",
        )

        gen_cfg: dict[str, Any] = {"engine": engine}
        if engine == "reinvent4":
            gen_cfg["generation_mode"] = self.ask_choice(
                "generation_mode",
                "REINVENT 4 generative paradigm.",
                "'denovo' for unconstrained novel scaffolds.",
                choices=_choices_from_schema(
                    GeneratorConfig, "generation_mode", _GEN_MODE_DESC
                ),
                default="denovo",
            )
            gen_cfg["reinvent_executable"] = self.ask_executable(
                "reinvent_executable",
                "Path to the REINVENT 4 CLI binary.",
                "Auto-detected from PATH, or absolute path to your reinvent4 env bin.",
                binary="reinvent",
            )
            gen_cfg["prior_model"] = self.ask_path(
                "prior_model",
                "Path to the pre-trained REINVENT 4 .prior checkpoint file.",
                "Use reinvent.prior for de novo generation.",
                default="priors/reinvent.prior",
            )
            gen_cfg["learning_rate"] = self.ask_float(
                "learning_rate",
                "Adam optimizer learning rate for RL policy updates.",
                "0.0001 (stable convergence without mode collapse).",
                default=0.0001,
                min_val=1e-6,
                max_val=1e-1,
            )
        else:
            gen_cfg["mutation_rate"] = self.ask_float(
                "mutation_rate",
                "Fraction of each GA batch generated via atom/substituent mutations.",
                "0.35 (balances BRICS recombination with local exploration).",
                default=0.35,
                min_val=0.0,
                max_val=1.0,
            )

        gen_cfg["batch_size"] = self.ask_int(
            "batch_size",
            "Number of molecules sampled and scored per optimization step.",
            "64 for GPU REINVENT 4; 16-32 for quick tests.",
            default=64 if engine == "reinvent4" else 16,
            min_val=2,
            max_val=1024,
        )
        gen_cfg["n_steps"] = self.ask_int(
            "n_steps",
            "Total number of RL or evolutionary optimization steps.",
            "100-150 for publication runs; 5-20 for quick exploration.",
            default=100 if engine == "reinvent4" else 10,
            min_val=1,
            max_val=5000,
        )
        gen_cfg["scaffold_memory_limit"] = self.ask_int(
            "scaffold_memory_limit",
            "Maximum identical Murcko scaffolds allowed before diversity penalty.",
            "5 (prevents reward hacking and preserves IntDiv1 > 0.80).",
            default=5,
            min_val=1,
            max_val=100,
        )

        # Step 4: SBDD Docking (if applicable)
        sbdd_cfg: dict[str, Any] | None = None
        if mode in {DesignMode.SBDD, DesignMode.HYBRID}:
            self._section(
                4,
                "Structure-Based Docking (Uni-Dock GPU)",
                "Configure receptor PDBQT, binding-site grid box, and search depth.",
            )
            receptor_path = self.ask_path(
                "sbdd.receptor_path",
                "Prepared receptor structure in PDBQT format (hydrogens + charges).",
                "e.g. benchmarks/targets/parp1/receptor_prepared.pdbqt",
                default="benchmarks/targets/parp1/receptor_prepared.pdbqt",
            )
            box_center = self.ask_vec3(
                "sbdd.box_center",
                "3D Cartesian center (x, y, z in Angstroms) of the binding pocket.",
                "Centroid of the co-crystallized ligand (e.g. -2.54, 39.66, 14.11).",
                default=(-2.541, 39.662, 14.108),
            )
            box_size = self.ask_vec3(
                "sbdd.box_size",
                "Docking search box dimensions (Angstroms) along X, Y, Z.",
                "22.0, 22.0, 22.0 (fits drug-like ligands with 4-6 A padding).",
                default=(22.0, 22.0, 22.0),
            )
            unidock_exe = self.ask_executable(
                "sbdd.unidock_executable",
                "Path to the Uni-Dock executable binary.",
                "Auto-detected from PATH, or absolute path to build/unidock.",
                binary="unidock",
            )
            scoring_fn = self.ask_choice(
                "sbdd.scoring_function",
                "Physics-based docking scoring function inside Uni-Dock.",
                "'vina' is the standard benchmark; 'vinardo' improves H-bond scoring.",
                choices=[
                    ("vina", "AutoDock Vina empirical scoring function"),
                    ("vinardo", "Vinardo (updated steric + H-bond terms)"),
                    ("ad4", "AutoDock4 force-field scoring"),
                ],
                default="vina",
            )
            search_mode = self.ask_choice(
                "sbdd.search_mode",
                "Uni-Dock GPU search preset trading speed vs. pose accuracy.",
                "'balance' for RL loops; 'fast' for rapid screening; 'detail' for "
                "final docking.",
                choices=[
                    ("fast", "Fastest GPU search (~2x speedup)"),
                    ("balance", "Balanced speed and pose accuracy (recommended)"),
                    ("detail", "Exhaustive search for highest pose accuracy"),
                ],
                default="balance",
            )
            exhaustiveness = self.ask_int(
                "sbdd.exhaustiveness",
                "Number of independent Monte Carlo search trajectories per ligand.",
                "8 for RL loops (16-32 for final high-precision docking).",
                default=8,
                min_val=1,
                max_val=128,
            )
            num_modes = self.ask_int(
                "sbdd.num_modes",
                "Maximum number of binding poses saved per docked ligand.",
                "3 (keeps disk usage lean during RL while preserving top poses).",
                default=3,
                min_val=1,
                max_val=20,
            )
            sbdd_cfg = {
                "receptor_path": receptor_path,
                "box_center": list(box_center),
                "box_size": list(box_size),
                "docking_engine": "unidock",
                "unidock_executable": unidock_exe,
                "scoring_function": scoring_fn,
                "search_mode": search_mode,
                "exhaustiveness": exhaustiveness,
                "num_modes": num_modes,
            }

        # Step 5: LBDD (if applicable)
        lbdd_cfg: dict[str, Any] | None = None
        if mode in {DesignMode.LBDD, DesignMode.HYBRID}:
            self._section(
                5,
                "Ligand-Based Scoring (3D Shape, Pharmacophore & QSAR)",
                "Configure known reference actives and optional QSAR modeling.",
            )
            ref_path = self.ask_path(
                "lbdd.reference_ligands_path",
                "3D SDF file of known active ligands for shape/pharmacophore overlay.",
                "e.g. benchmarks/targets/parp1/known_actives.sdf",
                default="benchmarks/targets/parp1/known_actives.sdf",
            )
            shape_engine = self.ask_choice(
                "lbdd.shape_engine",
                "3D shape & color overlap engine.",
                "'roshambo' uses GPU Gaussian shape if installed and automatically "
                "falls back to RDKit Open3DAlign + Gobbi 2D pharmacophore.",
                choices=_choices_from_schema(
                    LBDDConfig, "shape_engine", _SHAPE_ENGINE_DESC
                ),
                default="roshambo",
            )
            use_pharm = self.ask_bool(
                "lbdd.use_pharmacophore",
                "Combine 3D shape similarity with pharmacophore feature overlap.",
                "Yes — prevents shape mimics lacking key H-bond/aromatic features.",
                default=True,
            )
            novelty_pen = self.ask_bool(
                "lbdd.scaffold_novelty_penalty",
                "Reward novel Murcko scaffolds that differ from known reference drugs.",
                "Yes — essential for patentable, novel chemical series.",
                default=True,
            )
            train_qsar = self.ask_bool(
                "lbdd.train_qsar",
                "Train an on-the-fly Random Forest QSAR model from a labeled CSV.",
                "No unless you have a ChEMBL/BindingDB activity CSV (smiles, pIC50).",
                default=False,
            )
            qsar_path = None
            if train_qsar:
                qsar_path = self.ask_path(
                    "lbdd.qsar_dataset_path",
                    "Path to CSV with 'smiles' and numeric activity target columns.",
                    "e.g. data/target_chembl_pIC50.csv",
                    default="data/qsar_dataset.csv",
                )
            lbdd_cfg = {
                "reference_ligands_path": ref_path,
                "shape_engine": shape_engine,
                "use_pharmacophore": use_pharm,
                "train_qsar": train_qsar,
                "qsar_dataset_path": qsar_path,
                "scaffold_novelty_penalty": novelty_pen,
            }

        # Step 6: Multi-Parameter Optimization (Scoring Weights)
        self._section(
            6,
            "Multi-Parameter Optimization (MPO) Objective",
            "Balance potency, 3D shape, novelty, and drug-likeness (QED).",
        )
        aggregation = self.ask_choice(
            "aggregation",
            "How individual [0, 1] component scores are combined into one reward.",
            "'geometric_mean' enforces every objective simultaneously (prevents "
            "high docking score with terrible QED).",
            choices=[
                ("geometric_mean", "Strict MPO: penalizes any weak component"),
                ("weighted_sum", "Additive MPO: more forgiving during early steps"),
            ],
            default="geometric_mean",
        )

        scoring_list: list[dict[str, Any]] = []
        shape_name = lbdd_cfg["shape_engine"] if lbdd_cfg is not None else "roshambo"
        if mode == DesignMode.SBDD:
            w_dock = self.ask_float(
                "weight.unidock",
                "Relative weight for Uni-Dock binding affinity.",
                "0.75 (primary driver of SBDD optimization).",
                default=0.75,
                min_val=_MIN_WEIGHT,
                max_val=10.0,
            )
            dock_low = self.ask_float(
                "unidock.low (kcal/mol)",
                "Best (most negative) docking energy mapped near score 1.0.",
                "-12.0 kcal/mol for typical drug-like pockets.",
                default=-12.0,
                max_val=-1.0,
            )
            dock_high = self.ask_float(
                "unidock.high (kcal/mol)",
                "Weakest docking energy mapped near score 0.0.",
                "-6.0 kcal/mol.",
                default=-6.0,
                min_val=dock_low + 0.5,
                max_val=0.0,
            )
            w_qed = self.ask_float(
                "weight.qed",
                "Relative weight for RDKit Quantitative Estimate of Drug-likeness.",
                "0.25 (keeps generated molecules oral drug-like).",
                default=0.25,
                min_val=_MIN_WEIGHT,
                max_val=10.0,
            )
            scoring_list = [
                {
                    "name": "unidock",
                    "weight": w_dock,
                    "transform": "reverse_sigmoid",
                    "low": dock_low,
                    "high": dock_high,
                },
                {"name": "qed", "weight": w_qed, "transform": "identity"},
            ]
        elif mode == DesignMode.LBDD:
            w_shape = self.ask_float(
                "weight.roshambo",
                "Relative weight for 3D shape/pharmacophore similarity.",
                "0.50 (primary LBDD driver).",
                default=0.50,
                min_val=_MIN_WEIGHT,
                max_val=10.0,
            )
            w_nov = self.ask_float(
                "weight.scaffold_novelty",
                "Relative weight for Murcko scaffold novelty vs. known actives.",
                "0.30 (encourages scaffold hopping).",
                default=0.30,
                min_val=_MIN_WEIGHT,
                max_val=10.0,
            )
            w_qed = self.ask_float(
                "weight.qed",
                "Relative weight for QED drug-likeness.",
                "0.20.",
                default=0.20,
                min_val=_MIN_WEIGHT,
                max_val=10.0,
            )
            scoring_list = [
                {"name": shape_name, "weight": w_shape, "transform": "identity"},
                {"name": "scaffold_novelty", "weight": w_nov, "transform": "identity"},
                {"name": "qed", "weight": w_qed, "transform": "identity"},
            ]
        else:
            w_dock = self.ask_float(
                "weight.unidock",
                "Relative weight for Uni-Dock binding affinity.",
                "0.45.",
                default=0.45,
                min_val=_MIN_WEIGHT,
                max_val=10.0,
            )
            w_shape = self.ask_float(
                "weight.roshambo",
                "Relative weight for 3D shape/pharmacophore similarity.",
                "0.25.",
                default=0.25,
                min_val=_MIN_WEIGHT,
                max_val=10.0,
            )
            w_nov = self.ask_float(
                "weight.scaffold_novelty",
                "Relative weight for Murcko scaffold novelty.",
                "0.15.",
                default=0.15,
                min_val=_MIN_WEIGHT,
                max_val=10.0,
            )
            w_qed = self.ask_float(
                "weight.qed",
                "Relative weight for QED drug-likeness.",
                "0.15.",
                default=0.15,
                min_val=_MIN_WEIGHT,
                max_val=10.0,
            )
            scoring_list = [
                {
                    "name": "unidock",
                    "weight": w_dock,
                    "transform": "reverse_sigmoid",
                    "low": -12.0,
                    "high": -6.0,
                },
                {"name": shape_name, "weight": w_shape, "transform": "identity"},
                {"name": "scaffold_novelty", "weight": w_nov, "transform": "identity"},
                {"name": "qed", "weight": w_qed, "transform": "identity"},
            ]

        # Synthetic accessibility keeps the optimiser away from molecules that the
        # triage SA filter would reject anyway (same objective as `opendenovo auto`).
        w_sa = self.ask_float(
            "weight.sa_score",
            "Relative weight for synthetic accessibility (SA score, lower is easier).",
            "0.15. Prevents hard-to-make molecules from dominating the ranking.",
            default=0.15,
            min_val=_MIN_WEIGHT,
            max_val=10.0,
        )
        scoring_list.append(
            {
                "name": "sa_score",
                "weight": w_sa,
                "transform": "reverse_sigmoid",
                "low": 2.0,
                "high": 7.0,
            }
        )

        # Step 7: Post-Processing Triage
        self._section(
            7,
            "Post-Processing Triage & Retrosynthesis",
            "Configure med-chem filters, GNINA CNN, PLIP, and AiZynthFinder.",
        )
        filter_pains = self.ask_bool(
            "triage.filter_pains",
            "Reject Pan-Assay Interference Compounds (PAINS structural alerts).",
            "Yes — standard medicinal chemistry hygiene.",
            default=True,
        )
        filter_brenk = self.ask_bool(
            "triage.filter_brenk",
            "Reject reactive, toxic, or metabolically unstable Brenk alerts.",
            "Yes — prevents false-positive covalent/reactive hits.",
            default=True,
        )
        max_sa = self.ask_float(
            "triage.max_sa_score",
            "Maximum Ertl Synthetic Accessibility score (1 = trivial, 10 = hard).",
            "4.5 (keeps compounds realistic for bench synthesis).",
            default=4.5,
            min_val=1.0,
            max_val=10.0,
        )
        min_qed = self.ask_float(
            "triage.min_qed",
            "Minimum QED threshold for Stage 1 triage passage.",
            "0.35 (0.50+ for strict oral lead-like campaigns).",
            default=0.35,
            min_val=0.0,
            max_val=1.0,
        )
        run_gnina = self.ask_bool(
            "triage.run_gnina",
            "Re-dock and score top Pareto hits with GNINA 3D-CNN.",
            "Yes when a receptor PDBQT is available (removes Vina false positives).",
            default=sbdd_cfg is not None,
        )
        gnina_exe = "gnina"
        gnina_mode = "dock"
        gnina_min_cnn = 0.50
        top_k_rescore = 20
        if run_gnina:
            gnina_exe = self.ask_executable(
                "triage.gnina_executable",
                "Path to the GNINA executable binary.",
                "Auto-detected from PATH, or absolute path to your gnina binary.",
                binary="gnina",
            )
            gnina_mode = self.ask_choice(
                "triage.gnina_mode",
                "GNINA evaluation mode.",
                "'dock' re-docks each Stage-1 winner cleanly into the binding box.",
                choices=[
                    ("dock", "Full 3D-CNN docking inside the binding box"),
                    ("score_only", "Score existing docked poses without moving them"),
                    ("minimize", "Local energy minimization + CNN scoring"),
                ],
                default="dock",
            )
            gnina_min_cnn = self.ask_float(
                "triage.gnina_min_cnn_score",
                "Minimum GNINA CNN pose probability score (0 to 1).",
                "0.50 (higher = stronger 3D binding-site complementarity).",
                default=0.50,
                min_val=0.0,
                max_val=1.0,
            )
            top_k_rescore = self.ask_int(
                "triage.top_k_rescore",
                "Number of top Pareto candidates sent to GNINA rescoring.",
                "20-50 (balances thoroughness with GPU runtime).",
                default=20,
                min_val=1,
                max_val=500,
            )

        run_plip = self.ask_bool(
            "triage.run_plip",
            "Profile 3D protein-ligand interactions (H-bonds, pi-stacking) via PLIP.",
            "No unless PLIP is installed in your environment.",
            default=False,
        )
        run_retro = self.ask_bool(
            "triage.run_retrosynthesis",
            "Run AiZynthFinder MCTS retrosynthesis to verify commercial routes.",
            "Yes if AiZynthFinder models & stock are configured; otherwise No.",
            default=False,
        )
        aizynth_cfg = None
        if run_retro:
            aizynth_cfg = self.ask_path(
                "triage.aizynth_config_path",
                "Path to your AiZynthFinder config.yml (pointing to USPTO/ZINC).",
                "e.g. configs/aizynth_config.yml",
                default="configs/aizynth_config.yml",
            )
        top_k_report = self.ask_int(
            "triage.top_k_report",
            "Number of top ranked molecules rendered as 2D SVG cards in HTML report.",
            "25.",
            default=25,
            min_val=1,
            max_val=200,
        )

        payload: dict[str, Any] = {
            "project_name": project_name,
            "output_dir": output_dir,
            "mode": mode,
            "device": device,
            "n_jobs": n_jobs,
            "random_seed": random_seed,
            "prep": {
                "ph_min": ph_min,
                "ph_max": ph_max,
                "random_seed": random_seed,
            },
            "generator": gen_cfg,
            "sbdd": sbdd_cfg,
            "lbdd": lbdd_cfg,
            "triage": {
                "filter_pains": filter_pains,
                "filter_brenk": filter_brenk,
                "max_sa_score": max_sa,
                "min_qed": min_qed,
                "run_gnina": run_gnina,
                "gnina_executable": gnina_exe,
                "gnina_mode": gnina_mode,
                "gnina_min_cnn_score": gnina_min_cnn,
                "top_k_rescore": top_k_rescore,
                "run_plip": run_plip,
                "run_retrosynthesis": run_retro,
                "aizynth_config_path": aizynth_cfg,
                "top_k_report": top_k_report,
            },
            "aggregation": aggregation,
            "scoring": scoring_list,
        }
        return PipelineConfig.model_validate(payload)

    def _display_pipeline_summary(self, cfg: PipelineConfig) -> None:
        table = Table(
            title="[bold cyan]OpenDeNovo Campaign Summary[/bold cyan]",
            box=box.ROUNDED,
            border_style="bright_blue",
        )
        table.add_column("Parameter", style="bold magenta")
        table.add_column("Configured Value", style="bold white")

        table.add_row("Project / Output", f"{cfg.project_name} → {cfg.output_dir}")
        table.add_row(
            "Mode / Device", f"{cfg.mode.value.upper()} on {cfg.device.upper()}"
        )
        table.add_row(
            "Generator",
            f"{cfg.generator.engine} ({cfg.generator.n_steps} steps × "
            f"{cfg.generator.batch_size} batch)",
        )
        table.add_row(
            "Scoring",
            f"{cfg.aggregation}: "
            + ", ".join(f"{s.name} ({s.weight})" for s in cfg.scoring),
        )
        table.add_row(
            "Triage",
            f"PAINS={cfg.triage.filter_pains}, Brenk={cfg.triage.filter_brenk}, "
            f"SA<={cfg.triage.max_sa_score}, QED>={cfg.triage.min_qed}, "
            f"GNINA={cfg.triage.run_gnina}",
        )
        self.console.print()
        self.console.print(table)
        self.console.print()

    @staticmethod
    def _find_targets_root() -> Path | None:
        """Locate the benchmark targets directory from cwd or the source checkout."""
        for candidate in (
            Path.cwd() / "benchmarks" / "targets",
            Path.cwd() / "targets",
            Path(__file__).resolve().parents[2] / "benchmarks" / "targets",
        ):
            if candidate.is_dir():
                return candidate.resolve()
        return None

    def _run_auto_wizard(self) -> int:
        """Ask a handful of questions, then hand everything to ``AutoDesigner``."""
        self._section(
            1,
            "Automatic Campaign from a PDB Structure",
            "Everything else (binding site, receptor, references, settings) is "
            "decided for you.",
        )
        pdb = self.ask_str(
            "pdb",
            "4-character PDB ID (downloaded from RCSB) or a path to a local .pdb file.",
            "e.g. 1AQ1 (CDK2), 5DS3 (PARP-1), 3LN1 (COX-2).",
            default="",
        )
        preset = self.ask_choice(
            "preset",
            "How much computation to spend.",
            "'quick' to test the pipeline, 'standard' for a real campaign.",
            choices=[(k, v.description) for k, v in PRESETS.items()],
            default="standard",
        )
        mode = self.ask_choice(
            "mode",
            "Design paradigm. 'auto' picks the best one this machine supports.",
            "auto.",
            choices=[
                ("auto", "Choose automatically (recommended)"),
                ("sbdd", "Docking only"),
                ("lbdd", "Ligand-based only"),
                ("hybrid", "Docking + ligand-based"),
            ],
            default="auto",
        )
        ligand = self.ask_str(
            "ligand",
            "Residue name of the co-crystallized ligand that defines the pocket "
            "(RES or RES:CHAIN). Leave empty to detect automatically.",
            "Leave empty.",
            default="",
            allow_empty=True,
        )
        use_chembl = self.ask_bool(
            "use_chembl",
            "Fetch known active compounds from ChEMBL as references (needs internet).",
            "Yes unless you are offline.",
            default=True,
        )
        out_dir = self.ask_str(
            "output_dir",
            "Where all results are written.",
            f"outputs/{pdb.upper()}",
            default=f"outputs/{pdb.upper()}",
        )
        request = AutoRequest(
            pdb=pdb,
            output_dir=Path(out_dir),
            ligand=ligand or None,
            mode=mode,
            preset=preset,
            use_chembl=use_chembl,
            offline=not use_chembl and Path(pdb).is_file(),
        )

        def on_event(event: ProgressEvent) -> None:
            if event.status in {"start", "done", "warning", "error", "skipped"}:
                colour = {"warning": "yellow", "error": "red"}.get(event.status, "cyan")
                self.console.print(
                    f"[{colour}][{event.overall * 100:5.1f}%] {event.stage.value}: "
                    f"{event.message}[/{colour}]"
                )

        result = AutoDesigner(request, on_event=on_event).run()
        self.console.print(
            Panel(
                f"[bold green]Campaign {result.status}[/bold green]\n"
                f"Output: {result.output_dir}\n"
                f"Report: {result.report_html or 'n/a'}",
                border_style="green",
            )
        )
        return 0

    def _run_benchmark_wizard(self) -> int:
        self._section(
            1,
            "Benchmark Suite Configuration",
            "Configure multi-target SBDD vs. LBDD vs. Hybrid manuscript benchmarks.",
        )
        suite_name = self.ask_str(
            "suite_name",
            "Identifier for this benchmarking campaign.",
            "opendenovo_jcheminf_benchmark",
            default="opendenovo_jcheminf_benchmark",
        )
        out_dir = self.ask_str(
            "output_dir",
            "Directory for CSV/JSON results, Markdown/LaTeX tables, and 8 figures.",
            "benchmarks/results/interactive_benchmark",
            default="benchmarks/results/interactive_benchmark",
        )
        seeds_str = self.ask_str(
            "seeds",
            "Comma-separated random seeds for statistical mean ± SD error bars.",
            "42, 137, 2026 for publications; 42 for quick tests.",
            default="42, 137, 2026",
        )
        seeds = [
            int(s.strip()) for s in seeds_str.split(",") if s.strip().isdigit()
        ] or [42]

        override_steps = self.ask_int(
            "override_n_steps",
            "Override RL/GA steps across all target YAMLs (0 = keep YAML defaults).",
            "150 for full manuscript; 50 for fast GPU benchmark; 5 for smoke test.",
            default=50,
            min_val=0,
            max_val=5000,
        )
        override_batch = self.ask_int(
            "override_batch_size",
            "Override batch size across all target YAMLs (0 = keep YAML defaults).",
            "64 for GPU; 16 for rapid tests.",
            default=64,
            min_val=0,
            max_val=1024,
        )
        run_triage = self.ask_bool(
            "run_triage",
            "Run Stage 1-4 triage (PAINS/Brenk/SA/QED/GNINA) after every run.",
            "Yes — required to populate QED, SA, and GNINA columns in Table 1.",
            default=True,
        )
        gen_figs = self.ask_bool(
            "generate_figures",
            "Automatically render all 4 publication figures (300-DPI PNG + SVG).",
            "Yes.",
            default=True,
        )

        bench_device = self.ask_choice(
            "device",
            "Which hardware the suite will run on; selects the matching target "
            "configs (GPU REINVENT/ROSHAMBO vs. CPU BRICS GA).",
            "'cuda' for manuscript runs; 'cpu' for a laptop demo (LBDD only).",
            choices=[
                ("cuda", "GPU configs: sbdd.yaml / lbdd.yaml / hybrid.yaml"),
                ("cpu", "CPU configs: lbdd_cpu.yaml (no GPU needed)"),
            ],
            default="cuda",
        )

        targets_raw = self.ask_str(
            "targets",
            "Comma-separated public targets to include (parp1, cox2, cdk2).",
            "parp1, cox2, cdk2 (all 3 targets).",
            default="parp1, cox2, cdk2",
        )
        chosen_targets = [
            t.strip().lower() for t in targets_raw.split(",") if t.strip()
        ] or ["parp1"]

        modes_raw = self.ask_str(
            "modes",
            "Comma-separated design modes to compare (sbdd, lbdd, hybrid).",
            "sbdd, lbdd, hybrid.",
            default="sbdd, lbdd, hybrid",
        )
        chosen_modes = [
            m.strip().lower()
            for m in modes_raw.split(",")
            if m.strip().lower() in {"sbdd", "lbdd", "hybrid"}
        ] or ["sbdd", "lbdd", "hybrid"]

        save_path = Path(
            self.ask_str(
                "suite_yaml_path",
                "Where to save this benchmark suite YAML file.",
                "benchmarks/suite_interactive.yaml",
                default="benchmarks/suite_interactive.yaml",
            )
        )
        base_dir = save_path.resolve().parent

        pdb_map = {"parp1": "5DS3", "cox2": "3LN1", "cdk2": "1AQ1"}
        targets_root = self._find_targets_root()
        if targets_root is None:
            self.console.print(
                "[bold yellow]⚠ benchmarks/targets/ not found from here; target "
                "config paths are written as targets/<name>/<mode>.yaml and must "
                "exist relative to the suite file.[/bold yellow]\n"
            )
        specs: list[BenchmarkTargetSpec] = []
        for t in chosen_targets:
            mode_paths: dict[DesignMode, Path] = {}
            for m in chosen_modes:
                fname = f"{m}_cpu.yaml" if bench_device == "cpu" else f"{m}.yaml"
                if targets_root is None:
                    mode_paths[DesignMode(m)] = Path(f"targets/{t}/{fname}")
                    continue
                cfg_file = targets_root / t / fname
                if cfg_file.is_file():
                    mode_paths[DesignMode(m)] = Path(
                        os.path.relpath(cfg_file, base_dir)
                    )
                else:
                    self.console.print(
                        f"[yellow]⚠ skipping {t}/{m}: {cfg_file.name} does not exist"
                        f"{' (no CPU variant)' if bench_device == 'cpu' else ''}."
                        "[/yellow]"
                    )
            if not mode_paths:
                self.console.print(
                    f"[yellow]⚠ target '{t}' has no usable modes.[/yellow]"
                )
                continue
            ref_file = (
                (targets_root / t / "known_actives.smi") if targets_root else None
            )
            specs.append(
                BenchmarkTargetSpec(
                    name=t,
                    pdb_id=pdb_map.get(t),
                    reference_actives_path=(
                        Path(os.path.relpath(ref_file, base_dir))
                        if ref_file is not None and ref_file.is_file()
                        else Path(f"targets/{t}/known_actives.smi")
                    ),
                    modes=mode_paths,
                )
            )
        if not specs:
            self.console.print(
                "[bold red]✗ No runnable target/mode combination for this selection."
                "[/bold red]"
            )
            return 2

        suite = BenchmarkSuiteConfig(
            suite_name=suite_name,
            output_dir=Path(out_dir),
            seeds=seeds,
            run_triage=run_triage,
            generate_figures=gen_figs,
            override_n_steps=override_steps if override_steps > 0 else None,
            override_batch_size=override_batch if override_batch > 0 else None,
            targets=specs,
        )

        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(
            yaml.safe_dump(suite.model_dump(mode="json"), sort_keys=False),
            encoding="utf-8",
        )
        self.console.print(
            f"[bold green]✔ Saved benchmark suite YAML to {save_path}[/bold green]\n"
        )

        if self.ask_bool(
            "launch_now",
            "Execute the benchmark suite immediately in this terminal.",
            "Yes to start now; No if you want to launch with nohup in background.",
            default=False,
        ):
            runner = BenchmarkRunner(suite, base_dir=save_path.resolve().parent)
            res = runner.run()
            self.console.print(
                Panel(
                    f"[bold green]Benchmark Completed![/bold green]\n"
                    f"Runs: {res['num_runs']}\n"
                    f"Table: {res['markdown_table_path']}\n"
                    f"Figures: {len(res['figure_paths'])} files",
                    border_style="green",
                )
            )
        return 0

    def run(self) -> int:
        """Launch the interactive OpenDeNovo studio wizard.

        Returns 0 on success, 2 on invalid input, 130 if the user quits (Ctrl-C or
        end of input) -- never a traceback for those cases.
        """
        try:
            return self._run()
        except WizardAborted:
            self.console.print("\n[yellow]Wizard cancelled; nothing was run.[/yellow]")
            return 130
        except CampaignCancelled:
            self.console.print("\n[yellow]Campaign cancelled.[/yellow]")
            return 130

    def _run(self) -> int:
        self.show_banner()
        workflow = self.ask_choice(
            "workflow",
            "Select how you want to work.",
            "Choose 'auto' if you have a PDB ID; 'single' for full manual control.",
            choices=[
                ("auto", "Automatic: give a PDB ID, everything else is decided"),
                ("single", "Single De Novo Design Campaign (SBDD / LBDD / Hybrid)"),
                ("benchmark", "Multi-Target Manuscript Benchmark Suite"),
            ],
            default="auto",
        )
        if workflow == "auto":
            return self._run_auto_wizard()
        if workflow == "benchmark":
            return self._run_benchmark_wizard()

        cfg: PipelineConfig | None = None
        for _attempt in range(5):
            try:
                cfg = self._build_single_pipeline_config()
                break
            except ValidationError as exc:
                self.console.print(
                    "\n[bold red]✗ That combination is invalid:[/bold red]"
                )
                for err in exc.errors():
                    loc = ".".join(str(part) for part in err["loc"])
                    self.console.print(f"  [red]- {loc}: {err['msg']}[/red]")
                self.console.print(
                    "[yellow]Your answers are kept as defaults; press Enter to "
                    "accept them and change only what is wrong.[/yellow]\n"
                )
        if cfg is None:
            self.console.print(
                "[bold red]Too many invalid attempts; aborting.[/bold red]"
            )
            return 2
        self._display_pipeline_summary(cfg)

        cfg_path = Path(
            self.ask_str(
                "config_save_path",
                "File path where the validated master YAML will be saved.",
                f"configs/{cfg.project_name}.yaml",
                default=f"configs/{cfg.project_name}.yaml",
            )
        )
        save_config(cfg, cfg_path)
        self.console.print(
            f"[bold green]✔ Saved validated configuration to {cfg_path}[/bold green]\n"
        )

        action = self.ask_choice(
            "next_action",
            "Choose whether to execute immediately or keep the YAML for later.",
            "Choose 'run_and_triage' for a complete end-to-end campaign.",
            choices=[
                ("save_only", "Save YAML only (exit without running)"),
                ("run_only", "Run de novo generation now"),
                ("run_and_triage", "Run generation + full triage + HTML report now"),
            ],
            default="save_only",
        )
        if action == "save_only":
            self.console.print(
                f"[cyan]Run anytime with:[/cyan] [bold]opendenovo run {cfg_path}[/bold]"
            )
            return 0

        summary = PipelineRunner(cfg).run()
        self.console.print(
            Panel(
                f"[bold green]Generation Complete![/bold green]\n"
                f"Unique molecules: {summary.unique_count}\n"
                f"Unique scaffolds: {summary.unique_scaffolds}\n"
                f"Best score: {summary.best_score:.4f} | "
                f"IntDiv1: {summary.internal_diversity:.4f}",
                border_style="green",
            )
        )
        if action == "run_and_triage":
            t_summary, _ = TriageRunner(cfg).run(
                molecules_csv=Path(summary.molecules_csv)
            )
            self.console.print(
                Panel(
                    f"[bold green]Triage Complete![/bold green]\n"
                    f"Stage 1 passed: {t_summary.stage1_passed_count}\n"
                    f"Pareto Front 1: {t_summary.pareto_front1_count}\n"
                    f"HTML Report: {t_summary.html_report_path}",
                    border_style="bright_cyan",
                )
            )
        return 0
