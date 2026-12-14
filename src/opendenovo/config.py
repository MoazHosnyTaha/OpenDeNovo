"""Master YAML configuration schema and parser for OpenDeNovo."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class DesignMode(StrEnum):
    """Supported de novo design paradigms."""

    SBDD = "sbdd"
    LBDD = "lbdd"
    HYBRID = "hybrid"


class TransformType(StrEnum):
    """Normalization curves mapping raw scores onto [0.0, 1.0]."""

    IDENTITY = "identity"
    LINEAR = "linear"
    SIGMOID = "sigmoid"
    REVERSE_SIGMOID = "reverse_sigmoid"


class MoleculePrepConfig(BaseModel):
    """Settings for sanitization, protonation, filtering, and 3D embedding."""

    model_config = ConfigDict(extra="forbid")

    ph_min: float = Field(default=6.8, ge=0.0, le=14.0)
    ph_max: float = Field(default=7.8, ge=0.0, le=14.0)
    pka_precision: float = Field(default=1.0, gt=0.0, le=5.0)
    max_variants: int = Field(default=1, ge=1, le=64)
    filter_pains: bool = True
    mw_range: tuple[float, float] = (150.0, 600.0)
    logp_range: tuple[float, float] = (-2.0, 6.0)
    generate_3d: bool = True
    optimize_geometry: bool = True
    random_seed: int = 42

    @model_validator(mode="after")
    def validate_ranges(self) -> MoleculePrepConfig:
        if self.ph_min > self.ph_max:
            raise ValueError("ph_min must be less than or equal to ph_max.")
        if self.mw_range[0] >= self.mw_range[1]:
            raise ValueError("mw_range lower bound must be smaller than upper bound.")
        if self.logp_range[0] >= self.logp_range[1]:
            raise ValueError("logp_range lower bound must be smaller than upper bound.")
        return self


class SBDDConfig(BaseModel):
    """Structure-based docking target and search-box settings."""

    model_config = ConfigDict(extra="forbid")

    receptor_path: Path
    box_center: tuple[float, float, float]
    box_size: tuple[float, float, float] = (20.0, 20.0, 20.0)
    docking_engine: Literal["unidock", "gnina"] = "unidock"
    scoring_function: Literal["vina", "vinardo", "ad4"] = "vina"
    search_mode: Literal["fast", "balance", "detail"] = "balance"
    exhaustiveness: int = Field(default=8, ge=1)
    num_modes: int = Field(default=3, ge=1)
    unidock_executable: str = "unidock"
    obabel_executable: str = "obabel"
    docking_timeout_seconds: int = Field(default=3600, ge=0)


class LBDDConfig(BaseModel):
    """Ligand-based 3D shape, pharmacophore, and QSAR settings."""

    model_config = ConfigDict(extra="forbid")

    reference_ligands_path: Path
    shape_engine: Literal["roshambo", "rdkit_shape"] = "roshambo"
    use_pharmacophore: bool = True
    train_qsar: bool = False
    qsar_dataset_path: Path | None = None
    scaffold_novelty_penalty: bool = True


class GeneratorConfig(BaseModel):
    """Generative backbone configuration for REINVENT 4 and BRICS GA."""

    model_config = ConfigDict(extra="forbid")

    engine: Literal["reinvent4", "genetic_brics"] = "reinvent4"
    generation_mode: Literal["denovo", "libinvent", "linkinvent"] = "denovo"
    prior_model: Path | None = None
    input_smiles_path: Path | None = None
    seed_smiles: list[str] = Field(default_factory=list)
    batch_size: int = Field(default=64, ge=1)
    n_steps: int = Field(default=200, ge=1)
    learning_rate: float = Field(default=1e-4, gt=0.0)
    mutation_rate: float = Field(default=0.35, ge=0.0, le=1.0)
    scaffold_memory_limit: int = Field(default=5, ge=1)
    reinvent_executable: str = "reinvent"
    timeout_seconds: int | None = Field(default=None, ge=0)


class TriageConfig(BaseModel):
    """Automated post-processing funnel: filters, GNINA/PLIP, AiZynthFinder, HTML."""

    model_config = ConfigDict(extra="forbid")

    # Stage 1: Physicochemical, structural alert, SA, and Pareto filtering
    filter_pains: bool = True
    filter_brenk: bool = True
    max_sa_score: float = Field(default=4.5, ge=1.0, le=10.0)
    min_qed: float = Field(default=0.35, ge=0.0, le=1.0)
    lipinski_max_violations: int = Field(default=1, ge=0, le=4)
    veber_compliant: bool = True
    pareto_objectives: list[str] = Field(
        default_factory=lambda: ["raw_score", "qed", "neg_sa_score"]
    )

    # Stage 2: GNINA 1.3 CNN re-scoring and PLIP interaction fingerprinting
    run_gnina: bool = False
    gnina_executable: str = "gnina"
    gnina_cnn_scoring: Literal["rescore", "refinement", "all", "none"] = "rescore"
    gnina_mode: Literal["score_only", "minimize", "dock"] = "score_only"
    gnina_min_cnn_score: float = Field(default=0.5, ge=0.0, le=1.0)
    top_k_rescore: int = Field(default=50, ge=1)
    tool_timeout_seconds: int = Field(default=3600, ge=0)

    run_plip: bool = False
    plip_executable: str = "plip"
    required_interactions: list[str] = Field(default_factory=list)

    # Stage 3: AiZynthFinder retrosynthesis routing
    run_retrosynthesis: bool = False
    aizynth_executable: str = "aizynthcli"
    aizynth_config_path: Path | None = None
    aizynth_nproc: int = Field(default=4, ge=1)
    aizynth_max_steps: int = Field(default=6, ge=1)
    require_solved_route: bool = False
    top_k_retrosynthesis: int = Field(default=25, ge=1)

    # Stage 4: Exports and self-contained HTML dashboard
    top_k_report: int = Field(default=25, ge=1)
    export_sdf: bool = True
    generate_html_report: bool = True


class ScorerComponentConfig(BaseModel):
    """Configuration for one scoring plugin inside the composite reward."""

    model_config = ConfigDict(extra="forbid")

    name: str
    weight: float = Field(default=1.0, gt=0.0)
    transform: TransformType = TransformType.IDENTITY
    low: float = 0.0
    high: float = 1.0
    params: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_bounds(self) -> ScorerComponentConfig:
        if self.transform != TransformType.IDENTITY and self.low >= self.high:
            raise ValueError(
                f"Scorer '{self.name}': 'low' ({self.low}) must be less than "
                f"'high' ({self.high})."
            )
        return self


class PipelineConfig(BaseModel):
    """Master configuration governing all three de novo design modes."""

    model_config = ConfigDict(extra="forbid")

    project_name: str = "opendenovo_run"
    output_dir: Path = Path("outputs")
    mode: DesignMode
    device: Literal["cuda", "cpu"] = "cuda"
    n_jobs: int = Field(default=4, ge=1)
    random_seed: int = 42

    prep: MoleculePrepConfig = Field(default_factory=MoleculePrepConfig)
    generator: GeneratorConfig = Field(default_factory=GeneratorConfig)
    sbdd: SBDDConfig | None = None
    lbdd: LBDDConfig | None = None
    triage: TriageConfig = Field(default_factory=TriageConfig)
    aggregation: Literal["weighted_sum", "geometric_mean"] = "weighted_sum"
    scoring: list[ScorerComponentConfig] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_mode_requirements(self) -> PipelineConfig:
        if self.mode in (DesignMode.SBDD, DesignMode.HYBRID) and self.sbdd is None:
            raise ValueError(
                f"Mode '{self.mode.value}' requires an 'sbdd' config block."
            )
        if self.mode in (DesignMode.LBDD, DesignMode.HYBRID) and self.lbdd is None:
            raise ValueError(
                f"Mode '{self.mode.value}' requires an 'lbdd' config block."
            )
        return self


def load_config(path: str | Path) -> PipelineConfig:
    """Load and validate a YAML configuration file."""
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        raw_data = yaml.safe_load(handle)
    if not isinstance(raw_data, dict):
        raise ValueError("Master YAML configuration must map to a dictionary at root.")
    return PipelineConfig.model_validate(raw_data)


def save_config(config: PipelineConfig, path: str | Path) -> None:
    """Serialize a validated PipelineConfig back to YAML."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = config.model_dump(mode="json")
    with out_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False)
