"""Form schema, defaults and live validation of the master configuration.

A GUI needs more than the raw pydantic schema: labels, help text, units, grouping,
which fields matter for which mode, and error messages tied to a field path. That
metadata lives here (not in ``config.py``) and a test guarantees that every config
field has an entry, so a new field cannot silently appear in a form without help.
"""

from __future__ import annotations

import shutil
import types
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Literal, Union, get_args, get_origin

import yaml
from pydantic import BaseModel, ValidationError
from pydantic_core import PydanticUndefined

from opendenovo.config import (
    DesignMode,
    GeneratorConfig,
    LBDDConfig,
    MoleculePrepConfig,
    PipelineConfig,
    SBDDConfig,
    ScorerComponentConfig,
    TriageConfig,
)
from opendenovo.scoring.base import ScorerRegistry


@dataclass(frozen=True, slots=True)
class FieldMeta:
    label: str
    help: str
    group: str
    unit: str | None = None
    advanced: bool = False
    #: Only relevant when another field has one of these values, e.g.
    #: ``{"generator.engine": ["reinvent4"]}``. Absent = always relevant.
    applies_when: dict[str, list[str]] | None = None


def _m(
    label: str,
    help_: str,
    group: str,
    unit: str | None = None,
    advanced: bool = False,
    when: dict[str, list[str]] | None = None,
) -> FieldMeta:
    return FieldMeta(label, help_, group, unit, advanced, when)


_G_PROJECT = "Project"
_G_PREP = "Ligand preparation"
_G_TARGET = "Target & docking"
_G_REF = "Reference ligands"
_G_GEN = "Generator"
_G_FILT = "Triage: filters"
_G_RESCORE = "Triage: GNINA & PLIP"
_G_RETRO = "Triage: retrosynthesis"
_G_OUT = "Triage: output"
_G_SCORE = "Scoring"

_REINVENT = {"generator.engine": ["reinvent4"]}
_GA = {"generator.engine": ["genetic_brics"]}
_GNINA = {"triage.run_gnina": ["true"]}
_RETRO = {"triage.run_retrosynthesis": ["true"]}

#: ``"Model.field"`` -> display metadata. Every config field must appear here.
FIELD_META: dict[str, FieldMeta] = {
    # ---- PipelineConfig
    "PipelineConfig.project_name": _m(
        "Project name", "Label used in reports and file names.", _G_PROJECT
    ),
    "PipelineConfig.output_dir": _m(
        "Output folder", "Everything is written below this folder.", _G_PROJECT
    ),
    "PipelineConfig.mode": _m(
        "Workflow",
        "SBDD scores molecules by docking into the target; LBDD by similarity to known "
        "ligands; hybrid combines both.",
        _G_PROJECT,
    ),
    "PipelineConfig.device": _m(
        "Device",
        "cuda needs an NVIDIA GPU (much faster); cpu works anywhere.",
        _G_PROJECT,
    ),
    "PipelineConfig.n_jobs": _m(
        "CPU workers", "Parallel processes for ligand preparation.", _G_PROJECT
    ),
    "PipelineConfig.random_seed": _m(
        "Random seed", "Same seed gives reproducible runs.", _G_PROJECT, advanced=True
    ),
    "PipelineConfig.aggregation": _m(
        "Score aggregation",
        "weighted_sum is forgiving; geometric_mean punishes any weak objective.",
        _G_SCORE,
    ),
    # ---- MoleculePrepConfig
    "MoleculePrepConfig.ph_min": _m(
        "Minimum pH", "Lower end of the protonation pH range.", _G_PREP, "pH"
    ),
    "MoleculePrepConfig.ph_max": _m(
        "Maximum pH", "Upper end of the protonation pH range.", _G_PREP, "pH"
    ),
    "MoleculePrepConfig.pka_precision": _m(
        "pKa precision",
        "How wide a pKa window counts as 'could be protonated'.",
        _G_PREP,
        "pH units",
        True,
    ),
    "MoleculePrepConfig.max_variants": _m(
        "Protonation variants",
        "Maximum protonation states kept per molecule.",
        _G_PREP,
        advanced=True,
    ),
    "MoleculePrepConfig.filter_pains": _m(
        "Reject PAINS during preparation",
        "Drop assay-interference substructures before scoring.",
        _G_PREP,
    ),
    "MoleculePrepConfig.mw_range": _m(
        "Molecular weight range", "Molecules outside are rejected.", _G_PREP, "Da"
    ),
    "MoleculePrepConfig.logp_range": _m(
        "LogP range", "Molecules outside are rejected.", _G_PREP
    ),
    "MoleculePrepConfig.generate_3d": _m(
        "Generate 3D conformers", "Needed for docking and shape scoring.", _G_PREP
    ),
    "MoleculePrepConfig.optimize_geometry": _m(
        "Optimize geometry",
        "Force-field minimization of the 3D conformer (slower, better).",
        _G_PREP,
        advanced=True,
    ),
    "MoleculePrepConfig.random_seed": _m(
        "Embedding seed", "Seed for 3D conformer generation.", _G_PREP, advanced=True
    ),
    # ---- SBDDConfig
    "SBDDConfig.receptor_path": _m(
        "Receptor (PDBQT)", "Prepared protein used for docking.", _G_TARGET
    ),
    "SBDDConfig.box_center": _m(
        "Box center (x, y, z)", "Center of the docking search box.", _G_TARGET, "Å"
    ),
    "SBDDConfig.box_size": _m(
        "Box size (x, y, z)",
        "Edge lengths of the search box; 18-32 Å covers most pockets.",
        _G_TARGET,
        "Å",
    ),
    "SBDDConfig.docking_engine": _m(
        "Docking engine", "Program used to dock during generation.", _G_TARGET
    ),
    "SBDDConfig.scoring_function": _m(
        "Docking scoring function",
        "vina is the standard; vinardo often ranks H-bonds better.",
        _G_TARGET,
    ),
    "SBDDConfig.search_mode": _m(
        "Search effort",
        "fast / balance / detail trades speed against pose accuracy.",
        _G_TARGET,
    ),
    "SBDDConfig.exhaustiveness": _m(
        "Exhaustiveness", "Higher searches more thoroughly but slower.", _G_TARGET
    ),
    "SBDDConfig.num_modes": _m(
        "Poses per molecule",
        "Docked poses kept per molecule.",
        _G_TARGET,
        advanced=True,
    ),
    "SBDDConfig.unidock_executable": _m(
        "Uni-Dock program",
        "Name or path of the Uni-Dock executable.",
        _G_TARGET,
        advanced=True,
    ),
    "SBDDConfig.obabel_executable": _m(
        "Open Babel program",
        "Name or path of obabel (ligand format conversion).",
        _G_TARGET,
        advanced=True,
    ),
    "SBDDConfig.docking_timeout_seconds": _m(
        "Docking timeout",
        "Stop a docking call that runs longer than this; 0 means no limit.",
        _G_TARGET,
        "s",
        True,
    ),
    # ---- LBDDConfig
    "LBDDConfig.reference_ligands_path": _m(
        "Reference ligands", "SMILES or SDF file of known actives.", _G_REF
    ),
    "LBDDConfig.shape_engine": _m(
        "Shape engine",
        "roshambo is GPU-accelerated; rdkit_shape runs anywhere.",
        _G_REF,
    ),
    "LBDDConfig.use_pharmacophore": _m(
        "Use pharmacophore", "Add pharmacophore overlap to the shape score.", _G_REF
    ),
    "LBDDConfig.train_qsar": _m(
        "Train QSAR model",
        "Learn activity from a labelled dataset.",
        _G_REF,
        advanced=True,
    ),
    "LBDDConfig.qsar_dataset_path": _m(
        "QSAR dataset", "CSV of molecules with activity values.", _G_REF, advanced=True
    ),
    "LBDDConfig.scaffold_novelty_penalty": _m(
        "Penalize known scaffolds",
        "Reward scaffolds that are not among the references.",
        _G_REF,
    ),
    # ---- GeneratorConfig
    "GeneratorConfig.engine": _m(
        "Generator",
        "reinvent4 is a trained reinforcement-learning model (GPU); genetic_brics is "
        "a fragment-recombination algorithm that runs anywhere.",
        _G_GEN,
    ),
    "GeneratorConfig.generation_mode": _m(
        "REINVENT mode",
        "denovo, or decorate/link existing fragments.",
        _G_GEN,
        when=_REINVENT,
    ),
    "GeneratorConfig.prior_model": _m(
        "Prior model",
        "REINVENT prior checkpoint (.prior file).",
        _G_GEN,
        when=_REINVENT,
    ),
    "GeneratorConfig.input_smiles_path": _m(
        "Input SMILES",
        "Scaffolds or fragments for the decorate/link modes.",
        _G_GEN,
        when=_REINVENT,
    ),
    "GeneratorConfig.seed_smiles": _m(
        "Seed molecules",
        "Starting molecules for the genetic algorithm (e.g. known actives).",
        _G_GEN,
        when=_GA,
    ),
    "GeneratorConfig.batch_size": _m(
        "Batch size", "Molecules generated and scored per step.", _G_GEN
    ),
    "GeneratorConfig.n_steps": _m("Steps", "Number of optimization steps.", _G_GEN),
    "GeneratorConfig.learning_rate": _m(
        "Learning rate",
        "REINVENT reinforcement-learning step size.",
        _G_GEN,
        advanced=True,
        when=_REINVENT,
    ),
    "GeneratorConfig.mutation_rate": _m(
        "Mutation rate",
        "Chance a child molecule is mutated instead of recombined.",
        _G_GEN,
        advanced=True,
        when=_GA,
    ),
    "GeneratorConfig.scaffold_memory_limit": _m(
        "Scaffold memory",
        "Repeats of one scaffold allowed before it is penalized (diversity).",
        _G_GEN,
        advanced=True,
    ),
    "GeneratorConfig.reinvent_executable": _m(
        "REINVENT program",
        "Name or path of the reinvent executable.",
        _G_GEN,
        advanced=True,
        when=_REINVENT,
    ),
    "GeneratorConfig.timeout_seconds": _m(
        "Generator timeout",
        "Abort the external generator after this long; empty means no limit.",
        _G_GEN,
        "s",
        True,
    ),
    # ---- TriageConfig
    "TriageConfig.filter_pains": _m(
        "Reject PAINS", "Drop assay-interference substructures.", _G_FILT
    ),
    "TriageConfig.filter_brenk": _m(
        "Reject Brenk alerts", "Drop reactive or toxic substructures.", _G_FILT
    ),
    "TriageConfig.max_sa_score": _m(
        "Max synthetic accessibility",
        "SA score: 1 is trivial to make, 10 is very hard. Above this is rejected.",
        _G_FILT,
    ),
    "TriageConfig.min_qed": _m(
        "Min drug-likeness (QED)", "0 to 1; below this is rejected.", _G_FILT
    ),
    "TriageConfig.lipinski_max_violations": _m(
        "Lipinski violations allowed", "Rule-of-five breaches tolerated.", _G_FILT
    ),
    "TriageConfig.veber_compliant": _m(
        "Require Veber rules", "Rotatable bonds <= 10 and TPSA <= 140.", _G_FILT
    ),
    "TriageConfig.pareto_objectives": _m(
        "Pareto objectives",
        "Objectives used to rank hits without merging them into one number.",
        _G_FILT,
        advanced=True,
    ),
    "TriageConfig.run_gnina": _m(
        "Re-score with GNINA",
        "CNN re-scoring of the top hits (needs GNINA).",
        _G_RESCORE,
    ),
    "TriageConfig.gnina_executable": _m(
        "GNINA program",
        "Name or path of gnina.",
        _G_RESCORE,
        advanced=True,
        when=_GNINA,
    ),
    "TriageConfig.gnina_cnn_scoring": _m(
        "GNINA CNN mode",
        "When the CNN is applied.",
        _G_RESCORE,
        advanced=True,
        when=_GNINA,
    ),
    "TriageConfig.gnina_mode": _m(
        "GNINA mode",
        "dock re-docks; score_only/minimize use the saved docked pose.",
        _G_RESCORE,
        when=_GNINA,
    ),
    "TriageConfig.gnina_min_cnn_score": _m(
        "Min CNN score",
        "0 to 1; hits below this are rejected.",
        _G_RESCORE,
        when=_GNINA,
    ),
    "TriageConfig.top_k_rescore": _m(
        "Hits to re-score",
        "Only the best N are sent to GNINA.",
        _G_RESCORE,
        when=_GNINA,
    ),
    "TriageConfig.tool_timeout_seconds": _m(
        "Tool timeout",
        "Stop an external triage tool call after this long; 0 means no limit.",
        _G_RESCORE,
        "s",
        True,
    ),
    "TriageConfig.run_plip": _m(
        "Profile interactions (PLIP)",
        "Find H-bonds, stacking etc. in poses.",
        _G_RESCORE,
    ),
    "TriageConfig.plip_executable": _m(
        "PLIP program", "Name or path of plip.", _G_RESCORE, advanced=True
    ),
    "TriageConfig.required_interactions": _m(
        "Required interactions",
        "Interactions a hit must make, like HBond:MET109. Empty means none.",
        _G_RESCORE,
        advanced=True,
    ),
    "TriageConfig.run_retrosynthesis": _m(
        "Check synthetic routes",
        "AiZynthFinder retrosynthesis of the top hits.",
        _G_RETRO,
    ),
    "TriageConfig.aizynth_executable": _m(
        "AiZynthFinder program",
        "Name or path of aizynthcli.",
        _G_RETRO,
        advanced=True,
        when=_RETRO,
    ),
    "TriageConfig.aizynth_config_path": _m(
        "AiZynthFinder config",
        "config.yml with the models and stock files.",
        _G_RETRO,
        when=_RETRO,
    ),
    "TriageConfig.aizynth_nproc": _m(
        "Retrosynthesis workers",
        "Parallel processes.",
        _G_RETRO,
        advanced=True,
        when=_RETRO,
    ),
    "TriageConfig.aizynth_max_steps": _m(
        "Max route length", "Longest route searched.", _G_RETRO, "steps", True, _RETRO
    ),
    "TriageConfig.require_solved_route": _m(
        "Require a route", "Reject hits with no route found.", _G_RETRO, when=_RETRO
    ),
    "TriageConfig.top_k_retrosynthesis": _m(
        "Hits to check", "Only the best N get a route search.", _G_RETRO, when=_RETRO
    ),
    "TriageConfig.top_k_report": _m(
        "Hits in report", "How many hits the report and SDF include.", _G_OUT
    ),
    "TriageConfig.export_sdf": _m(
        "Export SDF", "Write the top hits with 3D poses.", _G_OUT
    ),
    "TriageConfig.generate_html_report": _m(
        "HTML report", "Write the dashboard.", _G_OUT
    ),
    # ---- ScorerComponentConfig
    "ScorerComponentConfig.name": _m(
        "Objective", "Which scoring plugin to use.", _G_SCORE
    ),
    "ScorerComponentConfig.weight": _m(
        "Weight", "Relative importance; must be above 0.", _G_SCORE
    ),
    "ScorerComponentConfig.transform": _m(
        "Transform",
        "How the raw value maps to 0-1. reverse_sigmoid suits 'lower is better' "
        "values such as docking energy.",
        _G_SCORE,
    ),
    "ScorerComponentConfig.low": _m(
        "Low", "Raw value mapped near 0 (or 1 for reverse_sigmoid).", _G_SCORE
    ),
    "ScorerComponentConfig.high": _m(
        "High", "Raw value mapped near 1 (or 0 for reverse_sigmoid).", _G_SCORE
    ),
    "ScorerComponentConfig.params": _m(
        "Extra parameters", "Plugin-specific options.", _G_SCORE, advanced=True
    ),
}

#: (section id, title, model, key in PipelineConfig or None for the root, modes)
SECTIONS: list[tuple[str, str, type[BaseModel], str | None, list[str]]] = [
    ("project", _G_PROJECT, PipelineConfig, None, ["sbdd", "lbdd", "hybrid"]),
    ("prep", _G_PREP, MoleculePrepConfig, "prep", ["sbdd", "lbdd", "hybrid"]),
    ("sbdd", _G_TARGET, SBDDConfig, "sbdd", ["sbdd", "hybrid"]),
    ("lbdd", _G_REF, LBDDConfig, "lbdd", ["lbdd", "hybrid"]),
    ("generator", _G_GEN, GeneratorConfig, "generator", ["sbdd", "lbdd", "hybrid"]),
    ("triage", "Triage", TriageConfig, "triage", ["sbdd", "lbdd", "hybrid"]),
]

_SECTION_FIELDS_SKIPPED = {
    "PipelineConfig": {
        "prep",
        "generator",
        "sbdd",
        "lbdd",
        "triage",
        "scoring",
        "aggregation",
    }
}


def all_config_models() -> list[type[BaseModel]]:
    return [
        PipelineConfig,
        MoleculePrepConfig,
        SBDDConfig,
        LBDDConfig,
        GeneratorConfig,
        TriageConfig,
        ScorerComponentConfig,
    ]


# ---------------------------------------------------------------- type description
def _unwrap(annotation: Any) -> tuple[Any, bool]:
    """Strip ``X | None``; return (inner annotation, nullable)."""
    origin = get_origin(annotation)
    if origin in (Union, types.UnionType):
        args = [a for a in get_args(annotation) if a is not type(None)]
        if len(args) == 1:
            return args[0], len(args) != len(get_args(annotation))
    return annotation, False


def _kind(annotation: Any) -> tuple[str, list[Any] | None]:
    """Widget-level type (bool, int, float, string, path, choice, list, ...)."""
    inner, _ = _unwrap(annotation)
    origin = get_origin(inner)
    if origin is Literal:
        return "choice", list(get_args(inner))
    if isinstance(inner, type):
        if issubclass(inner, Enum):
            return "choice", [m.value for m in inner]
        if issubclass(inner, bool):
            return "bool", None
        if issubclass(inner, int):
            return "int", None
        if issubclass(inner, float):
            return "float", None
        if issubclass(inner, str):
            return "string", None
        if issubclass(inner, Path):
            return "path", None
        if issubclass(inner, dict):
            return "object", None
    if origin is tuple or origin is list:
        return ("tuple" if origin is tuple else "list"), None
    if origin is dict:
        return "object", None
    return "object", None


def _jsonable(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple | list):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    return value


def describe_field(model: type[BaseModel], name: str, path: str) -> dict[str, Any]:
    """One form-field description (type, bounds, default, label, help, ...)."""
    info = model.model_fields[name]
    meta = FIELD_META.get(f"{model.__name__}.{name}")
    kind, choices = _kind(info.annotation)
    _, nullable = _unwrap(info.annotation)
    bounds: dict[str, float] = {}
    for item in info.metadata:
        for key in ("ge", "gt", "le", "lt"):
            if hasattr(item, key) and getattr(item, key) is not None:
                bounds[
                    {
                        "ge": "min",
                        "gt": "exclusive_min",
                        "le": "max",
                        "lt": "exclusive_max",
                    }[key]
                ] = getattr(item, key)
    default = (
        None
        if info.is_required()
        else _jsonable(info.get_default(call_default_factory=True))
    )
    out: dict[str, Any] = {
        "path": path,
        "name": name,
        "kind": kind,
        "required": info.is_required(),
        "nullable": nullable,
        "default": None if default is PydanticUndefined else default,
        "label": meta.label if meta else name.replace("_", " ").capitalize(),
        "help": meta.help if meta else "",
        "group": meta.group if meta else "",
        "unit": meta.unit if meta else None,
        "advanced": meta.advanced if meta else False,
        "applies_when": meta.applies_when if meta else None,
    }
    if choices is not None:
        out["choices"] = [_jsonable(c) for c in choices]
    inner, _ = _unwrap(info.annotation)
    if kind in ("tuple", "list") and get_args(inner):
        item_args = get_args(inner)
        out["item_kind"] = _kind(item_args[0])[0]
        if kind == "tuple":
            out["length"] = len([a for a in item_args if a is not Ellipsis])
    out.update(bounds)
    return out


def config_form_schema() -> dict[str, Any]:
    """Everything a GUI needs to render and validate the full configuration form.

    ``sections`` are in display order; each lists the modes it applies to. Field
    ``path`` values are dotted config paths (``sbdd.box_center``) that match both the
    YAML and the ``path`` of errors returned by :func:`validate_config`.
    """
    sections: list[dict[str, Any]] = []
    for sec_id, title, model, key, modes in SECTIONS:
        skip = _SECTION_FIELDS_SKIPPED.get(model.__name__, set())
        fields = [
            describe_field(model, name, f"{key}.{name}" if key else name)
            for name in model.model_fields
            if name not in skip
        ]
        sections.append(
            {
                "id": sec_id,
                "title": title,
                "modes": modes,
                "required": sec_id in ("sbdd", "lbdd"),
                "fields": fields,
            }
        )
    scoring_fields = [
        describe_field(ScorerComponentConfig, name, f"scoring[].{name}")
        for name in ScorerComponentConfig.model_fields
    ]
    return {
        "modes": [m.value for m in DesignMode],
        "sections": sections,
        "aggregation": describe_field(PipelineConfig, "aggregation", "aggregation"),
        "scoring": {
            "min_items": 1,
            "available": sorted(ScorerRegistry.available()),
            "fields": scoring_fields,
        },
    }


def default_config(mode: str = "hybrid") -> dict[str, Any]:
    """A starting configuration for a blank form (still needs paths filled in)."""
    mode = DesignMode(mode).value
    data: dict[str, Any] = {
        "project_name": "opendenovo_run",
        "output_dir": "outputs",
        "mode": mode,
        "device": "cuda",
        "n_jobs": 4,
        "random_seed": 42,
        "aggregation": "geometric_mean" if mode == "hybrid" else "weighted_sum",
        "prep": _jsonable(MoleculePrepConfig().model_dump()),
        "generator": _jsonable(GeneratorConfig().model_dump()),
        "triage": _jsonable(TriageConfig().model_dump()),
        "scoring": [],
    }
    if mode in ("sbdd", "hybrid"):
        data["sbdd"] = {
            "receptor_path": "",
            "box_center": [0.0, 0.0, 0.0],
            "box_size": [20.0, 20.0, 20.0],
        }
        data["scoring"].append(
            {
                "name": "unidock",
                "weight": 0.5 if mode == "hybrid" else 0.8,
                "transform": "reverse_sigmoid",
                "low": -12.0,
                "high": -6.0,
            }
        )
    if mode in ("lbdd", "hybrid"):
        data["lbdd"] = {"reference_ligands_path": ""}
        data["scoring"].append({"name": "rdkit_shape", "weight": 0.3})
    data["scoring"].append({"name": "qed", "weight": 0.2})
    return data


# ---------------------------------------------------------------------- validation
@dataclass(slots=True)
class Problem:
    """One validation message tied to a config path (``""`` = whole config)."""

    path: str
    message: str
    severity: Literal["error", "warning"] = "error"

    def to_dict(self) -> dict[str, str]:
        return {"path": self.path, "message": self.message, "severity": self.severity}


@dataclass(slots=True)
class ValidationReport:
    ok: bool
    problems: list[Problem] = field(default_factory=list)
    config: PipelineConfig | None = None

    @property
    def errors(self) -> list[Problem]:
        return [p for p in self.problems if p.severity == "error"]

    @property
    def warnings(self) -> list[Problem]:
        return [p for p in self.problems if p.severity == "warning"]

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "problems": [p.to_dict() for p in self.problems]}


def _clean_message(message: str) -> str:
    return message.removeprefix("Value error, ").strip()


def _path_of(loc: tuple[Any, ...]) -> str:
    out = ""
    for part in loc:
        if isinstance(part, int):
            out += f"[{part}]"
        else:
            out += ("." if out else "") + str(part)
    return out


def _which(executable: str) -> bool:
    return bool(shutil.which(executable)) or Path(executable).is_file()


def _semantic_problems(cfg: PipelineConfig) -> list[Problem]:
    """Checks the pydantic model cannot express: files, tools and cross-field rules."""
    out: list[Problem] = []
    scorer_names = {s.name.lower() for s in cfg.scoring}
    available = set(ScorerRegistry.available())
    for idx, comp in enumerate(cfg.scoring):
        if comp.name.lower() not in available:
            out.append(
                Problem(
                    f"scoring[{idx}].name",
                    f"Unknown scorer '{comp.name}'. Available: "
                    f"{', '.join(sorted(available))}.",
                )
            )
    if "unidock" in scorer_names and cfg.sbdd is None:
        out.append(Problem("scoring", "The 'unidock' objective needs an sbdd section."))
    if (
        scorer_names & {"roshambo", "rdkit_shape", "scaffold_novelty"}
        and cfg.lbdd is None
    ):
        # scaffold_novelty can read references from its own params.
        needs = [
            s
            for s in cfg.scoring
            if s.name.lower() in {"roshambo", "rdkit_shape"}
            or (
                s.name.lower() == "scaffold_novelty"
                and "reference_ligands_path" not in s.params
            )
        ]
        if needs:
            out.append(
                Problem("scoring", "Shape and novelty objectives need an lbdd section.")
            )
    if cfg.triage.run_gnina and cfg.sbdd is None:
        out.append(
            Problem("triage.run_gnina", "GNINA re-scoring needs an sbdd section.")
        )
    if cfg.triage.run_plip and cfg.sbdd is None:
        out.append(Problem("triage.run_plip", "PLIP profiling needs an sbdd section."))
    if cfg.triage.run_retrosynthesis and cfg.triage.aizynth_config_path is None:
        out.append(
            Problem(
                "triage.aizynth_config_path",
                "Retrosynthesis needs an AiZynthFinder config file.",
            )
        )

    def need_file(path: Path | None, where: str, what: str) -> None:
        if path is None:
            return
        if str(path) in ("", "."):  # An empty form field parses as the current dir.
            out.append(Problem(where, f"{what}: no file chosen yet.", "warning"))
        elif not Path(path).is_file():
            out.append(Problem(where, f"{what} not found: {path}", "warning"))

    def need_tool(executable: str, where: str, what: str) -> None:
        if not _which(executable):
            out.append(
                Problem(where, f"{what} '{executable}' was not found.", "warning")
            )

    if cfg.sbdd is not None:
        need_file(cfg.sbdd.receptor_path, "sbdd.receptor_path", "Receptor file")
        need_tool(cfg.sbdd.unidock_executable, "sbdd.unidock_executable", "Uni-Dock")
        need_tool(cfg.sbdd.obabel_executable, "sbdd.obabel_executable", "Open Babel")
    if cfg.lbdd is not None:
        need_file(
            cfg.lbdd.reference_ligands_path,
            "lbdd.reference_ligands_path",
            "Reference ligand file",
        )
        if cfg.lbdd.train_qsar:
            need_file(
                cfg.lbdd.qsar_dataset_path, "lbdd.qsar_dataset_path", "QSAR dataset"
            )
    if cfg.generator.engine == "reinvent4":
        need_tool(
            cfg.generator.reinvent_executable,
            "generator.reinvent_executable",
            "REINVENT",
        )
        need_file(cfg.generator.prior_model, "generator.prior_model", "Prior model")
    need_file(
        cfg.generator.input_smiles_path,
        "generator.input_smiles_path",
        "Input SMILES file",
    )
    if cfg.triage.run_gnina:
        need_tool(cfg.triage.gnina_executable, "triage.gnina_executable", "GNINA")
    if cfg.triage.run_plip:
        need_tool(cfg.triage.plip_executable, "triage.plip_executable", "PLIP")
    if cfg.triage.run_retrosynthesis:
        need_tool(
            cfg.triage.aizynth_executable, "triage.aizynth_executable", "AiZynthFinder"
        )
        need_file(
            cfg.triage.aizynth_config_path,
            "triage.aizynth_config_path",
            "AiZynthFinder config",
        )
    return out


def validate_config(source: Mapping[str, Any] | str | Path) -> ValidationReport:
    """Validate a configuration without raising, for live form feedback.

    ``source`` is a dict, YAML text, or a path to a YAML file. Errors block a run;
    warnings (missing files or programs) are shown but do not.
    """
    if isinstance(source, Path):
        if not source.is_file():
            return ValidationReport(False, [Problem("", f"File not found: {source}")])
        source = source.read_text(encoding="utf-8")
    if isinstance(source, str):
        try:
            source = yaml.safe_load(source)
        except yaml.YAMLError as exc:
            return ValidationReport(False, [Problem("", f"Invalid YAML: {exc}")])
    if not isinstance(source, Mapping):
        return ValidationReport(
            False, [Problem("", "The configuration must be a mapping of settings.")]
        )
    try:
        cfg = PipelineConfig.model_validate(dict(source))
    except ValidationError as exc:
        problems = [
            Problem(_path_of(tuple(err["loc"])), _clean_message(err["msg"]))
            for err in exc.errors()
        ]
        return ValidationReport(False, problems)
    problems = _semantic_problems(cfg)
    ok = not any(p.severity == "error" for p in problems)
    return ValidationReport(ok, problems, cfg if ok else None)
