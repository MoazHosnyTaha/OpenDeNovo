"""Request, decision and result models for automated campaigns (all JSON-friendly)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from opendenovo.structure.prepare import PDB_ID_RE


class AutoError(RuntimeError):
    """A user-fixable problem (missing tool, impossible mode, bad input)."""


class AutoRequest(BaseModel):
    """Everything a user can ask for. ``pdb`` is the only thing that is required.

    The JSON schema of this model (``AutoRequest.model_json_schema()``) is the form
    definition a GUI renders; defaults here are the "automatic" choices.
    """

    model_config = ConfigDict(extra="forbid")

    pdb: str = Field(
        description="4-character PDB ID (e.g. 1AQ1) or path to a .pdb file."
    )
    output_dir: Path | None = Field(
        default=None, description="Where everything is written. Default: outputs/<PDB>."
    )
    chain: str | None = Field(
        default=None, description="Receptor chain; default: auto."
    )
    ligand: str | None = Field(
        default=None,
        description="Binding-site ligand RES[:CHAIN[:SEQ]], e.g. STU. Default: auto.",
    )
    mode: Literal["auto", "sbdd", "lbdd", "hybrid"] = "auto"
    preset: Literal["quick", "standard", "thorough"] = "standard"
    device: Literal["auto", "cuda", "cpu"] = "auto"
    engine: Literal["auto", "genetic_brics", "reinvent4"] = "auto"
    seed: int = 42
    run_triage: bool = True
    use_chembl: bool = Field(
        default=True, description="Fetch known actives from ChEMBL (needs network)."
    )
    offline: bool = Field(
        default=False, description="Skip every network lookup; requires a local file."
    )
    box_padding: float = Field(default=6.0, ge=0.0, le=20.0)
    ph: float = Field(default=7.4, ge=0.0, le=14.0)
    n_steps: int | None = Field(default=None, ge=1, description="Override preset.")
    batch_size: int | None = Field(default=None, ge=1, description="Override preset.")
    n_jobs: int = Field(default=4, ge=1)
    prior_model: Path | None = None
    cache_dir: Path | None = None
    executables: dict[str, str] = Field(default_factory=dict)

    @property
    def is_pdb_id(self) -> bool:
        return bool(PDB_ID_RE.match(self.pdb.strip())) and not Path(self.pdb).exists()

    @model_validator(mode="after")
    def _check(self) -> AutoRequest:
        if self.offline and self.is_pdb_id:
            raise ValueError("offline mode needs a local PDB file, not a PDB ID.")
        return self


class Decision(BaseModel):
    """One automatic choice and the reason for it."""

    name: str
    value: str
    reason: str


class CampaignResult(BaseModel):
    """Everything produced by a campaign; written to ``campaign.json``."""

    status: Literal["completed", "failed", "cancelled", "planned"]
    #: "auto" for PDB-driven campaigns, "config" for runs of a YAML configuration.
    kind: Literal["auto", "config"] = "auto"
    pdb_id: str
    output_dir: str
    request: dict[str, Any]
    capabilities: dict[str, Any] = Field(default_factory=dict)
    target: dict[str, Any] = Field(default_factory=dict)
    references: dict[str, Any] = Field(default_factory=dict)
    decisions: list[Decision] = Field(default_factory=list)
    config_path: str | None = None
    generation: dict[str, Any] | None = None
    triage: dict[str, Any] | None = None
    report_html: str | None = None
    top_hits_csv: str | None = None
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None
    elapsed_seconds: float = 0.0
