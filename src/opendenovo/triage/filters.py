"""Stage 1 triage: deduplication, PAINS/Brenk, SA, Lipinski/Veber, Pareto."""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem, RDConfig
from rdkit.Chem import QED, Descriptors, FilterCatalog, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

from opendenovo.config import TriageConfig

_SASCORER_MODULE: Any = None
_SASCORER_LOADED: bool = False


def _load_rdkit_sascorer() -> Any:
    """Dynamically load RDKit's bundled Ertl & Schuffenhauer sascorer."""
    global _SASCORER_LOADED, _SASCORER_MODULE
    if _SASCORER_LOADED:
        return _SASCORER_MODULE
    _SASCORER_LOADED = True

    sa_dir = Path(RDConfig.RDContribDir) / "SA_Score"
    sa_file = sa_dir / "sascorer.py"
    if not sa_file.is_file():
        return None
    if str(sa_dir) not in sys.path:
        sys.path.insert(0, str(sa_dir))
    spec = importlib.util.spec_from_file_location("_rdkit_sascorer", sa_file)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
        _SASCORER_MODULE = module
    except Exception:
        _SASCORER_MODULE = None
    return _SASCORER_MODULE


def compute_sa_score(mol: Chem.Mol) -> float:
    """Compute synthetic accessibility score on [1.0 (easy), 10.0 (hard)]."""
    module = _load_rdkit_sascorer()
    if module is not None:
        return round(float(module.calculateScore(mol)), 4)

    # Deterministic complexity heuristic fallback if RDContrib SA_Score is absent.
    n_atoms = max(1, mol.GetNumHeavyAtoms())
    n_chiral = len(Chem.FindMolChiralCenters(mol, includeUnassigned=True))
    n_spiro = rdMolDescriptors.CalcNumSpiroAtoms(mol)
    n_bridge = rdMolDescriptors.CalcNumBridgeheadAtoms(mol)
    rings = mol.GetRingInfo().AtomRings()
    macrocycles = sum(1 for r in rings if len(r) > 8)
    est = (
        1.5
        + 0.04 * n_atoms
        + 0.6 * n_chiral
        + 1.0 * n_spiro
        + 1.0 * n_bridge
        + 1.5 * macrocycles
    )
    return round(float(np.clip(est, 1.0, 10.0)), 4)


@dataclass
class TriagedMolecule:
    """Unified hit record carrying Stages 1-3 triage annotations."""

    smiles: str
    canonical_smiles: str
    scaffold: str
    raw_score: float
    step: int = 0
    component_scores: dict[str, float] = field(default_factory=dict)

    # Stage 1 metrics
    mw: float = 0.0
    logp: float = 0.0
    tpsa: float = 0.0
    hbd: int = 0
    hba: int = 0
    rotatable_bonds: int = 0
    qed: float = 0.0
    sa_score: float = 10.0
    lipinski_violations: int = 0
    veber_pass: bool = False
    pains_alert: bool = False
    brenk_alert: bool = False
    passed_stage1: bool = False
    rejection_reason: str | None = None
    pareto_rank: int | None = None

    # Stage 2 metrics (GNINA 1.3 + PLIP)
    pose_path: str | None = None
    gnina_affinity: float | None = None
    gnina_cnn_score: float | None = None
    gnina_cnn_affinity: float | None = None
    passed_gnina: bool | None = None
    plip_interactions: list[str] = field(default_factory=list)
    passed_plip: bool | None = None

    # Stage 3 metrics (AiZynthFinder)
    retro_solved: bool | None = None
    retro_steps: int | None = None
    retro_score: float | None = None
    retro_precursors_in_stock: list[str] = field(default_factory=list)
    passed_retro: bool | None = None

    # Overall funnel decision
    passed_all: bool = False

    def objective_value(self, name: str) -> float:
        """Return maximization-oriented objective value for Pareto sorting."""
        key = name.lower()
        if key == "raw_score":
            return float(self.raw_score)
        if key == "qed":
            return float(self.qed)
        if key in {"neg_sa_score", "-sa_score", "sa_score"}:
            return -float(self.sa_score)
        if key == "gnina_cnn_score":
            return (
                float(self.gnina_cnn_score) if self.gnina_cnn_score is not None else 0.0
            )
        if key == "gnina_cnn_affinity":
            return (
                float(self.gnina_cnn_affinity)
                if self.gnina_cnn_affinity is not None
                else 0.0
            )
        if key in {"neg_gnina_affinity", "gnina_affinity"}:
            return (
                -float(self.gnina_affinity)
                if self.gnina_affinity is not None
                else -99.0
            )
        if key in self.component_scores:
            return float(self.component_scores[key])
        raise KeyError(f"Unknown Pareto objective '{name}'.")


def compute_pareto_ranks(
    records: Sequence[TriagedMolecule],
    objectives: Sequence[str] = ("raw_score", "qed", "neg_sa_score"),
) -> None:
    """Assign 1-indexed non-dominated Pareto front ranks in-place."""
    if not records:
        return
    n = len(records)
    matrix = np.array(
        [[rec.objective_value(obj) for obj in objectives] for rec in records],
        dtype=np.float64,
    )

    # dominated_by[i, j] is True when record j dominates record i (>= everywhere,
    # > somewhere). Built in row chunks to bound peak memory, then fronts are peeled
    # off by repeatedly removing records nobody left dominates: O(n^2) overall.
    dominated_by = np.zeros((n, n), dtype=bool)
    step = max(1, 4_000_000 // max(1, n * matrix.shape[1]))
    for start in range(0, n, step):
        block = matrix[start : start + step, None, :]  # (b, 1, k)
        ge = np.all(matrix[None, :, :] >= block, axis=2)
        gt = np.any(matrix[None, :, :] > block, axis=2)
        dominated_by[start : start + step] = ge & gt

    dominators_left = dominated_by.sum(axis=1)
    unassigned = np.ones(n, dtype=bool)
    rank = 1
    while unassigned.any():
        front = np.flatnonzero(unassigned & (dominators_left == 0))
        if front.size == 0:  # Defensive: cannot happen for a strict partial order.
            front = np.flatnonzero(unassigned)
        for idx in front:
            records[int(idx)].pareto_rank = rank
        unassigned[front] = False
        dominators_left = dominators_left - dominated_by[:, front].sum(axis=1)
        rank += 1


class Stage1Filter:
    """Deduplicates hits and applies PAINS/Brenk, SA, Lipinski, Veber, and Pareto."""

    def __init__(self, config: TriageConfig | None = None) -> None:
        self.config = config or TriageConfig()
        self._pains = self._build_catalog(
            FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS
        )
        self._brenk = self._build_catalog(
            FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK
        )

    @staticmethod
    def _build_catalog(catalog_id: Any) -> FilterCatalog.FilterCatalog:
        params = FilterCatalog.FilterCatalogParams()
        params.AddCatalog(catalog_id)
        return FilterCatalog.FilterCatalog(params)

    @staticmethod
    def _lipinski_violations(mw: float, logp: float, hbd: int, hba: int) -> int:
        return int(mw > 500.0) + int(logp > 5.0) + int(hbd > 5) + int(hba > 10)

    def evaluate(
        self,
        rows: Sequence[dict[str, Any]],
    ) -> list[TriagedMolecule]:
        """Deduplicate, annotate, filter, and Pareto-rank candidate rows."""
        dedup: dict[str, dict[str, Any]] = {}
        for row in rows:
            smi = (row.get("canonical_smiles") or row.get("smiles") or "").strip()
            if not smi:
                continue
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            canonical = Chem.MolToSmiles(mol, canonical=True)
            score = float(row.get("raw_score", 0.0) or 0.0)
            prev = dedup.get(canonical)
            if prev is None or score > float(prev.get("raw_score", 0.0) or 0.0):
                copy_row = dict(row)
                copy_row["_mol"] = mol
                copy_row["_canonical"] = canonical
                copy_row["raw_score"] = score
                dedup[canonical] = copy_row

        records: list[TriagedMolecule] = []
        reserved = {
            "step",
            "smiles",
            "canonical_smiles",
            "scaffold",
            "raw_score",
            "penalized_score",
            "_mol",
            "_canonical",
        }

        for canonical, row in dedup.items():
            mol: Chem.Mol = row["_mol"]
            scaf_mol = MurckoScaffold.GetScaffoldForMol(mol)
            scaffold = (
                Chem.MolToSmiles(scaf_mol, canonical=True)
                if scaf_mol is not None and scaf_mol.GetNumAtoms() > 0
                else canonical
            )

            mw = round(float(Descriptors.MolWt(mol)), 3)
            logp = round(float(Descriptors.MolLogP(mol)), 3)
            tpsa = round(float(Descriptors.TPSA(mol)), 3)
            hbd = int(Descriptors.NumHDonors(mol))
            hba = int(Descriptors.NumHAcceptors(mol))
            rot = int(Descriptors.NumRotatableBonds(mol))
            qed_val = round(float(QED.qed(mol)), 4)
            sa_val = compute_sa_score(mol)
            lip_v = self._lipinski_violations(mw, logp, hbd, hba)
            veber = rot <= 10 and tpsa <= 140.0
            pains = self._pains.HasMatch(mol)
            brenk = self._brenk.HasMatch(mol)

            comp_scores: dict[str, float] = {}
            for k, v in row.items():
                if k in reserved or v is None or v == "":
                    continue
                try:
                    comp_scores[k] = float(v)
                except (TypeError, ValueError):
                    continue

            reason: str | None = None
            if self.config.filter_pains and pains:
                reason = "pains_alert"
            elif self.config.filter_brenk and brenk:
                reason = "brenk_alert"
            elif sa_val > self.config.max_sa_score:
                reason = "sa_score_too_high"
            elif qed_val < self.config.min_qed:
                reason = "qed_too_low"
            elif lip_v > self.config.lipinski_max_violations:
                reason = "lipinski_violation"
            elif self.config.veber_compliant and not veber:
                reason = "veber_violation"

            rec = TriagedMolecule(
                smiles=str(row.get("smiles") or canonical),
                canonical_smiles=canonical,
                scaffold=scaffold,
                raw_score=float(row["raw_score"]),
                step=int(float(row.get("step", 0) or 0)),
                component_scores=comp_scores,
                mw=mw,
                logp=logp,
                tpsa=tpsa,
                hbd=hbd,
                hba=hba,
                rotatable_bonds=rot,
                qed=qed_val,
                sa_score=sa_val,
                lipinski_violations=lip_v,
                veber_pass=veber,
                pains_alert=pains,
                brenk_alert=brenk,
                passed_stage1=reason is None,
                rejection_reason=reason,
                passed_all=reason is None,
            )
            records.append(rec)

        passing = [r for r in records if r.passed_stage1]
        compute_pareto_ranks(passing, objectives=self.config.pareto_objectives)

        records.sort(
            key=lambda r: (
                not r.passed_stage1,
                r.pareto_rank if r.pareto_rank is not None else 999999,
                -r.raw_score,
            )
        )
        return records
