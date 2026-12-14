"""Abstract generator interface and scaffold-memory diversity filter."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

from opendenovo.progress import StepCallback
from opendenovo.scoring.base import CompositeScorer


@dataclass(slots=True)
class GenerationRecord:
    """Single molecule evaluated during a generative optimization step."""

    step: int
    smiles: str
    canonical_smiles: str
    scaffold: str
    raw_score: float
    penalized_score: float
    component_scores: dict[str, float] = field(default_factory=dict)


def extract_murcko_scaffold(smiles: str) -> str:
    """Return canonical Murcko scaffold SMILES, or canonical SMILES if acyclic."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    scaf = MurckoScaffold.GetScaffoldForMol(mol)
    if scaf is None or scaf.GetNumAtoms() == 0:
        return Chem.MolToSmiles(mol, canonical=True)
    return Chem.MolToSmiles(scaf, canonical=True)


class DiversityFilter:
    """Penalizes duplicate molecules and saturated scaffolds to curb mode collapse."""

    def __init__(
        self,
        scaffold_memory_limit: int = 5,
        min_score_to_register: float = 0.4,
    ) -> None:
        self.scaffold_memory_limit = max(1, int(scaffold_memory_limit))
        self.min_score_to_register = float(min_score_to_register)
        self.seen_smiles: set[str] = set()
        self.scaffold_counts: Counter[str] = Counter()

    def state_dict(self) -> dict[str, object]:
        """What the filter remembers, as JSON-friendly data (for checkpoints)."""
        return {
            "seen_smiles": sorted(self.seen_smiles),
            "scaffold_counts": dict(self.scaffold_counts),
        }

    def load_state(self, state: dict[str, object]) -> None:
        self.seen_smiles = set(state.get("seen_smiles", []))  # type: ignore[call-overload]
        self.scaffold_counts = Counter(state.get("scaffold_counts", {}))  # type: ignore[call-overload]

    def apply(
        self,
        smiles_list: Sequence[str],
        scores: np.ndarray,
    ) -> tuple[np.ndarray, list[str], list[str]]:
        """Apply duplicate and scaffold-saturation penalties to a score batch."""
        penalized = np.array(scores, dtype=np.float64, copy=True)
        canonical_list: list[str] = []
        scaffold_list: list[str] = []

        for idx, (smi, score) in enumerate(zip(smiles_list, scores, strict=True)):
            mol = Chem.MolFromSmiles(smi)
            if mol is None or not np.isfinite(score):
                penalized[idx] = 0.0
                canonical_list.append("")
                scaffold_list.append("")
                continue

            canonical = Chem.MolToSmiles(mol, canonical=True)
            scaffold = extract_murcko_scaffold(canonical)
            canonical_list.append(canonical)
            scaffold_list.append(scaffold)

            if canonical in self.seen_smiles:
                penalized[idx] = 0.0
                continue

            if self.scaffold_counts[scaffold] >= self.scaffold_memory_limit:
                penalized[idx] = 0.0
                continue

            self.seen_smiles.add(canonical)
            if float(score) >= self.min_score_to_register:
                self.scaffold_counts[scaffold] += 1

        return penalized, canonical_list, scaffold_list


class BaseGenerator(ABC):
    """Base contract for REINVENT 4 and evolutionary de novo generators."""

    @abstractmethod
    def run(
        self,
        scorer: CompositeScorer,
        output_dir: Path,
        on_step: StepCallback | None = None,
        resume: bool = False,
    ) -> list[GenerationRecord]:
        """Run iterative generation and return evaluated molecule records.

        ``on_step(step, total)`` is invoked after each step when the engine runs
        in-process; it may raise ``CampaignCancelled`` to abort the run. With
        ``resume`` the engine continues from the checkpoint in ``output_dir`` (and may
        run more steps than before); without it any old checkpoint is discarded.
        """
