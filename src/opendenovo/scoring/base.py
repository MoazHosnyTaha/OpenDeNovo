"""Abstract BaseScorer API, score normalizers, plugin registry, and composite scorer."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from rdkit import Chem
from rdkit.Chem import QED

from opendenovo.config import ScorerComponentConfig, TransformType


@dataclass(slots=True)
class ScoringResult:
    """Standardized output container returned by every scorer."""

    scorer_name: str
    raw_scores: np.ndarray
    normalized_scores: np.ndarray
    elapsed_seconds: float
    metadata: dict[str, Any] = field(default_factory=dict)


def transform_scores(
    values: np.ndarray,
    transform: TransformType = TransformType.IDENTITY,
    low: float = 0.0,
    high: float = 1.0,
) -> np.ndarray:
    """Map raw scores onto [0.0, 1.0], converting NaN entries to 0.0."""
    arr = np.asarray(values, dtype=np.float64)
    valid_mask = np.isfinite(arr)
    out = np.zeros_like(arr, dtype=np.float64)
    if not np.any(valid_mask):
        return out

    x = arr[valid_mask]
    if transform == TransformType.IDENTITY:
        transformed = np.clip(x, 0.0, 1.0)
    elif transform == TransformType.LINEAR:
        transformed = np.clip((x - low) / (high - low), 0.0, 1.0)
    elif transform == TransformType.SIGMOID:
        mid = 0.5 * (low + high)
        k = 6.0 / (high - low)
        z = np.clip(-k * (x - mid), -60.0, 60.0)
        transformed = 1.0 / (1.0 + np.exp(z))
    elif transform == TransformType.REVERSE_SIGMOID:
        # Ideal for docking energies (kcal/mol) where lower is better.
        mid = 0.5 * (low + high)
        k = 6.0 / (high - low)
        z = np.clip(k * (x - mid), -60.0, 60.0)
        transformed = 1.0 / (1.0 + np.exp(z))
    else:
        raise ValueError(f"Unsupported transform type: {transform}")

    out[valid_mask] = transformed
    return out


class BaseScorer(ABC):
    """Base interface for all SBDD, LBDD, and physicochemical scoring plugins."""

    name: str = "base"
    paradigm: Literal["sbdd", "lbdd", "physchem", "hybrid"] = "physchem"

    def __init__(
        self,
        transform: TransformType = TransformType.IDENTITY,
        low: float = 0.0,
        high: float = 1.0,
        **params: Any,
    ) -> None:
        self.transform = transform
        self.low = low
        self.high = high
        self.params = params

    @abstractmethod
    def _score_batch(self, smiles_list: Sequence[str]) -> np.ndarray:
        """Compute raw scores for a batch of valid SMILES strings."""

    def score(self, smiles_list: Sequence[str]) -> ScoringResult:
        """Validate inputs, execute batch scoring, and normalize onto [0, 1]."""
        start = time.perf_counter()
        n = len(smiles_list)
        if n == 0:
            empty = np.array([], dtype=np.float64)
            return ScoringResult(self.name, empty, empty, 0.0)

        valid_indices: list[int] = []
        valid_smiles: list[str] = []
        for idx, smi in enumerate(smiles_list):
            if (
                isinstance(smi, str)
                and smi.strip()
                and Chem.MolFromSmiles(smi) is not None
            ):
                valid_indices.append(idx)
                valid_smiles.append(smi)

        raw = np.full(n, np.nan, dtype=np.float64)
        if valid_smiles:
            batch_scores = np.asarray(self._score_batch(valid_smiles), dtype=np.float64)
            if batch_scores.shape != (len(valid_smiles),):
                raise ValueError(
                    f"Scorer '{self.name}' returned shape {batch_scores.shape}, "
                    f"expected ({len(valid_smiles)},)."
                )
            raw[valid_indices] = batch_scores

        normalized = transform_scores(raw, self.transform, self.low, self.high)
        elapsed = time.perf_counter() - start
        return ScoringResult(
            scorer_name=self.name,
            raw_scores=raw,
            normalized_scores=normalized,
            elapsed_seconds=elapsed,
            metadata={"valid_count": len(valid_smiles), "total_count": n},
        )


class ScorerRegistry:
    """Plugin registry mapping YAML scorer names to BaseScorer subclasses."""

    _registry: dict[str, type[BaseScorer]] = {}

    @classmethod
    def register(cls, name: str) -> Callable[[type[BaseScorer]], type[BaseScorer]]:
        def decorator(scorer_cls: type[BaseScorer]) -> type[BaseScorer]:
            key = name.lower()
            if key in cls._registry:
                raise KeyError(f"Scorer '{key}' is already registered.")
            scorer_cls.name = key
            cls._registry[key] = scorer_cls
            return scorer_cls

        return decorator

    @classmethod
    def build(cls, config: ScorerComponentConfig) -> BaseScorer:
        key = config.name.lower()
        if key not in cls._registry:
            available = ", ".join(sorted(cls._registry)) or "none"
            raise KeyError(f"Unknown scorer '{key}'. Registered scorers: {available}")
        scorer_cls = cls._registry[key]
        return scorer_cls(
            transform=config.transform,
            low=config.low,
            high=config.high,
            **config.params,
        )

    @classmethod
    def available(cls) -> list[str]:
        return sorted(cls._registry)


class CompositeScorer:
    """Aggregates multiple BaseScorer plugins into one multi-objective reward."""

    def __init__(
        self,
        components: Sequence[tuple[BaseScorer, float]],
        aggregation: Literal["weighted_sum", "geometric_mean"] = "weighted_sum",
    ) -> None:
        if not components:
            raise ValueError("CompositeScorer requires at least one scorer component.")
        self.scorers = [s for s, _ in components]
        weights = np.array([w for _, w in components], dtype=np.float64)
        if np.any(weights <= 0):
            raise ValueError("All scorer weights must be strictly positive.")
        self.weights = weights / weights.sum()
        self.aggregation = aggregation

    @classmethod
    def from_configs(
        cls,
        configs: Sequence[ScorerComponentConfig],
        aggregation: Literal["weighted_sum", "geometric_mean"] = "weighted_sum",
    ) -> CompositeScorer:
        pairs = [(ScorerRegistry.build(cfg), cfg.weight) for cfg in configs]
        return cls(pairs, aggregation=aggregation)

    def score(self, smiles_list: Sequence[str]) -> ScoringResult:
        start = time.perf_counter()
        results = [scorer.score(smiles_list) for scorer in self.scorers]
        matrix = np.vstack([res.normalized_scores for res in results])

        if self.aggregation == "weighted_sum":
            combined = np.tensordot(self.weights, matrix, axes=([0], [0]))
        elif self.aggregation == "geometric_mean":
            clipped = np.clip(matrix, 1e-6, 1.0)
            combined = np.exp(
                np.tensordot(self.weights, np.log(clipped), axes=([0], [0]))
            )
            # Zero out molecules that failed every component.
            all_zero = np.all(matrix == 0.0, axis=0)
            combined[all_zero] = 0.0
        else:
            raise ValueError(f"Unsupported aggregation method: {self.aggregation}")

        elapsed = time.perf_counter() - start
        return ScoringResult(
            scorer_name="composite",
            raw_scores=combined,
            normalized_scores=combined,
            elapsed_seconds=elapsed,
            metadata={"components": {res.scorer_name: res for res in results}},
        )


@ScorerRegistry.register("qed")
class QEDScorer(BaseScorer):
    """Built-in Quantitative Estimate of Drug-likeness (QED) scorer."""

    paradigm = "physchem"

    def _score_batch(self, smiles_list: Sequence[str]) -> np.ndarray:
        scores = []
        for smi in smiles_list:
            mol = Chem.MolFromSmiles(smi)
            scores.append(float(QED.qed(mol)) if mol is not None else np.nan)
        return np.asarray(scores, dtype=np.float64)


@ScorerRegistry.register("sa_score")
class SyntheticAccessibilityScorer(BaseScorer):
    """Ertl & Schuffenhauer synthetic accessibility (1 = easy .. 10 = hard).

    Use with ``reverse_sigmoid`` so easier-to-make molecules score higher; it makes
    generation optimize the same property the triage funnel later filters on.
    """

    paradigm = "physchem"

    def _score_batch(self, smiles_list: Sequence[str]) -> np.ndarray:
        # Imported lazily: the triage package imports the scoring package's siblings.
        from opendenovo.triage.filters import compute_sa_score

        scores = []
        for smi in smiles_list:
            mol = Chem.MolFromSmiles(smi)
            scores.append(compute_sa_score(mol) if mol is not None else np.nan)
        return np.asarray(scores, dtype=np.float64)
