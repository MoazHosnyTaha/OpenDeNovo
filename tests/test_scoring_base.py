from collections.abc import Sequence

import numpy as np
import pytest

from opendenovo.config import ScorerComponentConfig, TransformType
from opendenovo.scoring.base import (
    BaseScorer,
    CompositeScorer,
    QEDScorer,
    ScorerRegistry,
    transform_scores,
)


class DummyDockingScorer(BaseScorer):
    name = "dummy_dock"
    paradigm = "sbdd"

    def _score_batch(self, smiles_list: Sequence[str]) -> np.ndarray:
        return np.array([-10.5 for _ in smiles_list], dtype=np.float64)


def test_reverse_sigmoid_for_docking_energies() -> None:
    raw = np.array([-11.0, -8.5, -6.0, np.nan])
    norm = transform_scores(raw, TransformType.REVERSE_SIGMOID, low=-11.0, high=-6.0)
    assert norm[0] > 0.90
    assert np.isclose(norm[1], 0.5, atol=1e-6)
    assert norm[2] < 0.10
    assert norm[3] == 0.0


def test_base_scorer_handles_invalid_smiles() -> None:
    scorer = QEDScorer()
    res = scorer.score(["CC(=O)Oc1ccccc1C(=O)O", "NOT_A_SMILES"])
    assert np.isfinite(res.raw_scores[0])
    assert np.isnan(res.raw_scores[1])
    assert res.normalized_scores[1] == 0.0
    assert res.metadata["valid_count"] == 1


def test_composite_scorer_geometric_and_weighted() -> None:
    qed = QEDScorer()
    dock = DummyDockingScorer(
        transform=TransformType.REVERSE_SIGMOID, low=-11.0, high=-6.0
    )

    comp = CompositeScorer([(qed, 0.5), (dock, 0.5)], aggregation="geometric_mean")
    res = comp.score(["CC(=O)Oc1ccccc1C(=O)O", "INVALID"])
    assert 0.0 < res.normalized_scores[0] <= 1.0
    assert res.normalized_scores[1] == 0.0


def test_registry_builds_qed() -> None:
    cfg = ScorerComponentConfig(name="qed", weight=1.0)
    scorer = ScorerRegistry.build(cfg)
    assert isinstance(scorer, QEDScorer)
    with pytest.raises(KeyError):
        ScorerRegistry.build(ScorerComponentConfig(name="nonexistent"))
