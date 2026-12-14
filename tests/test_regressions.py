"""Regression tests for bugs found in the project review."""

from __future__ import annotations

import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

import opendenovo
from opendenovo import _proc
from opendenovo.benchmarking import extract_unidock_affinities
from opendenovo.config import DesignMode, MoleculePrepConfig, PipelineConfig
from opendenovo.generators import BricsGeneticGenerator, GenerationRecord
from opendenovo.pipeline import PipelineRunner, build_composite_scorer
from opendenovo.prep.molecule import MoleculePreparer
from opendenovo.progress import CampaignCancelled
from opendenovo.scoring import ScorerRegistry, SyntheticAccessibilityScorer
from opendenovo.scoring.sbdd import UniDockScorer, _first_line
from opendenovo.triage.filters import TriagedMolecule, compute_pareto_ranks


def _ref_smi(tmp_path: Path) -> Path:
    path = tmp_path / "refs.smi"
    path.write_text("CC(=O)Oc1ccccc1C(=O)O aspirin\nCC(C)Cc1ccc(C(C)C(=O)O)cc1 ibu\n")
    return path


# ------------------------------------------------ failed docking must not become 0.0
def test_failed_component_is_blank_not_zero_in_csv(tmp_path: Path) -> None:
    records = [
        GenerationRecord(1, "c1ccccc1", "c1ccccc1", "c1ccccc1", 0.8, 0.8,
                         {"unidock": 0.9, "unidock_raw": -11.0}),
        GenerationRecord(1, "CCO", "CCO", "", 0.7, 0.7,
                         {"unidock": 0.8, "unidock_raw": -10.0}),
        GenerationRecord(1, "CCN", "CCN", "", 0.6, 0.6,
                         {"unidock": 0.7, "unidock_raw": -9.0}),
        GenerationRecord(1, "CCC", "CCC", "", 0.0, 0.0, {"unidock": 0.0}),  # Failed.
        GenerationRecord(1, "CCCC", "CCCC", "", 0.0, 0.0, {"unidock": 0.0}),  # Failed.
    ]  # fmt: skip
    csv_path = tmp_path / "mols.csv"
    PipelineRunner._export_records(records, csv_path)
    best, mean = extract_unidock_affinities(csv_path)
    assert best == -11.0
    assert mean == pytest.approx(-10.0)  # Used to be -6.0 (zeros averaged in).


# ------------------------------------------------------------------- subprocess guard
def test_run_command_kills_hung_process_and_reports_timeout() -> None:
    start = time.perf_counter()
    proc = _proc.run_command(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        timeout=0.5,
        label="sleeper",
    )
    assert time.perf_counter() - start < 10
    assert proc.returncode == _proc.TIMEOUT_RETURNCODE
    assert "timed out" in proc.stderr


def test_run_command_passes_through_normal_output() -> None:
    proc = _proc.run_command([sys.executable, "-c", "print('hi')"], timeout=30)
    assert proc.returncode == 0 and proc.stdout.strip() == "hi"
    assert (
        _proc.run_command([sys.executable, "-c", "print(1)"], timeout=None).returncode
        == 0
    )


def test_unidock_uses_configured_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, object] = {}

    def fake(cmd: list[str], timeout: float | None, label: str) -> object:
        seen.update(timeout=timeout, label=label)
        return _proc.subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr("opendenovo.scoring.sbdd.run_command", fake)
    scorer = UniDockScorer("rec.pdbqt", (0, 0, 0), timeout_seconds=7)
    scorer._run_unidock(["unidock"])
    assert seen == {"timeout": 7, "label": "Uni-Dock"}


def test_first_line_strips_tool_banners() -> None:
    banner = (
        "An error occurred: CUDA Runtime Error. \n\nPlease report bugs ...\nThank you!"
    )
    assert _first_line(banner) == "CUDA Runtime Error."
    assert _first_line("") == "no error output"


# ------------------------------------------------------- config wiring that was dead
def _cfg(tmp_path: Path, **overrides: object) -> PipelineConfig:
    payload: dict[str, object] = {
        "output_dir": tmp_path / "out",
        "mode": DesignMode.LBDD,
        "device": "cpu",
        "n_jobs": 2,
        "prep": {"ph_min": 5.5, "ph_max": 6.5, "random_seed": 3},
        "lbdd": {
            "reference_ligands_path": _ref_smi(tmp_path),
            "shape_engine": "rdkit_shape",
        },
        "scoring": [
            {"name": "roshambo", "weight": 1.0},
            {"name": "qed", "weight": 1.0},
        ],
        "generator": {"engine": "genetic_brics", "batch_size": 4, "n_steps": 2},
    }
    payload.update(overrides)
    return PipelineConfig.model_validate(payload)


def test_shape_engine_choice_is_honoured(tmp_path: Path) -> None:
    scorer = build_composite_scorer(_cfg(tmp_path))
    assert {type(s).__name__ for s in scorer.scorers} == {
        "RDKitShapePharmacophoreScorer",
        "QEDScorer",
    }


def test_pharmacophore_flag_reaches_rdkit_shape_scorer(tmp_path: Path) -> None:
    cfg = _cfg(
        tmp_path,
        lbdd={
            "reference_ligands_path": _ref_smi(tmp_path),
            "shape_engine": "rdkit_shape",
            "use_pharmacophore": False,
        },
    )
    shape = build_composite_scorer(cfg).scorers[0]
    assert shape.pharmacophore_weight == 0.0 and shape.shape_weight == 1.0


def test_docking_scorer_inherits_ph_seed_timeout_and_jobs(tmp_path: Path) -> None:
    cfg = _cfg(
        tmp_path,
        mode=DesignMode.SBDD,
        lbdd=None,
        sbdd={
            "receptor_path": tmp_path / "r.pdbqt",
            "box_center": (0, 0, 0),
            "docking_timeout_seconds": 99,
        },
        scoring=[{"name": "unidock", "weight": 1.0, "transform": "reverse_sigmoid",
                  "low": -12, "high": -6}],
    )  # fmt: skip
    scorer = build_composite_scorer(cfg).scorers[0]
    assert isinstance(scorer, UniDockScorer)
    prep = scorer.preparer.config
    assert (prep.ph_min, prep.ph_max, prep.random_seed) == (5.5, 6.5, 3)
    assert prep.filter_pains is False  # Docking must not drop molecules via filters.
    assert scorer.timeout_seconds == 99 and scorer.n_jobs == 2


# ------------------------------------------------------------------ parallel prep
def test_parallel_prepare_matches_sequential() -> None:
    smiles = [
        "CCO", "c1ccccc1O", "CC(=O)N", "CCN", "CCCl",
        "c1ccncc1", "CCOC", "CCC(=O)O", "not_a_smiles", "CC(C)O",
    ]  # fmt: skip
    prep = MoleculePreparer(
        MoleculePrepConfig(mw_range=(10.0, 1000.0), logp_range=(-5.0, 10.0))
    )
    seq = prep.prepare_batch(smiles, n_jobs=1)
    par = prep.prepare_batch(smiles, n_jobs=2)
    assert [r.canonical_smiles for r in seq] == [r.canonical_smiles for r in par]
    assert [r.passed for r in seq] == [r.passed for r in par]
    assert [r.rejection_reason for r in seq] == [r.rejection_reason for r in par]
    assert sum(r.passed for r in par) == 9  # All valid SMILES embed; one invalid.
    ok = next(r for r in par if r.passed)
    assert ok.mols_3d[0].GetNumConformers() == 1
    assert ok.mols_3d[0].HasProp("Input_SMILES")  # Properties survive the processes.


# ------------------------------------------------------------------------- Pareto
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_pareto_ranks_match_bruteforce(seed: int) -> None:
    rng = random.Random(seed)
    recs = [
        TriagedMolecule("C", "C", "", raw_score=round(rng.random(), 1),
                        qed=round(rng.random(), 1), sa_score=round(rng.uniform(1, 10)))
        for _ in range(120)
    ]  # fmt: skip  # Rounded values create ties and exact duplicates.
    compute_pareto_ranks(recs)
    m = np.array([[r.raw_score, r.qed, -r.sa_score] for r in recs])
    remaining, rank, expected = set(range(len(recs))), 1, {}
    while remaining:
        front = [
            i for i in remaining
            if not any(
                np.all(m[j] >= m[i]) and np.any(m[j] > m[i])
                for j in remaining
                if j != i
            )
        ]  # fmt: skip
        for i in front:
            expected[i] = rank
        remaining -= set(front)
        rank += 1
    assert [r.pareto_rank for r in recs] == [expected[i] for i in range(len(recs))]


def test_pareto_scales_to_publication_size() -> None:
    rng = random.Random(0)
    recs = [
        TriagedMolecule("C", "C", "", raw_score=rng.random(), qed=rng.random(),
                        sa_score=rng.uniform(1, 10))
        for _ in range(3000)
    ]  # fmt: skip
    start = time.perf_counter()
    compute_pareto_ranks(recs)
    assert time.perf_counter() - start < 15  # Was ~16 s at n=3000 before.
    assert all(r.pareto_rank is not None for r in recs)


# ------------------------------------------------------------------------- SA scorer
def test_sa_scorer_is_registered_and_orders_molecules() -> None:
    assert "sa_score" in ScorerRegistry.available()
    scorer = SyntheticAccessibilityScorer()
    easy, hard = scorer._score_batch(
        [
            "CCO",
            "CN1C[C@H]2O[C@@](C)([C@@H]1OC)n1c3ccccc3c3c4c(c5c6ccccc6n2c5c31)C(=O)NC4",
        ]
    )
    assert easy < hard


# ------------------------------------------------------- progress / cancellation hooks
def test_generator_reports_each_step_and_can_be_cancelled(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, scoring=[{"name": "qed", "weight": 1.0}])
    steps: list[tuple[int, int]] = []
    PipelineRunner(cfg, on_step=lambda s, t: steps.append((s, t))).run()
    assert steps == [(1, 2), (2, 2)]

    def stop(step: int, total: int) -> None:
        raise CampaignCancelled

    scorer = build_composite_scorer(cfg)
    with pytest.raises(CampaignCancelled):
        BricsGeneticGenerator(cfg).run(scorer, tmp_path / "g", on_step=stop)


# ------------------------------------------------------------------------- versioning
def test_version_has_single_source_of_truth() -> None:
    root = Path(__file__).resolve().parents[1]
    pyproject = (root / "pyproject.toml").read_text()
    assert 'dynamic = ["version"]' in pyproject
    assert 'path = "src/opendenovo/__init__.py"' in pyproject
    assert not re.search(r"^version\s*=", pyproject, re.M)
    assert re.fullmatch(r"\d+\.\d+\.\d+", opendenovo.__version__)


def test_embedding_helper_still_works_for_reference_loading() -> None:
    mol = Chem.MolFromSmiles("CCO")
    assert AllChem.EmbedMolecule(Chem.AddHs(mol), randomSeed=1) == 0
