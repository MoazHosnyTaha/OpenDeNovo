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


# ------------------------------------------------- docked poses linked to molecules
def _fake_unidock_output(
    out_dir: Path, in_dir_files: list[Path], energies: list[float]
):
    for path, energy in zip(in_dir_files, energies, strict=True):
        (out_dir / f"{path.stem}_out.pdbqt").write_text(
            f"MODEL 1\nREMARK VINA RESULT:   {energy:.3f}  0.0  0.0\nATOM  X\nENDMDL\n"
        )


def test_pose_key_is_stable_across_smiles_spellings() -> None:
    from opendenovo.scoring.sbdd import pose_key

    assert pose_key("OCC") == pose_key("CCO") == pose_key("C(O)C")
    assert pose_key("CCO") != pose_key("CCN")
    assert len(pose_key("CCO")) == 16


def test_unidock_saves_one_pose_per_molecule_without_batch_collisions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from opendenovo.scoring.sbdd import find_pose, pose_key

    receptor = tmp_path / "rec.pdbqt"
    receptor.write_text("ATOM\n")
    poses = tmp_path / "poses"
    scorer = UniDockScorer(
        receptor,
        (0, 0, 0),
        keep_poses_dir=poses,
        unidock_executable=sys.executable,  # Only has to exist on PATH.
    )
    monkeypatch.setattr(
        scorer,
        "_prepare_batch_files",
        lambda smiles, in_dir: {
            i: in_dir.joinpath(f"lig_{i:05d}.pdbqt") for i in range(len(smiles))
        },
    )

    def fake_run(cmd: list[str]) -> object:
        out_dir = Path(cmd[cmd.index("--dir") + 1])
        files = [
            Path(x)
            for x in Path(cmd[cmd.index("--ligand_index") + 1]).read_text().split()
        ]
        _fake_unidock_output(out_dir, files, [-7.0 - i for i in range(len(files))])
        return _proc.subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(scorer, "_run_unidock", fake_run)
    # Both batches number their ligands from 0; they used to overwrite each other.
    first = scorer._score_batch(["CCO", "CCN"])
    second = scorer._score_batch(["CCC", "CCCl"])
    assert list(first) == [-7.0, -8.0] and list(second) == [-7.0, -8.0]
    for smi in ("CCO", "CCN", "CCC", "CCCl"):
        assert find_pose(poses, smi) is not None, smi
    assert len(list(poses.iterdir())) == 4
    assert find_pose(poses, "OCC") == find_pose(poses, "CCO")  # Spelling-independent.
    assert find_pose(poses, "CCO").name == pose_key("CCO") + ".pdbqt"
    assert find_pose(None, "CCO") is None and find_pose(poses, "CCCC") is None


def test_failed_docking_leaves_no_pose(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from opendenovo.scoring.sbdd import find_pose

    receptor = tmp_path / "rec.pdbqt"
    receptor.write_text("ATOM\n")
    scorer = UniDockScorer(
        receptor,
        (0, 0, 0),
        keep_poses_dir=tmp_path / "p",
        unidock_executable=sys.executable,
    )
    monkeypatch.setattr(
        scorer,
        "_prepare_batch_files",
        lambda smiles, in_dir: {
            i: in_dir / f"lig_{i:05d}.pdbqt" for i in range(len(smiles))
        },
    )
    monkeypatch.setattr(
        scorer,
        "_run_unidock",
        lambda cmd: _proc.subprocess.CompletedProcess(cmd, 0, "", ""),  # No outputs.
    )
    assert np.isnan(scorer._score_batch(["CCO"])).all()
    assert find_pose(tmp_path / "p", "CCO") is None


def test_composite_scorer_keeps_poses_under_output_dir_by_default(
    tmp_path: Path,
) -> None:
    from opendenovo.pipeline import DOCKED_POSES_DIRNAME

    cfg = _cfg(
        tmp_path,
        mode=DesignMode.SBDD,
        lbdd=None,
        sbdd={"receptor_path": tmp_path / "r.pdbqt", "box_center": (0, 0, 0)},
        scoring=[{"name": "unidock", "weight": 1.0, "transform": "reverse_sigmoid",
                  "low": -12, "high": -6}],
    )  # fmt: skip
    dock = build_composite_scorer(cfg).scorers[0]
    assert dock.keep_poses_dir == cfg.output_dir / DOCKED_POSES_DIRNAME


def _gnina_fixture(tmp_path: Path, mode: str):
    from opendenovo.config import SBDDConfig, TriageConfig
    from opendenovo.triage.rescoring import GninaRescorer

    receptor = tmp_path / "rec.pdbqt"
    receptor.write_text("ATOM\n")
    return GninaRescorer(
        SBDDConfig(receptor_path=receptor, box_center=(1.0, 2.0, 3.0)),
        TriageConfig(gnina_mode=mode),
        poses_dir=tmp_path / "poses",
    )


def test_triage_links_saved_poses_and_scores_them_in_place(tmp_path: Path) -> None:
    from opendenovo.scoring.sbdd import pose_key
    from opendenovo.triage.rescoring import attach_poses

    poses = tmp_path / "poses"
    poses.mkdir()
    (poses / (pose_key("CCO") + ".pdbqt")).write_text(
        "MODEL 1\nATOM  1\nENDMDL\nMODEL 2\nATOM  2\nENDMDL\n"
    )
    recs = [
        TriagedMolecule("CCO", "CCO", "", raw_score=0.5),
        TriagedMolecule("CCN", "CCN", "", raw_score=0.4),  # Never docked.
    ]
    assert attach_poses(recs, poses) == 1
    assert recs[0].pose_path and recs[1].pose_path is None
    assert attach_poses(recs, poses) == 0 and attach_poses(recs, None) == 0

    gnina = _gnina_fixture(tmp_path, "score_only")
    lig, mode = gnina._resolve_ligand_input(recs[0], 0, tmp_path)
    assert mode == "score_only"
    assert lig.read_text().strip() == "ATOM  1"  # Only the best pose (model 1).
    assert "--score_only" in gnina.build_command(lig, tmp_path / "o.sdf", mode)


def test_gnina_docks_instead_of_scoring_an_unposed_molecule(tmp_path: Path) -> None:
    gnina = _gnina_fixture(tmp_path, "score_only")
    lig, mode = gnina._resolve_ligand_input(
        TriagedMolecule("CCCCO", "CCCCO", "", raw_score=0.3), 0, tmp_path
    )
    assert mode == "dock" and lig.suffix == ".sdf"
    cmd = gnina.build_command(lig, tmp_path / "o.sdf", mode)
    assert "--score_only" not in cmd and "--center_x" in cmd
    # An explicitly configured mode is untouched when a pose exists.
    assert "--minimize" in _gnina_fixture(tmp_path, "minimize").build_command(
        lig, tmp_path / "o.sdf"
    )


def test_triage_runner_picks_up_default_pose_directory(tmp_path: Path) -> None:
    from opendenovo.pipeline import DOCKED_POSES_DIRNAME
    from opendenovo.triage import TriageRunner

    cfg = _cfg(tmp_path)
    assert TriageRunner(cfg).poses_dir is None
    (cfg.output_dir / DOCKED_POSES_DIRNAME).mkdir(parents=True)
    assert TriageRunner(cfg).poses_dir == cfg.output_dir / DOCKED_POSES_DIRNAME
    explicit = tmp_path / "elsewhere"
    assert TriageRunner(cfg, poses_dir=explicit).poses_dir == explicit


# ------------------------------------------------- RDKit console noise from prepare()
@pytest.mark.parametrize("n_jobs", [1, 2])
def test_invalid_molecules_are_rejected_without_rdkit_console_noise(
    n_jobs: int, capfd: pytest.CaptureFixture[str]
) -> None:
    bad = [
        "c1cccc1",
        "c1ccccc1N(C)(C)(C)C",
        "not_a_smiles",
        "C1CC",
    ]  # Can't kekulize etc.
    good = ["CCO", "c1ccccc1O", "CC(=O)N", "CCN"]
    prepared = MoleculePreparer().prepare_batch(bad + good, n_jobs=n_jobs)
    assert [r.passed for r in prepared[:4]] == [False] * 4
    assert all(r.rejection_reason for r in prepared[:4])
    captured = capfd.readouterr()
    text = captured.out + captured.err
    assert "kekulize" not in text.lower() and "Parse Error" not in text
    assert "Explicit valence" not in text
