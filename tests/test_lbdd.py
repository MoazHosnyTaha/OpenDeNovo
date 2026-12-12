from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from opendenovo.scoring.lbdd import (
    QSARScorer,
    RDKitShapePharmacophoreScorer,
    RoshamboScorer,
    ScaffoldNoveltyScorer,
)


def _write_reference_sdf(path: Path) -> Path:
    writer = Chem.SDWriter(str(path))
    for smi in ("CC(=O)Oc1ccccc1C(=O)O", "CC(C)Cc1ccc(C(C)C(=O)O)cc1"):
        mol = Chem.AddHs(Chem.MolFromSmiles(smi))
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        AllChem.EmbedMolecule(mol, params)
        writer.write(mol)
    writer.close()
    return path


def test_rdkit_shape_pharmacophore_self_similarity(tmp_path: Path) -> None:
    ref_sdf = _write_reference_sdf(tmp_path / "actives.sdf")
    scorer = RDKitShapePharmacophoreScorer(reference_ligands_path=ref_sdf)

    res = scorer.score(["CC(=O)Oc1ccccc1C(=O)O", "CCCCCCCCCC"])
    assert res.normalized_scores[0] > 0.85
    assert res.normalized_scores[0] > res.normalized_scores[1]


def test_roshambo_cpu_fallback_and_csv_parser(tmp_path: Path) -> None:
    ref_sdf = _write_reference_sdf(tmp_path / "actives.sdf")
    scorer = RoshamboScorer(
        reference_ligands_path=ref_sdf,
        device="cpu",
        fallback_to_rdkit=True,
    )
    res = scorer.score(["CC(=O)Oc1ccccc1C(=O)O"])
    assert scorer.last_backend == "rdkit_fallback"
    assert res.normalized_scores[0] > 0.85

    csv_path = tmp_path / "roshambo.csv"
    csv_path.write_text(
        "Molecule,ShapeTanimoto,ColorTanimoto,ComboTanimoto\n"
        "mol_0,0.90,0.80,1.70\n"
        "mol_1,0.40,0.20,0.60\n",
        encoding="utf-8",
    )
    parsed = RoshamboScorer._parse_roshambo_csv(csv_path, n_mols=3)
    assert parsed[0] == pytest.approx(0.85)
    assert parsed[1] == pytest.approx(0.30)
    assert np.isnan(parsed[2])


def test_scaffold_novelty_penalizes_exact_match(tmp_path: Path) -> None:
    ref_sdf = _write_reference_sdf(tmp_path / "actives.sdf")
    scorer = ScaffoldNoveltyScorer(
        reference_ligands_path=ref_sdf,
        exact_match_penalty=0.0,
    )
    # Benzene ring matches aspirin's Murcko scaffold; naphthalene is novel.
    res = scorer.score(["Cc1ccccc1", "c1ccc2ccccc2c1"])
    assert res.normalized_scores[0] == pytest.approx(0.0)
    assert res.normalized_scores[1] > 0.5


def test_qsar_scorer_trains_and_predicts(tmp_path: Path) -> None:
    dataset = tmp_path / "qsar.csv"
    dataset.write_text(
        "smiles,activity\n"
        "CC(=O)Oc1ccccc1C(=O)O,1\n"
        "O=C(O)c1ccccc1O,1\n"
        "COc1ccccc1C(=O)O,1\n"
        "Cc1ccccc1C(=O)O,1\n"
        "CCCCCCCC,0\n"
        "CCCCCCCCC,0\n"
        "CCCCCCCCCC,0\n"
        "CCCC(C)CCC,0\n",
        encoding="utf-8",
    )
    scorer = QSARScorer(
        dataset_path=dataset,
        task="classification",
        n_estimators=20,
        random_seed=42,
    )
    res = scorer.score(["O=C(O)c1ccccc1F", "CCCCCCCCCCC"])
    assert res.normalized_scores[0] > res.normalized_scores[1]
