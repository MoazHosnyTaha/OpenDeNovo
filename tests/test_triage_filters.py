from rdkit import Chem

from opendenovo.config import TriageConfig
from opendenovo.triage.filters import (
    Stage1Filter,
    TriagedMolecule,
    compute_pareto_ranks,
    compute_sa_score,
)


def test_sa_score_ranks_simple_vs_complex() -> None:
    ibuprofen = Chem.MolFromSmiles("CC(C)Cc1ccc(C(C)C(=O)O)cc1")
    complex_mol = Chem.MolFromSmiles(
        "C[C@]12CC[C@H]3[C@@H](CC=C4C[C@@H](O)CC[C@]43C)[C@@H]1CC[C@@H]2O"
    )
    sa_simple = compute_sa_score(ibuprofen)
    sa_complex = compute_sa_score(complex_mol)
    assert 1.0 <= sa_simple <= 10.0
    assert sa_simple < sa_complex


def test_stage1_dedup_alerts_and_pareto() -> None:
    rows = [
        {"smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "raw_score": 0.90},
        {"smiles": "CC(C(=O)O)c1ccc(CC(C)C)cc1", "raw_score": 0.50},
        {"smiles": "COc1ccc2cc(C(C)C(=O)O)ccc2c1", "raw_score": 0.85},
        {"smiles": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "raw_score": 0.70},
        {"smiles": "O=C1NC(=S)SC1=Cc1ccccc1", "raw_score": 0.99},
        {"smiles": "O=C(Cl)c1ccccc1", "raw_score": 0.95},
    ]
    stage1 = Stage1Filter(
        TriageConfig(filter_pains=True, filter_brenk=True, min_qed=0.3)
    )
    results = stage1.evaluate(rows)
    by_smi = {r.canonical_smiles: r for r in results}

    assert len(results) == 5
    ibu_can = Chem.MolToSmiles(
        Chem.MolFromSmiles("CC(C)Cc1ccc(C(C)C(=O)O)cc1"), canonical=True
    )
    assert by_smi[ibu_can].raw_score == 0.90
    assert by_smi[ibu_can].passed_stage1 is True

    pains_hits = [r for r in results if r.rejection_reason == "pains_alert"]
    brenk_hits = [r for r in results if r.rejection_reason == "brenk_alert"]
    assert len(pains_hits) == 1
    assert len(brenk_hits) == 1

    passing = [r for r in results if r.passed_stage1]
    assert len(passing) == 3
    assert any(r.pareto_rank == 1 for r in passing)


def test_pareto_non_dominated_sorting() -> None:
    m1 = TriagedMolecule("A", "A", "A", raw_score=0.9, qed=0.9, sa_score=2.0)
    m2 = TriagedMolecule("B", "B", "B", raw_score=0.8, qed=0.95, sa_score=2.0)
    m3 = TriagedMolecule("C", "C", "C", raw_score=0.5, qed=0.5, sa_score=4.0)
    compute_pareto_ranks([m1, m2, m3], objectives=("raw_score", "qed", "neg_sa_score"))
    assert m1.pareto_rank == 1
    assert m2.pareto_rank == 1
    assert m3.pareto_rank == 2
