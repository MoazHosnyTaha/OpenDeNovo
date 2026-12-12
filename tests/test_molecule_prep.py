from opendenovo.config import MoleculePrepConfig
from opendenovo.prep.molecule import MoleculePreparer


def test_prepare_aspirin_deprotonated_and_3d() -> None:
    cfg = MoleculePrepConfig(ph_min=7.0, ph_max=7.4, max_variants=1, generate_3d=True)
    preparer = MoleculePreparer(cfg)

    # Sodium salicylate-like salt test using aspirin + Na+ counterion
    rec = preparer.prepare("CC(=O)Oc1ccccc1C(=O)O.[Na+]")
    assert rec.passed is True
    assert rec.canonical_smiles is not None
    assert "[Na+]" not in rec.canonical_smiles
    assert len(rec.protonated_smiles) == 1
    assert "[O-]" in rec.protonated_smiles[0]  # Carboxylate at pH 7.0-7.4
    assert len(rec.mols_3d) == 1
    assert rec.mols_3d[0].GetNumConformers() == 1


def test_reject_invalid_and_small_molecules() -> None:
    preparer = MoleculePreparer(
        MoleculePrepConfig(mw_range=(150.0, 500.0), generate_3d=False)
    )

    bad = preparer.prepare("invalid_smiles!!!")
    assert bad.passed is False
    assert bad.rejection_reason == "invalid_smiles"

    ethanol = preparer.prepare("CCO")
    assert ethanol.passed is False
    assert ethanol.rejection_reason == "mw_out_of_range"
