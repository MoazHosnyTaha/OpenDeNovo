import subprocess
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem

from opendenovo.config import TransformType
from opendenovo.scoring.sbdd import (
    UniDockScorer,
    parse_pdbqt_affinity,
    parse_sdf_affinity,
    pose_key,
)


def test_parse_pdbqt_and_sdf_affinities(tmp_path: Path) -> None:
    pdbqt = tmp_path / "lig_00000_out.pdbqt"
    pdbqt.write_text(
        "MODEL 1\n"
        "REMARK VINA RESULT:   -9.84      0.000      0.000\n"
        "ENDMDL\n"
        "MODEL 2\n"
        "REMARK VINA RESULT:   -8.10      1.200      2.100\n"
        "ENDMDL\n",
        encoding="utf-8",
    )
    assert parse_pdbqt_affinity(pdbqt) == pytest.approx(-9.84)

    sdf = tmp_path / "lig_00001_out.sdf"
    mol = Chem.MolFromSmiles("CCO")
    mol.SetProp("docking_score", "-7.65")
    writer = Chem.SDWriter(str(sdf))
    writer.write(mol)
    writer.close()
    assert parse_sdf_affinity(sdf) == pytest.approx(-7.65)


def test_unidock_build_command_and_mocked_batch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    receptor = tmp_path / "receptor.pdbqt"
    receptor.write_text("ATOM      1  CA  ALA A   1       0.0   0.0   0.0\n")
    poses_dir = tmp_path / "saved_poses"

    scorer = UniDockScorer(
        receptor_path=receptor,
        box_center=(10.0, -5.0, 3.0),
        box_size=(22.0, 22.0, 22.0),
        ligand_format="sdf",
        keep_poses_dir=poses_dir,
        transform=TransformType.REVERSE_SIGMOID,
        low=-11.0,
        high=-6.0,
    )

    cmd = scorer.build_command(tmp_path / "idx.txt", tmp_path / "out")
    assert "--ligand_index" in cmd
    assert "--receptor" in cmd
    assert "--scoring" in cmd

    monkeypatch.setattr(
        "opendenovo.scoring.sbdd.shutil.which", lambda exe: f"/usr/bin/{exe}"
    )

    def fake_run(cmd_args: list[str]) -> subprocess.CompletedProcess[str]:
        out_dir = Path(cmd_args[cmd_args.index("--dir") + 1])
        idx_file = Path(cmd_args[cmd_args.index("--ligand_index") + 1])
        lig_paths = [
            Path(p) for p in idx_file.read_text(encoding="utf-8").splitlines() if p
        ]
        energies = [-10.8, -6.2]
        for i, lig_path in enumerate(lig_paths):
            out_pdbqt = out_dir / f"{lig_path.stem}_out.pdbqt"
            energy = energies[i % len(energies)]
            out_pdbqt.write_text(
                f"REMARK VINA RESULT: {energy:.2f} 0.0 0.0\n",
                encoding="utf-8",
            )
        return subprocess.CompletedProcess(cmd_args, 0, stdout="ok", stderr="")

    monkeypatch.setattr(scorer, "_run_unidock", fake_run)

    res = scorer.score(
        [
            "CC(=O)Oc1ccccc1C(=O)O",
            "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
            "INVALID_SMILES",
        ]
    )
    assert res.raw_scores[0] == pytest.approx(-10.8)
    assert res.raw_scores[1] == pytest.approx(-6.2)
    assert np.isnan(res.raw_scores[2])
    assert res.normalized_scores[0] > 0.9
    assert res.normalized_scores[1] < 0.15
    assert res.normalized_scores[2] == 0.0
    # Poses are saved per molecule (not per batch index) and only for scored ones.
    saved = sorted(p.suffix for p in poses_dir.iterdir())
    assert saved == [".pdbqt", ".pdbqt"]
    assert {p.stem for p in poses_dir.iterdir()} == {
        pose_key("CC(=O)Oc1ccccc1C(=O)O"),
        pose_key("CC(C)Cc1ccc(C(C)C(=O)O)cc1"),
    }


def test_unidock_missing_receptor_raises(tmp_path: Path) -> None:
    scorer = UniDockScorer(
        receptor_path=tmp_path / "missing.pdbqt",
        box_center=(0.0, 0.0, 0.0),
    )
    with pytest.raises(FileNotFoundError, match="Receptor file not found"):
        scorer.score(["CC(=O)Oc1ccccc1C(=O)O"])
