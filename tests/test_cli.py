from pathlib import Path

import pytest
from rdkit import Chem

from opendenovo.cli import main
from opendenovo.config import DesignMode, PipelineConfig, save_config


def _write_config(tmp_path: Path) -> Path:
    cfg = PipelineConfig(
        project_name="cli_test",
        mode=DesignMode.LBDD,
        lbdd={"reference_ligands_path": "actives.sdf"},
        scoring=[{"name": "qed", "weight": 1.0}],
    )
    cfg_path = tmp_path / "config.yaml"
    save_config(cfg, cfg_path)
    return cfg_path


def test_cli_validate_config(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_path = _write_config(tmp_path)

    exit_code = main(["validate-config", str(cfg_path)])

    assert exit_code == 0
    out = capsys.readouterr().out
    assert "[OK] Validated 'cli_test'" in out
    assert "mode=lbdd" in out


def test_cli_validate_config_missing_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = str(tmp_path / "missing.yaml")
    assert main(["validate-config", missing]) == 2
    assert "error: Configuration file not found" in capsys.readouterr().err


def test_cli_debug_flag_reraises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        main(["--debug", "validate-config", str(tmp_path / "missing.yaml")])


def test_cli_prep_ligands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg_path = _write_config(tmp_path)
    smi_path = tmp_path / "ligands.smi"
    smi_path.write_text(
        "# Example SMILES input\n\n"
        "CC(=O)Oc1ccccc1C(=O)O aspirin\n"
        "CCO ethanol\n"
        "NOT_A_SMILES bad\n",
        encoding="utf-8",
    )
    out_sdf = tmp_path / "out" / "prepared.sdf"

    exit_code = main(
        [
            "prep-ligands",
            str(smi_path),
            "--config",
            str(cfg_path),
            "--out",
            str(out_sdf),
        ]
    )

    assert exit_code == 0
    assert out_sdf.is_file()
    out = capsys.readouterr().out
    assert "Processed 3 molecules: 1 passed, 1 3D states saved" in out

    supplier = Chem.SDMolSupplier(str(out_sdf), removeHs=False)
    mols = [m for m in supplier if m is not None]
    assert len(mols) == 1
    assert mols[0].GetNumConformers() == 1
    assert mols[0].HasProp("Protonated_SMILES")
