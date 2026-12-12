from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from opendenovo.config import DesignMode, PipelineConfig, load_config, save_config


def test_sbdd_requires_sbdd_block() -> None:
    with pytest.raises(ValidationError, match="requires an 'sbdd' config block"):
        PipelineConfig(
            mode=DesignMode.SBDD,
            scoring=[{"name": "qed", "weight": 1.0}],
        )


def test_hybrid_requires_both_blocks() -> None:
    with pytest.raises(ValidationError, match="requires an 'lbdd' config block"):
        PipelineConfig(
            mode=DesignMode.HYBRID,
            sbdd={"receptor_path": "rec.pdbqt", "box_center": (0.0, 0.0, 0.0)},
            scoring=[{"name": "qed", "weight": 1.0}],
        )


def test_yaml_roundtrip(tmp_path: Path) -> None:
    cfg = PipelineConfig(
        project_name="unit_test",
        mode=DesignMode.LBDD,
        lbdd={"reference_ligands_path": "actives.sdf"},
        scoring=[{"name": "qed", "weight": 1.0}],
    )
    yaml_path = tmp_path / "config.yaml"
    save_config(cfg, yaml_path)

    loaded = load_config(yaml_path)
    assert loaded.project_name == "unit_test"
    assert loaded.mode == DesignMode.LBDD
    assert loaded.lbdd is not None


def test_unknown_yaml_key_rejected(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text(
        yaml.safe_dump(
            {
                "mode": "lbdd",
                "unknown_flag": True,
                "lbdd": {"reference_ligands_path": "a.sdf"},
                "scoring": [{"name": "qed"}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_config(bad_yaml)
