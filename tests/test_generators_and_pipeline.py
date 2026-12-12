import io
import json
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from opendenovo.cli import main
from opendenovo.config import DesignMode, PipelineConfig, save_config
from opendenovo.generators import DiversityFilter, Reinvent4Generator
from opendenovo.pipeline import PipelineRunner


def _make_ref_sdf(path: Path) -> Path:
    writer = Chem.SDWriter(str(path))
    for smi in (
        "CC(=O)Oc1ccccc1C(=O)O",
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    ):
        mol = Chem.AddHs(Chem.MolFromSmiles(smi))
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        AllChem.EmbedMolecule(mol, params)
        writer.write(mol)
    writer.close()
    return path


def test_diversity_filter_prevents_duplicates_and_scaffold_collapse() -> None:
    filt = DiversityFilter(scaffold_memory_limit=2, min_score_to_register=0.5)
    batch = [
        "Cc1ccccc1",
        "Cc1ccccc1",
        "CCc1ccccc1",
        "CCCc1ccccc1",
    ]
    scores = np.array([0.8, 0.8, 0.8, 0.8])
    penalized, _, _ = filt.apply(batch, scores)
    assert penalized[0] == pytest.approx(0.8)
    assert penalized[1] == pytest.approx(0.0)
    assert penalized[2] == pytest.approx(0.8)
    assert penalized[3] == pytest.approx(0.0)


def test_reinvent4_toml_rendering_and_cli_bridge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ref_sdf = _make_ref_sdf(tmp_path / "actives.sdf")
    cfg = PipelineConfig(
        project_name="r4_bridge_test",
        output_dir=tmp_path / "r4_out",
        mode=DesignMode.LBDD,
        device="cpu",
        generator={
            "engine": "reinvent4",
            "generation_mode": "libinvent",
            "batch_size": 16,
            "n_steps": 10,
        },
        lbdd={"reference_ligands_path": ref_sdf},
        scoring=[{"name": "qed", "weight": 1.0}],
    )
    gen = Reinvent4Generator(cfg, write_toml_only=True)
    gen.run(scorer=None, output_dir=cfg.output_dir)  # type: ignore[arg-type]

    toml_file = cfg.output_dir / "reinvent4_staged_learning.toml"
    assert toml_file.is_file()
    content = toml_file.read_text(encoding="utf-8")
    assert "ExternalProcess" in content
    assert "reinvent-score" in content
    assert "libinvent.prior" in content

    cfg_path = tmp_path / "cfg.yaml"
    save_config(cfg, cfg_path)
    monkeypatch.setattr("sys.stdin", io.StringIO("CC(=O)Oc1ccccc1C(=O)O\nINVALID\n"))
    exit_code = main(["reinvent-score", "--config", str(cfg_path)])
    assert exit_code == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload["version"] == 1
    preds = payload["payload"]["predictions"]
    assert len(preds) == 2
    assert preds[0] > 0.3
    assert preds[1] == pytest.approx(0.0)


def test_end_to_end_lbdd_pipeline_and_cli_run(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ref_sdf = _make_ref_sdf(tmp_path / "actives.sdf")
    out_dir = tmp_path / "run_out"
    cfg = PipelineConfig(
        project_name="e2e_lbdd",
        output_dir=out_dir,
        mode=DesignMode.LBDD,
        device="cpu",
        generator={
            "engine": "genetic_brics",
            "batch_size": 8,
            "n_steps": 3,
            "scaffold_memory_limit": 3,
        },
        lbdd={"reference_ligands_path": ref_sdf},
        scoring=[
            {"name": "roshambo", "weight": 0.4},
            {"name": "scaffold_novelty", "weight": 0.3},
            {"name": "qed", "weight": 0.3},
        ],
    )
    summary = PipelineRunner(cfg).run()
    assert summary.total_generated > 0
    assert summary.valid_count == summary.total_generated
    assert summary.unique_count > 0
    assert (out_dir / "generated_molecules.csv").is_file()
    assert (out_dir / "run_summary.json").is_file()

    cfg_path = tmp_path / "e2e.yaml"
    save_config(cfg, cfg_path)
    assert main(["run", str(cfg_path)]) == 0
    assert "[DONE] 'e2e_lbdd'" in capsys.readouterr().out

    smi_path = tmp_path / "test.smi"
    smi_path.write_text("CC(=O)Oc1ccccc1C(=O)O\nCCO\n", encoding="utf-8")
    score_csv = tmp_path / "scored.csv"
    assert (
        main(
            [
                "score",
                str(smi_path),
                "--config",
                str(cfg_path),
                "--out",
                str(score_csv),
            ]
        )
        == 0
    )
    assert score_csv.is_file()
