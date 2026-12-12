import csv
import json
from pathlib import Path

import pytest
from rdkit import Chem

from opendenovo.cli import main
from opendenovo.config import DesignMode, PipelineConfig, save_config
from opendenovo.triage import TriageRunner


def _write_generated_csv(path: Path) -> Path:
    rows = [
        {"step": 1, "smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "raw_score": 0.91},
        {"step": 1, "smiles": "COc1ccc2cc(C(C)C(=O)O)ccc2c1", "raw_score": 0.86},
        {"step": 2, "smiles": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "raw_score": 0.78},
        {"step": 2, "smiles": "COc1ccc(C(=O)O)cc1", "raw_score": 0.82},
        {"step": 3, "smiles": "O=C1NC(=S)SC1=Cc1ccccc1", "raw_score": 0.95},
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["step", "smiles", "raw_score"])
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_triage_runner_and_cli_generate_full_report(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    gen_csv = _write_generated_csv(tmp_path / "generated_molecules.csv")
    out_dir = tmp_path / "triage_out"
    cfg = PipelineConfig(
        project_name="phase3_report_test",
        output_dir=tmp_path / "proj",
        mode=DesignMode.LBDD,
        device="cpu",
        lbdd={"reference_ligands_path": tmp_path / "dummy.sdf"},
        scoring=[{"name": "qed", "weight": 1.0}],
    )
    summary, records = TriageRunner(cfg).run(gen_csv, output_dir=out_dir)

    assert summary.unique_input_count == 5
    assert summary.stage1_passed_count == 4
    assert summary.pareto_front1_count >= 1
    assert summary.sdf_exported_count == 4
    assert len(records) == 5

    html_file = out_dir / "triage_report.html"
    sdf_file = out_dir / "triaged_hits.sdf"
    csv_file = out_dir / "triaged_hits.csv"
    json_file = out_dir / "triage_summary.json"

    assert html_file.is_file()
    assert sdf_file.is_file()
    assert csv_file.is_file()
    assert json_file.is_file()

    html_text = html_file.read_text(encoding="utf-8")
    assert "OpenDeNovo Automated Triage Dashboard" in html_text
    assert "<svg" in html_text
    assert "Chemical Space (ECFP4 PCA)" in html_text
    assert "Multi-Objective Pareto Front" in html_text

    sup = Chem.SDMolSupplier(str(sdf_file), removeHs=False)
    mols = [m for m in sup if m is not None]
    assert len(mols) == 4
    assert mols[0].HasProp("SA_Score")
    assert mols[0].HasProp("Pareto_Rank")

    loaded_json = json.loads(json_file.read_text(encoding="utf-8"))
    assert loaded_json["project_name"] == "phase3_report_test"

    cfg_path = tmp_path / "cfg.yaml"
    save_config(cfg, cfg_path)
    cli_out = tmp_path / "cli_triage_out"
    exit_code = main(
        [
            "triage",
            str(gen_csv),
            "--config",
            str(cfg_path),
            "--out-dir",
            str(cli_out),
        ]
    )
    assert exit_code == 0
    assert "[TRIAGE] 'phase3_report_test'" in capsys.readouterr().out
    assert (cli_out / "triage_report.html").is_file()
