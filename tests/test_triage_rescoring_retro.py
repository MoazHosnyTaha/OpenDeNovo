import gzip
import json
import subprocess
from pathlib import Path

import pytest
from rdkit import Chem

from opendenovo.config import SBDDConfig, TriageConfig
from opendenovo.triage.filters import TriagedMolecule
from opendenovo.triage.rescoring import (
    GninaRescorer,
    PlipInteractionFilter,
    parse_gnina_sdf,
    parse_plip_xml,
)
from opendenovo.triage.retrosynthesis import (
    AiZynthFinderRunner,
    parse_aizynth_output,
)


def _sample_record(smiles: str, score: float = 0.85) -> TriagedMolecule:
    return TriagedMolecule(
        smiles=smiles,
        canonical_smiles=Chem.MolToSmiles(Chem.MolFromSmiles(smiles), canonical=True),
        scaffold="c1ccccc1",
        raw_score=score,
        qed=0.75,
        sa_score=2.1,
        passed_stage1=True,
        passed_all=True,
    )


def test_gnina_rescorer_mocked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    receptor = tmp_path / "rec.pdb"
    receptor.write_text("ATOM      1  CA  MET A 109       0.0   0.0   0.0\n")
    sbdd_cfg = SBDDConfig(receptor_path=receptor, box_center=(0.0, 0.0, 0.0))
    triage_cfg = TriageConfig(
        run_gnina=True,
        gnina_mode="score_only",
        gnina_min_cnn_score=0.6,
    )
    rescorer = GninaRescorer(sbdd_cfg, triage_cfg)

    monkeypatch.setattr(
        "opendenovo.triage.rescoring.shutil.which", lambda exe: f"/usr/bin/{exe}"
    )

    scores_seq = [(-9.4, 0.82, 7.3), (-6.1, 0.35, 4.9)]
    call_idx = {"i": 0}

    def fake_gnina(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        out_sdf = Path(cmd[cmd.index("-o") + 1])
        aff, cnn_s, cnn_a = scores_seq[call_idx["i"]]
        call_idx["i"] += 1
        mol = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")
        mol.SetProp("minimizedAffinity", str(aff))
        mol.SetProp("CNNscore", str(cnn_s))
        mol.SetProp("CNNaffinity", str(cnn_a))
        writer = Chem.SDWriter(str(out_sdf))
        writer.write(mol)
        writer.close()
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(rescorer, "_run_gnina", fake_gnina)

    r1 = _sample_record("CC(=O)Oc1ccccc1C(=O)O")
    r2 = _sample_record("CC(C)Cc1ccc(C(C)C(=O)O)cc1")
    poses_out = tmp_path / "gnina_poses"
    rescorer.rescore([r1, r2], output_poses_dir=poses_out)

    assert r1.gnina_affinity == pytest.approx(-9.4)
    assert r1.gnina_cnn_score == pytest.approx(0.82)
    assert r1.passed_gnina is True
    assert r1.passed_all is True
    assert r1.pose_path is not None

    assert r2.passed_gnina is False
    assert r2.passed_all is False

    aff, cnn_s, cnn_a = parse_gnina_sdf(Path(r1.pose_path))
    assert aff == pytest.approx(-9.4)
    assert cnn_s == pytest.approx(0.82)
    assert cnn_a == pytest.approx(7.3)


def test_plip_xml_parser_and_filter_mocked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    xml_text = """<?xml version='1.0' encoding='UTF-8'?>
    <report>
      <bindingsite id="1">
        <interactions>
          <hydrogen_bonds>
            <hydrogen_bond id="1">
              <resnr>109</resnr><restype>MET</restype>
            </hydrogen_bond>
          </hydrogen_bonds>
          <salt_bridges>
            <salt_bridge id="1">
              <resnr>186</resnr><restype>ASP</restype>
            </salt_bridge>
          </salt_bridges>
        </interactions>
      </bindingsite>
    </report>
    """
    xml_path = tmp_path / "report.xml"
    xml_path.write_text(xml_text, encoding="utf-8")
    parsed = parse_plip_xml(xml_path)
    assert parsed == ["HBond:MET109", "SaltBridge:ASP186"]

    receptor = tmp_path / "rec.pdb"
    pdb_line = (
        "ATOM      1  CA  MET A 109       1.000   2.000   3.000"
        "  1.00 20.00           C\n"
    )
    receptor.write_text(pdb_line, encoding="utf-8")
    pose_sdf = tmp_path / "pose.sdf"
    mol = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")
    writer = Chem.SDWriter(str(pose_sdf))
    writer.write(mol)
    writer.close()

    sbdd_cfg = SBDDConfig(receptor_path=receptor, box_center=(0.0, 0.0, 0.0))
    triage_cfg = TriageConfig(
        run_plip=True,
        required_interactions=["HBond:MET109", "ASP186"],
    )
    plip = PlipInteractionFilter(sbdd_cfg, triage_cfg)
    monkeypatch.setattr(
        "opendenovo.triage.rescoring.shutil.which", lambda exe: f"/usr/bin/{exe}"
    )

    def fake_plip(complex_pdb: Path, out_dir: Path) -> subprocess.CompletedProcess[str]:
        del complex_pdb
        (out_dir / "report.xml").write_text(xml_text, encoding="utf-8")
        return subprocess.CompletedProcess(["plip"], 0, stdout="", stderr="")

    monkeypatch.setattr(plip, "_run_plip", fake_plip)

    rec = _sample_record("CC(=O)Oc1ccccc1C(=O)O")
    rec.pose_path = str(pose_sdf)
    plip.filter_interactions([rec])
    assert rec.passed_plip is True
    assert "HBond:MET109" in rec.plip_interactions


def test_aizynthfinder_runner_and_json_parser(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    az_cfg = tmp_path / "aizynth.yml"
    az_cfg.write_text("stock:\n  zinc: stock.hdf5\n", encoding="utf-8")

    r1 = _sample_record("CC(=O)Oc1ccccc1C(=O)O")
    r2 = _sample_record("CC(C)Cc1ccc(C(C)C(=O)O)cc1")

    triage_cfg = TriageConfig(
        run_retrosynthesis=True,
        aizynth_config_path=az_cfg,
        aizynth_nproc=2,
        aizynth_max_steps=5,
        require_solved_route=True,
    )
    runner = AiZynthFinderRunner(triage_cfg)
    monkeypatch.setattr(
        "opendenovo.triage.retrosynthesis.shutil.which", lambda exe: f"/usr/bin/{exe}"
    )

    def fake_aizynth(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        out_path = Path(cmd[cmd.index("--output") + 1])
        leaf1 = {"type": "mol", "smiles": "O=C(O)c1ccccc1O", "in_stock": True}
        leaf2 = {"type": "mol", "smiles": "CC(=O)OC(C)=O", "in_stock": True}
        payload = [
            {
                "target": r1.canonical_smiles,
                "is_solved": True,
                "number_of_steps": 2,
                "top_score": 0.94,
                "trees": [
                    {
                        "type": "mol",
                        "smiles": r1.canonical_smiles,
                        "in_stock": False,
                        "children": [leaf1, leaf2],
                    }
                ],
            },
            {
                "target": r2.canonical_smiles,
                "is_solved": False,
                "number_of_steps": 7,
                "top_score": 0.25,
                "trees": [],
            },
        ]
        with gzip.open(out_path, "wt", encoding="utf-8") as handle:
            json.dump(payload, handle)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(runner, "_run_aizynth", fake_aizynth)
    solved_rate = runner.evaluate([r1, r2])

    assert solved_rate == pytest.approx(0.5)
    assert r1.retro_solved is True
    assert r1.retro_steps == 2
    assert len(r1.retro_precursors_in_stock) == 2
    assert r1.passed_all is True

    assert r2.retro_solved is False
    assert r2.passed_retro is False
    assert r2.passed_all is False

    csv_file = tmp_path / "az.csv"
    csv_file.write_text(
        "target,is_solved,number_of_steps,top_score,precursors_in_stock\n"
        f"{r1.canonical_smiles},True,2,0.94,O=C(O)c1ccccc1O;CC(=O)OC(C)=O\n",
        encoding="utf-8",
    )
    parsed_csv = parse_aizynth_output(csv_file)
    assert parsed_csv[r1.canonical_smiles]["is_solved"] is True
