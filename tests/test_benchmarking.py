import subprocess
from pathlib import Path

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from opendenovo.benchmarking import (
    BenchmarkRow,
    BenchmarkRunner,
    compute_novel_scaffolds,
    export_manuscript_latex_table,
    export_manuscript_markdown_table,
    generate_benchmark_figures,
    load_benchmark_suite,
    load_reference_scaffolds,
)
from opendenovo.cli import main
from opendenovo.config import DesignMode, PipelineConfig, save_config


def _write_ref_files(target_dir: Path, smiles_list: list[str]) -> tuple[Path, Path]:
    target_dir.mkdir(parents=True, exist_ok=True)
    smi_path = target_dir / "known_actives.smi"
    smi_path.write_text("\n".join(smiles_list) + "\n", encoding="utf-8")

    sdf_path = target_dir / "known_actives.sdf"
    writer = Chem.SDWriter(str(sdf_path))
    for smi in smiles_list:
        mol = Chem.AddHs(Chem.MolFromSmiles(smi))
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        AllChem.EmbedMolecule(mol, params)
        writer.write(mol)
    writer.close()
    return smi_path, sdf_path


def test_novel_scaffolds_against_reference(tmp_path: Path) -> None:
    smi_path, _ = _write_ref_files(tmp_path, ["CC(C)Cc1ccc(C(C)C(=O)O)cc1"])
    ref_scafs = load_reference_scaffolds(smi_path)
    assert "c1ccccc1" in ref_scafs

    uniq, novel, rate = compute_novel_scaffolds(
        ["Cc1ccccc1", "c1ccc2ccccc2c1", "c1ccncc1"],
        ref_scafs,
    )
    assert uniq == 3
    assert novel == 2
    assert rate == pytest.approx(2 / 3, abs=1e-3)


def test_tables_and_figures_generation(tmp_path: Path) -> None:
    rows = [
        BenchmarkRow(
            target="parp1",
            mode="sbdd",
            generator_engine="reinvent4",
            seed=42,
            total_generated=100,
            valid_count=98,
            unique_count=90,
            validity=0.98,
            uniqueness=0.918,
            internal_diversity=0.81,
            unique_scaffolds=42,
            novel_scaffolds=38,
            novel_scaffold_rate=0.905,
            stage1_passed_count=72,
            stage1_pass_rate=0.80,
            pareto_front1_count=9,
            mean_qed=0.69,
            mean_sa_score=2.85,
            best_composite_score=0.89,
            mean_top10_score=0.84,
            best_unidock_affinity=-10.9,
            mean_unidock_affinity=-9.2,
            mean_gnina_affinity=-9.4,
            mean_gnina_cnn_score=0.76,
            aizynth_solved_rate=0.72,
            generation_seconds=45.0,
            triage_seconds=12.0,
            total_runtime_seconds=57.0,
            molecules_per_second=1.75,
        ),
        BenchmarkRow(
            target="parp1",
            mode="sbdd",
            generator_engine="reinvent4",
            seed=137,
            total_generated=100,
            valid_count=96,
            unique_count=88,
            validity=0.96,
            uniqueness=0.917,
            internal_diversity=0.79,
            unique_scaffolds=40,
            novel_scaffolds=36,
            novel_scaffold_rate=0.90,
            stage1_passed_count=70,
            stage1_pass_rate=0.795,
            pareto_front1_count=8,
            mean_qed=0.67,
            mean_sa_score=2.95,
            best_composite_score=0.87,
            mean_top10_score=0.82,
            best_unidock_affinity=-10.5,
            mean_unidock_affinity=-9.0,
            mean_gnina_affinity=-9.1,
            mean_gnina_cnn_score=0.74,
            aizynth_solved_rate=0.68,
            generation_seconds=47.0,
            triage_seconds=13.0,
            total_runtime_seconds=60.0,
            molecules_per_second=1.67,
        ),
        BenchmarkRow(
            target="parp1",
            mode="hybrid",
            generator_engine="reinvent4",
            seed=42,
            total_generated=100,
            valid_count=99,
            unique_count=94,
            validity=0.99,
            uniqueness=0.949,
            internal_diversity=0.85,
            unique_scaffolds=50,
            novel_scaffolds=48,
            novel_scaffold_rate=0.96,
            stage1_passed_count=84,
            stage1_pass_rate=0.894,
            pareto_front1_count=12,
            mean_qed=0.76,
            mean_sa_score=2.45,
            best_composite_score=0.93,
            mean_top10_score=0.89,
            best_unidock_affinity=-11.2,
            mean_unidock_affinity=-9.7,
            mean_gnina_affinity=-9.8,
            mean_gnina_cnn_score=0.82,
            aizynth_solved_rate=0.84,
            generation_seconds=52.0,
            triage_seconds=14.0,
            total_runtime_seconds=66.0,
            molecules_per_second=1.52,
        ),
    ]

    md_path = export_manuscript_markdown_table(rows, tmp_path / "table.md")
    tex_path = export_manuscript_latex_table(rows, tmp_path / "table.tex")
    md_text = md_path.read_text(encoding="utf-8")
    tex_text = tex_path.read_text(encoding="utf-8")

    assert "PARP1" in md_text
    assert "±" in md_text
    assert "HYBRID" in md_text
    assert r"\toprule" in tex_text
    assert r"\pm" in tex_text

    figs = generate_benchmark_figures(rows, tmp_path / "figs")
    assert len(figs) == 8
    for fig_path in figs:
        assert fig_path.is_file()
        assert fig_path.stat().st_size > 1000


def test_benchmark_runner_and_cli_sbdd_lbdd_hybrid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    target_dir = tmp_path / "targets" / "parp1"
    smi_path, sdf_path = _write_ref_files(
        target_dir,
        [
            "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
            "COc1ccc2cc(C(C)C(=O)O)ccc2c1",
        ],
    )
    receptor = target_dir / "receptor.pdbqt"
    receptor.write_text("ATOM      1  CA  ALA A   1       0.0   0.0   0.0\n")

    monkeypatch.setattr(
        "opendenovo.scoring.sbdd.shutil.which", lambda exe: f"/usr/bin/{exe}"
    )

    def fake_unidock(self, cmd_args: list[str]) -> subprocess.CompletedProcess[str]:
        del self
        out_dir = Path(cmd_args[cmd_args.index("--dir") + 1])
        idx_file = Path(cmd_args[cmd_args.index("--ligand_index") + 1])
        for i, raw_p in enumerate(idx_file.read_text(encoding="utf-8").splitlines()):
            if not raw_p.strip():
                continue
            stem = Path(raw_p.strip()).stem
            energy = -9.5 - 0.1 * (i % 4)
            (out_dir / f"{stem}_out.pdbqt").write_text(
                f"REMARK VINA RESULT: {energy:.2f} 0.0 0.0\n",
                encoding="utf-8",
            )
        return subprocess.CompletedProcess(cmd_args, 0, stdout="", stderr="")

    monkeypatch.setattr(
        "opendenovo.scoring.sbdd.UniDockScorer._run_unidock", fake_unidock
    )

    sbdd_cfg = PipelineConfig(
        project_name="parp1_sbdd",
        mode=DesignMode.SBDD,
        device="cpu",
        generator={"engine": "genetic_brics", "batch_size": 6, "n_steps": 2},
        sbdd={"receptor_path": receptor.name, "box_center": (0.0, 0.0, 0.0)},
        scoring=[
            {
                "name": "unidock",
                "weight": 0.7,
                "transform": "reverse_sigmoid",
                "low": -12.0,
                "high": -6.0,
                "params": {"ligand_format": "sdf"},
            },
            {"name": "qed", "weight": 0.3},
        ],
    )
    lbdd_cfg = PipelineConfig(
        project_name="parp1_lbdd",
        mode=DesignMode.LBDD,
        device="cpu",
        generator={"engine": "genetic_brics", "batch_size": 6, "n_steps": 2},
        lbdd={"reference_ligands_path": sdf_path.name},
        scoring=[
            {"name": "roshambo", "weight": 0.5},
            {"name": "scaffold_novelty", "weight": 0.3},
            {"name": "qed", "weight": 0.2},
        ],
    )
    hybrid_cfg = PipelineConfig(
        project_name="parp1_hybrid",
        mode=DesignMode.HYBRID,
        device="cpu",
        generator={"engine": "genetic_brics", "batch_size": 6, "n_steps": 2},
        sbdd={"receptor_path": receptor.name, "box_center": (0.0, 0.0, 0.0)},
        lbdd={"reference_ligands_path": sdf_path.name},
        scoring=[
            {
                "name": "unidock",
                "weight": 0.4,
                "transform": "reverse_sigmoid",
                "low": -12.0,
                "high": -6.0,
                "params": {"ligand_format": "sdf"},
            },
            {"name": "roshambo", "weight": 0.3},
            {"name": "qed", "weight": 0.3},
        ],
    )
    save_config(sbdd_cfg, target_dir / "sbdd.yaml")
    save_config(lbdd_cfg, target_dir / "lbdd.yaml")
    save_config(hybrid_cfg, target_dir / "hybrid.yaml")

    suite_yaml = tmp_path / "suite.yaml"
    suite_yaml.write_text(
        f"""suite_name: unit_test_suite
output_dir: out_bench
seeds: [42]
run_triage: true
generate_figures: true
targets:
  - name: parp1
    reference_actives_path: targets/parp1/{smi_path.name}
    modes:
      sbdd: targets/parp1/sbdd.yaml
      lbdd: targets/parp1/lbdd.yaml
      hybrid: targets/parp1/hybrid.yaml
""",
        encoding="utf-8",
    )

    suite = load_benchmark_suite(suite_yaml)
    res = BenchmarkRunner(suite, base_dir=tmp_path).run()
    assert res["num_runs"] == 3
    by_mode = {r.mode: r for r in res["rows"]}
    assert by_mode["sbdd"].mean_unidock_affinity is not None
    assert by_mode["sbdd"].mean_unidock_affinity < -9.0
    assert by_mode["hybrid"].mean_unidock_affinity is not None
    assert Path(res["markdown_table_path"]).is_file()
    assert Path(res["latex_table_path"]).is_file()
    assert len(res["figure_paths"]) == 8

    cli_out = tmp_path / "cli_bench_out"
    exit_code = main(["benchmark", str(suite_yaml), "--out-dir", str(cli_out)])
    assert exit_code == 0
    assert "[BENCHMARK] 'unit_test_suite'" in capsys.readouterr().out
    assert (cli_out / "manuscript_table.tex").is_file()
