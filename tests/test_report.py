"""The Word report: text comes from the run, references only for tools used."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("docx")

from docx import Document  # noqa: E402

from opendenovo.config import DesignMode, PipelineConfig  # noqa: E402
from opendenovo.service import run_config  # noqa: E402
from opendenovo.service.figures import RunData  # noqa: E402
from opendenovo.service.report import (  # noqa: E402
    REFERENCES,
    Citations,
    ReportOptions,
    build_report,
    write_parts,
)


@pytest.fixture(scope="module")
def run_folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("report")
    refs = root / "refs.smi"
    refs.write_text(
        "CC(=O)Oc1ccccc1C(=O)O aspirin\nCC(C)Cc1ccc(C(C)C(=O)O)cc1 ibuprofen\n"
        "COc1ccc2cc(ccc2c1)C(C)C(=O)O naproxen\n",
        encoding="utf-8",
    )
    cfg = PipelineConfig.model_validate(
        {
            "output_dir": root / "run",
            "mode": DesignMode.LBDD,
            "project_name": "COX demo",
            "device": "cpu",
            "n_jobs": 1,
            "random_seed": 11,
            "lbdd": {"reference_ligands_path": refs, "shape_engine": "rdkit_shape"},
            "scoring": [
                {"name": "rdkit_shape", "weight": 1.0},
                {"name": "qed", "weight": 0.5},
            ],
            "generator": {"engine": "genetic_brics", "batch_size": 24, "n_steps": 5},
            "triage": {"top_k_report": 10, "min_qed": 0.0, "max_sa_score": 10.0},
        }
    )
    run_config(cfg)
    return root / "run"


def _text(path: Path) -> str:
    doc = Document(str(path))
    return "\n".join(p.text for p in doc.paragraphs)


def test_report_has_every_section_figures_and_tables(
    run_folder: Path, tmp_path: Path
) -> None:
    steps: list[str] = []
    out = build_report(
        run_folder,
        tmp_path / "r" / "report.docx",
        ReportOptions(author="A. Chemist", dpi=80, top_hits=5),
        progress=steps.append,
    )
    assert out.is_file() and out.stat().st_size > 20_000
    doc = Document(str(out))
    headings = [p.text for p in doc.paragraphs if p.style.name.startswith("Heading")]
    for expected in (
        "Summary",
        "1. Introduction",
        "2. Methods",
        "3. Results",
        "4. Limitations",
        "5. Reproducibility",
        "References",
        "Appendix: configuration",
    ):
        assert expected in headings, expected
    assert doc.core_properties.author == "A. Chemist"
    text = _text(out)
    assert "COX demo" in text and "genetic algorithm" in text and "Figure 1." in text
    assert len(doc.inline_shapes) >= 4  # Figures plus the structure images.
    assert len(doc.tables) >= 2  # Hits and versions.
    assert steps and steps[-1] == "Saving"


def test_methods_describe_what_was_run_and_cite_only_what_was_used(
    run_folder: Path,
) -> None:
    from opendenovo.service.figures import load_run_data
    from opendenovo.service.report import _load_config

    data = load_run_data(run_folder)
    cite = Citations()
    parts = write_parts(_load_config(run_folder), data, cite)
    methods = " ".join(" ".join(p) for _, p in parts.methods)
    assert (
        "5 generations with 24 molecules" in methods and "qed (weight 0.5)" in methods
    )
    used = set(cite.order)
    assert {"brics", "rdkit", "qed", "murcko", "lipinski", "pains", "brenk"} <= used
    # Nothing is cited for tools that were not part of this run.
    assert not used & {"vina", "unidock", "gnina", "plip", "aizynth", "reinvent4"}
    numbers = {int(n) for n, _ in cite.entries()}
    assert numbers == set(range(1, len(used) + 1))


def test_docking_run_methods_report_the_real_settings() -> None:
    config = {
        "project_name": "x",
        "mode": "sbdd",
        "random_seed": 3,
        "generator": {
            "engine": "reinvent4",
            "n_steps": 300,
            "batch_size": 64,
            "learning_rate": 0.0001,
        },
        "sbdd": {
            "docking_engine": "unidock",
            "scoring_function": "vina",
            "search_mode": "balance",
            "exhaustiveness": 8,
            "num_modes": 3,
            "box_center": [1.0, 2.0, 3.0],
            "box_size": [20, 20, 20],
        },
        "scoring": [{"name": "unidock", "weight": 1.0}],
        "triage": {
            "run_gnina": True,
            "top_k_rescore": 50,
            "gnina_mode": "score_only",
            "gnina_min_cnn_score": 0.5,
            "min_qed": 0.35,
            "max_sa_score": 4.5,
            "lipinski_max_violations": 1,
            "filter_pains": True,
        },
    }
    data = RunData(
        folder=Path("."),
        summary={"pdb_id": "1AQ1"},
        redock=-10.4,
        hits=[{"canonical_smiles": "CCO", "docking_affinity": -9.0, "raw_score": 0.8}],
    )
    cite = Citations()
    parts = write_parts(config, data, cite)
    text = " ".join(" ".join(p) for _, p in parts.methods)
    assert "entry 1AQ1" in text and "(1.0, 2.0, 3.0)" in text
    assert "300 steps with 64 molecules" in text and "exhaustiveness 8" in text
    assert "-10.4" in text and "GNINA" in text
    assert {"reinvent4", "unidock", "vina", "gnina", "pdb"} <= set(cite.order)
    assert any("kcal/mol" in s and "-10.4" in s for s in parts.summary)
    assert "aizynth" not in cite.order and any(
        "Retrosynthetic" in s for s in parts.limitations
    )


def test_citations_are_numbered_in_order_of_first_use() -> None:
    cite = Citations()
    assert cite("qed") == "[1]"
    assert cite("rdkit", "qed") == "[1, 2]"
    assert cite("rdkit") == "[2]"
    with pytest.raises(KeyError):
        cite("made-up")
    assert [n for n, _ in cite.entries()] == [1, 2]
    assert all(len(text) > 20 for text in REFERENCES.values())


def test_a_folder_without_results_is_refused(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        build_report(tmp_path, tmp_path / "x.docx")


def test_options_choose_figures_and_leave_out_the_configuration(
    run_folder: Path, tmp_path: Path
) -> None:
    out = build_report(
        run_folder,
        tmp_path / "small.docx",
        ReportOptions(
            figure_ids=["funnel"], dpi=60, include_config=False, notes="Checked by A."
        ),
    )
    text = _text(out)
    assert "Figure 1." in text and "Figure 2." not in text
    assert "Appendix: configuration" not in text and "Checked by A." in text
