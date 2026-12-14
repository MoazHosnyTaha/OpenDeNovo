"""Publication figures built from a finished run."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Any

import pytest

from opendenovo.config import DesignMode, PipelineConfig
from opendenovo.service import run_config
from opendenovo.service.figures import (
    FigureUnavailable,
    export_all,
    figure_catalogue,
    figure_spec,
    load_run_data,
    make_figure,
    render_png,
    save_figure,
)


@pytest.fixture(scope="module")
def run_folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("figs")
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
            "project_name": "figs",
            "device": "cpu",
            "n_jobs": 1,
            "random_seed": 3,
            "lbdd": {"reference_ligands_path": refs, "shape_engine": "rdkit_shape"},
            "scoring": [
                {"name": "rdkit_shape", "weight": 1.0},
                {"name": "qed", "weight": 1.0},
            ],
            "generator": {"engine": "genetic_brics", "batch_size": 24, "n_steps": 5},
            "triage": {"top_k_report": 10, "min_qed": 0.0, "max_sa_score": 10.0},
        }
    )
    run_config(cfg)
    return root / "run"


def _with_docking(folder: Path, dest: Path) -> Path:
    """A copy of the run's hits table with docking energies and a re-dock reference."""
    import shutil

    shutil.copytree(folder, dest)
    path = dest / "triage" / "triaged_hits.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fields = list(reader.fieldnames or [])
    rng = random.Random(1)
    for i, row in enumerate(rows):
        row["docking_affinity"] = f"{-6 - rng.random() * 4:.2f}"
        row["pareto_rank"] = "1" if i % 5 == 0 else "2"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    manifest = dest / "campaign.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    data["decisions"] = [
        {
            "name": "score",
            "value": "x",
            "reason": "Calibrated on co-crystal re-dock (-8.4 kcal/mol).",
        }
    ]
    manifest.write_text(json.dumps(data), encoding="utf-8")
    return dest


def test_run_data_is_read_from_the_folder(run_folder: Path) -> None:
    data = load_run_data(run_folder)
    assert data.name == "figs" and data.mode == "lbdd"
    assert len(data.molecules) >= 50
    assert {m["step"] for m in data.molecules} == {1, 2, 3, 4, 5}
    assert len(data.actives) == 3 and data.hits
    assert data.redock is None and data.docked() == []


def test_catalogue_explains_why_docking_figures_are_missing(run_folder: Path) -> None:
    data = load_run_data(run_folder)
    status = {spec.id: why for spec, why in figure_catalogue(data)}
    assert "docking" in (status["docking_distribution"] or "")
    assert "docking" in (status["docking_vs_properties"] or "")
    for fig_id in ("score_progression", "funnel", "property_distributions"):
        assert status[fig_id] is None, fig_id
    with pytest.raises(FigureUnavailable):
        make_figure("docking_distribution", data)
    with pytest.raises(KeyError):
        make_figure("nope", data)


def test_every_figure_is_made_when_the_run_has_docking(
    run_folder: Path, tmp_path: Path
) -> None:
    folder = _with_docking(run_folder, tmp_path / "docked")
    data = load_run_data(folder)
    assert data.redock == -8.4 and len(data.docked()) == len(data.hits)
    catalogue = figure_catalogue(data)
    assert len(catalogue) == 12
    missing = [s.id for s, why in catalogue if why is not None]
    assert missing == ["interaction_frequency"]  # Needs saved poses and a protein.
    for spec, why in catalogue:
        if why is not None:
            continue
        fig = make_figure(spec.id, data)
        png = render_png(fig, dpi=60)
        assert png.startswith(b"\x89PNG"), spec.id
        assert spec.title and spec.caption and figure_spec(spec.id) is spec


def test_saving_in_every_format_and_resolution(
    run_folder: Path, tmp_path: Path
) -> None:
    data = load_run_data(_with_docking(run_folder, tmp_path / "d"))
    fig = make_figure("docking_distribution", data)
    sizes = {}
    for dpi in (100, 300):
        path = save_figure(fig, tmp_path / f"f{dpi}.png", dpi=dpi)
        sizes[dpi] = path.stat().st_size
    assert sizes[300] > sizes[100]
    assert b"<svg" in save_figure(fig, tmp_path / "f.svg").read_bytes()[:400]
    assert save_figure(fig, tmp_path / "f.pdf").read_bytes().startswith(b"%PDF")
    with pytest.raises(ValueError):
        save_figure(fig, tmp_path / "f.gif")


def test_text_stays_editable_in_vector_files(run_folder: Path, tmp_path: Path) -> None:
    data = load_run_data(_with_docking(run_folder, tmp_path / "d"))
    svg = save_figure(make_figure("funnel", data), tmp_path / "funnel.svg").read_text()
    assert "Final hits" in svg  # Real text, not outlines.


def test_export_all_writes_only_the_figures_the_run_supports(
    run_folder: Path, tmp_path: Path
) -> None:
    plain = export_all(load_run_data(run_folder), tmp_path / "plain", "png", 80)
    names = {p.stem for p in plain}
    assert "funnel" in names and "docking_distribution" not in names
    full = export_all(
        load_run_data(_with_docking(run_folder, tmp_path / "d")),
        tmp_path / "all",
        "pdf",
        80,
    )
    assert len(full) == 11 and all(p.suffix == ".pdf" for p in full)


def test_an_empty_folder_gives_no_figures(tmp_path: Path) -> None:
    data = load_run_data(tmp_path)
    assert data.molecules == [] and data.hits == []
    assert all(why for _spec, why in figure_catalogue(data))
    assert export_all(data, tmp_path / "out") == []


def _unused(_: Any) -> None:  # Keep imports honest for type checkers.
    return None
