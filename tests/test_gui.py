"""Desktop app: run headless (offscreen Qt) against the real service layer."""

from __future__ import annotations

import os
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("PySide6.QtWidgets")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from opendenovo.gui import editors  # noqa: E402
from opendenovo.gui.app import MainWindow  # noqa: E402
from opendenovo.gui.forms import SectionForm  # noqa: E402
from opendenovo.gui.jobs import JobRunner  # noqa: E402
from opendenovo.gui.model import ConfigModel  # noqa: E402
from opendenovo.gui.results_page import ResultsPage, svg_icon  # noqa: E402
from opendenovo.gui.run_page import RunPage, blocking_problems  # noqa: E402
from opendenovo.gui.scoring import ScoringPage  # noqa: E402
from opendenovo.gui.target_page import TargetPage  # noqa: E402
from opendenovo.reporting.html import export_triaged_csv  # noqa: E402
from opendenovo.service import (  # noqa: E402
    SuggestResult,
    config_form_schema,
    default_config,
)
from opendenovo.triage.filters import TriagedMolecule  # noqa: E402


@pytest.fixture(scope="session")
def app() -> Iterator[QApplication]:
    instance = QApplication.instance() or QApplication([])
    yield instance  # type: ignore[misc]


def _wait(app: QApplication, predicate: Any, timeout: float = 120.0) -> None:
    end = time.time() + timeout
    while not predicate():
        app.processEvents()
        if time.time() > end:
            raise AssertionError("timed out waiting for the GUI")
        time.sleep(0.01)
    app.processEvents()


def _lbdd(tmp_path: Path) -> dict[str, Any]:
    refs = tmp_path / "refs.smi"
    refs.write_text("CC(=O)Oc1ccccc1C(=O)O aspirin\nCC(C)Cc1ccc(C(C)C(=O)O)cc1 ibu\n")
    data = default_config("lbdd")
    data.update(
        project_name="gui", output_dir=str(tmp_path / "run"), device="cpu", n_jobs=1
    )
    data["lbdd"].update(reference_ligands_path=str(refs), shape_engine="rdkit_shape")
    data["generator"].update(engine="genetic_brics", batch_size=6, n_steps=3)
    data["scoring"] = [
        {"name": "rdkit_shape", "weight": 1.0},
        {"name": "qed", "weight": 1.0},
    ]
    data["triage"]["top_k_report"] = 5
    return data


def _section(model: ConfigModel, sid: str) -> SectionForm:
    section = next(s for s in config_form_schema()["sections"] if s["id"] == sid)
    return SectionForm(model, section)


# ------------------------------------------------------------------------ model
def test_model_paths_validation_and_mode_switch(app: QApplication) -> None:
    model = ConfigModel()
    seen: list[str] = []
    model.changed.connect(seen.append)
    assert model.mode == "hybrid" and "sbdd" in model.data and "lbdd" in model.data
    model.set("generator.batch_size", 32)
    assert model.get("generator.batch_size") == 32 and model.dirty
    assert seen[-1] == "generator.batch_size"
    model.set("generator.batch_size", 32)  # No-op: no signal.
    assert seen.count("generator.batch_size") == 1

    model.set("generator.n_steps", 0)
    assert not model.report.ok
    assert any(p.path == "generator.n_steps" for p in model.report.errors)
    model.set("generator.n_steps", 10)
    assert model.report.ok

    model.set("mode", "lbdd")
    assert model.mode == "lbdd" and "sbdd" not in model.data
    assert [c["name"] for c in model.get("scoring")].count("rdkit_shape") == 1
    model.set_mode("sbdd")
    assert "lbdd" not in model.data and model.report.ok
    assert model.get("scoring")[0]["name"] == "unidock"
    assert model.get("nope.deep", "dflt") == "dflt"


def test_model_remembers_parked_sections_and_roundtrips_files(
    app: QApplication, tmp_path: Path
) -> None:
    model = ConfigModel()
    model.set("lbdd.reference_ligands_path", "refs.smi")
    model.set_mode("sbdd")
    model.set_mode("hybrid")
    assert model.get("lbdd.reference_ligands_path") == "refs.smi"

    path = model.save_file(tmp_path / "sub" / "c.yaml")
    assert path.is_file() and not model.dirty
    other = ConfigModel()
    other.load_file(path)
    assert other.data == model.data and other.path == path
    (tmp_path / "bad.yaml").write_text("- a list\n")
    with pytest.raises(ValueError):
        other.load_file(tmp_path / "bad.yaml")
    with pytest.raises(ValueError):
        ConfigModel().save_file()


# ---------------------------------------------------------------------- editors
def test_every_field_kind_in_the_schema_gets_an_editor_that_round_trips(
    app: QApplication,
) -> None:
    for section in config_form_schema()["sections"]:
        for field in section["fields"]:
            editor = editors.build_editor(field)
            value = field["default"]
            if value is None and not field["nullable"]:
                value = {"tuple": [1.0] * field.get("length", 3)}.get(field["kind"])
            if (
                field["kind"] in ("choice", "bool", "int", "float")
                and value is not None
            ):
                editor.setValue(value)
                assert editor.value() == value, field["path"]
    box = editors.build_editor(
        {"kind": "tuple", "item_kind": "float", "length": 3, "unit": "Å"}
    )
    box.setValue([1.5, -2, 3])
    assert box.value() == [1.5, -2.0, 3.0]
    names = editors.build_editor({"kind": "list"})
    names.setValue(["a", "b"])
    assert names.value() == ["a", "b"]


def test_nullable_and_json_editors(app: QApplication) -> None:
    nullable = editors.build_editor(
        {"kind": "int", "nullable": True, "min": 1, "max": 9, "default": None}
    )
    assert nullable.value() is None
    nullable.setValue(4)
    assert nullable.value() == 4
    nullable.setValue(None)
    assert nullable.value() is None
    js = editors.JsonEditor()
    got: list[int] = []
    js.valueChanged.connect(lambda: got.append(1))
    js.edit.setText('{"a": 1}')
    js.edit.editingFinished.emit()
    assert js.value() == {"a": 1} and got == [1]
    js.edit.setText("{oops")
    js.edit.editingFinished.emit()
    assert "JSON" in js.problemText() and js.value() == {"a": 1}


# ------------------------------------------------------------------------ forms
def test_form_edits_flow_to_the_model_and_back(app: QApplication) -> None:
    model = ConfigModel()
    form = _section(model, "generator")
    label, steps, field = form.rows["generator.n_steps"]
    assert steps.value() == model.get("generator.n_steps")
    steps.spin.setValue(77)
    assert model.get("generator.n_steps") == 77
    model.set("generator.n_steps", 12)  # Programmatic change shows in the widget.
    assert steps.value() == 12
    model.load(
        {**model.snapshot(), "generator": {**model.get("generator"), "n_steps": 5}}
    )
    assert steps.value() == 5


def test_form_shows_validation_errors_next_to_the_field(app: QApplication) -> None:
    model = ConfigModel()
    prep = _section(model, "prep")
    model.set("prep.ph_min", 9.0)
    model.set("prep.ph_max", 5.0)
    problems = [e.problemText() for _, e, _ in prep.rows.values()]
    assert any("ph_min" in p or "less" in p for p in problems) or not model.report.ok
    model.set("generator.n_steps", 0)
    gen = _section(model, "generator")
    assert gen.rows["generator.n_steps"][1].problemText()
    model.set("generator.n_steps", 5)
    assert not gen.rows["generator.n_steps"][1].problemText()


def test_form_hides_advanced_and_disables_irrelevant_fields(app: QApplication) -> None:
    model = ConfigModel()
    form = _section(model, "generator")
    form.show()
    mutation = form.rows["generator.mutation_rate"]
    assert mutation[1].isHidden()
    form.set_show_advanced(True)
    assert not mutation[1].isHidden()
    model.set("generator.engine", "genetic_brics")
    assert mutation[1].isEnabled()
    prior = form.rows["generator.prior_model"]
    assert not prior[1].isEnabled()  # REINVENT-only.
    model.set("generator.engine", "reinvent4")
    assert prior[1].isEnabled() and not mutation[1].isEnabled()


# ---------------------------------------------------------------------- scoring
def test_scoring_page_adds_removes_and_reports_errors(app: QApplication) -> None:
    model = ConfigModel(default_config("lbdd"))
    page = ScoringPage(model)
    n = len(model.get("scoring"))
    assert len(page._rows) == n
    page._add_clicked()
    assert len(model.get("scoring")) == n + 1
    page._rows[0].weight.spin.setValue(2.5)
    assert model.get("scoring")[0]["weight"] == 2.5
    page._rows[0].transform.combo.setCurrentIndex(
        page._rows[0].transform.combo.findData("sigmoid")
    )
    entry = model.get("scoring")[0]
    assert entry["transform"] == "sigmoid" and "low" in entry
    page._remove(page._rows[-1])
    assert len(model.get("scoring")) == n
    page.aggregation.combo.setCurrentIndex(
        page.aggregation.combo.findData("weighted_sum")
    )
    assert model.get("aggregation") == "weighted_sum"
    page._rows[0].name.setCurrentText("magic")
    assert not model.report.ok
    assert "Unknown scorer" in page._rows[0].note.text()
    model.load(default_config("sbdd"))  # External change rebuilds the rows.
    assert [r.name.currentText() for r in page._rows][0] == "unidock"


# --------------------------------------------------------------------- main app
def test_main_window_navigation_mode_and_title(
    app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    win = MainWindow()
    keys = ["target", "project", "prep", "sbdd", "lbdd", "generator", "triage"]
    assert all(k in win._page_index for k in keys + ["scoring", "run", "results"])
    assert win.nav.count() == 10
    sbdd_item = win.nav.item(win._page_index["sbdd"])
    lbdd_item = win.nav.item(win._page_index["lbdd"])
    assert sbdd_item.flags() & sbdd_item.flags().ItemIsEnabled
    win.mode_box.setCurrentIndex(win.mode_box.findData("lbdd"))
    assert win.model.mode == "lbdd"
    assert not (sbdd_item.flags() & sbdd_item.flags().ItemIsEnabled)
    assert lbdd_item.flags() & lbdd_item.flags().ItemIsEnabled
    assert "*" in win.windowTitle()

    win.model.set("generator.n_steps", 0)
    assert "problem" in win._summary.text()
    assert win.nav.item(win._page_index["generator"]).text().startswith("✖")
    win.model.set("generator.n_steps", 5)
    assert not win.nav.item(win._page_index["generator"]).text().startswith("✖")

    win.show()
    mutation = win.forms["generator"].rows["generator.mutation_rate"][1]
    assert mutation.isHidden()
    win.advanced.setChecked(True)
    assert not mutation.isHidden()

    saved = tmp_path / "c.yaml"
    win.model.save_file(saved)
    other = MainWindow()
    assert other.open_file(saved) and other.model.mode == "lbdd"
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    assert not other.open_file(tmp_path / "nope.yaml")
    win.model.dirty = False
    other.model.dirty = False
    win.close()
    other.close()


# -------------------------------------------------------------------------- run
def test_blocking_problems_names_missing_inputs(
    app: QApplication, tmp_path: Path
) -> None:
    model = ConfigModel(default_config("lbdd"))
    blockers = blocking_problems(model.report)
    assert any("lbdd.reference_ligands_path" in b for b in blockers)
    ready = ConfigModel(_lbdd(tmp_path))
    assert blocking_problems(ready.report) == []


def test_run_page_runs_a_campaign_with_progress_and_finishes(
    app: QApplication, tmp_path: Path
) -> None:
    model = ConfigModel(default_config("lbdd"))
    runner = JobRunner()
    page = RunPage(model, runner)
    assert not page.run_btn.isEnabled()  # Missing reference file.
    page.start()
    assert not runner.busy

    model.load(_lbdd(tmp_path))
    assert page.run_btn.isEnabled() and "Ready" in page.checks.text()
    page.start()
    assert runner.busy and page.stop_btn.isEnabled() and not page.run_btn.isEnabled()
    _wait(app, lambda: not page._running_here)
    assert runner.job.state == "completed"
    assert page.bar.value() == 1000 and "Finished" in page.status.text()
    assert page.report_btn.isEnabled() and not page.stop_btn.isEnabled()
    assert (tmp_path / "run" / "campaign.json").is_file()
    assert "[generation]" in page.log.toPlainText()


def test_run_page_stop_button_cancels(app: QApplication, tmp_path: Path) -> None:
    data = _lbdd(tmp_path)
    data["generator"]["n_steps"] = 400
    model = ConfigModel(data)
    runner = JobRunner()
    page = RunPage(model, runner)
    page.start()
    _wait(app, lambda: page.bar.value() > 0 or not runner.busy)
    page.stop()
    _wait(app, lambda: not page._running_here)
    assert runner.job.state == "cancelled" and "Stopped" in page.status.text()
    assert page.run_btn.isEnabled()


def test_runner_refuses_a_second_job_while_busy(app: QApplication) -> None:
    runner = JobRunner()
    import threading

    gate = threading.Event()
    runner.run(lambda emit, cancel: gate.wait(10))
    with pytest.raises(RuntimeError):
        runner.run(lambda emit, cancel: None)
    gate.set()
    _wait(app, lambda: not runner.busy)


# ----------------------------------------------------------------------- target
def test_target_page_auto_suggest_fills_the_whole_config(
    app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from opendenovo.automation import AutoRequest
    from opendenovo.automation.models import Decision

    seen: dict[str, AutoRequest] = {}

    def fake_suggest(request: AutoRequest, emit: Any, cancel: Any) -> SuggestResult:
        seen["req"] = request
        return SuggestResult(
            output_dir=str(tmp_path),
            config_path=str(tmp_path / "config.yaml"),
            config=_lbdd(tmp_path),
            decisions=[Decision(name="mode", value="lbdd", reason="no ligand")],
            warnings=["careful"],
        )

    monkeypatch.setattr("opendenovo.gui.target_page.suggest_config", fake_suggest)
    model = ConfigModel()
    runner = JobRunner()
    page = TargetPage(model, runner)
    page.suggest()
    assert "Enter a PDB" in page.status.text() and not runner.busy

    page.pdb.setText("1abc")
    page.preset.setCurrentText("quick")
    page.padding.setValue(8)
    page.suggest()
    _wait(app, lambda: not runner.busy and not page._last_task)
    req = seen["req"]
    assert (req.pdb, req.preset, req.box_padding, req.mode) == (
        "1abc",
        "quick",
        8,
        "auto",
    )
    assert model.mode == "lbdd" and model.get("generator.engine") == "genetic_brics"
    assert "no ligand" in page.log.toPlainText() and "careful" in page.log.toPlainText()
    assert page.suggest_btn.isEnabled()


def test_target_page_reports_failures_and_bad_input(
    app: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_: Any, **__: Any) -> None:
        raise RuntimeError("no network")

    monkeypatch.setattr("opendenovo.gui.target_page.suggest_config", boom)
    page = TargetPage(ConfigModel(), JobRunner())
    page.pdb.setText("1abc")
    page.offline.setChecked(True)  # Offline + a PDB ID is rejected before running.
    page.suggest()
    assert "local PDB file" in page.status.text() and page.suggest_btn.isEnabled()
    page.offline.setChecked(False)
    page.suggest()
    _wait(app, lambda: page.suggest_btn.isEnabled())
    assert "no network" in page.status.text()


def test_target_page_inspect_lists_sites(
    app: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    info = {
        "pdb_id": "1ABC",
        "title": "A kinase",
        "chains": ["A", "B"],
        "sites": [{"key": "STU:A:400", "heavy_atoms": 35, "protein_contacts": 60}],
        "recommended_site": "STU:A:400",
    }
    monkeypatch.setattr(
        "opendenovo.gui.target_page.inspect_structure", lambda *a, **k: info
    )
    page = TargetPage(ConfigModel(), JobRunner())
    page.pdb.setText("1ABC")
    page.inspect()
    _wait(app, lambda: page.inspect_btn.isEnabled())
    text = page.log.toPlainText()
    assert "A kinase" in text and "STU:A:400" in text and "Recommended" in text


# ---------------------------------------------------------------------- results
def _make_campaign(root: Path) -> Path:
    folder = root / "camp"
    triage = folder / "triage"
    recs = []
    for smi, raw in (("CCO", 0.9), ("c1ccccc1O", 0.5), ("CCN", 0.7)):
        rec = TriagedMolecule(smi, smi, "", raw_score=raw, qed=0.5, sa_score=2.0)
        rec.passed_all = rec.passed_stage1 = True
        rec.component_scores = {"unidock_raw": -10.0 + raw}
        recs.append(rec)
    export_triaged_csv(recs, triage / "triaged_hits.csv")
    (folder / "campaign.json").write_text(
        '{"status": "completed", "pdb_id": "1ABC", "output_dir": "x", '
        '"generation": {"unique_molecules": 3, "best_score": 0.9}, '
        '"triage": {"final_passed": 3}}'
    )
    return folder


def test_results_page_lists_campaigns_and_hits(
    app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_campaign(tmp_path)
    page = ResultsPage(ConfigModel())
    page.set_folder(tmp_path)
    assert page.campaigns.rowCount() == 1
    assert page.campaigns.item(0, 0).text().startswith("camp")
    assert page.campaigns.item(0, 4).text() == "3"
    assert page.hits.rowCount() == 3  # First campaign auto-selected.
    assert not page.hits.item(0, 0).icon().isNull()
    assert page.hits.item(0, 1).text() == "CCO"

    page._sort_by_column(2)  # Dock energy, best (most negative) first.
    first = page.hits.item(0, 1).text()
    assert first == "c1ccccc1O"  # Dock -9.5 beats CCN -9.3 and CCO -9.1.
    page._sort_by_column(2)  # Same column again: reversed.
    assert page.hits.item(0, 1).text() == "CCO"
    page._sort_by_column(2)
    page.hits.selectRow(0)
    assert page.copy_btn.isEnabled() and not page.pose_btn.isEnabled()
    page._copy_smiles()
    assert app.clipboard().text() == "c1ccccc1O"
    assert "c1ccccc1O" in page.info.text()

    empty = ResultsPage(ConfigModel())
    empty.set_folder(tmp_path / "nothing")
    assert empty.campaigns.rowCount() == 0 and "No campaigns" in empty.info.text()


def test_results_page_survives_a_campaign_without_hits(
    app: QApplication, tmp_path: Path
) -> None:
    folder = tmp_path / "failed"
    folder.mkdir()
    (folder / "campaign.json").write_text(
        '{"status": "failed", "pdb_id": "1ABC", "output_dir": "x", "error": "boom"}'
    )
    page = ResultsPage(ConfigModel())
    page.set_folder(tmp_path)
    assert page.campaigns.rowCount() == 1 and page.hits.rowCount() == 0
    assert "No hit table" in page.info.text()


def test_svg_icon_renders(app: QApplication) -> None:
    from opendenovo.service import depict_smiles

    icon = svg_icon(depict_smiles("CCO"), 100, 80)
    assert not icon.isNull() and icon.pixmap(100, 80).width() == 100


def test_gui_launcher_is_wired_into_the_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    called: list[list[str]] = []
    monkeypatch.setattr(
        "opendenovo.gui.main", lambda argv=None: called.append(argv) or 0
    )
    from opendenovo import cli

    assert cli.main(["gui"]) == 0 and called == [[]]
    cfg = Path("x.yaml")
    assert cli.main(["gui", str(cfg)]) == 0 and called[-1] == [str(cfg)]
