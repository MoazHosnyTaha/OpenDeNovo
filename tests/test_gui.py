"""Desktop app: run headless (offscreen Qt) against the real service layer."""

from __future__ import annotations

import os
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from test_viewer_scene import run_with_pose  # noqa: F401

pytest.importorskip("PySide6.QtWidgets")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEvent, Qt  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from opendenovo.automation import Capabilities  # noqa: E402
from opendenovo.gui import (
    editors,  # noqa: E402
    settings,  # noqa: E402
)
from opendenovo.gui.app import PAGES, MainWindow  # noqa: E402
from opendenovo.gui.choices import ChoiceRow  # noqa: E402
from opendenovo.gui.dashboard import DashboardPage  # noqa: E402
from opendenovo.gui.forms import SectionForm  # noqa: E402
from opendenovo.gui.icons import ICON_NAMES, make_pixmap  # noqa: E402
from opendenovo.gui.jobs import JobRunner  # noqa: E402
from opendenovo.gui.model import ConfigModel  # noqa: E402
from opendenovo.gui.readiness import blocking_problems  # noqa: E402
from opendenovo.gui.results_page import ResultsPage, svg_icon  # noqa: E402
from opendenovo.gui.scoring import ScoringPage  # noqa: E402
from opendenovo.gui.target_page import TargetPage  # noqa: E402
from opendenovo.gui.theme import (  # noqa: E402
    DARK,
    LIGHT,
    ThemeManager,
    current_palette,
)
from opendenovo.gui.widgets import LineChart  # noqa: E402
from opendenovo.reporting.html import export_triaged_csv  # noqa: E402
from opendenovo.service import (  # noqa: E402
    SuggestResult,
    config_form_schema,
    default_config,
)
from opendenovo.triage.filters import TriagedMolecule  # noqa: E402


@pytest.fixture(autouse=True)
def _isolated_settings(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Never read or write the user's real application settings."""
    monkeypatch.setenv(
        "OPENDENOVO_SETTINGS", str(tmp_path_factory.mktemp("qt") / "settings.ini")
    )


@pytest.fixture(autouse=True)
def _no_real_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    """The window probes the computer in the background; keep tests fast and fixed."""
    monkeypatch.setattr(
        "opendenovo.gui.context.detect_capabilities", lambda *a, **k: _caps()
    )


@pytest.fixture(autouse=True)
def _discard_windows() -> Iterator[None]:
    """Every live window restyles whenever any theme changes, so old ones slow later
    tests down: delete what a test created."""
    yield
    instance = QApplication.instance()
    if instance is not None:
        for widget in instance.topLevelWidgets():
            widget.deleteLater()
        instance.processEvents()
        instance.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)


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


def _caps(**kw: Any) -> Capabilities:
    base: dict[str, Any] = {
        "cuda": False,
        "gpu_name": None,
        "unidock": None,
        "obabel": None,
        "gnina": None,
        "plip": None,
        "aizynthcli": None,
        "reinvent": None,
        "reinvent_prior": None,
        "roshambo": False,
    }
    base.update(kw)
    return Capabilities(**base)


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
    label, memory, field = form.rows["generator.scaffold_memory_limit"]
    assert memory.value() == model.get("generator.scaffold_memory_limit")
    memory.spin.setValue(9)
    assert model.get("generator.scaffold_memory_limit") == 9
    model.set("generator.scaffold_memory_limit", 4)  # Programmatic change shows too.
    assert memory.value() == 4
    model.load(
        {
            **model.snapshot(),
            "generator": {**model.get("generator"), "scaffold_memory_limit": 3},
        }
    )
    assert memory.value() == 3


def test_guided_rows_pick_options_custom_values_and_mark_the_recommendation(
    app: QApplication,
) -> None:
    model = ConfigModel()
    model.set("generator.engine", "genetic_brics")
    form = _section(model, "generator")
    _, steps, _ = form.rows["generator.n_steps"]
    assert isinstance(steps, ChoiceRow)
    labels = [b.text() for b in steps._buttons.buttons()]
    assert labels[:2] == ["Quick (5)", "★ Standard (30)"] and labels[-1] == "Custom…"
    steps._buttons.button(2).click()  # Thorough (100)
    assert model.get("generator.n_steps") == 100 and steps.custom_editor.isHidden()
    assert "Recommended" in steps.note.text() and not steps.is_recommended()
    steps.use_recommended()
    assert model.get("generator.n_steps") == 30 and steps.is_recommended()
    assert "★ Recommended:" in steps.note.text()

    steps._buttons.button(steps._custom_id).click()  # Custom: type any number.
    steps.custom_editor.spin.setValue(321)
    assert model.get("generator.n_steps") == 321
    model.set("generator.n_steps", 100)
    assert steps._buttons.checkedId() == 2  # A matching value selects the option again.
    model.set("generator.n_steps", 77)
    assert (
        steps._buttons.checkedId() == steps._custom_id
        and steps.custom_editor.value() == 77
    )

    model.set("generator.engine", "reinvent4")  # Different engine, different options.
    labels = [b.text() for b in steps._buttons.buttons()]
    assert labels[0] == "Quick (20)" and "★ Standard (100)" in labels
    assert model.get("generator.n_steps") == 77  # The user's value is kept.


def test_guided_bool_rows_use_yes_no(app: QApplication) -> None:
    model = ConfigModel()
    form = _section(model, "triage")
    _, gnina, _ = form.rows["triage.run_gnina"]
    assert isinstance(gnina, ChoiceRow)
    gnina._buttons.button(0).click()
    assert model.get("triage.run_gnina") is True
    gnina._buttons.button(1).click()
    assert model.get("triage.run_gnina") is False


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
def test_main_window_workflow_mode_and_title(
    app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    win = MainWindow()
    wf = win.editor
    assert wf.currentIndex() == 0  # Chooser first.
    wf.chooser.cards["lbdd"].button.click()
    assert wf.in_wizard and win.model.mode == "lbdd" and wf.current_step == "setup"
    assert wf._step_ids == [
        "setup",
        "target",
        "references",
        "generator",
        "objectives",
        "filters",
        "review",
    ]
    assert "*" in win.windowTitle()
    wf.model.set_mode("hybrid")
    assert "docking" in wf._step_ids and "references" in wf._step_ids

    win.model.set("generator.n_steps", 0)
    assert "problem" in win._summary.text()
    gen_row = wf._step_ids.index("generator")
    assert wf.nav.item(gen_row).text().startswith("✖")
    win.model.set("generator.n_steps", 5)
    assert not wf.nav.item(gen_row).text().startswith("✖")

    win.show()
    mutation = wf.forms["generator"].rows["generator.mutation_rate"][1]
    assert mutation.isHidden()
    wf.advanced.setChecked(True)
    assert not mutation.isHidden()

    saved = tmp_path / "c.yaml"
    win.model.save_file(saved)
    other = MainWindow()
    assert other.open_file(saved) and other.model.mode == "hybrid"
    assert other.editor.in_wizard and other.editor.current_step == "review"
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    assert not other.open_file(tmp_path / "nope.yaml")
    win.model.dirty = False
    other.model.dirty = False
    win.close()
    other.close()


def test_choosing_a_workflow_applies_the_recommendations_for_this_computer(
    app: QApplication,
) -> None:
    win = MainWindow()
    win.store.set(_caps(cuda=True, reinvent="/r", unidock="/u", obabel="/o"))
    wf = win.editor
    wf.chooser.cards["hybrid"].button.click()
    assert win.model.get("device") == "cuda"
    assert win.model.get("generator.engine") == "reinvent4"
    assert win.model.get("generator.n_steps") == 100  # Standard for REINVENT.
    assert win.model.get("sbdd.exhaustiveness") == 8

    wf.show_chooser()  # A second pick does not overwrite what the user may have set.
    win.model.set("generator.n_steps", 123)
    wf.chooser.cards["lbdd"].button.click()
    assert win.model.get("generator.n_steps") == 123
    win.model.dirty = False
    win.close()


def test_workflow_cards_show_the_recommendation_and_missing_tools(
    app: QApplication,
) -> None:
    win = MainWindow()
    chooser = win.editor.chooser
    win.store.set(_caps(unidock="/u", obabel="/o"))
    chooser.set_context(win.store.context())
    assert "Recommended" in chooser.cards["hybrid"].badge.text()
    assert (
        chooser.cards["lbdd"].badge.isHidden()
        or chooser.cards["lbdd"].badge.text() == ""
    )
    win.store.set(_caps())  # No docking tools.
    chooser.set_context(win.store.context())
    assert chooser.cards["sbdd"].badge.text() == "Needs setup"
    assert "Uni-Dock" in chooser.cards["sbdd"].reason.text()
    assert "Recommended" in chooser.cards["lbdd"].badge.text()
    win.model.dirty = False
    win.close()


def test_wizard_navigation_use_recommended_and_review_gate(
    app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started: list[int] = []
    monkeypatch.setattr(MainWindow, "_start_run", lambda self: started.append(1))
    win = MainWindow()
    wf = win.editor
    wf.chooser.cards["lbdd"].button.click()
    assert not wf.back_btn.isEnabled()
    seen = []
    for _ in range(len(wf._step_ids) - 1):
        seen.append(wf.current_step)
        wf.next_btn.click()
    assert wf.current_step == "review" and seen[0] == "setup"
    assert wf.next_btn.isHidden() and wf.back_btn.isEnabled()
    assert not wf.review.start_btn.isEnabled()  # Reference file missing.
    assert "reference_ligands_path" in wf.review.problems.text()

    win.model.load(_lbdd(tmp_path))
    wf.show_wizard("review")
    assert wf.review.start_btn.isEnabled() and "Ready" in wf.review.problems.text()
    wf.review.start_btn.click()
    assert started == [1]

    wf.show_step("generator")
    win.model.set("generator.n_steps", 77)
    wf.steps["generator"].use_recommended()
    assert win.model.get("generator.n_steps") == 30
    wf.back_btn.click()
    assert wf.current_step == "references"
    win.model.dirty = False
    win.close()


def test_quick_start_and_dashboard_workflow_shortcut_open_the_wizard(
    app: QApplication,
) -> None:
    win = MainWindow()
    win.dashboard.quick_start.emit("1AQ1")
    assert win.stack.currentWidget() is win.editor and win.editor.in_wizard
    assert win.editor.current_step == "target"
    assert win.editor.target_page.pdb.text() == "1AQ1"
    win.dashboard.choose_workflow.emit("lbdd")
    assert win.model.mode == "lbdd" and win.editor.current_step == "setup"
    win.model.dirty = False
    win.close()


def test_rail_navigates_between_pages_and_shows_one_active(app: QApplication) -> None:
    win = MainWindow()
    assert [k for k, _, _ in PAGES] == [
        "dashboard",
        "workflow",
        "runs",
        "results",
        "report",
        "about",
    ]
    assert win.stack.currentWidget() is win.dashboard
    for key, _icon, _caption in PAGES:
        win.buttons[key].click()
        assert win.stack.currentWidget() is win.pages[key]
        assert [b.isChecked() for b in win.buttons.values()].count(True) == 1
        assert not win.buttons[key].icon().isNull()
    win.model.dirty = False
    win.close()


def test_theme_toggle_restyles_and_is_remembered(app: QApplication) -> None:
    win = MainWindow()
    first = win.theme.name
    flipped = "dark" if first == "light" else "light"
    win.theme_button.click()
    assert win.theme.name == flipped
    assert current_palette().name == flipped
    assert app.palette().color(app.palette().ColorRole.Window).name() == (
        DARK.bg if flipped == "dark" else LIGHT.bg
    )
    assert "Light" in win.theme_button.text() or "Dark" in win.theme_button.text()
    assert ThemeManager().name == flipped  # Reloaded from the settings file.
    with pytest.raises(ValueError):
        win.theme.set_theme("pink")
    win.theme.set_theme("light")
    win.model.dirty = False
    win.close()


def test_dashboard_shows_workspace_totals_chart_and_tools(
    app: QApplication, tmp_path: Path
) -> None:
    settings.set_workspace(tmp_path)
    camp = _make_campaign(tmp_path)
    csv_file = camp / "generated_molecules.csv"
    csv_file.write_text(
        "step,smiles,canonical_smiles,scaffold,raw_score,penalized_score\n"
        "1,C,C,,0.2,0.2\n1,CC,CC,,0.4,0.4\n2,CCC,CCC,,0.6,0.6\n"
    )
    page = DashboardPage()
    assert page.t_runs.value.text() == "1" and page.t_mols.value.text() == "3"
    assert page.t_hits.value.text() == "3"
    assert "-9" in page.t_dock.value.text()  # docking energy from the hits table
    assert page.chart.has_data() and "camp" in page.chart_card.title.text()

    got: list[str] = []
    page.open_campaign.connect(got.append)
    page.quick_start.connect(got.append)
    page.choose_workflow.connect(got.append)
    page.pdb.setText("  1AQ1 ")
    page._quick()
    page.choose_workflow.emit("hybrid")
    assert got == ["1AQ1", "hybrid"]

    caps = Capabilities(
        cuda=False,
        gpu_name=None,
        unidock=None,
        obabel=None,
        gnina=None,
        plip=None,
        aizynthcli=None,
        reinvent=None,
        reinvent_prior=None,
        roshambo=False,
    )
    page.show_capabilities(caps)
    assert "Uni-Dock and Open Babel" in page.system_note.text()
    page.set_active_runs([{"name": "r1", "stage": "generation", "progress": 0.4}])
    assert page.active_box.count() == 2
    page.set_active_runs([])
    assert page.active_box.count() == 1


def test_dashboard_with_an_empty_workspace_does_not_fail(
    app: QApplication, tmp_path: Path
) -> None:
    settings.set_workspace(tmp_path / "nothing-here")
    page = DashboardPage()
    assert page.t_runs.value.text() == "0" and not page.chart.has_data()
    assert page.t_dock.value.text() == "–"


def test_icons_draw_for_every_name_and_reject_unknown(app: QApplication) -> None:
    for name in ICON_NAMES:
        pix = make_pixmap(name, "#ffffff", 48)
        assert not pix.isNull() and pix.toImage().pixelColor(24, 24).alpha() >= 0
        assert any(
            pix.toImage().pixelColor(x, y).alpha() > 0
            for x in range(0, 48, 2)
            for y in range(0, 48, 2)
        ), name
    with pytest.raises(ValueError):
        make_pixmap("nope", "#fff")


def test_line_chart_accepts_series(app: QApplication) -> None:
    chart = LineChart("t")
    assert not chart.has_data()
    chart.resize(300, 200)
    chart.grab()
    chart.set_series({"best": [0.1, 0.5, 0.4], "mean": [0.0, 0.2, 0.3], "empty": []})
    assert chart.has_data() and "empty" not in chart._series
    assert not chart.grab().isNull()
    chart.set_series({"flat": [1.0, 1.0]})
    assert not chart.grab().isNull()


# -------------------------------------------------------------------------- run
def test_blocking_problems_names_missing_inputs(
    app: QApplication, tmp_path: Path
) -> None:
    model = ConfigModel(default_config("lbdd"))
    blockers = blocking_problems(model.report)
    assert any("lbdd.reference_ligands_path" in b for b in blockers)
    ready = ConfigModel(_lbdd(tmp_path))
    assert blocking_problems(ready.report) == []


def _runs_window(tmp_path: Path) -> MainWindow:
    """A window whose runs live in the test's own folder."""
    win = MainWindow(ConfigModel(_lbdd(tmp_path)))
    win.manager.base_dir = tmp_path / "ws"
    return win


def test_starting_a_run_adds_a_card_that_progresses_and_finishes(
    app: QApplication, tmp_path: Path
) -> None:
    win = _runs_window(tmp_path)
    win.editor.review.triage.setChecked(False)
    assert win.run_page.cards == {}
    win._start_run()
    assert win.stack.currentWidget() is win.run_page
    (run_id,) = [r.id for r in win.manager.runs()]
    _wait(app, lambda: win.manager.get(run_id).state == "completed")
    _wait(app, lambda: win.run_page.cards[run_id].state.text() == "Finished")
    card = win.run_page.cards[run_id]
    assert card.bar.value() == 1000 and "Step" in card.numbers.text()
    assert card.continue_btn.isHidden() and not card.extend_btn.isHidden()
    assert not win.run_page.empty.isVisible()
    assert (Path(win.manager.get(run_id).output_dir) / "campaign.json").is_file()
    win.model.dirty = False
    win.close()


def test_start_is_ignored_while_the_settings_have_blocking_problems(
    app: QApplication,
) -> None:
    win = MainWindow(ConfigModel(default_config("lbdd")))  # No reference file yet.
    win._start_run()
    assert win.manager.runs() == [] and win.stack.currentWidget() is not win.run_page
    win.model.dirty = False
    win.close()


def test_stop_continue_and_add_steps_from_the_cards(
    app: QApplication, tmp_path: Path
) -> None:
    data = _lbdd(tmp_path)
    data["generator"]["n_steps"] = 4000
    win = MainWindow(ConfigModel(data))
    win.manager.base_dir = tmp_path / "ws"
    win.editor.review.triage.setChecked(False)
    win._start_run()
    (run_id,) = [r.id for r in win.manager.runs()]
    card = win.run_page.cards[run_id]
    _wait(app, lambda: win.manager.get(run_id).steps_done >= 2)
    assert not card.stop_btn.isHidden() and card.continue_btn.isHidden()
    assert not card.remove_btn.isEnabled()
    card.stop_btn.click()
    _wait(app, lambda: win.manager.get(run_id).state == "stopped")
    _wait(app, lambda: card.state.text() == "Stopped")
    assert not card.continue_btn.isHidden() and card.stop_btn.isHidden()
    assert "Continue" in card.message.text() and card.remove_btn.isEnabled()
    done = win.manager.get(run_id).steps_done
    assert done >= 2

    assert card.extend_to(done + 3)  # Shrink the job: continue with just 3 more steps.
    _wait(app, lambda: win.manager.get(run_id).state == "completed", 120)
    assert win.manager.get(run_id).steps_done == done + 3
    win.model.dirty = False
    win.close()


def test_the_log_toggle_shows_run_events_and_remove_forgets_the_card(
    app: QApplication, tmp_path: Path
) -> None:
    win = _runs_window(tmp_path)
    win.editor.review.triage.setChecked(False)
    win._start_run()
    (run_id,) = [r.id for r in win.manager.runs()]
    _wait(app, lambda: win.manager.get(run_id).state == "completed")
    card = win.run_page.cards[run_id]
    card.log_btn.setChecked(True)
    assert "[generation]" in card.log.toPlainText() and not card.log.isHidden()
    folder = Path(win.manager.get(run_id).output_dir)
    card.remove()
    _wait(app, lambda: run_id not in win.run_page.cards)
    assert win.run_page.empty.isVisible() or not win.run_page.cards
    assert folder.is_dir()  # Files are kept unless asked.
    win.model.dirty = False
    win.close()


def test_run_limits_are_saved_and_applied(app: QApplication, tmp_path: Path) -> None:
    win = _runs_window(tmp_path)
    win.run_page.parallel.setValue(3)
    win.run_page.heavy.setValue(2)
    assert (win.manager.max_parallel, win.manager.max_heavy) == (3, 2)
    again = MainWindow()
    assert (again.manager.max_parallel, again.manager.max_heavy) == (3, 2)
    for w in (win, again):
        w.model.dirty = False
        w.close()


def test_runs_from_an_earlier_session_come_back_as_interrupted_cards(
    app: QApplication, tmp_path: Path
) -> None:
    import json

    from opendenovo.gui import settings as gui_settings

    win = _runs_window(tmp_path)
    win.editor.review.triage.setChecked(False)
    win._start_run()
    (run_id,) = [r.id for r in win.manager.runs()]
    _wait(app, lambda: win.manager.get(run_id).state == "completed")
    registry = gui_settings.registry_path()
    data = json.loads(registry.read_text(encoding="utf-8"))
    data["runs"][0]["state"] = "running"
    registry.write_text(json.dumps(data), encoding="utf-8")
    win.model.dirty = False
    win.close()

    again = MainWindow()
    card = again.run_page.cards[run_id]
    assert card.state.text() == "Interrupted" and not card.continue_btn.isHidden()
    again.model.dirty = False
    again.close()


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


# ---------------------------------------------------------------------- figures
def _finished_run(tmp_path: Path) -> Path:
    from opendenovo.service import run_config

    data = _lbdd(tmp_path)
    data["generator"]["n_steps"] = 4
    run_config(data, None)
    return tmp_path / "run"


def test_figures_tab_lists_figures_previews_and_exports(
    app: QApplication, tmp_path: Path
) -> None:
    folder = _finished_run(tmp_path)
    page = ResultsPage(ConfigModel())
    page.set_folder(tmp_path)
    assert page.campaigns.rowCount() == 1
    assert page.figures.data is None  # Nothing is drawn until the tab is opened.

    page.tabs.setCurrentWidget(page.figures)
    panel = page.figures
    assert panel.data is not None and panel.data.folder == folder
    ids = panel.available_ids()
    assert {"score_progression", "funnel", "top_grid"} <= set(ids)
    assert "docking_distribution" not in ids
    assert panel.current == ids[0] and panel.preview.has_image()
    assert panel.caption.text() and panel.save_btn.isEnabled()

    panel.select("funnel")
    assert panel.current == "funnel" and panel.title.text() == "Filter funnel"
    out = panel.save_current(tmp_path / "f.png", dpi=100)
    assert out.read_bytes().startswith(b"\x89PNG")
    panel.format_box.setCurrentText("PDF")
    assert not panel.dpi_box.isEnabled()
    files = panel.export_everything(tmp_path / "all")
    assert len(files) == len(ids) and all(f.suffix == ".pdf" for f in files)

    # Greyed-out figures explain themselves.
    unavailable = [
        panel.listing.item(i)
        for i in range(panel.listing.count())
        if "n/a" in panel.listing.item(i).text()
    ]
    assert unavailable and "Not available" in unavailable[0].toolTip()


def test_figures_tab_handles_a_folder_without_results(
    app: QApplication, tmp_path: Path
) -> None:
    from opendenovo.gui.figures_panel import FiguresPanel

    panel = FiguresPanel()
    panel.set_run(tmp_path)
    assert panel.available_ids() == [] and not panel.save_btn.isEnabled()
    assert not panel.export_all_btn.isEnabled()
    panel.set_run(None)
    assert "Choose a finished run" in panel.caption.text()


# -------------------------------------------------------------------- 3D viewer
def _viewer_hits(rows: int = 2) -> dict[str, Any]:
    from test_viewer_scene import SMILES

    return {
        "rows": [
            {
                "canonical_smiles": SMILES,
                "raw_score": 1.0 - 0.1 * i,
                "docking_affinity": -7.0 - i,
            }
            for i in range(rows)
        ]
    }


def test_viewer_lists_hits_and_shows_their_interactions(
    app: QApplication,
    tmp_path: Path,
    run_with_pose: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from opendenovo.gui import viewer3d

    monkeypatch.setattr(viewer3d, "load_hits", lambda *a, **k: _viewer_hits())
    monkeypatch.setattr(viewer3d.Viewer3D, "_ensure_web", lambda self: False)
    folder, _ = run_with_pose
    view = viewer3d.Viewer3D()
    assert not view.png_btn.isEnabled()
    view.set_run(folder)
    assert view.hit_count() == 2 and view.listing.count() == 2
    assert (
        view.scene is not None
        and view.table.rowCount() == len(view.scene["interactions"]) > 0
    )
    assert "kcal/mol" in view.listing.item(0).text()
    assert "Salt bridge × 1" in view.energy.text() and view.html_btn.isEnabled()

    page = view.save_html(tmp_path / "pose.html")
    assert "setScene(" in page.read_text(encoding="utf-8")
    import base64

    out = view.save_png_data(
        "data:image/png;base64," + base64.b64encode(b"\x89PNGx").decode(),
        tmp_path / "p.png",
    )
    assert out.read_bytes() == b"\x89PNGx"
    view.set_run(None)
    assert view.scene is None and not view.html_btn.isEnabled()


def test_viewer_explains_why_there_is_nothing_to_show(
    app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from opendenovo.gui import viewer3d

    monkeypatch.setattr(viewer3d.Viewer3D, "_ensure_web", lambda self: False)
    view = viewer3d.Viewer3D()
    view.set_run(tmp_path)  # No protein structure in this folder.
    assert "no protein" in view.message.text().lower() and view.listing.count() == 0


def test_results_page_opens_the_viewer_lazily(
    app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from opendenovo.gui import viewer3d

    monkeypatch.setattr(viewer3d.Viewer3D, "_ensure_web", lambda self: False)
    folder = _finished_run(tmp_path)
    page = ResultsPage(ConfigModel())
    page.set_folder(tmp_path)
    assert page.viewer.folder is None  # Not loaded until its tab is opened.
    page.tabs.setCurrentWidget(page.viewer)
    assert page.viewer.folder == folder
    assert "no protein" in page.viewer.message.text().lower()  # A ligand-based run.


@pytest.mark.skipif(
    not os.environ.get("OPENDENOVO_TEST_WEBENGINE"),
    reason="starts Chromium; set OPENDENOVO_TEST_WEBENGINE=1 to run",
)
def test_viewer_page_loads_in_webengine(app: QApplication) -> None:
    import time

    from PySide6.QtCore import QUrl
    from PySide6.QtWebEngineWidgets import QWebEngineView

    from opendenovo.service.viewer import ASSETS, viewer_html

    web = QWebEngineView()
    done: list[bool] = []
    web.loadFinished.connect(done.append)
    web.setHtml(viewer_html(None), QUrl.fromLocalFile(str(ASSETS) + "/"))
    end = time.time() + 40
    while not done and time.time() < end:
        app.processEvents()
        time.sleep(0.05)
    assert done == [True]
    result: list[str] = []
    web.page().runJavaScript(
        "typeof $3Dmol + ' ' + typeof window.setScene", result.append
    )
    while not result and time.time() < end:
        app.processEvents()
        time.sleep(0.05)
    assert result == ["object function"]


# ------------------------------------------------------------------ report, about
def test_report_page_lists_runs_figures_and_writes_a_document(
    app: QApplication, tmp_path: Path
) -> None:
    pytest.importorskip("docx")
    from docx import Document

    from opendenovo.gui.report_page import ReportPage

    folder = _finished_run(tmp_path)
    page = ReportPage()
    assert not page.create_btn.isEnabled()
    page.set_folder(tmp_path)
    assert page.run_box.count() == 1 and page.run_path() == folder
    ids = page.chosen_figures()
    assert {"funnel", "score_progression"} <= set(
        ids
    ) and "docking_distribution" not in ids
    greyed = [
        page.figures.item(i)
        for i in range(page.figures.count())
        if not page.figures.item(i).flags() & Qt.ItemFlag.ItemIsUserCheckable
    ]
    assert greyed and "Not available" in greyed[0].toolTip()
    page._check_all(False)
    assert page.chosen_figures() == []
    page._check_all(True)

    page.title_edit.setText("My title")
    page.dpi_box.setCurrentIndex(0)
    page.hits_spin.setValue(3)
    out = tmp_path / "out" / "r.docx"
    created: list[str] = []
    page.created.connect(created.append)
    page.create(out)
    assert not page.create_btn.isEnabled()  # Busy while it builds.
    assert page.runner.job is not None and page.runner.job.join(120)
    for _ in range(50):
        app.processEvents()
        if created:
            break
    assert (
        created == [str(out)]
        and page.open_btn.isEnabled()
        and "Saved" in page.status.text()
    )
    assert Document(str(out)).paragraphs[0].text == "My title"


def test_report_page_without_runs_explains_itself(
    app: QApplication, tmp_path: Path
) -> None:
    from opendenovo.gui.report_page import ReportPage

    page = ReportPage()
    page.set_folder(tmp_path)
    assert page.run_path() is None and "No finished run" in page.status.text()
    assert not page.create_btn.isEnabled()


def test_about_page_shows_and_searches_the_guide(app: QApplication) -> None:
    from opendenovo.gui.about_page import AboutPage
    from opendenovo.service.guide import sections

    page = AboutPage()
    assert page.listing.count() == len(sections()) >= 10
    assert "OpenDeNovo" in page.browser.toPlainText()
    assert page.show_section("settings") and "Recommended" in page.browser.toPlainText()
    page.search_box.setText("checkpoint")
    titles = [page.listing.item(i).text() for i in range(page.listing.count())]
    assert titles and titles[0].startswith("Runs") and len(titles) < len(sections())
    page.search_box.setText("zzzzqqq")
    assert page.listing.count() == 0 and "Nothing" in page.browser.toPlainText()


def test_main_window_has_real_report_and_about_pages(
    app: QApplication, tmp_path: Path
) -> None:
    from opendenovo.gui.about_page import AboutPage
    from opendenovo.gui.report_page import ReportPage

    win = MainWindow()
    try:
        assert isinstance(win.pages["report"], ReportPage)
        assert isinstance(win.pages["about"], AboutPage)
        win.show_page("report")
        win.show_page("about")
        win.toggle_theme()  # The guide restyles without error.
    finally:
        win.deleteLater()
