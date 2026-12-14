"""Main window and entry point."""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QStackedWidget,
    QToolBar,
    QWidget,
)

from opendenovo import __version__
from opendenovo.gui.forms import SectionForm, scrollable
from opendenovo.gui.jobs import JobRunner
from opendenovo.gui.model import ConfigModel
from opendenovo.gui.results_page import ResultsPage
from opendenovo.gui.run_page import RunPage
from opendenovo.gui.scoring import ScoringPage
from opendenovo.gui.target_page import TargetPage
from opendenovo.service import config_form_schema

_TITLES = {
    "project": "Project",
    "prep": "Ligand preparation",
    "sbdd": "Structure-based (receptor)",
    "lbdd": "Ligand-based (references)",
    "generator": "Generator",
    "triage": "Triage",
}


class MainWindow(QMainWindow):
    def __init__(self, model: ConfigModel | None = None) -> None:
        super().__init__()
        self.model = model or ConfigModel()
        self.runner = JobRunner(self)
        self.setWindowTitle(f"OpenDeNovo {__version__}")
        self.resize(1180, 820)

        schema = config_form_schema()
        self.nav = QListWidget()
        self.nav.setFixedWidth(210)
        self.stack = QStackedWidget()
        self._page_index: dict[str, int] = {}
        self._section_modes: dict[str, list[str]] = {}
        self.forms: dict[str, SectionForm] = {}

        self.target_page = TargetPage(self.model, self.runner)
        self._add_page("target", "1 · Target (PDB)", scrollable(self.target_page))
        for section in schema["sections"]:
            form = SectionForm(self.model, section)
            self.forms[section["id"]] = form
            self._section_modes[section["id"]] = section["modes"]
            self._add_page(section["id"], _TITLES[section["id"]], scrollable(form))
        self.scoring_page = ScoringPage(self.model)
        self._add_page("scoring", "Scoring objectives", scrollable(self.scoring_page))
        self.run_page = RunPage(self.model, self.runner)
        self._add_page("run", "Run", self.run_page)
        self.results_page = ResultsPage(self.model)
        self._add_page("results", "Results", self.results_page)

        central = QWidget()
        row = QHBoxLayout(central)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.nav)
        row.addWidget(self.stack, 1)
        self.setCentralWidget(central)
        self.nav.currentRowChanged.connect(self._page_changed)
        self.nav.setCurrentRow(0)

        self._build_toolbar()
        self._summary = QLabel()
        self.statusBar().addPermanentWidget(self._summary)
        self.model.validated.connect(self._on_validated)
        self.model.changed.connect(self._on_changed)
        self.runner.started.connect(self._update_title)
        self.runner.finished.connect(self._update_title)
        self._on_validated(self.model.report)
        self._on_changed("")

    # ---------------------------------------------------------------- layout
    def _add_page(self, key: str, title: str, widget: QWidget) -> None:
        self.nav.addItem(QListWidgetItem(title))
        self._page_index[key] = self.stack.addWidget(widget)

    def _page_changed(self, row: int) -> None:
        self.stack.setCurrentIndex(row)
        if row == self._page_index["results"]:
            self.results_page.suggest_default_folder()

    def show_page(self, key: str) -> None:
        self.nav.setCurrentRow(self._page_index[key])

    def _build_toolbar(self) -> None:
        bar = QToolBar("Main")
        bar.setMovable(False)
        self.addToolBar(bar)
        for text, shortcut, slot in (
            ("New", QKeySequence.StandardKey.New, self.action_new),
            ("Open…", QKeySequence.StandardKey.Open, self.action_open),
            ("Save", QKeySequence.StandardKey.Save, self.action_save),
            ("Save as…", QKeySequence.StandardKey.SaveAs, self.action_save_as),
        ):
            act = QAction(text, self)
            act.setShortcut(shortcut)
            act.triggered.connect(slot)
            bar.addAction(act)
        bar.addSeparator()
        bar.addWidget(QLabel(" Workflow: "))
        self.mode_box = QComboBox()
        for mode, label in (
            ("sbdd", "Structure-based"),
            ("lbdd", "Ligand-based"),
            ("hybrid", "Hybrid"),
        ):
            self.mode_box.addItem(label, mode)
        self.mode_box.currentIndexChanged.connect(
            lambda: self.model.set_mode(self.mode_box.currentData())
        )
        bar.addWidget(self.mode_box)
        bar.addSeparator()
        self.advanced = QCheckBox("Show advanced settings")
        self.advanced.toggled.connect(self._toggle_advanced)
        bar.addWidget(self.advanced)

    def _toggle_advanced(self, on: bool) -> None:
        for form in self.forms.values():
            form.set_show_advanced(on)

    # ---------------------------------------------------------------- reaction
    def _on_changed(self, _path: str) -> None:
        mode = self.model.mode
        was = self.mode_box.blockSignals(True)
        self.mode_box.setCurrentIndex(max(self.mode_box.findData(mode), 0))
        self.mode_box.blockSignals(was)
        for key, modes in self._section_modes.items():
            item = self.nav.item(self._page_index[key])
            used = mode in modes
            item.setFlags(
                item.flags() | Qt.ItemFlag.ItemIsEnabled
                if used
                else item.flags() & ~Qt.ItemFlag.ItemIsEnabled
            )
            item.setToolTip("" if used else "Not used by the selected workflow.")
        self._update_title()

    def _on_validated(self, report: object) -> None:
        errors = len(report.errors)  # type: ignore[attr-defined]
        warns = len(report.warnings)  # type: ignore[attr-defined]
        self._summary.setText(
            ("✔ valid" if errors == 0 else f"✖ {errors} problem(s)")
            + (f"  ⚠ {warns} warning(s)" if warns else "")
        )
        self.statusBar().setStyleSheet("" if errors == 0 else "color: #b91c1c;")
        for key in self._section_modes:
            item = self.nav.item(self._page_index[key])
            prefix = f"{key}." if key != "project" else ""
            bad = any(
                p.path.startswith(prefix) if prefix else "." not in p.path
                for p in report.errors  # type: ignore[attr-defined]
                if p.path and not p.path.startswith("scoring")
            )
            base = _TITLES[key].removeprefix("✖ ")
            item.setText(("✖ " if bad else "") + base)
        scoring_bad = any(
            p.path.startswith("scoring") or p.path == "aggregation"
            for p in report.errors  # type: ignore[attr-defined]
        )
        self.nav.item(self._page_index["scoring"]).setText(
            ("✖ " if scoring_bad else "") + "Scoring objectives"
        )

    def _update_title(self, *_: object) -> None:
        name = self.model.path.name if self.model.path else "untitled"
        star = "*" if self.model.dirty else ""
        busy = "  [running]" if self.runner.busy else ""
        self.setWindowTitle(f"OpenDeNovo {__version__} — {name}{star}{busy}")

    # ----------------------------------------------------------------- actions
    def _confirm_discard(self) -> bool:
        if not self.model.dirty:
            return True
        answer = QMessageBox.question(
            self,
            "Unsaved changes",
            "Discard the current settings?",
            QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
        )
        return answer == QMessageBox.StandardButton.Discard

    def action_new(self) -> None:
        if self._confirm_discard():
            self.model.new(self.model.mode)
            self._update_title()

    def action_open(self) -> None:
        if not self._confirm_discard():
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Open configuration", "", "YAML (*.yaml *.yml)"
        )
        if path:
            self.open_file(path)

    def open_file(self, path: str | Path) -> bool:
        try:
            self.model.load_file(path)
        except Exception as exc:
            QMessageBox.warning(self, "Cannot open", str(exc))
            return False
        self._update_title()
        return True

    def action_save(self) -> bool:
        if self.model.path is None:
            return self.action_save_as()
        self.model.save_file()
        self._update_title()
        return True

    def action_save_as(self) -> bool:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save configuration", "config.yaml", "YAML (*.yaml *.yml)"
        )
        if not path:
            return False
        self.model.save_file(path)
        self._update_title()
        return True

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if self.runner.busy:
            answer = QMessageBox.question(
                self,
                "Run in progress",
                "A run is in progress. Stop it and quit?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self.runner.cancel()
            if self.runner.job is not None:
                self.runner.job.join(30)
        elif not self._confirm_discard():
            event.ignore()
            return
        event.accept()


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    app = QApplication.instance() or QApplication(["opendenovo"])
    app.setApplicationName("OpenDeNovo")
    window = MainWindow()
    if args and Path(args[0]).is_file():
        window.open_file(args[0])
    window.show()
    return app.exec()
