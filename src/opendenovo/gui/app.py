"""Main window (icon rail + pages) and entry point."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from opendenovo import __version__
from opendenovo.gui.context import CapabilityStore
from opendenovo.gui.dashboard import DashboardPage
from opendenovo.gui.icons import make_icon
from opendenovo.gui.jobs import JobRunner
from opendenovo.gui.model import ConfigModel
from opendenovo.gui.results_page import ResultsPage
from opendenovo.gui.run_page import RunPage
from opendenovo.gui.theme import ThemeManager
from opendenovo.gui.widgets import label
from opendenovo.gui.workflow_page import WorkflowPage

#: (key, icon, caption) of the rail, top to bottom.
PAGES = (
    ("dashboard", "dashboard", "Dashboard"),
    ("workflow", "workflow", "Workflow"),
    ("runs", "runs", "Runs"),
    ("results", "results", "Results"),
    ("report", "report", "Report"),
    ("about", "about", "About"),
)


class _Placeholder(QWidget):
    def __init__(self, title: str, text: str) -> None:
        super().__init__()
        self.setObjectName("page")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(28, 24, 28, 24)
        lay.addWidget(label(title, h1=True))
        lay.addWidget(label(text, muted=True))
        lay.addStretch(1)


class MainWindow(QMainWindow):
    def __init__(
        self, model: ConfigModel | None = None, theme: ThemeManager | None = None
    ) -> None:
        super().__init__()
        self.theme = theme or ThemeManager()
        self.theme.apply()
        self.model = model or ConfigModel()
        self.runner = JobRunner(self)
        self.setWindowTitle(f"OpenDeNovo {__version__}")
        self.resize(1280, 860)

        self.store = CapabilityStore(self)
        self.dashboard = DashboardPage(self.store)
        self.editor = WorkflowPage(self.model, self.runner, self.store)
        self.editor.start_requested.connect(self._start_run)
        self.run_page = RunPage(self.model, self.runner)
        self.results_page = ResultsPage(self.model)
        self.pages: dict[str, QWidget] = {
            "dashboard": self.dashboard,
            "workflow": self.editor,
            "runs": self.run_page,
            "results": self.results_page,
            "report": _Placeholder(
                "Report", "A Word report of a finished run appears here."
            ),
            "about": _Placeholder(
                "About", "Guide, best settings and references appear here."
            ),
        }
        self.stack = QStackedWidget()
        for key, _icon, _caption in PAGES:
            self.stack.addWidget(self.pages[key])

        self.rail = QFrame()
        self.rail.setObjectName("rail")
        self.rail.setFixedWidth(88)
        rail_lay = QVBoxLayout(self.rail)
        rail_lay.setContentsMargins(0, 12, 0, 12)
        self.buttons: dict[str, QToolButton] = {}
        for key, _icon, caption in PAGES:
            button = QToolButton()
            button.setObjectName("railButton")
            button.setText(caption)
            button.setCheckable(True)
            button.setAutoExclusive(True)
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
            button.setIconSize(QSize(28, 28))
            button.setFixedHeight(64)
            button.clicked.connect(lambda _=False, k=key: self.show_page(k))
            rail_lay.addWidget(button)
            self.buttons[key] = button
        rail_lay.addStretch(1)
        self.theme_button = QToolButton()
        self.theme_button.setObjectName("railButton")
        self.theme_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
        self.theme_button.setIconSize(QSize(26, 26))
        self.theme_button.setFixedHeight(60)
        self.theme_button.clicked.connect(self.toggle_theme)
        rail_lay.addWidget(self.theme_button)

        central = QWidget()
        row = QHBoxLayout(central)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        row.addWidget(self.rail)
        row.addWidget(self.stack, 1)
        self.setCentralWidget(central)

        self._build_menu()
        self._summary = QLabel()
        self.statusBar().addPermanentWidget(self._summary)
        self.theme.changed.connect(self._restyle)
        self.model.validated.connect(self._on_validated)
        self.model.changed.connect(self._update_title)
        self.runner.started.connect(self._on_run_started)
        self.runner.progress.connect(self._on_run_progress)
        self.runner.finished.connect(self._on_run_finished)
        self.dashboard.quick_start.connect(self._quick_start)
        self.dashboard.choose_workflow.connect(self._choose_workflow)
        self.dashboard.open_campaign.connect(self._open_campaign)
        self._restyle()
        self._on_validated(self.model.report)
        self.show_page("dashboard")

    # ----------------------------------------------------------------- pages
    def show_page(self, key: str) -> None:
        self.stack.setCurrentWidget(self.pages[key])
        self.buttons[key].setChecked(True)
        if key == "results":
            self.results_page.suggest_default_folder()
        if key == "dashboard":
            self.dashboard.refresh()

    def _quick_start(self, pdb: str) -> None:
        self.editor.target_page.pdb.setText(pdb)
        self.editor.show_wizard("target")
        self.show_page("workflow")

    def _choose_workflow(self, mode: str) -> None:
        self.model.set_mode(mode)
        self.editor.show_wizard("setup")
        self.show_page("workflow")

    def _start_run(self) -> None:
        self.show_page("runs")
        self.run_page.start()

    def _open_campaign(self, path: str) -> None:
        self.results_page.set_folder(path)
        self.show_page("results")

    # ----------------------------------------------------------------- theme
    def toggle_theme(self) -> None:
        self.theme.toggle()

    def _restyle(self, *_: Any) -> None:
        pal = self.theme.palette
        for key, icon, _caption in PAGES:
            self.buttons[key].setIcon(make_icon(icon, pal.rail_text, pal.on_accent))
        dark = self.theme.name == "dark"
        self.theme_button.setText("Light" if dark else "Dark")
        self.theme_button.setIcon(make_icon("sun" if dark else "moon", pal.rail_text))
        for chart_owner in (self.dashboard,):
            chart_owner.update()
        self.dashboard.chart.update()

    # ------------------------------------------------------------------ menu
    def _build_menu(self) -> None:
        file_menu = self.menuBar().addMenu("&File")
        for text, shortcut, slot in (
            ("&New", QKeySequence.StandardKey.New, self.action_new),
            ("&Open configuration…", QKeySequence.StandardKey.Open, self.action_open),
            ("&Save", QKeySequence.StandardKey.Save, self.action_save),
            ("Save &as…", QKeySequence.StandardKey.SaveAs, self.action_save_as),
        ):
            act = QAction(text, self)
            act.setShortcut(shortcut)
            act.triggered.connect(slot)
            file_menu.addAction(act)
        file_menu.addSeparator()
        quit_act = QAction("&Quit", self)
        quit_act.setShortcut(QKeySequence.StandardKey.Quit)
        quit_act.triggered.connect(self.close)
        file_menu.addAction(quit_act)
        view = self.menuBar().addMenu("&View")
        dark = QAction("Dark mode", self)
        dark.setCheckable(True)
        dark.setChecked(self.theme.name == "dark")
        dark.triggered.connect(self.toggle_theme)
        self.theme.changed.connect(lambda name: dark.setChecked(name == "dark"))
        view.addAction(dark)

    # -------------------------------------------------------------- reactions
    def _on_validated(self, report: object) -> None:
        errors = len(report.errors)  # type: ignore[attr-defined]
        warns = len(report.warnings)  # type: ignore[attr-defined]
        self._summary.setText(
            ("✔ valid" if errors == 0 else f"✖ {errors} problem(s)")
            + (f"   ⚠ {warns} warning(s)" if warns else "")
        )
        self._update_title()

    def _update_title(self, *_: Any) -> None:
        name = self.model.path.name if self.model.path else "untitled"
        star = "*" if self.model.dirty else ""
        busy = "  [running]" if self.runner.busy else ""
        self.setWindowTitle(f"OpenDeNovo {__version__} — {name}{star}{busy}")

    def _on_run_started(self) -> None:
        self._update_title()
        self.dashboard.set_active_runs(
            [
                {
                    "name": self.model.get("project_name", "run"),
                    "stage": "starting",
                    "progress": 0.0,
                }
            ]
        )

    def _on_run_progress(self, event: Any) -> None:
        self.dashboard.set_active_runs(
            [
                {
                    "name": self.model.get("project_name", "run"),
                    "stage": f"{event.stage.value}: {event.message}",
                    "progress": event.overall,
                }
            ]
        )

    def _on_run_finished(self, _job: object) -> None:
        self._update_title()
        self.dashboard.set_active_runs([])
        self.dashboard.refresh()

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
        self.editor.show_wizard("review")
        self.show_page("workflow")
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

    def closeEvent(self, event: Any) -> None:  # noqa: N802 (Qt API)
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
