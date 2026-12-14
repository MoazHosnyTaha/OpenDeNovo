"""Settings editor: target, every config section and the scoring objectives."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from opendenovo.gui.forms import SectionForm, scrollable
from opendenovo.gui.jobs import JobRunner
from opendenovo.gui.model import ConfigModel
from opendenovo.gui.scoring import ScoringPage
from opendenovo.gui.target_page import TargetPage
from opendenovo.service import ValidationReport, config_form_schema

_TITLES = {
    "project": "Project",
    "prep": "Ligand preparation",
    "sbdd": "Structure-based (receptor)",
    "lbdd": "Ligand-based (references)",
    "generator": "Generator",
    "triage": "Triage",
}


class EditorPage(QWidget):
    """All settings pages with a side list, a workflow switch and an advanced toggle."""

    def __init__(self, model: ConfigModel, runner: JobRunner) -> None:
        super().__init__()
        self.setObjectName("page")
        self.model = model
        schema = config_form_schema()
        self.nav = QListWidget()
        self.nav.setFixedWidth(220)
        self.stack = QStackedWidget()
        self._page_index: dict[str, int] = {}
        self._section_modes: dict[str, list[str]] = {}
        self.forms: dict[str, SectionForm] = {}

        self.target_page = TargetPage(model, runner)
        self._add_page("target", "1 · Target (PDB)", scrollable(self.target_page))
        for section in schema["sections"]:
            form = SectionForm(model, section)
            self.forms[section["id"]] = form
            self._section_modes[section["id"]] = section["modes"]
            self._add_page(section["id"], _TITLES[section["id"]], scrollable(form))
        self.scoring_page = ScoringPage(model)
        self._add_page("scoring", "Scoring objectives", scrollable(self.scoring_page))

        head = QHBoxLayout()
        head.addWidget(QLabel("Workflow:"))
        self.mode_box = QComboBox()
        for mode, text in (
            ("sbdd", "Structure-based"),
            ("lbdd", "Ligand-based"),
            ("hybrid", "Hybrid"),
        ):
            self.mode_box.addItem(text, mode)
        self.mode_box.currentIndexChanged.connect(
            lambda: self.model.set_mode(self.mode_box.currentData())
        )
        head.addWidget(self.mode_box)
        self.advanced = QCheckBox("Show advanced settings")
        self.advanced.toggled.connect(self._toggle_advanced)
        head.addWidget(self.advanced)
        head.addStretch(1)

        body = QHBoxLayout()
        body.addWidget(self.nav)
        body.addWidget(self.stack, 1)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(20, 16, 20, 16)
        outer.addLayout(head)
        outer.addLayout(body, 1)

        self.nav.currentRowChanged.connect(self.stack.setCurrentIndex)
        self.nav.setCurrentRow(0)
        model.validated.connect(self._on_validated)
        model.changed.connect(self._on_changed)
        self._on_validated(model.report)
        self._on_changed("")

    def _add_page(self, key: str, title: str, widget: QWidget) -> None:
        self.nav.addItem(QListWidgetItem(title))
        self._page_index[key] = self.stack.addWidget(widget)

    def show_page(self, key: str) -> None:
        self.nav.setCurrentRow(self._page_index[key])

    def _toggle_advanced(self, on: bool) -> None:
        for form in self.forms.values():
            form.set_show_advanced(on)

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

    def _on_validated(self, report: ValidationReport) -> None:
        for key in self._section_modes:
            item = self.nav.item(self._page_index[key])
            prefix = f"{key}." if key != "project" else ""
            bad = any(
                p.path.startswith(prefix) if prefix else "." not in p.path
                for p in report.errors
                if p.path and not p.path.startswith("scoring")
            )
            item.setText(("✖ " if bad else "") + _TITLES[key])
        scoring_bad = any(
            p.path.startswith("scoring") or p.path == "aggregation"
            for p in report.errors
        )
        self.nav.item(self._page_index["scoring"]).setText(
            ("✖ " if scoring_bad else "") + "Scoring objectives"
        )
