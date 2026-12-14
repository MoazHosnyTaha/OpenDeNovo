"""Report page: choose a run, choose what goes in, get a Word document."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from opendenovo.automation.events import ProgressEvent, Stage
from opendenovo.gui.jobs import JobRunner
from opendenovo.gui.widgets import Card, label
from opendenovo.service import list_campaigns
from opendenovo.service.figures import figure_catalogue, load_run_data

DPI_CHOICES = (150, 300, 600)


def docx_available() -> bool:
    return importlib.util.find_spec("docx") is not None


class ReportPage(QWidget):
    """Builds ``report.docx`` for a finished run."""

    created = Signal(str)  # path of the new file

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("page")
        self._folder: Path | None = None
        self._campaigns: list[dict[str, Any]] = []
        self.last_path: Path | None = None
        self.runner = JobRunner(self)
        self.runner.progress.connect(self._on_progress)
        self.runner.finished.connect(self._on_finished)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(28, 24, 28, 24)
        outer.setSpacing(12)
        outer.addWidget(label("Report", h1=True))
        outer.addWidget(
            label(
                "A Word document of a finished run: summary, methods written from the settings "
                "that were really used, results with tables and figures, limitations, "
                "reproducibility details and references.",
                muted=True,
            )
        )

        body = QHBoxLayout()
        body.setSpacing(14)
        outer.addLayout(body, 1)

        # ---- left: what to report on and the text fields
        left = Card("Run and details")
        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        self.run_box = QComboBox()
        self.run_box.currentIndexChanged.connect(self._run_changed)
        self.title_edit = QLineEdit()
        self.title_edit.setPlaceholderText("De novo design report: <project>")
        self.author_edit = QLineEdit()
        self.author_edit.setPlaceholderText("Your name (optional)")
        self.hits_spin = QSpinBox()
        self.hits_spin.setRange(1, 100)
        self.hits_spin.setValue(10)
        self.dpi_box = QComboBox()
        for dpi in DPI_CHOICES:
            self.dpi_box.addItem(f"{dpi} dpi", dpi)
        self.dpi_box.setCurrentIndex(1)
        form.addRow("Run", self.run_box)
        form.addRow("Title", self.title_edit)
        form.addRow("Author", self.author_edit)
        form.addRow("Molecules in table", self.hits_spin)
        form.addRow("Figure resolution", self.dpi_box)
        left.body.addLayout(form)
        self.interactions_box = QCheckBox("Binding-site interactions of the best poses")
        self.interactions_box.setChecked(True)
        self.config_box = QCheckBox("Appendix with the full configuration")
        self.config_box.setChecked(True)
        left.body.addWidget(self.interactions_box)
        left.body.addWidget(self.config_box)
        left.body.addWidget(label("Note for the summary (optional)", muted=True))
        self.notes = QPlainTextEdit()
        self.notes.setPlaceholderText("A sentence of context, e.g. why this target.")
        self.notes.setMaximumHeight(90)
        left.body.addWidget(self.notes)
        left.body.addStretch(1)
        body.addWidget(left, 1)

        # ---- right: figures
        right = Card("Figures to include")
        self.figures = QListWidget()
        right.body.addWidget(self.figures, 1)
        pick = QHBoxLayout()
        self.all_btn = QPushButton("All")
        self.none_btn = QPushButton("None")
        pick.addWidget(self.all_btn)
        pick.addWidget(self.none_btn)
        pick.addStretch(1)
        right.body.addLayout(pick)
        body.addWidget(right, 1)
        self.all_btn.clicked.connect(lambda: self._check_all(True))
        self.none_btn.clicked.connect(lambda: self._check_all(False))

        # ---- bottom: action and status
        bottom = QHBoxLayout()
        self.create_btn = QPushButton("Create Word report…")
        self.create_btn.setProperty("primary", True)
        self.open_btn = QPushButton("Open report")
        self.folder_btn = QPushButton("Show in folder")
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setMaximumWidth(160)
        self.progress.hide()
        bottom.addWidget(self.create_btn)
        bottom.addWidget(self.open_btn)
        bottom.addWidget(self.folder_btn)
        bottom.addWidget(self.progress)
        bottom.addWidget(self.status, 1)
        outer.addLayout(bottom)
        self.create_btn.clicked.connect(self._ask_and_create)
        self.open_btn.clicked.connect(self._open)
        self.folder_btn.clicked.connect(self._show_folder)
        self._enable()

    # ------------------------------------------------------------------ content
    def set_folder(self, folder: str | Path | None) -> None:
        """List the runs found in (or at) ``folder``."""
        self._folder = Path(folder) if folder else None
        self._campaigns = []
        if self._folder is not None and self._folder.is_dir():
            self._campaigns = list_campaigns(self._folder)
            if not self._campaigns and (self._folder / "campaign.json").is_file():
                self._campaigns = list_campaigns(self._folder.parent)
        self.run_box.blockSignals(True)
        self.run_box.clear()
        for campaign in self._campaigns:
            self.run_box.addItem(
                f"{campaign['name']}  ({campaign.get('status', '')})", campaign["path"]
            )
        self.run_box.blockSignals(False)
        self._run_changed()

    def select_run(self, path: str | Path) -> bool:
        for index in range(self.run_box.count()):
            if Path(self.run_box.itemData(index)) == Path(path):
                self.run_box.setCurrentIndex(index)
                return True
        return False

    def run_path(self) -> Path | None:
        data = self.run_box.currentData()
        return Path(data) if data else None

    def _run_changed(self, _index: int = 0) -> None:
        self.figures.clear()
        path = self.run_path()
        if path is None:
            self.status.setText(
                "No finished run found. Finish a run first, or open a results folder."
            )
            self._enable()
            return
        self.status.setText("")
        data = load_run_data(path)
        for spec, why in figure_catalogue(data):
            item = QListWidgetItem(
                spec.title if why is None else f"{spec.title}  (n/a)"
            )
            item.setData(Qt.ItemDataRole.UserRole, spec.id)
            if why is None:
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(Qt.CheckState.Checked)
                item.setToolTip(spec.caption)
            else:
                item.setFlags(Qt.ItemFlag.NoItemFlags)
                item.setForeground(QColor("#9aa3b2"))
                item.setToolTip(f"Not available: {why}.")
            self.figures.addItem(item)
        self._enable()

    def chosen_figures(self) -> list[str]:
        ids = []
        for row in range(self.figures.count()):
            item = self.figures.item(row)
            if (
                item.flags() & Qt.ItemFlag.ItemIsUserCheckable
                and item.checkState() == Qt.CheckState.Checked
            ):
                ids.append(item.data(Qt.ItemDataRole.UserRole))
        return ids

    def _check_all(self, on: bool) -> None:
        for row in range(self.figures.count()):
            item = self.figures.item(row)
            if item.flags() & Qt.ItemFlag.ItemIsUserCheckable:
                item.setCheckState(
                    Qt.CheckState.Checked if on else Qt.CheckState.Unchecked
                )

    def _enable(self) -> None:
        ready = (
            docx_available() and self.run_path() is not None and not self.runner.busy
        )
        self.create_btn.setEnabled(ready)
        self.all_btn.setEnabled(self.figures.count() > 0)
        self.none_btn.setEnabled(self.figures.count() > 0)
        has = self.last_path is not None and self.last_path.is_file()
        self.open_btn.setEnabled(has)
        self.folder_btn.setEnabled(has)
        if not docx_available():
            self.status.setText(
                "Word reports need python-docx: python -m pip install python-docx"
            )

    # ----------------------------------------------------------------- creating
    def _ask_and_create(self) -> None:
        run = self.run_path()
        if run is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save report", str(run / "report.docx"), "Word document (*.docx)"
        )
        if path:
            self.create(path if path.lower().endswith(".docx") else path + ".docx")

    def create(self, path: str | Path) -> None:
        """Build the report in a background job (the page stays usable)."""
        from opendenovo.service.report import ReportOptions, build_report

        run = self.run_path()
        if run is None or self.runner.busy:
            return
        options = ReportOptions(
            title=self.title_edit.text().strip(),
            author=self.author_edit.text().strip(),
            top_hits=self.hits_spin.value(),
            figure_ids=self.chosen_figures(),
            dpi=int(self.dpi_box.currentData()),
            include_interactions=self.interactions_box.isChecked(),
            include_config=self.config_box.isChecked(),
            notes=self.notes.toPlainText(),
        )
        target = Path(path)

        def task(sink: Any, _token: Any) -> Path:
            def say(message: str) -> None:
                sink(ProgressEvent(Stage.TRIAGE, "progress", message))

            return build_report(run, target, options, progress=say)

        self.last_path = None
        self.progress.show()
        self.status.setText("Starting…")
        self.runner.run(task, name="report")
        self._enable()

    def _on_progress(self, event: ProgressEvent) -> None:
        self.status.setText(event.message + "…")

    def _on_finished(self, job: Any) -> None:
        self.progress.hide()
        if job.error:
            self.status.setText(f"The report could not be created: {job.error}")
        else:
            self.last_path = Path(job.result)
            self.status.setText(f"Saved {self.last_path}")
            self.created.emit(str(self.last_path))
        self._enable()

    def _open(self) -> None:
        if self.last_path is None:
            return
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.last_path))):
            QMessageBox.information(
                self, "Report", f"Open this file in Word:\n{self.last_path}"
            )

    def _show_folder(self) -> None:
        if self.last_path is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.last_path.parent)))
