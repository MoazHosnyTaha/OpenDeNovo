"""Run step: check, start, watch, stop."""

from __future__ import annotations

import time
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from opendenovo.automation.events import ProgressEvent
from opendenovo.gui.jobs import JobRunner
from opendenovo.gui.model import ConfigModel
from opendenovo.service import ValidationReport, run_config


def blocking_problems(report: ValidationReport) -> list[str]:
    """What stops a run: errors, plus input files that are missing or not chosen."""
    blockers = [f"{p.path or 'config'}: {p.message}" for p in report.errors]
    for p in report.warnings:
        missing = "no file chosen" in p.message or "not found" in p.message
        if missing and p.path.endswith(("_path", "_executable")):
            blockers.append(f"{p.path}: {p.message}")
    return blockers


class RunPage(QWidget):
    def __init__(self, model: ConfigModel, runner: JobRunner) -> None:
        super().__init__()
        self.model = model
        self.runner = runner
        self._started = 0.0
        self._report: Path | None = None
        self._running_here = False

        layout = QVBoxLayout(self)
        self.checks = QLabel()
        self.checks.setWordWrap(True)
        self.checks.setTextFormat(Qt.TextFormat.RichText)
        layout.addWidget(self.checks)

        row = QHBoxLayout()
        self.triage = QCheckBox(
            "Run triage after generation (filters, rescoring, report)"
        )
        self.triage.setChecked(True)
        self.run_btn = QPushButton("Run")
        self.run_btn.setDefault(True)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setEnabled(False)
        self.report_btn = QPushButton("Open report")
        self.report_btn.setEnabled(False)
        self.folder_btn = QPushButton("Open folder")
        row.addWidget(self.triage, 1)
        for b in (self.run_btn, self.stop_btn, self.report_btn, self.folder_btn):
            row.addWidget(b)
        layout.addLayout(row)

        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        layout.addWidget(self.bar)
        self.status = QLabel("Ready.")
        layout.addWidget(self.status)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(5000)
        layout.addWidget(self.log, 1)

        self.run_btn.clicked.connect(self.start)
        self.stop_btn.clicked.connect(self.stop)
        self.report_btn.clicked.connect(self._open_report)
        self.folder_btn.clicked.connect(self._open_folder)
        runner.progress.connect(self._on_progress)
        runner.finished.connect(self._on_finished)
        model.validated.connect(self.show_report)
        self._clock = QTimer(self)
        self._clock.timeout.connect(self._tick)
        self.show_report(model.report)

    # -------------------------------------------------------------- readiness
    def show_report(self, report: ValidationReport) -> None:
        blockers = blocking_problems(report)
        if not blockers:
            head = "<b style='color:#15803d'>✔ Ready to run.</b>"
        else:
            head = (
                f"<b style='color:#b91c1c'>✖ {len(blockers)} thing(s) to fix "
                "before running:</b>"
            )
        items = [
            f"<li style='color:#b91c1c'>{p.path or 'config'}: {p.message}</li>"
            for p in report.errors
        ] + [
            f"<li style='color:#b45309'>{p.path or 'config'}: {p.message}</li>"
            for p in report.warnings
        ]
        self.checks.setText(head + ("<ul>" + "".join(items) + "</ul>" if items else ""))
        self.run_btn.setEnabled(not blockers and not self.runner.busy)

    # ------------------------------------------------------------------ control
    def start(self) -> None:
        if self.runner.busy or blocking_problems(self.model.report):
            return
        data = self.model.snapshot()
        with_triage = self.triage.isChecked()
        self.log.clear()
        self.bar.setValue(0)
        self._report = None
        self.report_btn.setEnabled(False)
        self._running_here = True
        self._started = time.perf_counter()
        self._clock.start(1000)
        self.run_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.status.setText("Starting…")
        self.runner.run(
            lambda emit, cancel: run_config(data, emit, cancel, with_triage), "run"
        )

    def stop(self) -> None:
        self.stop_btn.setEnabled(False)
        self.status.setText("Stopping after the current step…")
        self.runner.cancel()

    def _tick(self) -> None:
        elapsed = int(time.perf_counter() - self._started)
        text = self.status.text().split("  ·  ")[0]
        self.status.setText(f"{text}  ·  {elapsed // 60}:{elapsed % 60:02d}")

    def _on_progress(self, event: ProgressEvent) -> None:
        if not self._running_here:
            return
        self.bar.setValue(int(event.overall * 1000))
        self.status.setText(f"{event.stage.value}: {event.message}")
        if event.status != "progress" or event.data.get("step") is None:
            self.log.appendPlainText(f"[{event.stage.value}] {event.message}")
        else:
            self.log.appendPlainText(f"  {event.message}")

    def _on_finished(self, job: object) -> None:
        if not self._running_here:
            return
        self._running_here = False
        self._clock.stop()
        self.stop_btn.setEnabled(False)
        self.run_btn.setEnabled(not blocking_problems(self.model.report))
        state = job.state  # type: ignore[attr-defined]
        if state == "completed":
            result = job.result  # type: ignore[attr-defined]
            self.bar.setValue(1000)
            self.status.setText(f"Finished in {result.elapsed_seconds:.0f} s.")
            if result.report_html:
                self._report = Path(result.report_html)
                self.report_btn.setEnabled(True)
        elif state == "cancelled":
            self.status.setText("Stopped. Partial results are in the output folder.")
        else:
            self.status.setText(f"Failed: {job.error}")  # type: ignore[attr-defined]
            self.log.appendPlainText(f"FAILED: {job.error}")  # type: ignore[attr-defined]

    def _out_dir(self) -> Path:
        return Path(str(self.model.get("output_dir", "."))).expanduser()

    def _open_report(self) -> None:
        if self._report and self._report.is_file():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._report)))

    def _open_folder(self) -> None:
        folder = self._out_dir()
        folder.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder.resolve())))
