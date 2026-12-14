"""Runs: every run as a card with progress, Stop, Continue and Extend."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from opendenovo.gui import settings
from opendenovo.gui.forms import scrollable
from opendenovo.gui.widgets import Badge, Card, label
from opendenovo.service.runs import RunManager, RunRecord

#: state -> (badge kind, wording)
STATE_STYLE: dict[str, tuple[str, str]] = {
    "queued": ("muted", "Waiting"),
    "running": ("accent", "Running"),
    "stopping": ("warn", "Stopping…"),
    "stopped": ("warn", "Stopped"),
    "completed": ("good", "Finished"),
    "failed": ("bad", "Failed"),
    "interrupted": ("warn", "Interrupted"),
}


class RunsBridge(QObject):
    """Hands run changes from worker threads to the GUI thread."""

    changed = Signal(object)  # RunRecord

    def __init__(self, manager: RunManager, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.manager = manager
        manager.subscribe(self.changed.emit)  # Emitting from a worker queues it.


def clock(seconds: float | None) -> str:
    if seconds is None:
        return "–"
    s = int(seconds)
    h, rest = divmod(s, 3600)
    m, sec = divmod(rest, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


class RunCard(Card):
    open_results = Signal(str)  # output folder

    def __init__(self, bridge: RunsBridge, rec: RunRecord) -> None:
        super().__init__()
        self.manager = bridge.manager
        self.run_id = rec.id
        self._rec = rec

        head = QHBoxLayout()
        self.name = label("", h2=True)
        self.mode = Badge("", "muted")
        self.state = Badge("", "muted")
        head.addWidget(self.name, 1)
        head.addWidget(self.mode)
        head.addWidget(self.state)
        self.body.addLayout(head)

        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.body.addWidget(self.bar)
        self.message = label("", muted=True)
        self.numbers = label("")
        self.body.addWidget(self.message)
        self.body.addWidget(self.numbers)

        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setToolTip(
            "Stops after the current step. Nothing is lost: Continue picks up there."
        )
        self.continue_btn = QPushButton("Continue")
        self.continue_btn.setProperty("primary", True)
        self.continue_btn.setToolTip("Carry on from the last saved step.")
        self.extend_btn = QPushButton("Add steps…")
        self.extend_btn.setToolTip(
            "Run more steps on top of what is done (e.g. 300 → 500)."
        )
        self.results_btn = QPushButton("Results")
        self.report_btn = QPushButton("Report")
        self.folder_btn = QPushButton("Folder")
        self.log_btn = QPushButton("Log")
        self.log_btn.setCheckable(True)
        self.remove_btn = QPushButton("Remove")
        buttons = QHBoxLayout()
        for b in (
            self.stop_btn,
            self.continue_btn,
            self.extend_btn,
            self.results_btn,
            self.report_btn,
            self.folder_btn,
            self.log_btn,
        ):
            buttons.addWidget(b)
        buttons.addStretch(1)
        buttons.addWidget(self.remove_btn)
        self.body.addLayout(buttons)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(2000)
        self.log.setMinimumHeight(140)
        self.log.setMaximumHeight(220)
        self.log.hide()
        self.body.addWidget(self.log)

        self.stop_btn.clicked.connect(lambda: self.manager.stop(self.run_id))
        self.continue_btn.clicked.connect(self.continue_run)
        self.extend_btn.clicked.connect(self.ask_extend)
        self.results_btn.clicked.connect(
            lambda: self.open_results.emit(self._rec.output_dir)
        )
        self.report_btn.clicked.connect(self._open_report)
        self.folder_btn.clicked.connect(self._open_folder)
        self.log_btn.toggled.connect(self._toggle_log)
        self.remove_btn.clicked.connect(self.ask_remove)
        self.update_from(rec)

    # ------------------------------------------------------------------ display
    def update_from(self, rec: RunRecord) -> None:
        self._rec = rec
        kind, text = STATE_STYLE.get(rec.state, ("muted", rec.state))
        self.name.setText(rec.name)
        self.mode.setText(rec.mode.upper())
        self.state.setText(text)
        self.state.set_kind(kind)
        self.bar.setValue(int(rec.overall * 1000))
        shown = rec.message
        if rec.error and rec.state == "failed":
            shown = rec.error
        self.message.setText(shown)
        self.stop_btn.setVisible(rec.state in ("queued", "running"))
        self.continue_btn.setVisible(rec.state in ("stopped", "interrupted", "failed"))
        self.extend_btn.setVisible(rec.state in ("completed", "stopped", "interrupted"))
        self.results_btn.setVisible(
            rec.state in ("completed", "stopped", "interrupted")
        )
        self.report_btn.setVisible(bool(rec.report_html))
        self.remove_btn.setEnabled(not rec.active)
        self.tick()
        if self.log_btn.isChecked():
            self._fill_log()

    def tick(self) -> None:
        """Refresh the numbers that change with time."""
        rec = self._rec
        try:
            elapsed = self.manager.elapsed(self.run_id)
            eta = self.manager.eta_seconds(self.run_id)
        except KeyError:
            return
        parts = []
        if rec.n_steps:
            parts.append(f"Step {rec.steps_done} of {rec.n_steps}")
        parts.append(f"time {clock(elapsed)}")
        if eta is not None:
            parts.append(f"about {clock(eta)} left")
        self.numbers.setText("   ·   ".join(parts))

    # ------------------------------------------------------------------ actions
    def continue_run(self) -> None:
        try:
            self.manager.resume(self.run_id)
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot continue", str(exc))

    def extend_to(self, n_steps: int) -> bool:
        try:
            self.manager.resume(self.run_id, n_steps=n_steps)
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot add steps", str(exc))
            return False
        return True

    def ask_extend(self) -> None:
        rec = self._rec
        done = max(rec.steps_done, 1)
        total, ok = QInputDialog.getInt(
            self,
            "Add steps",
            f"{done} steps are done. How many steps in total?",
            max(rec.n_steps, done) + max(20, done // 2),
            done + 1,
            100000,
        )
        if ok:
            self.extend_to(total)

    def ask_remove(self) -> None:
        box = QMessageBox(self)
        box.setWindowTitle("Remove run")
        box.setText(f"Remove “{self._rec.name}” from the list?")
        keep = box.addButton("Remove from list", QMessageBox.ButtonRole.AcceptRole)
        wipe = box.addButton(
            "Also delete its files", QMessageBox.ButtonRole.DestructiveRole
        )
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.exec()
        clicked = box.clickedButton()
        if clicked in (keep, wipe):
            self.remove(delete_files=clicked is wipe)

    def remove(self, delete_files: bool = False) -> None:
        self.manager.remove(self.run_id, delete_files=delete_files)

    def _toggle_log(self, on: bool) -> None:
        self.log.setVisible(on)
        if on:
            self._fill_log()

    def _fill_log(self) -> None:
        self.log.setPlainText("\n".join(self.manager.log_lines(self.run_id)))
        bar = self.log.verticalScrollBar()
        bar.setValue(bar.maximum())

    def _open_report(self) -> None:
        if self._rec.report_html and Path(self._rec.report_html).is_file():
            QDesktopServices.openUrl(QUrl.fromLocalFile(self._rec.report_html))

    def _open_folder(self) -> None:
        QDesktopServices.openUrl(QUrl.fromLocalFile(self._rec.output_dir))


class RunsPage(QWidget):
    open_results = Signal(str)

    def __init__(self, bridge: RunsBridge) -> None:
        super().__init__()
        self.setObjectName("page")
        self.bridge = bridge
        self.manager = bridge.manager
        self.cards: dict[str, RunCard] = {}

        outer = QVBoxLayout(self)
        outer.setContentsMargins(28, 24, 28, 24)
        outer.addWidget(label("Runs", h1=True))
        outer.addWidget(
            label(
                "Every run you started, with where it is. Stop keeps all work; "
                "Continue resumes at the last finished step; Add steps extends a "
                "finished run (for example 300 → 500).",
                muted=True,
            )
        )

        limits = QHBoxLayout()
        self.parallel = QSpinBox()
        self.parallel.setRange(1, 16)
        self.heavy = QSpinBox()
        self.heavy.setRange(1, 4)
        self.parallel.setValue(self.manager.max_parallel)
        self.heavy.setValue(self.manager.max_heavy)
        self.parallel.valueChanged.connect(self._limits_changed)
        self.heavy.valueChanged.connect(self._limits_changed)
        limits.addWidget(QLabel("Runs at once:"))
        limits.addWidget(self.parallel)
        limits.addWidget(QLabel("   Docking runs at once:"))
        limits.addWidget(self.heavy)
        hint = label(
            "Docking uses the graphics card, so one at a time is usually best.",
            muted=True,
        )
        limits.addWidget(hint, 1)
        outer.addLayout(limits)

        self.holder = QWidget()
        self.column = QVBoxLayout(self.holder)
        self.column.setContentsMargins(0, 0, 0, 0)
        self.column.setSpacing(12)
        self.empty = Card("No runs yet")
        self.empty.body.addWidget(
            label(
                "Pick a workflow, set the parameters and press Start run: the run "
                "appears here.",
                muted=True,
            )
        )
        self.column.addWidget(self.empty)
        self.column.addStretch(1)
        outer.addWidget(scrollable(self.holder), 1)

        bridge.changed.connect(self._on_change)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(1000)
        self.reload()

    # ------------------------------------------------------------------- content
    def reload(self) -> None:
        for rec in self.manager.runs():
            self._on_change(rec)

    def _on_change(self, rec: RunRecord) -> None:
        card = self.cards.get(rec.id)
        try:
            self.manager.get(rec.id)
        except KeyError:  # Removed.
            if card is not None:
                card.setParent(None)
                card.deleteLater()
                del self.cards[rec.id]
            self.empty.setVisible(not self.cards)
            return
        if card is None:
            card = RunCard(self.bridge, rec)
            card.open_results.connect(self.open_results)
            self.cards[rec.id] = card
            self.column.insertWidget(0, card)
        else:
            card.update_from(rec)
        self.empty.setVisible(False)
        self._reorder()

    def _reorder(self) -> None:
        order = [r.id for r in self.manager.runs()]
        for index, run_id in enumerate(order):
            card = self.cards.get(run_id)
            if card is not None and self.column.indexOf(card) != index:
                self.column.insertWidget(index, card)

    def _tick(self) -> None:
        for card in self.cards.values():
            if card._rec.state == "running":
                card.tick()

    def _limits_changed(self) -> None:
        self.manager.max_parallel = self.parallel.value()
        self.manager.max_heavy = self.heavy.value()
        settings.set_run_limits(self.parallel.value(), self.heavy.value())
        self.manager._pump()  # A raised limit may let waiting runs start.


__all__ = ["RunCard", "RunsBridge", "RunsPage", "STATE_STYLE", "clock"]
