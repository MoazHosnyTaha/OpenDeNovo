"""Bridge between worker-thread jobs and the Qt event loop."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QObject, Signal

from opendenovo.automation.events import EventSink, ProgressEvent
from opendenovo.progress import CancelToken
from opendenovo.service import BackgroundJob


class JobRunner(QObject):
    """Runs one job at a time and reports on the GUI thread.

    ``BackgroundJob`` calls back from its worker thread; emitting a Qt signal there
    makes Qt deliver it queued to this object's (GUI) thread, so slots connected to
    :attr:`progress` and :attr:`finished` may touch widgets freely.
    """

    progress = Signal(object)  # ProgressEvent
    finished = Signal(object)  # BackgroundJob
    started = Signal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.job: BackgroundJob[Any] | None = None

    @property
    def busy(self) -> bool:
        return self.job is not None and self.job.is_running

    def run(
        self, task: Callable[[EventSink, CancelToken], Any], name: str = "job"
    ) -> BackgroundJob[Any]:
        if self.busy:
            raise RuntimeError("A job is already running.")
        job: BackgroundJob[Any] = BackgroundJob(
            task, on_event=self._on_event, on_done=self._on_done, name=name
        )
        self.job = job
        self.started.emit()
        return job.start()

    def cancel(self) -> None:
        if self.job is not None:
            self.job.cancel()

    def _on_event(self, event: ProgressEvent) -> None:  # worker thread
        self.progress.emit(event)

    def _on_done(self, job: BackgroundJob[Any]) -> None:  # worker thread
        self.finished.emit(job)
