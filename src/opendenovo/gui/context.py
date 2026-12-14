"""Shared knowledge about this computer (GPU, installed tools), probed once."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QObject, Signal

from opendenovo.automation.capabilities import Capabilities, detect_capabilities
from opendenovo.gui.jobs import JobRunner
from opendenovo.service.recommendations import Context


class CapabilityStore(QObject):
    """Detects capabilities in the background; widgets read :attr:`caps` and listen
    to :attr:`changed`."""

    changed = Signal(object)  # Capabilities

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.caps: Capabilities | None = None
        self._runner = JobRunner(self)
        self._runner.finished.connect(self._done)

    def ensure(self) -> None:
        """Start probing unless already known or in progress."""
        if self.caps is None and not self._runner.busy:
            self._runner.run(lambda emit, cancel: detect_capabilities(), "probe")

    def set(self, caps: Capabilities) -> None:
        self.caps = caps
        self.changed.emit(caps)

    def _done(self, job: Any) -> None:
        if job.state == "completed":
            self.set(job.result)

    def context(self, mode: str = "hybrid", engine: str = "genetic_brics") -> Context:
        return Context.from_capabilities(self.caps, mode, engine)
