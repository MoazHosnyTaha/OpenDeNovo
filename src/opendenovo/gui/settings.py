"""Small persistent application settings."""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import QSettings


def _settings() -> QSettings:
    """The settings store; ``OPENDENOVO_SETTINGS=<file.ini>`` redirects it (tests)."""
    override = os.environ.get("OPENDENOVO_SETTINGS")
    if override:
        return QSettings(override, QSettings.Format.IniFormat)
    return QSettings("OpenDeNovo", "OpenDeNovo")


def store() -> QSettings:
    return _settings()


def _write(key: str, value: str) -> None:
    store = _settings()
    store.setValue(key, value)
    store.sync()  # Flush now: a temporary QSettings may never be written otherwise.


def default_workspace() -> Path:
    return Path.home() / "OpenDeNovo"


def workspace() -> Path:
    """Folder where new runs are created and the dashboard looks for results."""
    saved = _settings().value("workspace", "")
    return Path(str(saved)).expanduser() if saved else default_workspace()


def set_workspace(path: str | Path) -> None:
    _write("workspace", str(path))


def registry_path() -> Path:
    """Where the list of runs is kept: it must not depend on the chosen workspace."""
    override = os.environ.get("OPENDENOVO_SETTINGS")
    if override:
        return Path(override).with_name("runs.json")
    return Path.home() / ".opendenovo" / "runs.json"


def run_limits() -> tuple[int, int]:
    """(runs at once, docking runs at once)."""
    s = _settings()
    return int(s.value("max_parallel", 2)), int(s.value("max_heavy", 1))  # type: ignore[arg-type]


def set_run_limits(max_parallel: int, max_heavy: int) -> None:
    store = _settings()
    store.setValue("max_parallel", int(max_parallel))
    store.setValue("max_heavy", int(max_heavy))
    store.sync()
