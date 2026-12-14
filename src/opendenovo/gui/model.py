"""The configuration being edited: one dict, validated after every change."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml
from PySide6.QtCore import QObject, Signal

from opendenovo.service import ValidationReport, default_config, validate_config

_MODE_BLOCKS = {"sbdd": ("sbdd",), "lbdd": ("lbdd",), "hybrid": ("sbdd", "lbdd")}
# Scoring objectives that cannot run without a given section.
_NEEDS_SECTION = {
    "unidock": "sbdd",
    "roshambo": "lbdd",
    "rdkit_shape": "lbdd",
    "scaffold_novelty": "lbdd",
}
_DEFAULT_OBJECTIVE = {"sbdd": "unidock", "lbdd": "rdkit_shape"}


class ConfigModel(QObject):
    """Holds the master configuration as plain data (the same shape as the YAML).

    Every widget reads and writes through :meth:`get` / :meth:`set` with dotted paths
    (``generator.batch_size``). After a change the whole configuration is validated by
    :func:`opendenovo.service.validate_config`, so the GUI shows exactly the same
    errors as ``opendenovo validate-config``.
    """

    changed = Signal(str)  # Path that changed; "" when the whole config was replaced.
    validated = Signal(object)  # ValidationReport

    def __init__(self, data: dict[str, Any] | None = None) -> None:
        super().__init__()
        self._data: dict[str, Any] = (
            deepcopy(data) if data else default_config("hybrid")
        )
        self._stash: dict[str, Any] = {}
        self._report: ValidationReport = validate_config(self._data)
        self.path: Path | None = None  # File the config was loaded from / saved to.
        self.dirty = False

    # ------------------------------------------------------------------ reading
    @property
    def data(self) -> dict[str, Any]:
        return self._data

    @property
    def report(self) -> ValidationReport:
        return self._report

    @property
    def mode(self) -> str:
        return str(self._data.get("mode", "hybrid"))

    def snapshot(self) -> dict[str, Any]:
        return deepcopy(self._data)

    def get(self, path: str, default: Any = None) -> Any:
        node: Any = self._data
        for part in path.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    # ------------------------------------------------------------------ writing
    def set(self, path: str, value: Any) -> None:
        if path == "mode":
            self.set_mode(str(value))
            return
        node = self._data
        parts = path.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        if node.get(parts[-1]) == value:
            return
        node[parts[-1]] = value
        self.dirty = True
        self.changed.emit(path)
        self.revalidate()

    def set_mode(self, mode: str) -> None:
        """Switch workflow; sections the new mode needs are restored or created."""
        if mode == self._data.get("mode"):
            return
        for block in ("sbdd", "lbdd"):  # Park sections the new mode does not use.
            if block in self._data and block not in _MODE_BLOCKS.get(mode, ()):
                self._stash[block] = self._data.pop(block)
        self._data["mode"] = mode
        defaults = default_config(mode)
        for block in _MODE_BLOCKS.get(mode, ()):
            if block not in self._data:
                self._data[block] = self._stash.pop(block, None) or defaults[block]
        active = _MODE_BLOCKS.get(mode, ())
        scoring: list[dict[str, Any]] = [
            c
            for c in self._data.get("scoring", [])
            if _NEEDS_SECTION.get(str(c.get("name")), "") in ("", *active)
        ]
        defaults_by_name = {c["name"]: c for c in defaults["scoring"]}
        for block in active:  # Each active workflow needs its signature objective.
            names = {c.get("name") for c in scoring}
            if not any(_NEEDS_SECTION.get(str(n)) == block for n in names):
                objective = defaults_by_name[_DEFAULT_OBJECTIVE[block]]
                scoring.insert(0 if block == "sbdd" else len(scoring), objective)
        self._data["scoring"] = scoring
        self.dirty = True
        self.changed.emit("")
        self.revalidate()

    def load(self, data: dict[str, Any], path: Path | None = None) -> None:
        """Replace the whole configuration (open file, auto-suggest, new)."""
        self._data = deepcopy(data)
        self._stash.clear()
        self.path = path
        self.dirty = False
        self.changed.emit("")
        self.revalidate()

    def new(self, mode: str = "hybrid") -> None:
        self.load(default_config(mode))

    def load_file(self, path: str | Path) -> None:
        text = Path(path).read_text(encoding="utf-8")
        data = yaml.safe_load(text)
        if not isinstance(data, dict):
            raise ValueError(
                "The file is not an OpenDeNovo configuration (YAML mapping)."
            )
        self.load(data, Path(path))

    def save_file(self, path: str | Path | None = None) -> Path:
        target = Path(path) if path else self.path
        if target is None:
            raise ValueError("No file chosen.")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            yaml.safe_dump(self._data, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        self.path = target
        self.dirty = False
        return target

    def revalidate(self) -> ValidationReport:
        self._report = validate_config(self._data)
        self.validated.emit(self._report)
        return self._report
