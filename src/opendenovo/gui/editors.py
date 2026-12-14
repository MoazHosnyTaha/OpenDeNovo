"""Small input widgets, one per field kind in the form schema."""

from __future__ import annotations

import json
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

_INT_LIMIT = 2_000_000_000
_COLORS = {"error": "#b91c1c", "warning": "#b45309"}


class Editor(QWidget):
    """Common interface: ``value()``, ``setValue()``, ``valueChanged`` and a problem
    line shown under the input."""

    valueChanged = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._outer = QVBoxLayout(self)
        self._outer.setContentsMargins(0, 0, 0, 0)
        self._outer.setSpacing(2)
        self._row = QHBoxLayout()
        self._row.setContentsMargins(0, 0, 0, 0)
        self._outer.addLayout(self._row)
        self._problem = QLabel()
        self._problem.setWordWrap(True)
        self._problem.hide()
        self._outer.addWidget(self._problem)

    # -- to override
    def value(self) -> Any:  # pragma: no cover - interface
        raise NotImplementedError

    def setValue(self, value: Any) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def _blocked(self, widget: QWidget, fn: Any) -> None:
        was = widget.blockSignals(True)
        try:
            fn()
        finally:
            widget.blockSignals(was)

    # -- shared
    def setProblem(self, message: str | None, severity: str = "error") -> None:
        if not message:
            self._problem.hide()
            self._problem.setText("")
            return
        icon = "✖" if severity == "error" else "⚠"
        self._problem.setText(f"{icon} {message}")
        self._problem.setStyleSheet(
            f"color: {_COLORS.get(severity, '#b91c1c')}; font-size: 11px;"
        )
        self._problem.show()

    def problemText(self) -> str:
        return self._problem.text() if not self._problem.isHidden() else ""


class BoolEditor(Editor):
    def __init__(self) -> None:
        super().__init__()
        self.box = QCheckBox()
        self._row.addWidget(self.box)
        self._row.addStretch(1)
        self.box.toggled.connect(self.valueChanged)

    def value(self) -> bool:
        return self.box.isChecked()

    def setValue(self, value: Any) -> None:
        self._blocked(self.box, lambda: self.box.setChecked(bool(value)))


class IntEditor(Editor):
    def __init__(self, field: dict[str, Any]) -> None:
        super().__init__()
        self.spin = QSpinBox()
        low = field.get("min", field.get("exclusive_min", -_INT_LIMIT - 1))
        if "exclusive_min" in field and "min" not in field:
            low = int(field["exclusive_min"]) + 1
        self.spin.setRange(int(low), int(field.get("max", _INT_LIMIT)))
        if field.get("unit"):
            self.spin.setSuffix(f" {field['unit']}")
        self.spin.setMinimumWidth(110)
        self.spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.PlusMinus)
        self._row.addWidget(self.spin)
        self._row.addStretch(1)
        self.spin.valueChanged.connect(self.valueChanged)

    def value(self) -> int:
        return int(self.spin.value())

    def setValue(self, value: Any) -> None:
        self._blocked(self.spin, lambda: self.spin.setValue(int(value or 0)))


def _make_float_spin(field: dict[str, Any]) -> QDoubleSpinBox:
    default = field.get("default")
    small = isinstance(default, int | float) and 0 < abs(default) < 0.01
    spin = QDoubleSpinBox()
    spin.setDecimals(8 if small else 3)
    low = field.get("min", -1e9)
    if "exclusive_min" in field and "min" not in field:
        low = float(field["exclusive_min"]) + 10 ** -spin.decimals()
    spin.setRange(float(low), float(field.get("max", 1e9)))
    spin.setSingleStep(0.1 if not small else 1e-5)
    if field.get("unit"):
        spin.setSuffix(f" {field['unit']}")
    spin.setMinimumWidth(110)
    spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.PlusMinus)
    return spin


class FloatEditor(Editor):
    def __init__(self, field: dict[str, Any]) -> None:
        super().__init__()
        self.spin = _make_float_spin(field)
        self._row.addWidget(self.spin)
        self._row.addStretch(1)
        self.spin.valueChanged.connect(self.valueChanged)

    def value(self) -> float:
        return float(self.spin.value())

    def setValue(self, value: Any) -> None:
        self._blocked(self.spin, lambda: self.spin.setValue(float(value or 0.0)))


class StrEditor(Editor):
    def __init__(self) -> None:
        super().__init__()
        self.edit = QLineEdit()
        self._row.addWidget(self.edit, 1)
        self.edit.textChanged.connect(self.valueChanged)

    def value(self) -> str:
        return self.edit.text()

    def setValue(self, value: Any) -> None:
        self._blocked(
            self.edit, lambda: self.edit.setText("" if value is None else str(value))
        )


class PathEditor(StrEditor):
    def __init__(self, label: str = "") -> None:
        super().__init__()
        self._title = label or "Choose file"
        button = QPushButton("Browse…")
        button.clicked.connect(self._browse)
        self._row.addWidget(button)

    def _browse(self) -> None:
        current = self.edit.text()
        # A folder-looking value selects a folder, anything else a file.
        if any(k in self._title.lower() for k in ("folder", "directory")):
            chosen = QFileDialog.getExistingDirectory(self, self._title, current)
        else:
            chosen, _ = QFileDialog.getOpenFileName(self, self._title, current)
        if chosen:
            self.edit.setText(chosen)


class ChoiceEditor(Editor):
    def __init__(self, choices: list[Any]) -> None:
        super().__init__()
        self.combo = QComboBox()
        for choice in choices:
            self.combo.addItem(str(choice), choice)
        self._row.addWidget(self.combo)
        self._row.addStretch(1)
        self.combo.currentIndexChanged.connect(self.valueChanged)

    def value(self) -> Any:
        return self.combo.currentData()

    def setValue(self, value: Any) -> None:
        index = self.combo.findData(value)
        self._blocked(self.combo, lambda: self.combo.setCurrentIndex(max(index, 0)))


class TupleEditor(Editor):
    def __init__(self, field: dict[str, Any]) -> None:
        super().__init__()
        self.spins: list[QDoubleSpinBox] = []
        for _ in range(int(field.get("length", 2))):
            spin = _make_float_spin({**field, "default": None, "unit": None})
            spin.setMinimumWidth(90)
            spin.valueChanged.connect(self.valueChanged)
            self._row.addWidget(spin)
            self.spins.append(spin)
        if field.get("unit"):
            self._row.addWidget(QLabel(field["unit"]))
        self._row.addStretch(1)

    def value(self) -> list[float]:
        return [float(s.value()) for s in self.spins]

    def setValue(self, value: Any) -> None:
        values = list(value or [0.0] * len(self.spins))
        for spin, v in zip(self.spins, values, strict=False):
            self._blocked(spin, lambda s=spin, x=v: s.setValue(float(x)))


class ListEditor(Editor):
    """A list of strings, one per line."""

    def __init__(self) -> None:
        super().__init__()
        self.text = QPlainTextEdit()
        self.text.setFixedHeight(64)
        self.text.setPlaceholderText("one entry per line")
        self._row.addWidget(self.text, 1)
        self.text.textChanged.connect(self.valueChanged)

    def value(self) -> list[str]:
        return [ln.strip() for ln in self.text.toPlainText().splitlines() if ln.strip()]

    def setValue(self, value: Any) -> None:
        self._blocked(self.text, lambda: self.text.setPlainText("\n".join(value or [])))


class JsonEditor(Editor):
    """Free-form mapping (plugin parameters) edited as JSON text."""

    def __init__(self) -> None:
        super().__init__()
        self.edit = QLineEdit()
        self.edit.setPlaceholderText('{"key": "value"}')
        self._row.addWidget(self.edit, 1)
        self.edit.editingFinished.connect(self._finish)
        self._last: Any = {}

    def _finish(self) -> None:
        text = self.edit.text().strip()
        try:
            parsed = json.loads(text) if text else {}
        except ValueError:
            self.setProblem("Not valid JSON.")
            return
        if not isinstance(parsed, dict):
            self.setProblem('Must be a JSON object, like {"a": 1}.')
            return
        self.setProblem(None)
        if parsed != self._last:
            self._last = parsed
            self.valueChanged.emit()

    def value(self) -> dict[str, Any]:
        return self._last

    def setValue(self, value: Any) -> None:
        self._last = dict(value or {})
        self._blocked(
            self.edit,
            lambda: self.edit.setText(json.dumps(self._last) if self._last else ""),
        )


class NullableEditor(Editor):
    """Wraps an editor with a checkbox: unchecked means "not set" (``None``)."""

    def __init__(self, inner: Editor) -> None:
        super().__init__()
        self.inner = inner
        self.check = QCheckBox("Set")
        self._row.addWidget(self.check)
        self._row.addWidget(inner, 1)
        inner.setEnabled(False)
        self.check.toggled.connect(self._toggled)
        inner.valueChanged.connect(self.valueChanged)

    def _toggled(self, on: bool) -> None:
        self.inner.setEnabled(on)
        self.valueChanged.emit()

    def value(self) -> Any:
        return self.inner.value() if self.check.isChecked() else None

    def setValue(self, value: Any) -> None:
        self._blocked(self.check, lambda: self.check.setChecked(value is not None))
        self.inner.setEnabled(value is not None)
        if value is not None:
            self.inner.setValue(value)

    def setProblem(self, message: str | None, severity: str = "error") -> None:
        self.inner.setProblem(message, severity)

    def problemText(self) -> str:
        return self.inner.problemText()


def build_editor(field: dict[str, Any]) -> Editor:
    """The right input widget for one form-schema field description."""
    kind = field["kind"]
    inner: Editor
    if kind == "bool":
        return BoolEditor()
    if kind == "choice":
        return ChoiceEditor(field["choices"])
    if kind == "int":
        inner = IntEditor(field)
    elif kind == "float":
        inner = FloatEditor(field)
    elif kind == "path":
        inner = PathEditor(field.get("label", ""))
    elif kind == "tuple":
        return TupleEditor(field)
    elif kind == "list":
        return ListEditor()
    elif kind == "object":
        return JsonEditor()
    else:
        inner = StrEditor()
    return NullableEditor(inner) if field.get("nullable") else inner


__all__ = ["Editor", "NullableEditor", "Qt", "build_editor"]
