"""Guided parameter row: pick a labelled option (one is recommended) or type a value."""

from __future__ import annotations

from typing import Any

from PySide6.QtWidgets import QButtonGroup, QHBoxLayout, QLabel, QPushButton, QWidget

from opendenovo.gui.editors import Editor, build_editor
from opendenovo.service.recommendations import Recommendation

_CUSTOM = object()


class ChoiceRow(Editor):
    """Option buttons with a ★ on the recommended one, a reason line, and *Custom*.

    The custom box is the ordinary editor for the field, so any valid value can still
    be typed.
    """

    def __init__(self, field: dict[str, Any], recommendation: Recommendation) -> None:
        super().__init__()
        self.field = field
        self._rec = recommendation
        self._buttons = QButtonGroup(self)
        self._buttons.setExclusive(True)
        self._values: dict[int, Any] = {}
        self._holder = QWidget()
        self._holder_lay = QHBoxLayout(self._holder)
        self._holder_lay.setContentsMargins(0, 0, 0, 0)
        self._holder_lay.setSpacing(6)
        self._row.addWidget(self._holder, 1)
        self.custom_editor = build_editor(field)
        self.custom_editor.valueChanged.connect(self._custom_changed)
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setProperty("muted", True)
        self._outer.addWidget(self.note)
        self._outer.addWidget(self.custom_editor)
        self._build(recommendation)
        self._buttons.idClicked.connect(self._clicked)

    # ---------------------------------------------------------------- building
    def _build(self, rec: Recommendation) -> None:
        for button in list(self._buttons.buttons()):
            self._buttons.removeButton(button)
            button.setParent(None)
        self._values.clear()
        for i, opt in enumerate(rec.options):
            star = (
                "★ "
                if opt.value == rec.recommended
                and not isinstance(opt.value, bool)
                or opt.value is rec.recommended
                else ""
            )
            button = QPushButton(f"{star}{opt.label}")
            button.setCheckable(True)
            button.setProperty("choice", True)
            button.setToolTip(opt.note)
            self._buttons.addButton(button, i)
            self._holder_lay.addWidget(button)
            self._values[i] = opt.value
        custom = QPushButton("Custom…")
        custom.setCheckable(True)
        custom.setProperty("choice", True)
        custom.setToolTip("Type any value")
        self._custom_id = len(rec.options)
        self._buttons.addButton(custom, self._custom_id)
        self._holder_lay.addWidget(custom)
        self._values[self._custom_id] = _CUSTOM
        self._rec = rec
        self._refresh_note()

    def set_recommendation(self, rec: Recommendation) -> None:
        """Replace the options (e.g. the generator engine changed)."""
        if rec == self._rec:
            return
        current = self.value()
        self._build(rec)
        self.setValue(current)

    # ------------------------------------------------------------------ values
    def value(self) -> Any:
        chosen = self._values.get(self._buttons.checkedId(), _CUSTOM)
        return self.custom_editor.value() if chosen is _CUSTOM else chosen

    def setValue(self, value: Any) -> None:
        opt = self._rec.option_for(value)
        was = self._buttons.blockSignals(True)
        try:
            if opt is not None:
                index = self._rec.options.index(opt)
                self._buttons.button(index).setChecked(True)
            else:
                self._buttons.button(self._custom_id).setChecked(True)
                self.custom_editor.setValue(value)
        finally:
            self._buttons.blockSignals(was)
        self._sync_custom_visibility()
        self._refresh_note()

    def is_recommended(self) -> bool:
        return self._rec.option_for(self.value()) is self._rec.option_for(
            self._rec.recommended
        )

    def use_recommended(self) -> None:
        self.setValue(self._rec.recommended)
        self.valueChanged.emit()

    # ------------------------------------------------------------------- slots
    def _clicked(self, button_id: int) -> None:
        if self._values[button_id] is _CUSTOM:
            self.custom_editor.setValue(self.custom_editor.value())
        self._sync_custom_visibility()
        self._refresh_note()
        self.valueChanged.emit()

    def _custom_changed(self) -> None:
        if self._buttons.checkedId() == self._custom_id:
            self.valueChanged.emit()

    def _sync_custom_visibility(self) -> None:
        self.custom_editor.setVisible(self._buttons.checkedId() == self._custom_id)

    def _refresh_note(self) -> None:
        opt = (
            self._rec.option_for(self.value())
            if self._buttons.checkedId() >= 0
            else None
        )
        best = self._rec.option_for(self._rec.recommended)
        parts = []
        if opt is not None:
            parts.append(opt.note)
        if best is not None:
            if opt is best:
                parts.append(f"★ Recommended: {self._rec.why}")
            else:
                parts.append(f"★ Recommended is “{best.label}”: {self._rec.why}")
        self.note.setText("  ".join(parts))

    def setEnabled(self, enabled: bool) -> None:  # noqa: N802 (Qt API)
        super().setEnabled(enabled)
        self.custom_editor.setEnabled(enabled)
