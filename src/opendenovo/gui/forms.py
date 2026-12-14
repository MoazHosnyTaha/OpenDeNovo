"""Schema-driven settings forms."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFormLayout,
    QGroupBox,
    QLabel,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from opendenovo.gui.choices import ChoiceRow
from opendenovo.gui.context import CapabilityStore
from opendenovo.gui.editors import Editor, build_editor
from opendenovo.gui.model import ConfigModel
from opendenovo.service import ValidationReport
from opendenovo.service.recommendations import recommend


def _label_text(field: dict[str, Any]) -> str:
    return field["label"] + (" *" if field.get("required") else "")


class SectionForm(QWidget):
    """Form for one schema section: a group box per field group, one row per field.

    Everything about the rows (type, bounds, label, help, unit, advanced flag,
    "applies when") comes from :func:`opendenovo.service.config_form_schema`; nothing
    here is specific to any one setting.
    """

    def __init__(
        self,
        model: ConfigModel,
        section: dict[str, Any],
        store: CapabilityStore | None = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.section = section
        self.store = store
        self.rows: dict[str, tuple[QLabel, Editor, dict[str, Any]]] = {}
        self._show_advanced = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        groups: dict[str, QFormLayout] = {}
        boxes: dict[str, QGroupBox] = {}
        for field in section["fields"]:
            name = field.get("group") or section["title"]
            if name not in groups:
                box = QGroupBox(name.replace("&", "&&"))  # "&" would be a mnemonic
                form = QFormLayout(box)
                form.setFieldGrowthPolicy(
                    QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow
                )
                form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
                layout.addWidget(box)
                groups[name], boxes[name] = form, box
            label = QLabel(_label_text(field))
            label.setToolTip(field["help"])
            rec = recommend(field["path"], self._context())
            editor = (
                ChoiceRow(field, rec)
                if rec is not None and field["kind"] != "tuple"
                else build_editor(field)
            )
            editor.setToolTip(field["help"])
            editor.valueChanged.connect(self._on_edit)
            groups[name].addRow(label, editor)
            self.rows[field["path"]] = (label, editor, field)
        self._boxes = boxes
        layout.addStretch(1)
        model.changed.connect(self._on_model_changed)
        model.validated.connect(self.show_problems)
        if store is not None:
            store.changed.connect(lambda _caps: self._refresh_recommendations())
        self.refresh()
        self.show_problems(model.report)

    # ---------------------------------------------------------------- editing
    def _on_edit(self) -> None:
        sender = self.sender()
        for path, (_, editor, _) in self.rows.items():
            if editor is sender:
                self.model.set(path, editor.value())
                return

    def _context(self) -> Any:
        engine = self.model.get("generator.engine", "genetic_brics")
        if self.store is not None:
            return self.store.context(self.model.mode, engine)
        from opendenovo.service.recommendations import Context

        return Context(mode=self.model.mode, engine=engine)

    def _refresh_recommendations(self) -> None:
        ctx = self._context()
        for path, (_, editor, _field) in self.rows.items():
            if isinstance(editor, ChoiceRow):
                rec = recommend(path, ctx)
                if rec is not None:
                    editor.set_recommendation(rec)

    def _on_model_changed(self, path: str) -> None:
        self._refresh_recommendations()  # The mode or engine may have changed.
        if path == "" or path in self.rows:
            self.refresh()
        else:
            self._apply_visibility()  # A controlling field may have changed.

    def refresh(self) -> None:
        for path, (_, editor, field) in self.rows.items():
            value = self.model.get(path)
            if value is None and not field.get("nullable"):
                value = field.get("default")
            editor.setValue(value)
        self._apply_visibility()

    # ------------------------------------------------------------- visibility
    def set_show_advanced(self, show: bool) -> None:
        self._show_advanced = show
        self._apply_visibility()

    def _applies(self, field: dict[str, Any]) -> bool:
        condition = field.get("applies_when")
        if not condition:
            return True
        for key, allowed in condition.items():
            value = self.model.get(key)
            text = str(value).lower() if value is not None else ""
            if text not in allowed:
                return False
        return True

    def _apply_visibility(self) -> None:
        shown_groups: set[str] = set()
        for _, (label, editor, field) in self.rows.items():
            visible = self._show_advanced or not field.get("advanced")
            label.setVisible(visible)
            editor.setVisible(visible)
            applies = self._applies(field)
            label.setEnabled(applies)
            editor.setEnabled(applies)
            if visible:
                shown_groups.add(field.get("group") or self.section["title"])
        for name, box in self._boxes.items():
            box.setVisible(name in shown_groups)

    # ----------------------------------------------------------------- problems
    def show_problems(self, report: ValidationReport) -> None:
        by_path = {p.path: p for p in report.problems}
        for path, (_, editor, _) in self.rows.items():
            problem = by_path.get(path)
            editor.setProblem(
                problem.message if problem else None,
                problem.severity if problem else "error",
            )


def scrollable(widget: QWidget) -> QScrollArea:
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QScrollArea.Shape.NoFrame)
    area.setWidget(widget)
    return area
