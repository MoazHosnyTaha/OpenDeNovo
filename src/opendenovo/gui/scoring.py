"""Editor for the scoring objectives (name, weight, transform, bounds, parameters)."""

from __future__ import annotations

from typing import Any

from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from opendenovo.gui.editors import ChoiceEditor, FloatEditor, JsonEditor, build_editor
from opendenovo.gui.model import ConfigModel
from opendenovo.service import ValidationReport, config_form_schema

_HELP = {
    "unidock": "Docking score from Uni-Dock (structure-based).",
    "rdkit_shape": "3D shape/pharmacophore similarity to the reference ligands.",
    "qed": "Drug-likeness (QED).",
    "sa_score": "Synthetic accessibility (lower is easier to make).",
}


class ComponentRow(QFrame):
    """One scoring objective."""

    def __init__(self, names: list[str], fields: dict[str, dict[str, Any]]) -> None:
        super().__init__()
        self.setFrameShape(QFrame.Shape.StyledPanel)
        outer = QVBoxLayout(self)
        top = QHBoxLayout()
        self.name = QComboBox()
        self.name.setEditable(
            True
        )  # Allows plugin scorers that are not registered yet.
        self.name.addItems(names)
        self.weight: FloatEditor = build_editor(fields["weight"])  # type: ignore[assignment]
        self.transform: ChoiceEditor = build_editor(fields["transform"])  # type: ignore[assignment]
        self.remove = QPushButton("Remove")
        top.addWidget(QLabel("Objective"))
        top.addWidget(self.name, 1)
        top.addWidget(QLabel("Weight"))
        top.addWidget(self.weight)
        top.addWidget(self.transform)
        top.addWidget(self.remove)
        outer.addLayout(top)

        form = QFormLayout()
        self.low: FloatEditor = build_editor(fields["low"])  # type: ignore[assignment]
        self.high: FloatEditor = build_editor(fields["high"])  # type: ignore[assignment]
        self.params = JsonEditor()
        for key, widget in (
            ("low", self.low),
            ("high", self.high),
            ("params", self.params),
        ):
            widget.setToolTip(fields[key]["help"])
            form.addRow(fields[key]["label"], widget)
        outer.addLayout(form)
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.hide()
        outer.addWidget(self.note)

    def editors(self) -> list[Any]:
        return [
            self.name,
            self.weight,
            self.transform,
            self.low,
            self.high,
            self.params,
        ]

    def to_dict(self) -> dict[str, Any]:
        item: dict[str, Any] = {
            "name": self.name.currentText().strip(),
            "weight": self.weight.value(),
        }
        transform = self.transform.value()
        if transform != "identity":
            item.update(
                transform=transform, low=self.low.value(), high=self.high.value()
            )
        if self.params.value():
            item["params"] = self.params.value()
        return item

    def set_from(self, item: dict[str, Any]) -> None:
        self.name.setCurrentText(str(item.get("name", "")))
        self.weight.setValue(item.get("weight", 1.0))
        self.transform.setValue(item.get("transform", "identity"))
        self.low.setValue(item.get("low", 0.0))
        self.high.setValue(item.get("high", 1.0))
        self.params.setValue(item.get("params", {}))
        self._update_bounds_enabled()
        self.name.setToolTip(_HELP.get(self.name.currentText(), ""))

    def _update_bounds_enabled(self) -> None:
        on = self.transform.value() != "identity"
        self.low.setEnabled(on)
        self.high.setEnabled(on)

    def show_problems(self, messages: list[str]) -> None:
        self.note.setVisible(bool(messages))
        self.note.setText("\n".join("✖ " + m for m in messages))
        self.note.setStyleSheet("color: #b91c1c; font-size: 11px;")


class ScoringPage(QWidget):
    def __init__(self, model: ConfigModel) -> None:
        super().__init__()
        self.model = model
        schema = config_form_schema()
        self._fields = {f["name"]: f for f in schema["scoring"]["fields"]}
        self._available: list[str] = list(schema["scoring"]["available"])
        self._rows: list[ComponentRow] = []
        self._syncing = False

        layout = QVBoxLayout(self)
        intro = QLabel(
            "Objectives the generator tries to maximise. Each is scaled to 0–1 by its "
            "transform, then combined by weight."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)
        agg_form = QFormLayout()
        self.aggregation = build_editor(schema["aggregation"])
        self.aggregation.setToolTip(schema["aggregation"]["help"])
        self.aggregation.valueChanged.connect(
            lambda: self.model.set("aggregation", self.aggregation.value())
        )
        agg_form.addRow(schema["aggregation"]["label"], self.aggregation)
        layout.addLayout(agg_form)

        self._rows_box = QVBoxLayout()
        layout.addLayout(self._rows_box)
        add = QPushButton("Add objective")
        add.clicked.connect(self._add_clicked)
        layout.addWidget(add)
        self.summary = QLabel()
        layout.addWidget(self.summary)
        layout.addStretch(1)

        model.changed.connect(self._on_model_changed)
        model.validated.connect(self.show_problems)
        self.rebuild()

    # ------------------------------------------------------------------ sync
    def _on_model_changed(self, path: str) -> None:
        if self._syncing:
            return
        if path in ("", "scoring"):
            self.rebuild()
        if path in ("", "aggregation"):
            self.aggregation.setValue(self.model.get("aggregation", "weighted_sum"))

    def rebuild(self) -> None:
        for row in self._rows:
            row.setParent(None)
            row.deleteLater()
        self._rows = []
        self.aggregation.setValue(self.model.get("aggregation", "weighted_sum"))
        for item in self.model.get("scoring", []) or []:
            self._append_row(item)
        self._update_summary()

    def _append_row(self, item: dict[str, Any]) -> None:
        row = ComponentRow(self._available, self._fields)
        row.set_from(item)
        for editor in row.editors():
            signal = getattr(editor, "valueChanged", None) or editor.currentTextChanged
            signal.connect(self._edited)
        row.remove.clicked.connect(lambda _=False, r=row: self._remove(r))
        self._rows.append(row)
        self._rows_box.addWidget(row)

    def _push(self) -> None:
        self._syncing = True
        try:
            self.model.set("scoring", [r.to_dict() for r in self._rows])
        finally:
            self._syncing = False
        self._update_summary()

    def _edited(self) -> None:
        for row in self._rows:
            row._update_bounds_enabled()
        self._push()

    def _add_clicked(self) -> None:
        used = {r.name.currentText() for r in self._rows}
        name = next((n for n in self._available if n not in used), self._available[0])
        item: dict[str, Any] = {"name": name, "weight": 1.0}
        self._append_row(item)
        self._push()

    def _remove(self, row: ComponentRow) -> None:
        self._rows.remove(row)
        row.setParent(None)
        row.deleteLater()
        self._push()

    def _update_summary(self) -> None:
        total = sum(r.weight.value() for r in self._rows)
        self.summary.setText(
            f"{len(self._rows)} objective(s); weights add up to {total:.2f} "
            "(they are normalised when combined)."
        )

    # -------------------------------------------------------------- problems
    def show_problems(self, report: ValidationReport) -> None:
        per_row: dict[int, list[str]] = {}
        for problem in report.errors:
            if problem.path.startswith("scoring["):
                index = int(problem.path[len("scoring[") : problem.path.index("]")])
                per_row.setdefault(index, []).append(problem.message)
        for i, row in enumerate(self._rows):
            row.show_problems(per_row.get(i, []))
