"""Workflow: choose a workflow, then a guided step-by-step parameter wizard."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from opendenovo.gui.choices import ChoiceRow
from opendenovo.gui.context import CapabilityStore
from opendenovo.gui.forms import SectionForm, scrollable
from opendenovo.gui.jobs import JobRunner
from opendenovo.gui.model import ConfigModel
from opendenovo.gui.readiness import blocking_problems
from opendenovo.gui.scoring import ScoringPage
from opendenovo.gui.target_page import TargetPage
from opendenovo.gui.theme import WORKFLOW_COLORS
from opendenovo.gui.widgets import Badge, Card, label
from opendenovo.service import (
    ValidationReport,
    config_form_schema,
    describe_config,
    recommend,
    recommended_config,
    suggest_workflow,
    workflow_steps,
)
from opendenovo.service.recommendations import STEPS, WORKFLOWS


class WorkflowCard(QFrame):
    """One selectable workflow."""

    chosen = Signal(str)

    def __init__(self, mode: str) -> None:
        super().__init__()
        info = WORKFLOWS[mode]
        self.mode = mode
        colour = WORKFLOW_COLORS[mode]
        self.setObjectName("card")
        self.setStyleSheet(
            f"QFrame#card {{ border: 2px solid {colour}; border-radius: 16px; }}"
        )
        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 18, 20, 18)
        lay.setSpacing(8)
        title = label(info.title, h1=True)
        title.setStyleSheet(f"color: {colour};")
        lay.addWidget(title)
        lay.addWidget(label(info.tagline, h2=True))
        lay.addWidget(label(f"You need: {info.needs}", muted=True))
        lay.addWidget(label(f"Best when: {info.best_when}", muted=True))
        self.badge = Badge("", "muted")
        self.badge.hide()
        self.reason = label("", muted=True)
        lay.addWidget(self.badge, 0, Qt.AlignmentFlag.AlignLeft)
        lay.addWidget(self.reason)
        lay.addStretch(1)
        self.button = QPushButton(f"Use {info.title.lower()}")
        self.button.setProperty("primary", True)
        self.button.clicked.connect(lambda: self.chosen.emit(mode))
        lay.addWidget(self.button)

    def mark(self, recommended: bool, why: str, warning: str = "") -> None:
        self.badge.setVisible(recommended or bool(warning))
        if warning:
            self.badge.setText("Needs setup")
            self.badge.set_kind("warn")
            self.reason.setText(warning)
        elif recommended:
            self.badge.setText("★ Recommended for this computer")
            self.badge.set_kind("good")
            self.reason.setText(why)
        else:
            self.reason.setText("")


class WorkflowChooser(QWidget):
    chosen = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("page")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(28, 24, 28, 24)
        lay.setSpacing(14)
        lay.addWidget(label("Choose a workflow", h1=True))
        lay.addWidget(
            label(
                "Pick how new molecules should be designed. You will then be guided "
                "through the settings, with a recommended choice for each.",
                muted=True,
            )
        )
        grid = QGridLayout()
        grid.setSpacing(16)
        self.cards: dict[str, WorkflowCard] = {}
        for col, mode in enumerate(("sbdd", "lbdd", "hybrid")):
            card = WorkflowCard(mode)
            card.chosen.connect(self.chosen)
            grid.addWidget(card, 0, col)
            grid.setColumnStretch(col, 1)
            self.cards[mode] = card
        lay.addLayout(grid)
        lay.addStretch(1)

    def set_context(self, ctx: Any) -> None:
        best, why = suggest_workflow(ctx)
        for mode, card in self.cards.items():
            warning = ""
            if mode in ("sbdd", "hybrid") and not ctx.can_dock:
                warning = (
                    "Uni-Dock and Open Babel were not found; docking will not run."
                )
            card.mark(mode == best, why, warning)


class SectionStep(QWidget):
    """A wizard step made of one or more config sections."""

    def __init__(
        self,
        model: ConfigModel,
        store: CapabilityStore,
        step_id: str,
        sections: list[dict[str, Any]],
    ) -> None:
        super().__init__()
        info = STEPS[step_id]
        self.forms = [SectionForm(model, s, store) for s in sections]
        inner = QWidget()
        inner.setObjectName("page")
        col = QVBoxLayout(inner)
        col.setContentsMargins(4, 4, 12, 4)
        col.addWidget(label(info.title, h1=True))
        col.addWidget(label(info.blurb, muted=True))
        use = QPushButton("★ Use all recommended")
        use.setToolTip("Set every guided field in this step to its recommended option.")
        use.clicked.connect(self.use_recommended)
        col.addWidget(use, 0, Qt.AlignmentFlag.AlignLeft)
        for form in self.forms:
            col.addWidget(form)
        col.addStretch(1)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scrollable(inner))

    def use_recommended(self) -> None:
        for form in self.forms:
            for _label, editor, _field in form.rows.values():
                if isinstance(editor, ChoiceRow) and editor.isEnabled():
                    editor.use_recommended()

    def set_show_advanced(self, show: bool) -> None:
        for form in self.forms:
            form.set_show_advanced(show)


class ReviewStep(QWidget):
    start_requested = Signal()

    def __init__(self, model: ConfigModel) -> None:
        super().__init__()
        self.model = model
        lay = QVBoxLayout(self)
        lay.addWidget(label("Review & run", h1=True))
        self.problems = label("")
        self.problems.setTextFormat(Qt.TextFormat.RichText)
        lay.addWidget(self.problems)
        self.summary = QVBoxLayout()
        holder = QWidget()
        holder.setLayout(self.summary)
        lay.addWidget(scrollable(holder), 1)
        buttons = QHBoxLayout()
        self.triage = QCheckBox("Filter and rank hits after generation (triage)")
        self.triage.setChecked(True)
        buttons.addWidget(self.triage)
        self.save_btn = QPushButton("Save settings…")
        self.start_btn = QPushButton("Start run")
        self.start_btn.setProperty("primary", True)
        self.start_btn.clicked.connect(self.start_requested)
        buttons.addStretch(1)
        buttons.addWidget(self.save_btn)
        buttons.addWidget(self.start_btn)
        lay.addLayout(buttons)
        model.validated.connect(lambda _r: self.refresh())
        model.changed.connect(lambda _p: self.refresh())
        self.refresh()

    def refresh(self) -> None:
        blockers = blocking_problems(self.model.report)
        warns = [p for p in self.model.report.warnings if p.severity == "warning"]
        if blockers:
            items = "".join(f"<li>{b}</li>" for b in blockers)
            self.problems.setText(
                f"<b style='color:#dc2626'>✖ {len(blockers)} thing(s) to fix first:</b><ul>{items}</ul>"
            )
        else:
            note = f" ({len(warns)} note(s) below)" if warns else ""
            self.problems.setText(f"<b style='color:#16a34a'>✔ Ready to run.{note}</b>")
        self.start_btn.setEnabled(not blockers)
        while self.summary.count():
            item = self.summary.takeAt(0)
            if item.widget():
                item.widget().setParent(None)
        groups: dict[str, Card] = {}
        for group, name, value in describe_config(self.model.data):
            if group not in groups:
                groups[group] = Card(group)
                self.summary.addWidget(groups[group])
            groups[group].body.addLayout(self._line(name, value))
        self.summary.addStretch(1)

    @staticmethod
    def _line(name: str, value: str) -> QHBoxLayout:
        row = QHBoxLayout()
        left = label(name, muted=True)
        left.setMinimumWidth(170)
        row.addWidget(left)
        row.addWidget(label(value), 1)
        return row


class WorkflowPage(QStackedWidget):
    """Chooser first; once a workflow is chosen, the guided wizard."""

    start_requested = Signal()

    def __init__(
        self, model: ConfigModel, runner: JobRunner, store: CapabilityStore
    ) -> None:
        super().__init__()
        self.model = model
        self.store = store
        self.chooser = WorkflowChooser()
        self.chooser.chosen.connect(self._chosen)
        self.addWidget(self.chooser)

        schema = config_form_schema()
        by_id = {s["id"]: s for s in schema["sections"]}
        self.pages: dict[str, QWidget] = {}
        self.forms: dict[str, SectionForm] = {}
        self.target_page = TargetPage(model, runner)
        self.scoring_page = ScoringPage(model)
        self.review = ReviewStep(model)
        self.review.start_requested.connect(self.start_requested)
        self.pages["target"] = scrollable(self.target_page)
        self.pages["objectives"] = scrollable(self.scoring_page)
        self.pages["review"] = self.review
        self.steps: dict[str, SectionStep] = {}
        for step_id, info in STEPS.items():
            if info.sections:
                step = SectionStep(
                    model, store, step_id, [by_id[s] for s in info.sections]
                )
                self.steps[step_id] = step
                self.pages[step_id] = step
                for form in step.forms:
                    self.forms[form.section["id"]] = form

        wizard = QWidget()
        wizard.setObjectName("page")
        outer = QVBoxLayout(wizard)
        outer.setContentsMargins(20, 16, 20, 16)
        head = QHBoxLayout()
        self.mode_badge = Badge("", "good")
        change = QPushButton("← Change workflow")
        change.clicked.connect(self.show_chooser)
        self.advanced = QCheckBox("Show advanced settings")
        self.advanced.toggled.connect(self._toggle_advanced)
        head.addWidget(change)
        head.addWidget(self.mode_badge)
        head.addStretch(1)
        head.addWidget(self.advanced)
        outer.addLayout(head)
        body = QHBoxLayout()
        self.nav = QListWidget()
        self.nav.setFixedWidth(210)
        self.content = QStackedWidget()
        for page in self.pages.values():
            self.content.addWidget(page)
        body.addWidget(self.nav)
        body.addWidget(self.content, 1)
        outer.addLayout(body, 1)
        foot = QHBoxLayout()
        self.back_btn = QPushButton("Back")
        self.next_btn = QPushButton("Next")
        self.next_btn.setProperty("primary", True)
        self.back_btn.clicked.connect(lambda: self._move(-1))
        self.next_btn.clicked.connect(lambda: self._move(1))
        foot.addStretch(1)
        foot.addWidget(self.back_btn)
        foot.addWidget(self.next_btn)
        outer.addLayout(foot)
        self.addWidget(wizard)

        self.nav.currentRowChanged.connect(self._row_changed)
        model.changed.connect(self._on_changed)
        model.validated.connect(self._on_validated)
        store.changed.connect(lambda _c: self._refresh_chooser())
        self._step_ids: list[str] = []
        self._rebuild_steps()
        self._refresh_chooser()

    # ----------------------------------------------------------------- state
    @property
    def in_wizard(self) -> bool:
        return self.currentIndex() == 1

    @property
    def current_step(self) -> str | None:
        row = self.nav.currentRow()
        return self._step_ids[row] if 0 <= row < len(self._step_ids) else None

    def show_chooser(self) -> None:
        self._refresh_chooser()
        self.setCurrentIndex(0)

    def show_wizard(self, step: str | None = None) -> None:
        self._rebuild_steps()
        self.setCurrentIndex(1)
        if step is not None:
            self.show_step(step)

    def show_step(self, step_id: str) -> None:
        if step_id in self._step_ids:
            self.nav.setCurrentRow(self._step_ids.index(step_id))

    def _chosen(self, mode: str) -> None:
        fresh = not self.model.dirty
        self.model.set_mode(mode)
        if fresh:
            self.apply_recommended()
        self.show_wizard("setup")

    def apply_recommended(self) -> None:
        """Set every catalogued parameter to its recommendation for this computer."""
        engine = recommend("generator.engine", self.store.context(self.model.mode))
        if engine is not None:
            self._set_if_present("generator.engine", engine.recommended)
        ctx = self.store.context(self.model.mode, self.model.get("generator.engine"))
        for path, value in recommended_config(ctx).items():
            self._set_if_present(path, value)

    def _set_if_present(self, path: str, value: Any) -> None:
        parent = path.rpartition(".")[0]
        if parent and self.model.get(parent) is None:
            return  # That section is not part of this workflow.
        self.model.set(path, value)

    def _refresh_chooser(self) -> None:
        self.chooser.set_context(self.store.context(self.model.mode))

    # ----------------------------------------------------------------- steps
    def _rebuild_steps(self) -> None:
        mode = self.model.mode
        steps = workflow_steps(mode)
        ids = [s.id for s in steps]
        if ids == self._step_ids:
            self._mark_steps()
            return
        keep = self.current_step
        was = self.nav.blockSignals(True)
        self.nav.clear()
        for number, step in enumerate(steps, start=1):
            self.nav.addItem(QListWidgetItem(f"{number} · {step.title}"))
        self._step_ids = ids
        self.nav.blockSignals(was)
        self.mode_badge.setText(WORKFLOWS[mode].title)
        self.mode_badge.setStyleSheet(
            f"color: {WORKFLOW_COLORS[mode]}; border: 1px solid {WORKFLOW_COLORS[mode]};"
            "border-radius: 9px; padding: 1px 12px; font-weight: 700;"
        )
        self.nav.setCurrentRow(ids.index(keep) if keep in ids else 0)
        self._row_changed(self.nav.currentRow())
        self._mark_steps()

    def _row_changed(self, row: int) -> None:
        if 0 <= row < len(self._step_ids):
            self.content.setCurrentWidget(self.pages[self._step_ids[row]])
        self.back_btn.setEnabled(row > 0)
        last = row == len(self._step_ids) - 1
        self.next_btn.setVisible(not last)

    def _move(self, delta: int) -> None:
        row = max(0, min(len(self._step_ids) - 1, self.nav.currentRow() + delta))
        self.nav.setCurrentRow(row)

    def _toggle_advanced(self, on: bool) -> None:
        for step in self.steps.values():
            step.set_show_advanced(on)

    def _on_changed(self, path: str) -> None:
        if path in ("", "mode"):
            self._rebuild_steps()
            self._refresh_chooser()

    def _on_validated(self, report: ValidationReport) -> None:
        self._mark_steps()

    def _mark_steps(self) -> None:
        report = self.model.report
        for row, step_id in enumerate(self._step_ids):
            info = STEPS[step_id]
            prefixes = tuple(f"{s}." for s in info.sections if s != "project")
            bad = False
            for p in report.errors:
                if step_id == "setup" and p.path and "." not in p.path:
                    bad = bad or not p.path.startswith(("scoring", "aggregation"))
                elif step_id == "objectives":
                    bad = bad or p.path.startswith(("scoring", "aggregation"))
                elif prefixes and p.path.startswith(prefixes):
                    bad = True
            number = row + 1
            text = f"{number} · {info.title}"
            self.nav.item(row).setText(("✖ " if bad else "") + text)


__all__ = [
    "ReviewStep",
    "SectionStep",
    "WorkflowCard",
    "WorkflowChooser",
    "WorkflowPage",
]
