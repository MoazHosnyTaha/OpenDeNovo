"""Dashboard: the state of the machine, the workspace and the latest work."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from opendenovo.automation.capabilities import Capabilities, detect_capabilities
from opendenovo.gui import settings
from opendenovo.gui.forms import scrollable
from opendenovo.gui.jobs import JobRunner
from opendenovo.gui.theme import WORKFLOW_COLORS
from opendenovo.gui.widgets import Badge, Card, LineChart, StatTile, label
from opendenovo.service import list_campaigns, load_hits, load_score_history

TIPS = (
    "Start with the Quick effort preset to check that your target prepares correctly "
    "before a long run.",
    "A docked co-crystal ligand that re-docks near its crystal pose tells you the "
    "docking box is trustworthy.",
    "Hybrid mode usually gives the most robust ranking: it needs both a receptor and "
    "known actives.",
    "More steps beat bigger batches when the score is still climbing at the end of a run.",
    "Use Stop at any time. A stopped run can be continued, or extended with more steps.",
    "Docking energies are estimates: confirm the top hits with a second method "
    "(GNINA rescoring, PLIP interactions) before synthesis.",
)

_WORKFLOWS = (
    ("sbdd", "Structure-based", "Dock-guided design from a receptor."),
    ("lbdd", "Ligand-based", "Design around known active ligands."),
    ("hybrid", "Hybrid", "Both signals combined."),
)


def _tool_rows(caps: Capabilities) -> list[tuple[str, bool, str]]:
    gpu = caps.gpu_name or "no NVIDIA GPU found (CPU only)"
    return [
        ("GPU", caps.cuda, gpu),
        ("Uni-Dock", caps.unidock is not None, "docking engine"),
        ("Open Babel", caps.obabel is not None, "receptor/ligand conversion"),
        ("REINVENT 4", caps.reinvent is not None, "neural generator"),
        ("GNINA", caps.gnina is not None, "CNN pose rescoring"),
        ("PLIP", caps.plip is not None, "interaction profiling"),
        ("AiZynthFinder", caps.aizynthcli is not None, "retrosynthesis check"),
    ]


class DashboardPage(QWidget):
    quick_start = Signal(str)  # PDB ID typed in the quick-start box
    choose_workflow = Signal(str)
    open_campaign = Signal(str)  # Campaign folder
    workspace_changed = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("page")
        self._probe = JobRunner(self)
        self._probe.finished.connect(self._on_probe_done)
        self._campaigns: list[dict[str, Any]] = []
        self._tip = 0

        inner = QWidget()
        inner.setObjectName("page")
        root = QVBoxLayout(inner)
        root.setContentsMargins(28, 24, 28, 24)
        root.setSpacing(16)

        head = QHBoxLayout()
        titles = QVBoxLayout()
        titles.addWidget(label("Dashboard", h1=True))
        self.workspace_label = label("", muted=True)
        titles.addWidget(self.workspace_label)
        head.addLayout(titles, 1)
        change = QPushButton("Change workspace…")
        change.clicked.connect(self._choose_workspace)
        refresh = QPushButton("Refresh")
        refresh.clicked.connect(self.refresh)
        head.addWidget(change)
        head.addWidget(refresh)
        root.addLayout(head)

        tiles = QHBoxLayout()
        self.t_runs = StatTile("Campaigns")
        self.t_mols = StatTile("Molecules generated")
        self.t_hits = StatTile("Hits passed triage")
        self.t_dock = StatTile("Best docking energy")
        for t in (self.t_runs, self.t_mols, self.t_hits, self.t_dock):
            tiles.addWidget(t)
        root.addLayout(tiles)

        grid = QGridLayout()
        grid.setSpacing(16)
        root.addLayout(grid)

        quick = Card("Quick start")
        quick.body.addWidget(
            label("Type a PDB ID and let the planner set everything up.", muted=True)
        )
        qrow = QHBoxLayout()
        self.pdb = QLineEdit()
        self.pdb.setPlaceholderText("e.g. 1AQ1")
        go = QPushButton("Start")
        go.setProperty("primary", True)
        go.clicked.connect(self._quick)
        self.pdb.returnPressed.connect(self._quick)
        qrow.addWidget(self.pdb, 1)
        qrow.addWidget(go)
        quick.body.addLayout(qrow)
        wrow = QHBoxLayout()
        for key, title, _tip in _WORKFLOWS:
            b = QPushButton(title)
            b.setToolTip(_tip)
            b.setStyleSheet(
                f"border: 2px solid {WORKFLOW_COLORS[key]}; border-radius: 10px; padding: 6px;"
            )
            b.clicked.connect(lambda _=False, k=key: self.choose_workflow.emit(k))
            wrow.addWidget(b)
        quick.body.addLayout(wrow)
        grid.addWidget(quick, 0, 0)

        self.system = Card("This computer")
        self.system_grid = QGridLayout()
        self.system.body.addLayout(self.system_grid)
        self.system_note = label("Checking…", muted=True)
        self.system.body.addWidget(self.system_note)
        grid.addWidget(self.system, 0, 1)

        self.chart_card = Card("Score progression (latest completed campaign)")
        self.chart = LineChart("Best and mean score per step")
        self.chart_card.body.addWidget(self.chart)
        grid.addWidget(self.chart_card, 1, 0)

        self.recent = Card("Recent campaigns")
        self.recent_box = QVBoxLayout()
        self.recent.body.addLayout(self.recent_box)
        grid.addWidget(self.recent, 1, 1)

        self.active = Card("Runs in progress")
        self.active_box = QVBoxLayout()
        self.active.body.addLayout(self.active_box)
        grid.addWidget(self.active, 2, 0)

        tip = Card("Tip")
        self.tip_label = label(TIPS[0])
        nxt = QPushButton("Next tip")
        nxt.clicked.connect(self._next_tip)
        tip.body.addWidget(self.tip_label)
        tip.body.addWidget(nxt, 0, Qt.AlignmentFlag.AlignLeft)
        grid.addWidget(tip, 2, 1)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        for card in (
            quick,
            self.system,
            self.chart_card,
            self.recent,
            self.active,
            tip,
        ):
            card.body.addStretch(1)
        root.addStretch(1)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scrollable(inner))
        self.set_active_runs([])
        self.refresh()
        self._probe_system()

    # ------------------------------------------------------------------ data
    def refresh(self) -> None:
        ws = settings.workspace()
        self.workspace_label.setText(f"Workspace: {ws}")
        self._campaigns = list_campaigns(ws) if ws.is_dir() else []
        done = [c for c in self._campaigns if c.get("status") == "completed"]
        mols = sum(int(c.get("unique_molecules") or 0) for c in done)
        hits = sum(int(c.get("hits") or 0) for c in done)
        self.t_runs.set(str(len(self._campaigns)), f"{len(done)} completed")
        self.t_mols.set(f"{mols:,}", "unique, across completed campaigns")
        self.t_hits.set(f"{hits:,}", "after all filters")
        best = self._best_docking(done[:10])
        self.t_dock.set(
            f"{best:.1f} kcal/mol" if best is not None else "–",
            "most negative, last 10 campaigns"
            if best is not None
            else "no docked hits yet",
        )
        self._fill_recent()
        self._fill_chart(done)

    @staticmethod
    def _best_docking(campaigns: list[dict[str, Any]]) -> float | None:
        best: float | None = None
        for c in campaigns:
            try:
                table = load_hits(c["path"], sort_by="docking_affinity", limit=1)
            except (FileNotFoundError, OSError, KeyError):
                continue
            rows = table["rows"]
            value = rows[0].get("docking_affinity") if rows else None
            if value is not None and (best is None or value < best):
                best = float(value)
        return best

    def _fill_chart(self, done: list[dict[str, Any]]) -> None:
        for c in done:
            history = load_score_history(c["path"])
            if history["best"]:
                self.chart.set_series(history)
                self.chart_card.title.setText(
                    f"Score progression: {c['name']} ({len(history['best'])} steps)"
                )
                return
        self.chart.set_series({})

    def _fill_recent(self) -> None:
        while self.recent_box.count():
            item = self.recent_box.takeAt(0)
            if item.widget():
                item.widget().setParent(None)
            elif item.layout():
                self._clear(item.layout())
        if not self._campaigns:
            self.recent_box.addWidget(
                label("Nothing here yet. Start a run from Workflow.", muted=True)
            )
            return
        for c in self._campaigns[:6]:
            line = QHBoxLayout()
            btn = QPushButton(
                f"{c['name']}" + (f"  ({c['pdb_id']})" if c.get("pdb_id") else "")
            )
            btn.setFlat(True)
            btn.setStyleSheet("text-align: left; border: none; padding: 4px;")
            btn.clicked.connect(
                lambda _=False, path=c["path"]: self.open_campaign.emit(path)
            )
            status = c.get("status", "")
            kind = {"completed": "good", "failed": "bad", "cancelled": "warn"}.get(
                status, "muted"
            )
            hits = c.get("hits")
            line.addWidget(btn, 1)
            if hits is not None:
                line.addWidget(label(f"{hits} hits", muted=True))
            line.addWidget(Badge(status, kind))
            self.recent_box.addLayout(line)

    def _clear(self, layout: Any) -> None:
        while layout.count():
            item = layout.takeAt(0)
            if item.widget():
                item.widget().setParent(None)
            elif item.layout():
                self._clear(item.layout())

    # ----------------------------------------------------------------- system
    def _probe_system(self) -> None:
        if not self._probe.busy:
            self._probe.run(lambda emit, cancel: detect_capabilities(), "probe")

    def _on_probe_done(self, job: Any) -> None:
        if job.state != "completed":
            self.system_note.setText(f"Could not inspect the system: {job.error}")
            return
        self.show_capabilities(job.result)

    def show_capabilities(self, caps: Capabilities) -> None:
        self._clear(self.system_grid)
        for r, (name, ok, detail) in enumerate(_tool_rows(caps)):
            self.system_grid.addWidget(label(name), r, 0)
            self.system_grid.addWidget(
                Badge("ready" if ok else "missing", "good" if ok else "warn"), r, 1
            )
            self.system_grid.addWidget(label(detail, muted=True), r, 2)
        missing = []
        if not caps.can_dock:
            missing.append("structure-based docking needs Uni-Dock and Open Babel")
        if caps.reinvent is None:
            missing.append("without REINVENT the built-in genetic generator is used")
        self.system_note.setText(
            "All main tools found."
            if not missing
            else "Note: " + "; ".join(missing) + "."
        )

    # ----------------------------------------------------------------- active
    def set_active_runs(self, runs: list[dict[str, Any]]) -> None:
        """``runs``: dicts with ``name``, ``state``, ``stage`` and ``progress`` (0..1)."""
        self._clear(self.active_box)
        if not runs:
            self.active_box.addWidget(label("No runs in progress.", muted=True))
            return
        for r in runs:
            top = QHBoxLayout()
            top.addWidget(label(str(r.get("name", "run"))), 1)
            top.addWidget(label(str(r.get("stage", "")), muted=True))
            self.active_box.addLayout(top)
            bar = QProgressBar()
            bar.setRange(0, 1000)
            bar.setValue(int(float(r.get("progress", 0.0)) * 1000))
            self.active_box.addWidget(bar)

    # ------------------------------------------------------------------ slots
    def _quick(self) -> None:
        pdb = self.pdb.text().strip()
        if pdb:
            self.quick_start.emit(pdb)

    def _next_tip(self) -> None:
        self._tip = (self._tip + 1) % len(TIPS)
        self.tip_label.setText(TIPS[self._tip])

    def _choose_workspace(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self, "Workspace folder", str(settings.workspace())
        )
        if chosen:
            settings.set_workspace(chosen)
            self.workspace_changed.emit(chosen)
            self.refresh()
