"""Results step: past campaigns and their hits."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import QByteArray, QSize, Qt, QUrl
from PySide6.QtGui import (
    QDesktopServices,
    QGuiApplication,
    QIcon,
    QImage,
    QPainter,
    QPixmap,
)
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from opendenovo.gui.figures_panel import FiguresPanel
from opendenovo.gui.model import ConfigModel
from opendenovo.gui.viewer3d import Viewer3D
from opendenovo.service import depict_smiles, list_campaigns, load_hits, pose_molblock

_ICON_W, _ICON_H = 190, 120
_MAX_ROWS = 300
_HIT_COLUMNS = [
    ("canonical_smiles", "SMILES"),
    ("docking_affinity", "Dock (kcal/mol)"),
    ("raw_score", "Score"),
    ("qed", "QED"),
    ("sa_score", "SA"),
    ("pareto_rank", "Pareto"),
]


def svg_icon(svg: str, width: int = _ICON_W, height: int = _ICON_H) -> QIcon:
    """Render an SVG string to an icon (white background)."""
    renderer = QSvgRenderer(QByteArray(svg.encode("utf-8")))
    image = QImage(width, height, QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.white)
    painter = QPainter(image)
    renderer.render(painter)
    painter.end()
    return QIcon(QPixmap.fromImage(image))


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


class ResultsPage(QWidget):
    def __init__(self, model: ConfigModel) -> None:
        super().__init__()
        self.model = model
        self._campaigns: list[dict[str, Any]] = []
        self._hits: dict[str, Any] | None = None
        self._folder: Path | None = None

        layout = QVBoxLayout(self)
        bar = QHBoxLayout()
        self.folder_label = QLabel("No folder chosen.")
        choose = QPushButton("Choose results folder…")
        refresh = QPushButton("Refresh")
        bar.addWidget(self.folder_label, 1)
        bar.addWidget(choose)
        bar.addWidget(refresh)
        layout.addLayout(bar)
        choose.clicked.connect(self._choose)
        refresh.clicked.connect(self.refresh)

        split = QSplitter(Qt.Orientation.Vertical)
        layout.addWidget(split, 1)

        self.campaigns = QTableWidget(0, 6)
        self.campaigns.setHorizontalHeaderLabels(
            ["Campaign", "Status", "Mode", "Molecules", "Hits", "Best score"]
        )
        self.campaigns.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.campaigns.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.campaigns.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.Stretch
        )
        self.campaigns.itemSelectionChanged.connect(self._campaign_selected)
        split.addWidget(self.campaigns)

        lower = QWidget()
        lv = QVBoxLayout(lower)
        lv.setContentsMargins(0, 0, 0, 0)
        self.hits = QTableWidget(0, len(_HIT_COLUMNS) + 1)
        self.hits.setHorizontalHeaderLabels(
            ["Structure"] + [label for _, label in _HIT_COLUMNS]
        )
        self.hits.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.hits.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.hits.setSortingEnabled(False)
        self.hits.setIconSize(QSize(_ICON_W, _ICON_H))
        self.hits.verticalHeader().setDefaultSectionSize(_ICON_H + 6)
        self.hits.setColumnWidth(0, _ICON_W + 6)
        self.hits.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeMode.Stretch
        )
        self.hits.horizontalHeader().sectionClicked.connect(self._sort_by_column)
        self.hits.itemSelectionChanged.connect(self._hit_selected)
        lv.addWidget(self.hits, 1)
        self.info = QLabel("Select a campaign.")
        self.info.setWordWrap(True)
        lv.addWidget(self.info)
        actions = QHBoxLayout()
        self.report_btn = QPushButton("Open report")
        self.folder_btn = QPushButton("Open folder")
        self.copy_btn = QPushButton("Copy SMILES")
        self.pose_btn = QPushButton("Save pose (.mol)…")
        for b in (self.report_btn, self.folder_btn, self.copy_btn, self.pose_btn):
            actions.addWidget(b)
        actions.addStretch(1)
        lv.addLayout(actions)
        self.tabs = QTabWidget()
        self.tabs.addTab(lower, "Hits")
        self.figures = FiguresPanel()
        self.tabs.addTab(self.figures, "Figures")
        self.viewer = Viewer3D()
        self.tabs.addTab(self.viewer, "3D viewer")
        self._figures_for: str | None = None
        self._viewer_for: str | None = None
        self.tabs.currentChanged.connect(self._tab_changed)
        split.addWidget(self.tabs)
        split.setSizes([110, 560])

        self.report_btn.clicked.connect(self._open_report)
        self.folder_btn.clicked.connect(self._open_folder)
        self.copy_btn.clicked.connect(self._copy_smiles)
        self.pose_btn.clicked.connect(self._save_pose)
        self._sort_col = -1
        self._sort_flipped = False
        self._enable_actions()

    # ---------------------------------------------------------------- folder
    def set_folder(self, folder: str | Path) -> None:
        self._folder = Path(folder).resolve()
        self.folder_label.setText(str(self._folder))
        self.refresh()

    def _choose(self) -> None:
        start = str(self._folder or Path(str(self.model.get("output_dir", "."))).parent)
        chosen = QFileDialog.getExistingDirectory(self, "Results folder", start)
        if chosen:
            self.set_folder(chosen)

    def folder(self) -> Path | None:
        """The folder being browsed (a workspace or a single run)."""
        return self._folder

    def selected_path(self) -> str | None:
        """Folder of the selected run, if any."""
        campaign = self._selected_campaign()
        return str(campaign["path"]) if campaign else None

    def suggest_default_folder(self) -> None:
        if self._folder is None:
            out = Path(str(self.model.get("output_dir", "outputs"))).expanduser()
            self.set_folder(out.parent if out.parent.is_dir() else Path("."))

    def refresh(self) -> None:
        if self._folder is None:
            return
        self._campaigns = list_campaigns(self._folder)
        # A folder that is itself a campaign (or the campaign's parent) both work.
        if not self._campaigns and (self._folder / "campaign.json").is_file():
            self._campaigns = list_campaigns(self._folder.parent)
        table = self.campaigns
        table.setRowCount(len(self._campaigns))
        for row, c in enumerate(self._campaigns):
            label = c["name"] + (f"  ({c['pdb_id']})" if c.get("pdb_id") else "")
            values = [
                label,
                c.get("status", ""),
                c.get("mode") or "",
                _fmt(c.get("unique_molecules")),
                _fmt(c.get("hits")),
                _fmt(c.get("best_score")),
            ]
            for col, text in enumerate(values):
                table.setItem(row, col, QTableWidgetItem(text))
        if not self._campaigns:
            self.info.setText("No campaigns found in this folder.")
            self.hits.setRowCount(0)
        elif table.currentRow() < 0:
            table.selectRow(0)

    # ---------------------------------------------------------------- hits
    def _selected_campaign(self) -> dict[str, Any] | None:
        row = self.campaigns.currentRow()
        return self._campaigns[row] if 0 <= row < len(self._campaigns) else None

    def _tab_changed(self, _index: int = 0) -> None:
        """Figures are drawn only when their tab is open (it takes a moment)."""
        campaign = self._selected_campaign()
        if (
            self.tabs.currentWidget() is self.viewer
            and campaign is not None
            and self._viewer_for != campaign["path"]
        ):
            self._viewer_for = campaign["path"]
            self.viewer.set_run(campaign["path"])
        if (
            self.tabs.currentWidget() is self.figures
            and campaign is not None
            and self._figures_for != campaign["path"]
        ):
            self._figures_for = campaign["path"]
            self.figures.set_run(campaign["path"])

    def _campaign_selected(self) -> None:
        campaign = self._selected_campaign()
        self._hits = None
        self.hits.setRowCount(0)
        self._figures_for = None
        self._viewer_for = None
        self.figures.set_run(None)
        self.viewer.set_run(None)
        self._tab_changed()
        if campaign is None:
            return
        if campaign.get("status") == "failed" and campaign.get("error"):
            self.info.setText(f"Failed: {campaign['error']}")
        try:
            self._hits = load_hits(
                campaign["path"], sort_by=None, limit=_MAX_ROWS, only_passed=True
            )
        except (FileNotFoundError, OSError) as exc:
            self.info.setText(f"No hit table for this campaign yet ({exc}).")
            self._enable_actions()
            return
        self._sort_col = -1
        self._fill_hits()

    def _fill_hits(self) -> None:
        assert self._hits is not None
        rows = self._hits["rows"]
        self.hits.setRowCount(len(rows))
        for r, rec in enumerate(rows):
            item = QTableWidgetItem()
            item.setIcon(
                svg_icon(depict_smiles(rec["canonical_smiles"], _ICON_W, _ICON_H))
            )
            self.hits.setItem(r, 0, item)
            for c, (key, _) in enumerate(_HIT_COLUMNS, start=1):
                cell = QTableWidgetItem(_fmt(rec.get(key)))
                cell.setToolTip(str(rec.get(key, "")))
                self.hits.setItem(r, c, cell)
        for c, (key, _) in enumerate(_HIT_COLUMNS, start=1):  # Hide empty columns.
            self.hits.setColumnHidden(
                c,
                key != "canonical_smiles"
                and not any(r.get(key) is not None for r in rows),
            )
        total = self._hits["total"]
        shown = len(rows)
        self.info.setText(
            f"{total} hit(s) passed triage"
            + (f"; showing the first {shown}." if shown < total else ".")
            + " Click a column heading to sort."
        )
        self._enable_actions()

    def _sort_by_column(self, col: int) -> None:
        campaign = self._selected_campaign()
        if col == 0 or campaign is None or self._hits is None:
            return
        key = _HIT_COLUMNS[col - 1][0]
        # First click: natural order (best first); clicking again flips it.
        self._sort_flipped = (
            (not self._sort_flipped) if col == self._sort_col else False
        )
        self._sort_col = col
        try:
            self._hits = load_hits(
                campaign["path"], sort_by=key, limit=_MAX_ROWS, only_passed=True
            )
            if self._sort_flipped:
                self._hits["rows"].reverse()
        except (KeyError, FileNotFoundError):
            return
        self._fill_hits()

    def _current_hit(self) -> dict[str, Any] | None:
        row = self.hits.currentRow()
        if self._hits and 0 <= row < len(self._hits["rows"]):
            return self._hits["rows"][row]
        return None

    def _hit_selected(self) -> None:
        self._enable_actions()
        hit = self._current_hit()
        if hit is None:
            return
        parts = [hit["canonical_smiles"]]
        if hit.get("plip_interactions"):
            parts.append("Interactions: " + ", ".join(hit["plip_interactions"]))
        if hit.get("rejection_reason"):
            parts.append(f"Note: {hit['rejection_reason']}")
        self.info.setText("\n".join(parts))

    def _enable_actions(self) -> None:
        hit = self._current_hit()
        campaign = self._selected_campaign()
        self.copy_btn.setEnabled(hit is not None)
        self.pose_btn.setEnabled(bool(hit and hit.get("pose_path")))
        self.report_btn.setEnabled(
            bool(self._hits and self._hits.get("report_path"))
            or bool(campaign and campaign.get("report_html"))
        )
        self.folder_btn.setEnabled(campaign is not None)

    # --------------------------------------------------------------- actions
    def _open_report(self) -> None:
        campaign = self._selected_campaign() or {}
        path = (self._hits or {}).get("report_path") or campaign.get("report_html")
        if path and Path(path).is_file():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def _open_folder(self) -> None:
        campaign = self._selected_campaign()
        if campaign:
            QDesktopServices.openUrl(QUrl.fromLocalFile(campaign["path"]))

    def _copy_smiles(self) -> None:
        hit = self._current_hit()
        if hit:
            QGuiApplication.clipboard().setText(hit["canonical_smiles"])

    def _save_pose(self) -> None:
        hit = self._current_hit()
        if not hit or not hit.get("pose_path"):
            return
        block = pose_molblock(hit["pose_path"], hit["canonical_smiles"])
        if block is None:
            self.info.setText("The docked pose could not be read.")
            return
        target, _ = QFileDialog.getSaveFileName(
            self, "Save pose", "pose.mol", "MOL (*.mol)"
        )
        if target:
            Path(target).write_text(block, encoding="utf-8")
            self.info.setText(f"Saved {target}")
