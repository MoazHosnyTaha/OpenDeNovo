"""3D tab: docked poses with their interactions, in an embedded web view (3Dmol.js)."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

from PySide6.QtCore import QUrl, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from opendenovo.gui.widgets import label
from opendenovo.interactions import KIND_LABELS, KINDS
from opendenovo.service import load_hits
from opendenovo.service.viewer import (
    ASSETS,
    SceneUnavailable,
    build_scene,
    find_receptor,
    save_interactive_html,
    viewer_html,
)

#: Colours of the interaction lines (same as in the page).
KIND_COLORS = {
    "hbond": "#0072B2",
    "hydrophobic": "#8a8f98",
    "pi_stack": "#009E73",
    "salt_bridge": "#CC79A7",
}
MAX_LISTED = 40


def webengine_available() -> bool:
    try:
        from PySide6.QtWebEngineWidgets import QWebEngineView  # noqa: F401
    except Exception:
        return False
    return True


class Viewer3D(QWidget):
    """Hit list, 3D view, interaction switches and a table of the contacts."""

    scene_shown = Signal(str)  # SMILES

    def __init__(self) -> None:
        super().__init__()
        self.folder: Path | None = None
        self.scene: dict[str, Any] | None = None
        self._hits: list[dict[str, Any]] = []
        self._ready = False
        self._pending: dict[str, Any] | None = None
        self._web: Any = None

        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 8, 0, 0)

        left = QVBoxLayout()
        left.addWidget(label("Top hits", h2=True))
        self.listing = QListWidget()
        self.listing.setFixedWidth(210)
        self.listing.currentRowChanged.connect(self.show_hit)
        left.addWidget(self.listing, 1)
        outer.addLayout(left)

        middle = QVBoxLayout()
        self.message = label("Choose a finished run with a protein target.", muted=True)
        middle.addWidget(self.message)
        self.host = QVBoxLayout()
        middle.addLayout(self.host, 1)
        outer.addLayout(middle, 1)

        right = QVBoxLayout()
        right.setSpacing(6)
        right.addWidget(label("Show", h2=True))
        self.toggles: dict[str, QCheckBox] = {}
        for key, text, on in (
            ("protein", "Protein", True),
            ("surface", "Protein surface", False),
            ("cocrystal", "Co-crystal ligand (ghost)", True),
            ("labels", "Residue labels", True),
            ("distances", "Distances", True),
        ):
            box = QCheckBox(text)
            box.setChecked(on)
            box.toggled.connect(lambda checked, k=key: self._option(k, checked))
            self.toggles[key] = box
            right.addWidget(box)
        right.addWidget(label("Interactions", h2=True))
        for kind in KINDS:
            box = QCheckBox(KIND_LABELS[kind])
            box.setChecked(True)
            box.setStyleSheet(
                f"QCheckBox {{ color: {KIND_COLORS[kind]}; font-weight: 600; }}"
            )
            box.toggled.connect(lambda checked, k=kind: self._option(k, checked))
            self.toggles[kind] = box
            right.addWidget(box)
        self.dark = QCheckBox("Dark background")
        self.dark.toggled.connect(
            lambda on: self._option("bg", "#101626" if on else "#ffffff")
        )
        right.addWidget(self.dark)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Residue", "Type", "Å"])
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.setMinimumWidth(250)
        right.addWidget(self.table, 1)
        self.energy = QLabel("")
        self.energy.setWordWrap(True)
        self.energy.setMinimumHeight(52)
        right.addWidget(self.energy)
        buttons = QHBoxLayout()
        self.reset_btn = QPushButton("Reset view")
        self.png_btn = QPushButton("Save image…")
        self.html_btn = QPushButton("Save interactive page…")
        buttons.addWidget(self.reset_btn)
        buttons.addWidget(self.png_btn)
        right.addLayout(buttons)
        right.addWidget(self.html_btn)
        outer.addLayout(right)

        self.reset_btn.clicked.connect(lambda: self._js("resetView()"))
        self.png_btn.clicked.connect(self._save_png)
        self.html_btn.clicked.connect(self._save_html)
        self._enable()

    # ------------------------------------------------------------------ web view
    def _ensure_web(self) -> bool:
        if self._web is not None:
            return True
        if not webengine_available():
            self.message.setText(
                "The 3D viewer needs Qt WebEngine. Install the full PySide6 package: "
                "python -m pip install PySide6"
            )
            return False
        from PySide6.QtWebEngineWidgets import QWebEngineView

        self._web = QWebEngineView()
        self._web.setMinimumSize(420, 360)
        self._web.loadFinished.connect(self._loaded)
        self._web.setHtml(viewer_html(None), QUrl.fromLocalFile(str(ASSETS) + "/"))
        self.host.addWidget(self._web)
        return True

    def _loaded(self, ok: bool) -> None:
        self._ready = ok
        if ok and self._pending is not None:
            self._push(self._pending)
            self._pending = None

    def _js(self, code: str, callback: Any = None) -> None:
        if self._web is None or not self._ready:
            return
        if callback is None:
            self._web.page().runJavaScript(code)
        else:
            self._web.page().runJavaScript(code, callback)

    def _push(self, scene: dict[str, Any]) -> None:
        self._js(f"setScene({json.dumps(scene)})")
        for key, box in self.toggles.items():
            if (
                key not in ("protein", "cocrystal", "labels", "distances")
                and not box.isChecked()
            ):
                self._js(f"setOption({json.dumps(key)}, false)")
        for key in ("surface",):
            if self.toggles[key].isChecked():
                self._js(f"setOption({json.dumps(key)}, true)")
        if not self.toggles["protein"].isChecked():
            self._js('setOption("protein", false)')

    def _option(self, name: str, value: Any) -> None:
        self._js(f"setOption({json.dumps(name)}, {json.dumps(value)})")

    # ------------------------------------------------------------------- content
    def set_run(self, folder: str | Path | None) -> None:
        """Load the top hits of a run; the first one is shown."""
        self.folder = Path(folder) if folder is not None else None
        self.listing.blockSignals(True)
        self.listing.clear()
        self.listing.blockSignals(False)
        self.scene = None
        self._hits = []
        self.table.setRowCount(0)
        self.energy.setText("")
        if self.folder is None:
            self.message.setText("Choose a finished run with a protein target.")
            self._enable()
            return
        if find_receptor(self.folder) is None:
            self.message.setText(
                "This run has no protein structure, so there is no pose to show "
                "(ligand-based runs have no docking)."
            )
            self._enable()
            return
        try:
            rows = load_hits(self.folder, only_passed=True)["rows"]
        except FileNotFoundError:
            rows = []
        self._hits = rows[:MAX_LISTED]
        if not self._hits:
            self.message.setText("This run has no hits yet.")
            self._enable()
            return
        self.message.setText("Select a hit to see how it sits in the pocket.")
        for rank, row in enumerate(self._hits, 1):
            energy = row.get("docking_affinity")
            text = f"{rank}.  " + (
                f"{energy:.1f} kcal/mol"
                if energy is not None
                else f"score {row['raw_score']:.2f}"
            )
            self.listing.addItem(QListWidgetItem(text))
        self.listing.setCurrentRow(0)
        self._enable()

    def hit_count(self) -> int:
        return len(self._hits)

    def show_smiles(self, smiles: str) -> bool:
        """Show a given molecule (from the Hits tab); False if it is not listed."""
        for row, hit in enumerate(self._hits):
            if hit.get("canonical_smiles") == smiles:
                self.listing.setCurrentRow(row)
                return True
        return False

    def show_hit(self, row: int) -> None:
        if self.folder is None or not 0 <= row < len(self._hits):
            return
        hit = self._hits[row]
        try:
            scene = build_scene(
                self.folder, hit["canonical_smiles"], hit.get("pose_path")
            )
        except SceneUnavailable as why:
            self.scene = None
            self.table.setRowCount(0)
            self.energy.setText("")
            self.message.setText(f"No 3D view for this molecule: {why}")
            self._enable()
            return
        self.scene = scene
        self.message.setText(hit["canonical_smiles"])
        self._fill_table(scene)
        if self._ensure_web():
            if self._ready:
                self._push(scene)
            else:
                self._pending = scene
        self._enable()
        self.scene_shown.emit(hit["canonical_smiles"])

    def _fill_table(self, scene: dict[str, Any]) -> None:
        interactions = scene["interactions"]
        self.table.setRowCount(len(interactions))
        for row, item in enumerate(interactions):
            cells = [
                item["residue"],
                KIND_LABELS[item["kind"]],
                f"{item['distance']:.1f}",
            ]
            for col, text in enumerate(cells):
                self.table.setItem(row, col, QTableWidgetItem(text))
        summary = scene["summary"]
        counts = "; ".join(
            f"{KIND_LABELS[k]} × {summary[k]}" for k in KINDS if summary[k]
        )
        energy = scene.get("energy")
        head = f"Docking energy {energy:.1f} kcal/mol. " if energy is not None else ""
        self.energy.setText(head + (counts or "No interactions found."))

    # -------------------------------------------------------------------- saving
    def _enable(self) -> None:
        has = self.scene is not None
        for button in (self.reset_btn, self.png_btn, self.html_btn):
            button.setEnabled(has)

    def save_html(self, path: str | Path) -> Path:
        if self.scene is None:
            raise RuntimeError("No pose is shown.")
        return save_interactive_html(self.scene, path)

    def save_png_data(self, data_url: str, path: str | Path) -> Path:
        """Write a ``data:image/png;base64,…`` URL (what the page returns) to a file."""
        _, _, payload = data_url.partition(",")
        out = Path(path)
        out.write_bytes(base64.b64decode(payload))
        return out

    def _save_png(self) -> None:
        start = str((self.folder or Path.home()) / "pose.png")
        path, _ = QFileDialog.getSaveFileName(self, "Save image", start, "PNG (*.png)")
        if not path:
            return

        def write(data_url: str) -> None:
            if not data_url:
                QMessageBox.warning(
                    self, "Cannot save", "The 3D view is not ready yet."
                )
                return
            self.save_png_data(data_url, path)

        self._js("pngURI()", write)

    def _save_html(self) -> None:
        start = str((self.folder or Path.home()) / "pose.html")
        path, _ = QFileDialog.getSaveFileName(
            self, "Save interactive page", start, "HTML (*.html)"
        )
        if path:
            try:
                self.save_html(path)
            except Exception as exc:
                QMessageBox.warning(self, "Cannot save", str(exc))
