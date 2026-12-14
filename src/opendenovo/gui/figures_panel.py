"""Figures tab: publication-style figures of a run, previewed and exportable."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QColor, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from opendenovo.gui.widgets import label
from opendenovo.service.figures import (
    FigureUnavailable,
    RunData,
    export_all,
    figure_catalogue,
    load_run_data,
    make_figure,
    render_png,
    save_figure,
)

DPI_CHOICES = (150, 300, 600)
FORMATS = ("png", "svg", "pdf")


class _Preview(QLabel):
    """A pixmap that stays sharp and keeps its shape as the panel is resized."""

    def __init__(self) -> None:
        super().__init__()
        self._source = QPixmap()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(QSize(320, 240))
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet("background: white; border-radius: 6px;")

    def set_png(self, png: bytes) -> None:
        self._source = QPixmap()
        self._source.loadFromData(png, "PNG")
        self._rescale()

    def clear_image(self) -> None:
        self._source = QPixmap()
        self.clear()

    def has_image(self) -> bool:
        return not self._source.isNull()

    def resizeEvent(self, event: object) -> None:  # noqa: N802 (Qt API)
        super().resizeEvent(event)  # type: ignore[arg-type]
        self._rescale()

    def _rescale(self) -> None:
        if self._source.isNull():
            return
        self.setPixmap(
            self._source.scaled(
                self.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )


class FiguresPanel(QWidget):
    figure_shown = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self.data: RunData | None = None
        self.current: str | None = None

        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 8, 0, 0)

        left = QVBoxLayout()
        self.listing = QListWidget()
        self.listing.setFixedWidth(230)
        self.listing.currentItemChanged.connect(self._on_item)
        left.addWidget(self.listing, 1)
        self.export_all_btn = QPushButton("Export all…")
        self.export_all_btn.setToolTip("Save every available figure into a folder.")
        left.addWidget(self.export_all_btn)
        outer.addLayout(left)

        right = QVBoxLayout()
        self.title = label("", h2=True)
        self.preview = _Preview()
        self.caption = label("", muted=True)
        right.addWidget(self.title)
        right.addWidget(self.preview, 1)
        right.addWidget(self.caption)
        controls = QHBoxLayout()
        self.format_box = QComboBox()
        self.format_box.addItems([f.upper() for f in FORMATS])
        self.dpi_box = QComboBox()
        for dpi in DPI_CHOICES:
            self.dpi_box.addItem(f"{dpi} dpi", dpi)
        self.dpi_box.setCurrentIndex(1)
        self.save_btn = QPushButton("Save figure…")
        self.save_btn.setProperty("primary", True)
        controls.addWidget(QLabel("Format"))
        controls.addWidget(self.format_box)
        controls.addWidget(QLabel("Resolution"))
        controls.addWidget(self.dpi_box)
        controls.addStretch(1)
        controls.addWidget(self.save_btn)
        right.addLayout(controls)
        outer.addLayout(right, 1)

        self.save_btn.clicked.connect(self._save_clicked)
        self.export_all_btn.clicked.connect(self._export_all_clicked)
        self.format_box.currentTextChanged.connect(self._format_changed)
        self._format_changed()
        self.set_run(None)

    # ------------------------------------------------------------------ content
    def set_run(self, folder: str | Path | None) -> None:
        self.listing.clear()
        self.preview.clear_image()
        self.current = None
        self.title.setText("")
        self.caption.setText("")
        self.data = None
        if folder is None:
            self.caption.setText("Choose a finished run to see its figures.")
            self._enable()
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self.data = load_run_data(folder)
            first: QListWidgetItem | None = None
            for spec, why_not in figure_catalogue(self.data):
                item = QListWidgetItem(spec.title)
                item.setData(Qt.ItemDataRole.UserRole, spec.id)
                if why_not is not None:
                    item.setFlags(Qt.ItemFlag.NoItemFlags)
                    item.setForeground(QColor("#9aa3b2"))
                    item.setToolTip(f"Not available for this run: {why_not}")
                    item.setText(f"{spec.title}  (n/a)")
                elif first is None:
                    first = item
                self.listing.addItem(item)
        finally:
            QApplication.restoreOverrideCursor()
        if first is not None:
            self.listing.setCurrentItem(first)
        else:
            self.caption.setText(
                "This run has no results to plot yet (it may not have scored any molecules)."
            )
        self._enable()

    def available_ids(self) -> list[str]:
        ids = []
        for row in range(self.listing.count()):
            item = self.listing.item(row)
            if item.flags() & Qt.ItemFlag.ItemIsEnabled:
                ids.append(str(item.data(Qt.ItemDataRole.UserRole)))
        return ids

    def select(self, figure_id: str) -> None:
        for row in range(self.listing.count()):
            item = self.listing.item(row)
            if item.data(Qt.ItemDataRole.UserRole) == figure_id:
                self.listing.setCurrentItem(item)
                return
        raise KeyError(figure_id)

    def _on_item(self, item: QListWidgetItem | None, _previous: object = None) -> None:
        if item is None or self.data is None:
            return
        figure_id = str(item.data(Qt.ItemDataRole.UserRole))
        from opendenovo.service.figures import figure_spec

        spec = figure_spec(figure_id)
        self.title.setText(spec.title)
        self.caption.setText(spec.caption)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            dpr = self.devicePixelRatioF()
            png = render_png(make_figure(figure_id, self.data), dpi=int(120 * dpr))
        except FigureUnavailable as why:
            self.preview.clear_image()
            self.caption.setText(f"Not available: {why}")
            self.current = None
        else:
            self.preview.set_png(png)
            self.current = figure_id
            self.figure_shown.emit(figure_id)
        finally:
            QApplication.restoreOverrideCursor()
        self._enable()

    # ------------------------------------------------------------------- export
    def _format(self) -> str:
        return self.format_box.currentText().lower()

    def _dpi(self) -> int:
        return int(self.dpi_box.currentData())

    def _format_changed(self) -> None:
        self.dpi_box.setEnabled(self._format() == "png")
        self.dpi_box.setToolTip(
            ""
            if self._format() == "png"
            else "Vector files do not depend on resolution."
        )

    def _enable(self) -> None:
        has = self.data is not None and self.current is not None
        self.save_btn.setEnabled(has)
        self.export_all_btn.setEnabled(
            self.data is not None and bool(self.available_ids())
        )

    def save_current(self, path: str | Path, dpi: int | None = None) -> Path:
        """Save the figure on screen (format from the file extension)."""
        if self.data is None or self.current is None:
            raise RuntimeError("No figure is selected.")
        return save_figure(
            make_figure(self.current, self.data), path, dpi or self._dpi()
        )

    def export_everything(self, folder: str | Path) -> list[Path]:
        if self.data is None:
            return []
        return export_all(self.data, folder, self._format(), self._dpi())

    def _save_clicked(self) -> None:
        if self.current is None:
            return
        fmt = self._format()
        start = str(
            (self.data.folder if self.data else Path.home()) / f"{self.current}.{fmt}"
        )
        path, _ = QFileDialog.getSaveFileName(
            self, "Save figure", start, f"{fmt.upper()} (*.{fmt})"
        )
        if path:
            try:
                self.save_current(path)
            except (
                Exception
            ) as exc:  # A full disk or a bad path must not crash the app.
                QMessageBox.warning(self, "Cannot save", str(exc))

    def _export_all_clicked(self) -> None:
        start = str(self.data.folder / "figures") if self.data else ""
        chosen = QFileDialog.getExistingDirectory(self, "Export all figures to…", start)
        if chosen:
            try:
                files = self.export_everything(chosen)
            except Exception as exc:
                QMessageBox.warning(self, "Cannot export", str(exc))
                return
            QMessageBox.information(
                self, "Figures saved", f"{len(files)} figure(s) saved in {chosen}."
            )
