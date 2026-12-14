"""Reusable themed building blocks: cards, stat tiles, badges, a small line chart."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from opendenovo.gui.theme import current_palette


def label(
    text: str = "", *, h1: bool = False, h2: bool = False, muted: bool = False
) -> QLabel:
    lab = QLabel(text)
    lab.setWordWrap(True)
    if h1:
        lab.setProperty("h1", True)
    if h2:
        lab.setProperty("h2", True)
    if muted:
        lab.setProperty("muted", True)
    return lab


class Card(QFrame):
    """A rounded surface with an optional title."""

    def __init__(self, title: str = "", accent: bool = False) -> None:
        super().__init__()
        self.setObjectName("card")
        if accent:
            self.setProperty("accent", True)
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(16, 14, 16, 14)
        self.body.setSpacing(8)
        self.title = label(title, h2=True)
        if title:
            self.body.addWidget(self.title)


class StatTile(QFrame):
    """A big number with a caption."""

    def __init__(self, caption: str, value: str = "–", note: str = "") -> None:
        super().__init__()
        self.setObjectName("card")
        self.setProperty("accent", True)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 12, 16, 12)
        lay.setSpacing(2)
        self.caption = label(caption, muted=True)
        self.value = QLabel(value)
        self.value.setProperty("stat", True)
        self.note = label(note, muted=True)
        for w in (self.caption, self.value, self.note):
            lay.addWidget(w)

    def set(self, value: str, note: str = "") -> None:
        self.value.setText(value)
        self.note.setText(note)


class Badge(QLabel):
    """A small coloured pill: ``kind`` is good, warn, bad, accent or muted."""

    def __init__(self, text: str = "", kind: str = "muted") -> None:
        super().__init__(text)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.set_kind(kind)

    def set_kind(self, kind: str) -> None:
        p = current_palette()
        colour = {"good": p.good, "warn": p.warn, "bad": p.bad, "accent": p.accent}.get(
            kind, p.muted
        )
        self.setStyleSheet(
            f"background: transparent; color: {colour}; border: 1px solid {colour};"
            "border-radius: 9px; padding: 1px 9px; font-size: 11px; font-weight: 600;"
        )


def row(*widgets: QWidget, stretch_last: bool = False) -> QHBoxLayout:
    lay = QHBoxLayout()
    lay.setContentsMargins(0, 0, 0, 0)
    for w in widgets:
        lay.addWidget(w)
    if stretch_last:
        lay.addStretch(1)
    return lay


class LineChart(QWidget):
    """Minimal multi-series line chart that follows the active theme."""

    def __init__(self, title: str = "", x_label: str = "step") -> None:
        super().__init__()
        self.title = title
        self.x_label = x_label
        self._series: dict[str, list[float]] = {}
        self.setMinimumHeight(190)

    def set_series(self, series: dict[str, list[float]]) -> None:
        self._series = {k: list(v) for k, v in series.items() if v}
        self.update()

    def has_data(self) -> bool:
        return bool(self._series)

    def paintEvent(self, _event: object) -> None:  # noqa: N802 (Qt API)
        pal = current_palette()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        text = QColor(pal.muted)
        p.setPen(text)
        if not self._series:
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No data yet")
            return
        left, right, top, bottom = 44, 12, 24, 26
        plot = QRectF(left, top, w - left - right, h - top - bottom)
        values = [v for s in self._series.values() for v in s]
        lo, hi = min(values), max(values)
        if hi - lo < 1e-9:
            lo, hi = lo - 0.5, hi + 0.5
        pad = (hi - lo) * 0.08
        lo, hi = lo - pad, hi + pad
        n = max(len(s) for s in self._series.values())

        p.setPen(QPen(QColor(pal.border), 1))
        for k in range(5):
            y = plot.top() + plot.height() * k / 4
            p.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            p.setPen(text)
            p.drawText(
                QRectF(0, y - 8, left - 6, 16),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                f"{hi - (hi - lo) * k / 4:.2f}",
            )
            p.setPen(QPen(QColor(pal.border), 1))
        p.setPen(text)
        p.drawText(
            QRectF(plot.left(), h - 20, plot.width(), 16),
            Qt.AlignmentFlag.AlignCenter,
            f"{self.x_label} (1–{n})",
        )
        p.drawText(
            QRectF(left, 2, w - left, 18), Qt.AlignmentFlag.AlignLeft, self.title
        )

        for idx, (name, ys) in enumerate(self._series.items()):
            colour = QColor(pal.series[idx % len(pal.series)])
            pen = QPen(colour, 2.2)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(pen)
            pts = [
                QPointF(
                    plot.left() + plot.width() * (i / max(n - 1, 1)),
                    plot.bottom() - plot.height() * (y - lo) / (hi - lo),
                )
                for i, y in enumerate(ys)
            ]
            for a, b in zip(pts, pts[1:], strict=False):
                p.drawLine(a, b)
            if len(pts) == 1:
                p.drawEllipse(pts[0], 3, 3)
            lx = w - right - 90 * (len(self._series) - idx)
            p.drawLine(QPointF(lx, 12), QPointF(lx + 14, 12))
            p.setPen(text)
            p.drawText(QPointF(lx + 18, 16), name)
        p.end()
