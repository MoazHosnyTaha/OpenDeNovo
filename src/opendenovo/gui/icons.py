"""Vector icons drawn in code (crisp at any size, recoloured per theme)."""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap

ICON_NAMES = (
    "dashboard",
    "workflow",
    "runs",
    "results",
    "report",
    "about",
    "sun",
    "moon",
)


def _draw(name: str, p: QPainter, s: float) -> None:
    """Draw ``name`` in a square of side ``s`` using the painter's current pen."""
    m = s * 0.16
    r = QRectF(m, m, s - 2 * m, s - 2 * m)
    if name == "dashboard":
        g = r.width() * 0.08
        w = (r.width() - g) / 2
        for dx, dy, hh in (
            (0, 0, 0.6),
            (w + g, 0, 0.4),
            (0, w * 0.6 + g, 0.4),
            (w + g, w * 0.4 + g, 0.6),
        ):
            p.drawRoundedRect(QRectF(r.left() + dx, r.top() + dy, w, w * 2 * hh), 3, 3)
    elif name == "workflow":
        pts = [
            QPointF(r.left() + 0.1 * r.width(), r.center().y()),
            QPointF(r.center().x(), r.top() + 0.1 * r.height()),
            QPointF(r.center().x(), r.bottom() - 0.1 * r.height()),
            QPointF(r.right() - 0.1 * r.width(), r.center().y()),
        ]
        for a, b in ((0, 1), (0, 2), (1, 3), (2, 3)):
            p.drawLine(pts[a], pts[b])
        for pt in pts:
            p.setBrush(p.pen().color())
            p.drawEllipse(pt, s * 0.07, s * 0.07)
    elif name == "runs":
        p.drawEllipse(r)
        tri = QPainterPath()
        tri.moveTo(r.left() + r.width() * 0.4, r.top() + r.height() * 0.3)
        tri.lineTo(r.left() + r.width() * 0.4, r.top() + r.height() * 0.7)
        tri.lineTo(r.left() + r.width() * 0.72, r.center().y())
        tri.closeSubpath()
        p.setBrush(p.pen().color())
        p.drawPath(tri)
    elif name == "results":
        base = r.bottom()
        for i, h in enumerate((0.45, 0.8, 0.6)):
            bw = r.width() * 0.22
            x = r.left() + i * (bw + r.width() * 0.17)
            p.drawRoundedRect(
                QRectF(x, base - r.height() * h, bw, r.height() * h), 2, 2
            )
    elif name == "report":
        w, h = r.width() * 0.78, r.height()
        page = QRectF(r.center().x() - w / 2, r.top(), w, h)
        p.drawRoundedRect(page, 3, 3)
        for k in (0.3, 0.5, 0.7):
            y = page.top() + h * k
            p.drawLine(
                QPointF(page.left() + w * 0.2, y), QPointF(page.right() - w * 0.2, y)
            )
    elif name == "about":
        p.drawEllipse(r)
        c = r.center()
        p.drawLine(
            QPointF(c.x(), c.y() - r.height() * 0.02),
            QPointF(c.x(), c.y() + r.height() * 0.25),
        )
        p.setBrush(p.pen().color())
        p.drawEllipse(QPointF(c.x(), c.y() - r.height() * 0.22), s * 0.035, s * 0.035)
    elif name == "sun":
        c = r.center()
        p.drawEllipse(c, r.width() * 0.22, r.width() * 0.22)
        for k in range(8):
            a = math.radians(k * 45)
            p.drawLine(
                QPointF(
                    c.x() + math.cos(a) * r.width() * 0.34,
                    c.y() + math.sin(a) * r.width() * 0.34,
                ),
                QPointF(
                    c.x() + math.cos(a) * r.width() * 0.5,
                    c.y() + math.sin(a) * r.width() * 0.5,
                ),
            )
    elif name == "moon":
        path = QPainterPath()
        path.addEllipse(r)
        cut = QPainterPath()
        cut.addEllipse(
            QRectF(
                r.left() + r.width() * 0.3,
                r.top() - r.height() * 0.05,
                r.width() * 0.85,
                r.height() * 0.85,
            )
        )
        p.drawPath(path.subtracted(cut))
    else:
        raise ValueError(f"Unknown icon '{name}'.")


def make_pixmap(name: str, color: str, size: int = 64) -> QPixmap:
    if name not in ICON_NAMES:
        raise ValueError(f"Unknown icon '{name}'.")
    pix = QPixmap(size, size)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    pen = QPen(QColor(color))
    pen.setWidthF(size * 0.075)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)
    try:
        _draw(name, p, float(size))
    finally:
        p.end()  # Never leave a painter open on a pixmap that is about to be freed.
    return pix


def make_icon(name: str, color: str, active_color: str | None = None) -> QIcon:
    icon = QIcon()
    icon.addPixmap(make_pixmap(name, color), QIcon.Mode.Normal, QIcon.State.Off)
    icon.addPixmap(
        make_pixmap(name, active_color or color), QIcon.Mode.Normal, QIcon.State.On
    )
    return icon
