"""Light and dark themes (palette + style sheet), remembered between sessions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QObject, QSettings, Signal
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

from opendenovo.gui.settings import store as _store

#: Accent per workflow, used for cards, badges and charts.
WORKFLOW_COLORS = {"sbdd": "#3b82f6", "lbdd": "#10b981", "hybrid": "#8b5cf6"}


_CHECK = (Path(__file__).resolve().parent.parent / "assets" / "check.svg").as_posix()


@dataclass(frozen=True, slots=True)
class Palette:
    name: str
    bg: str
    surface: str
    surface2: str
    border: str
    text: str
    muted: str
    accent: str
    accent_hover: str
    on_accent: str
    good: str
    warn: str
    bad: str
    rail: str
    rail_text: str
    rail_active: str
    series: tuple[str, ...]


LIGHT = Palette(
    name="light",
    bg="#f3f5fb",
    surface="#ffffff",
    surface2="#eef1f8",
    border="#dde2ee",
    text="#1b2234",
    muted="#667085",
    accent="#4f46e5",
    accent_hover="#4338ca",
    on_accent="#ffffff",
    good="#16a34a",
    warn="#d97706",
    bad="#dc2626",
    rail="#1e2a52",
    rail_text="#c9d3f5",
    rail_active="#4f46e5",
    series=("#4f46e5", "#10b981", "#f59e0b", "#ef4444", "#06b6d4", "#ec4899"),
)

DARK = Palette(
    name="dark",
    bg="#0f1424",
    surface="#171d33",
    surface2="#1f2745",
    border="#2a3358",
    text="#e6eaf8",
    muted="#97a1c4",
    accent="#7c83ff",
    accent_hover="#9399ff",
    on_accent="#0f1424",
    good="#34d399",
    warn="#fbbf24",
    bad="#f87171",
    rail="#0a0f1f",
    rail_text="#9aa6d6",
    rail_active="#7c83ff",
    series=("#7c83ff", "#34d399", "#fbbf24", "#f87171", "#22d3ee", "#f472b6"),
)

_current: Palette = LIGHT


def current_palette() -> Palette:
    """The palette now in use (custom-painted widgets read colours from here)."""
    return _current


def stylesheet(p: Palette) -> str:
    return f"""
* {{ font-size: 13px; }}
QMainWindow, QDialog {{ background: {p.bg}; }}
QWidget#page {{ background: {p.bg}; }}
QLabel {{ background: transparent; color: {p.text}; }}
QLabel[muted="true"] {{ color: {p.muted}; }}
QLabel[h1="true"] {{ font-size: 24px; font-weight: 700; }}
QLabel[h2="true"] {{ font-size: 16px; font-weight: 600; }}
QLabel[stat="true"] {{ font-size: 26px; font-weight: 700; }}
QFrame#card {{
    background: {p.surface}; border: 1px solid {p.border}; border-radius: 14px;
}}
QFrame#card[accent="true"] {{ border-left: 4px solid {p.accent}; }}
QFrame#rail {{ background: {p.rail}; border: none; }}
QToolButton#railButton {{
    color: {p.rail_text}; background: transparent; border: none;
    border-radius: 12px; padding: 8px 4px; margin: 3px 6px; font-size: 11px;
}}
QToolButton#railButton:hover {{ background: rgba(255,255,255,0.08); }}
QToolButton#railButton:checked {{
    background: {p.rail_active}; color: {p.on_accent};
}}
QPushButton {{
    background: {p.surface2}; color: {p.text}; border: 1px solid {p.border};
    border-radius: 8px; padding: 6px 14px;
}}
QPushButton:hover {{ border-color: {p.accent}; }}
QPushButton:disabled {{ color: {p.muted}; background: {p.surface}; }}
QPushButton[primary="true"] {{
    background: {p.accent}; color: {p.on_accent}; border: none; font-weight: 600;
}}
QPushButton[primary="true"]:hover {{ background: {p.accent_hover}; }}
QPushButton[primary="true"]:disabled {{ background: {p.border}; color: {p.muted}; }}
QPushButton[danger="true"] {{ color: {p.bad}; border-color: {p.bad}; }}
QPushButton[choice="true"] {{
    padding: 8px 14px; border-radius: 10px; background: {p.surface};
}}
QPushButton[choice="true"]:checked {{
    background: {p.accent}; color: {p.on_accent}; border-color: {p.accent};
}}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit, QTextBrowser,
QTextEdit {{
    background: {p.surface}; color: {p.text}; border: 1px solid {p.border};
    border-radius: 8px; padding: 4px 8px;
    selection-background-color: {p.accent}; selection-color: {p.on_accent};
}}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus,
QPlainTextEdit:focus {{ border-color: {p.accent}; }}
QComboBox QAbstractItemView {{
    background: {p.surface}; color: {p.text}; border: 1px solid {p.border};
    selection-background-color: {p.accent}; selection-color: {p.on_accent};
}}
QGroupBox {{
    background: {p.surface}; border: 1px solid {p.border}; border-radius: 14px;
    margin-top: 14px; padding: 14px 10px 10px 10px; font-weight: 600;
}}
QGroupBox::title {{
    subcontrol-origin: margin; left: 14px; padding: 0 6px; color: {p.accent};
}}
QCheckBox {{ background: transparent; color: {p.text}; spacing: 8px; }}
QCheckBox::indicator {{
    width: 16px; height: 16px; border-radius: 4px;
    border: 2px solid {p.muted}; background: {p.surface};
}}
QCheckBox::indicator:checked {{
    background: {p.accent}; border-color: {p.accent}; image: url({_CHECK});
}}
QProgressBar {{
    background: {p.surface2}; border: none; border-radius: 7px; height: 14px;
    text-align: center; color: {p.text};
}}
QProgressBar::chunk {{ background: {p.accent}; border-radius: 7px; }}
QTableWidget, QListWidget {{
    background: {p.surface}; alternate-background-color: {p.surface2};
    color: {p.text}; border: 1px solid {p.border}; border-radius: 10px;
    gridline-color: {p.border};
    selection-background-color: {p.accent}; selection-color: {p.on_accent};
}}
QHeaderView::section {{
    background: {p.surface2}; color: {p.muted}; border: none;
    border-bottom: 1px solid {p.border}; padding: 6px; font-weight: 600;
}}
QTabWidget::pane {{ border: 1px solid {p.border}; border-radius: 10px; top: -1px; }}
QTabBar::tab {{
    background: transparent; color: {p.muted}; padding: 8px 16px;
    border-bottom: 3px solid transparent;
}}
QTabBar::tab:selected {{ color: {p.accent}; border-bottom-color: {p.accent}; }}
QScrollArea {{ background: transparent; border: none; }}
QScrollBar:vertical {{ background: transparent; width: 12px; margin: 2px; }}
QScrollBar::handle:vertical {{
    background: {p.border}; border-radius: 5px; min-height: 30px;
}}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 12px; margin: 2px; }}
QScrollBar::handle:horizontal {{
    background: {p.border}; border-radius: 5px; min-width: 30px;
}}
QToolTip {{
    background: {p.surface2}; color: {p.text}; border: 1px solid {p.border};
    padding: 4px;
}}
QMenuBar, QMenu, QStatusBar {{ background: {p.surface}; color: {p.text}; }}
QMenu::item:selected {{ background: {p.accent}; color: {p.on_accent}; }}
QSplitter::handle {{ background: {p.border}; }}
"""


def qpalette(p: Palette) -> QPalette:
    pal = QPalette()
    roles = {
        QPalette.ColorRole.Window: p.bg,
        QPalette.ColorRole.WindowText: p.text,
        QPalette.ColorRole.Base: p.surface,
        QPalette.ColorRole.AlternateBase: p.surface2,
        QPalette.ColorRole.Text: p.text,
        QPalette.ColorRole.Button: p.surface2,
        QPalette.ColorRole.ButtonText: p.text,
        QPalette.ColorRole.Highlight: p.accent,
        QPalette.ColorRole.HighlightedText: p.on_accent,
        QPalette.ColorRole.ToolTipBase: p.surface2,
        QPalette.ColorRole.ToolTipText: p.text,
        QPalette.ColorRole.PlaceholderText: p.muted,
    }
    for role, colour in roles.items():
        pal.setColor(role, QColor(colour))
    return pal


class ThemeManager(QObject):
    """Applies and remembers the theme."""

    changed = Signal(str)

    def __init__(self, settings: QSettings | None = None) -> None:
        super().__init__()
        self._settings = settings or _store()
        saved = str(self._settings.value("theme", "light"))
        self.name = saved if saved in ("light", "dark") else "light"

    @property
    def palette(self) -> Palette:
        return DARK if self.name == "dark" else LIGHT

    def apply(self) -> None:
        global _current
        _current = self.palette
        app = QApplication.instance()
        if app is not None:
            app.setStyle("Fusion")
            app.setPalette(qpalette(_current))
            app.setStyleSheet(stylesheet(_current))
        self.changed.emit(self.name)

    def set_theme(self, name: str) -> None:
        if name not in ("light", "dark"):
            raise ValueError("Theme must be 'light' or 'dark'.")
        self.name = name
        self._settings.setValue("theme", name)
        self._settings.sync()
        self.apply()

    def toggle(self) -> str:
        self.set_theme("light" if self.name == "dark" else "dark")
        return self.name
