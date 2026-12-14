"""About page: the guide, searchable, styled to match the theme."""

from __future__ import annotations

from typing import Any

from PySide6.QtWidgets import (
    QHBoxLayout,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from opendenovo.gui.theme import current_palette
from opendenovo.gui.widgets import label
from opendenovo.service.guide import Section, search


def guide_css() -> str:
    p = current_palette()
    return f"""
body {{ color: {p.text}; font-size: 14px; }}
h1 {{ color: {p.accent}; font-size: 24px; }}
h3 {{ color: {p.accent}; margin-top: 16px; }}
code {{ background: {p.surface2}; color: {p.text}; font-family: monospace; }}
a {{ color: {p.accent}; }}
.note {{ background: {p.surface2}; color: {p.text}; }}
table.tbl {{ border-collapse: collapse; }}
table.tbl th {{ background: {p.surface2}; text-align: left; padding: 6px; }}
table.tbl td {{ border-top: 1px solid {p.border}; padding: 6px; vertical-align: top; }}
dt {{ margin-top: 8px; }}
"""


class AboutPage(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("page")
        self._shown: list[Section] = []
        outer = QVBoxLayout(self)
        outer.setContentsMargins(28, 24, 28, 24)
        outer.setSpacing(12)
        outer.addWidget(label("About and guide", h1=True))
        self.search_box = QLineEdit()
        self.search_box.setPlaceholderText(
            "Search the guide (for example: GPU, checkpoint, QED)…"
        )
        self.search_box.setClearButtonEnabled(True)
        outer.addWidget(self.search_box)
        body = QHBoxLayout()
        body.setSpacing(14)
        self.listing = QListWidget()
        self.listing.setFixedWidth(230)
        self.browser = QTextBrowser()
        self.browser.setOpenExternalLinks(True)
        body.addWidget(self.listing)
        body.addWidget(self.browser, 1)
        outer.addLayout(body, 1)
        self.search_box.textChanged.connect(self._filter)
        self.listing.currentRowChanged.connect(self._show)
        self._filter("")

    def restyle(self) -> None:
        """Apply the current theme to the page text."""
        self.browser.document().setDefaultStyleSheet(guide_css())
        self._show(self.listing.currentRow())

    def _filter(self, query: str) -> None:
        self._shown = search(query)
        self.listing.blockSignals(True)
        self.listing.clear()
        for section in self._shown:
            item = QListWidgetItem(section.title)
            item.setToolTip(section.blurb)
            self.listing.addItem(item)
        self.listing.blockSignals(False)
        if self._shown:
            self.listing.setCurrentRow(0)
            self.browser.document().setDefaultStyleSheet(guide_css())
            self._show(0)
        else:
            self.browser.setHtml("<p>Nothing in the guide matches that.</p>")

    def _show(self, row: int) -> None:
        if not 0 <= row < len(self._shown):
            return
        section = self._shown[row]
        self.browser.setHtml(
            f"<h1>{section.title}</h1><p><i>{section.blurb}</i></p>{section.html}"
        )
        self.browser.verticalScrollBar().setValue(0)

    def show_section(self, section_id: str) -> bool:
        self.search_box.clear()
        for row, section in enumerate(self._shown):
            if section.id == section_id:
                self.listing.setCurrentRow(row)
                return True
        return False

    def current_html(self) -> Any:
        return self.browser.toHtml()
