"""Native desktop front-end (PySide6) built on :mod:`opendenovo.service`.

Install with ``pip install "opendenovo[gui]"`` and start with ``opendenovo gui``.
"""

from __future__ import annotations


def main(argv: list[str] | None = None) -> int:
    """Start the application (imports Qt lazily so the core package never needs it)."""
    from opendenovo.gui.app import main as _main

    return _main(argv)


__all__ = ["main"]
