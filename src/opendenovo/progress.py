"""Progress and cancellation primitives shared by the pipeline and front-ends.

These are intentionally UI-agnostic: a CLI can print them, a GUI can bind them to a
progress bar and a "Stop" button, and a test can record them.
"""

from __future__ import annotations

import threading
from collections.abc import Callable

StepCallback = Callable[[int, int], None]
"""``callback(step, total_steps)`` invoked after every generation step."""


class CampaignCancelled(Exception):
    """Raised to unwind a running campaign after a cancellation request."""


class CancelToken:
    """Thread-safe cancellation flag a GUI can set from another thread."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def raise_if_cancelled(self) -> None:
        if self._event.is_set():
            raise CampaignCancelled("Campaign cancelled by user.")
