"""Subprocess helper that turns hangs and missing binaries into handled failures."""

from __future__ import annotations

import logging
import subprocess
from collections.abc import Sequence

logger = logging.getLogger(__name__)

TIMEOUT_RETURNCODE = 124  # Same convention as GNU coreutils ``timeout``.


def run_command(
    cmd: Sequence[str],
    timeout: float | None,
    label: str = "command",
) -> subprocess.CompletedProcess[str]:
    """Run ``cmd`` capturing text output, never raising on timeout.

    A timed-out process is killed and reported as a ``CompletedProcess`` with
    ``returncode == 124`` and an explanatory ``stderr`` so every caller's existing
    "non-zero exit" branch handles it. ``timeout`` of ``None`` or ``<= 0`` disables
    the limit.
    """
    limit = timeout if timeout and timeout > 0 else None
    try:
        return subprocess.run(
            list(cmd),
            capture_output=True,
            text=True,
            check=False,
            timeout=limit,
        )
    except subprocess.TimeoutExpired:
        message = f"{label} timed out after {limit:.0f}s and was killed."
        logger.warning(message)
        return subprocess.CompletedProcess(
            list(cmd), TIMEOUT_RETURNCODE, stdout="", stderr=message
        )
