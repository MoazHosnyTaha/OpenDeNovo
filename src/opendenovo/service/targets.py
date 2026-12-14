"""Target preparation as a stand-alone step (no campaign needed)."""

from __future__ import annotations

from typing import Any

from opendenovo.automation.capabilities import Capabilities
from opendenovo.automation.events import EventSink
from opendenovo.automation.service import AutoDesigner, inspect_structure
from opendenovo.progress import CancelToken
from opendenovo.structure.rcsb import HttpClient

__all__ = ["inspect_structure", "prepare_structure"]


def prepare_structure(
    request: Any,
    on_event: EventSink | None = None,
    cancel: CancelToken | None = None,
    http: HttpClient | None = None,
    capabilities: Capabilities | None = None,
) -> dict[str, Any]:
    """Download/read a structure and prepare receptor, box and co-crystal ligand.

    ``request`` is an :class:`~opendenovo.automation.AutoRequest`; only its structure
    fields matter here (``pdb``, ``chain``, ``ligand``, ``box_padding``, ``ph``,
    ``output_dir``, ``offline``, ``cache_dir``). Returns the prepared target as plain
    data (receptor and ligand file paths, box center and size, chosen site,
    warnings) plus the decisions made and the output folder.
    """
    designer = AutoDesigner(
        request, on_event=on_event, cancel=cancel, http=http, capabilities=capabilities
    )
    target = designer.prepare_target_only()
    return {
        "output_dir": str(designer.out_dir),
        "target": target.to_dict(),
        "decisions": [d.model_dump() for d in designer.decisions],
        "warnings": list(designer.warnings),
    }
