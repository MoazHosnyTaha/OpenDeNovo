"""One-call automation: PDB ID in, triaged de novo hits out (GUI-ready API)."""

from opendenovo.automation.capabilities import Capabilities, detect_capabilities
from opendenovo.automation.events import ProgressEvent, Stage
from opendenovo.automation.models import (
    AutoError,
    AutoRequest,
    CampaignResult,
    Decision,
)
from opendenovo.automation.presets import PRESETS, Preset
from opendenovo.automation.service import AutoDesigner, inspect_structure

__all__ = [
    "PRESETS",
    "AutoDesigner",
    "AutoError",
    "AutoRequest",
    "CampaignResult",
    "Capabilities",
    "Decision",
    "Preset",
    "ProgressEvent",
    "Stage",
    "detect_capabilities",
    "inspect_structure",
]
