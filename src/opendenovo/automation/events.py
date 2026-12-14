"""Structured progress events: the contract between the engine and any front-end."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal


class Stage(StrEnum):
    CAPABILITIES = "capabilities"
    STRUCTURE = "structure"
    REFERENCES = "references"
    PLAN = "plan"
    GENERATION = "generation"
    TRIAGE = "triage"
    DONE = "done"


# Share of the overall progress bar each stage occupies (sums to 1.0).
STAGE_WEIGHTS: dict[Stage, float] = {
    Stage.CAPABILITIES: 0.02,
    Stage.STRUCTURE: 0.10,
    Stage.REFERENCES: 0.08,
    Stage.PLAN: 0.02,
    Stage.GENERATION: 0.58,
    Stage.TRIAGE: 0.20,
    Stage.DONE: 0.0,
}

Status = Literal["start", "progress", "done", "skipped", "warning", "error"]


@dataclass(slots=True)
class ProgressEvent:
    """One thing that happened. JSON-serializable so it can cross a process boundary."""

    stage: Stage
    status: Status
    message: str
    fraction: float | None = None  # Progress within the stage, 0..1.
    overall: float = 0.0  # Progress of the whole campaign, 0..1.
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage.value,
            "status": self.status,
            "message": self.message,
            "fraction": self.fraction,
            "overall": round(self.overall, 4),
            "data": self.data,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), default=str)


EventSink = Callable[[ProgressEvent], None]


def overall_progress(stage: Stage, within: float) -> float:
    """Map (stage, fraction-within-stage) to overall campaign progress."""
    done = 0.0
    for s, weight in STAGE_WEIGHTS.items():
        if s == stage:
            return min(1.0, done + weight * max(0.0, min(1.0, within)))
        done += weight
    return 1.0
