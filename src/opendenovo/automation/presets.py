"""Effort presets: one word chooses sensible run sizes for every engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

PresetName = Literal["quick", "standard", "thorough"]


@dataclass(frozen=True, slots=True)
class Preset:
    description: str
    ga_steps: int
    ga_batch: int
    rl_steps: int
    rl_batch: int
    exhaustiveness: int
    search_mode: Literal["fast", "balance", "detail"]
    shape_references: int
    top_k_rescore: int
    top_k_report: int


PRESETS: dict[str, Preset] = {
    "quick": Preset(
        "Minutes. Smoke test / first look.",
        ga_steps=5,
        ga_batch=16,
        rl_steps=20,
        rl_batch=32,
        exhaustiveness=8,
        search_mode="fast",
        shape_references=3,
        top_k_rescore=10,
        top_k_report=10,
    ),
    "standard": Preset(
        "Balanced run for a real campaign.",
        ga_steps=30,
        ga_batch=48,
        rl_steps=100,
        rl_batch=64,
        exhaustiveness=8,
        search_mode="balance",
        shape_references=6,
        top_k_rescore=20,
        top_k_report=25,
    ),
    "thorough": Preset(
        "Publication-grade depth; long runtime.",
        ga_steps=100,
        ga_batch=96,
        rl_steps=250,
        rl_batch=128,
        exhaustiveness=16,
        search_mode="detail",
        shape_references=10,
        top_k_rescore=50,
        top_k_report=50,
    ),
}
