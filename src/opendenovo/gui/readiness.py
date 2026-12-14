"""What stops a run from starting."""

from __future__ import annotations

from opendenovo.service import ValidationReport


def blocking_problems(report: ValidationReport) -> list[str]:
    """What stops a run: errors, plus input files that are missing or not chosen."""
    blockers = [f"{p.path or 'config'}: {p.message}" for p in report.errors]
    for p in report.warnings:
        missing = "no file chosen" in p.message or "not found" in p.message
        if missing and p.path.endswith(("_path", "_executable")):
            blockers.append(f"{p.path}: {p.message}")
    return blockers
