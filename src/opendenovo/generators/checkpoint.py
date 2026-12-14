"""Checkpoints: stop a generation run, resume it later, or extend it with more steps.

A run keeps two files under ``<output_dir>/checkpoints``:

``records.jsonl``
    Every scored molecule, appended step by step. A stopped or crashed run therefore
    still has its results, and a resumed run starts from them.
``state.json``
    What the engine needs to carry on from the last finished step (for the genetic
    engine: population, elite pool, random-number state and diversity memory). It is
    replaced atomically, so it is never half-written.

Resuming is only allowed when the settings that shape the search are unchanged; the
number of steps may grow, which is how a 300-step run is extended to 500.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from opendenovo.config import PipelineConfig
from opendenovo.generators.base import GenerationRecord

CHECKPOINT_DIRNAME = "checkpoints"
FORMAT_VERSION = 1

#: Settings that may change between a run and its continuation without invalidating it.
_EXCLUDED_ROOT = ("output_dir", "project_name", "n_jobs", "device")
_EXCLUDED_GENERATOR = ("n_steps", "timeout_seconds")


def fingerprint(config: PipelineConfig) -> str:
    """Hash of everything that decides *what* a run searches for (not how long)."""
    data = config.model_dump(mode="json")
    for key in _EXCLUDED_ROOT:
        data.pop(key, None)
    for key in _EXCLUDED_GENERATOR:
        data.get("generator", {}).pop(key, None)
    blob = json.dumps(data, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:16]


@dataclass(slots=True)
class CheckpointStatus:
    """What can be done with the checkpoint in a folder."""

    engine: str
    steps_done: int
    updated: float
    fingerprint: str
    chkpt_file: str = ""


class CheckpointStore:
    """Reads and writes the checkpoint files of one output folder."""

    def __init__(self, output_dir: Path) -> None:
        self.dir = Path(output_dir) / CHECKPOINT_DIRNAME
        self.state_path = self.dir / "state.json"
        self.records_path = self.dir / "records.jsonl"

    # ------------------------------------------------------------------ writing
    def clear(self) -> None:
        if self.dir.is_dir():
            shutil.rmtree(self.dir, ignore_errors=True)

    def append_records(self, records: list[GenerationRecord]) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        with self.records_path.open("a", encoding="utf-8") as handle:
            for rec in records:
                handle.write(json.dumps(asdict(rec)) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def save_state(self, state: dict[str, Any]) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        payload = {"version": FORMAT_VERSION, "updated": time.time(), **state}
        tmp = self.state_path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, self.state_path)

    # ------------------------------------------------------------------ reading
    def load_state(self) -> dict[str, Any] | None:
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict) or data.get("version") != FORMAT_VERSION:
            return None
        return data

    def load_records(self, max_step: int | None = None) -> list[GenerationRecord]:
        """All saved records, optionally only up to and including ``max_step``."""
        if not self.records_path.is_file():
            return []
        out: list[GenerationRecord] = []
        with self.records_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                    rec = GenerationRecord(**row)
                except (ValueError, TypeError):
                    continue  # A torn last line after a crash.
                if max_step is None or rec.step <= max_step:
                    out.append(rec)
        return out

    def status(self) -> CheckpointStatus | None:
        state = self.load_state()
        if state is None:
            return None
        return CheckpointStatus(
            engine=str(state.get("engine", "")),
            steps_done=int(state.get("step", 0)),
            updated=float(state.get("updated", 0.0)),
            fingerprint=str(state.get("fingerprint", "")),
            chkpt_file=str(state.get("chkpt_file", "")),
        )

    def compatible(self, config: PipelineConfig) -> tuple[CheckpointStatus | None, str]:
        """The checkpoint if this config may continue it, else why not."""
        status = self.status()
        if status is None:
            return None, "There is no checkpoint to resume from."
        if status.engine != config.generator.engine:
            return None, (
                f"The checkpoint was made by '{status.engine}' but the settings use "
                f"'{config.generator.engine}'."
            )
        if status.fingerprint != fingerprint(config):
            return None, (
                "The settings changed since the checkpoint was written (only the "
                "number of steps may change when continuing a run)."
            )
        return status, ""


def inspect_run(output_dir: Path) -> CheckpointStatus | None:
    """The checkpoint of a run folder, for showing "300 steps done, can extend"."""
    return CheckpointStore(Path(output_dir)).status()


__all__ = [
    "CHECKPOINT_DIRNAME",
    "CheckpointStatus",
    "CheckpointStore",
    "fingerprint",
    "inspect_run",
]
