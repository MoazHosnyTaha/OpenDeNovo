"""Several runs at once: a persistent list, a queue, and Stop / Continue / Extend.

:class:`RunManager` is toolkit-neutral. It keeps every run in a small JSON file, so
after the application is closed (or crashes) the runs are still listed and the
unfinished ones can be continued from their checkpoint. Callbacks arrive on worker
threads; a GUI hands them to its own thread.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel

from opendenovo.automation.events import EventSink, ProgressEvent
from opendenovo.automation.models import CampaignResult
from opendenovo.config import PipelineConfig, save_config
from opendenovo.generators.checkpoint import CheckpointStore
from opendenovo.progress import CancelToken
from opendenovo.service.runner import BackgroundJob, ConfigInvalid, run_config
from opendenovo.service.schema import validate_config

logger = logging.getLogger(__name__)

RunState = Literal[
    "queued", "running", "stopping", "stopped", "completed", "failed", "interrupted"
]
ACTIVE_STATES: tuple[str, ...] = ("queued", "running", "stopping")
RESTARTABLE_STATES: tuple[str, ...] = ("stopped", "interrupted", "failed", "completed")
_LOG_LINES = 2000
_REGISTRY_VERSION = 1

#: ``runner(source, on_event, cancel, run_triage, resume) -> CampaignResult``
Runner = Callable[..., CampaignResult]


class RunRecord(BaseModel):
    """Everything the Runs page shows about one run (saved in ``runs.json``)."""

    id: str
    name: str
    mode: str
    engine: str
    output_dir: str
    state: RunState = "queued"
    heavy: bool = False  # Docking-heavy runs share the GPU: at most one at a time.
    run_triage: bool = True
    resume: bool = False  # The next start continues the checkpoint.
    created: float = 0.0
    started: float | None = None
    finished: float | None = None
    elapsed_before: float = 0.0  # Time spent in earlier segments of this run.
    steps_done: int = 0
    n_steps: int = 0
    overall: float = 0.0
    stage: str = ""
    message: str = ""
    error: str | None = None
    report_html: str | None = None

    @property
    def active(self) -> bool:
        return self.state in ACTIVE_STATES

    @property
    def config_path(self) -> Path:
        return Path(self.output_dir) / "config.yaml"


def is_heavy(config: PipelineConfig) -> bool:
    """Does this run keep the GPU busy (docking, or a neural generator on CUDA)?"""
    if any(c.name.lower() == "unidock" for c in config.scoring):
        return True
    return config.generator.engine == "reinvent4" and config.device == "cuda"


def unique_output_dir(base: Path, taken: set[str]) -> Path:
    """``base`` if free, else ``base-2``, ``base-3`` … (never reuse a run's folder)."""

    def free(path: Path) -> bool:
        if str(path.resolve()) in taken:
            return False
        return not path.exists() or (path.is_dir() and not any(path.iterdir()))

    if free(base):
        return base
    n = 2
    while not free(base.with_name(f"{base.name}-{n}")):
        n += 1
    return base.with_name(f"{base.name}-{n}")


class RunManager:
    """Starts, queues, stops and continues runs; remembers them between sessions."""

    def __init__(
        self,
        registry_path: Path,
        base_dir: Path | None = None,
        max_parallel: int = 2,
        max_heavy: int = 1,
        runner: Runner | None = None,
    ) -> None:
        self.registry_path = Path(registry_path)
        self.base_dir = Path(base_dir) if base_dir else self.registry_path.parent
        self.max_parallel = max(1, max_parallel)
        self.max_heavy = max(1, max_heavy)
        self._runner: Runner = runner or run_config
        self._lock = threading.RLock()
        self._changed = threading.Condition(self._lock)
        self._runs: dict[str, RunRecord] = {}
        self._jobs: dict[str, BackgroundJob[CampaignResult]] = {}
        self._logs: dict[str, deque[str]] = {}
        self._segment: dict[str, tuple[int, float]] = {}  # id -> (step0, time0)
        self._listeners: list[Callable[[RunRecord], None]] = []
        self._last_save = 0.0
        self._load()

    # --------------------------------------------------------------- listeners
    def subscribe(self, listener: Callable[[RunRecord], None]) -> None:
        """``listener(record)`` runs after any change, on whichever thread caused it."""
        self._listeners.append(listener)

    def _notify(self, rec: RunRecord) -> None:
        for listener in list(self._listeners):
            try:
                listener(rec.model_copy())
            except Exception:
                logger.exception("Run listener failed")

    # ---------------------------------------------------------------- inspection
    def runs(self) -> list[RunRecord]:
        """All runs, newest first (copies)."""
        with self._lock:
            ordered = sorted(self._runs.values(), key=lambda r: r.created, reverse=True)
            return [r.model_copy() for r in ordered]

    def get(self, run_id: str) -> RunRecord:
        with self._lock:
            return self._runs[run_id].model_copy()

    def active_runs(self) -> list[RunRecord]:
        return [r for r in self.runs() if r.active]

    def elapsed(self, run_id: str) -> float:
        with self._lock:
            rec = self._runs[run_id]
            live = (
                time.time() - rec.started
                if rec.state in ("running", "stopping") and rec.started
                else 0.0
            )
            return rec.elapsed_before + live

    def eta_seconds(self, run_id: str) -> float | None:
        """Time left for the generation steps, from this session's pace (or None)."""
        with self._lock:
            rec = self._runs[run_id]
            seg = self._segment.get(run_id)
            if rec.state != "running" or seg is None or rec.n_steps <= 0:
                return None
            step0, t0 = seg
            advanced = rec.steps_done - step0
            if advanced < 1:
                return None
            pace = (time.time() - t0) / advanced
            return max(0.0, pace * (rec.n_steps - rec.steps_done))

    def log_lines(self, run_id: str) -> list[str]:
        """Recent log lines; for a run from an earlier session, read from its events."""
        with self._lock:
            if run_id in self._logs:
                return list(self._logs[run_id])
            rec = self._runs[run_id]
        lines: list[str] = []
        path = Path(rec.output_dir) / "events.jsonl"
        try:
            for raw in path.read_text(encoding="utf-8").splitlines()[-300:]:
                event = json.loads(raw)
                lines.append(f"[{event['stage']}] {event['message']}")
        except (OSError, ValueError, KeyError):
            pass
        return lines

    def checkpoint_steps(self, run_id: str) -> int:
        """Steps saved in the run's checkpoint (what Continue would start from)."""
        status = CheckpointStore(Path(self.get(run_id).output_dir)).status()
        return status.steps_done if status else 0

    # ------------------------------------------------------------------ control
    def submit(
        self,
        source: PipelineConfig | Mapping[str, Any],
        name: str | None = None,
        run_triage: bool = True,
    ) -> RunRecord:
        """Queue a new run; it starts as soon as the limits allow."""
        report = validate_config(
            source
            if not isinstance(source, PipelineConfig)
            else source.model_dump(mode="json")
        )
        if report.config is None:
            raise ConfigInvalid(report.errors)
        cfg = report.config
        with self._lock:
            taken = {str(Path(r.output_dir).resolve()) for r in self._runs.values()}
            out = Path(cfg.output_dir).expanduser()
            if not out.is_absolute():
                out = self.base_dir / out
            out = unique_output_dir(out, taken).resolve()
            cfg = cfg.model_copy(update={"output_dir": out})
            out.mkdir(parents=True, exist_ok=True)
            save_config(cfg, out / "config.yaml")  # So an interrupted run can resume.
            rec = RunRecord(
                id=uuid.uuid4().hex[:10],
                name=name or f"{cfg.project_name} ({cfg.mode.value})",
                mode=cfg.mode.value,
                engine=cfg.generator.engine,
                output_dir=str(out),
                heavy=is_heavy(cfg),
                run_triage=run_triage,
                created=time.time(),
                n_steps=cfg.generator.n_steps,
                message="Waiting for a free slot",
            )
            self._runs[rec.id] = rec
            self._logs[rec.id] = deque(maxlen=_LOG_LINES)
            self._save(force=True)
        self._notify(rec)
        self._pump()
        return self.get(rec.id)

    def stop(self, run_id: str) -> None:
        """Stop after the current step. The work done so far is kept."""
        with self._lock:
            rec = self._runs[run_id]
            if rec.state == "queued":
                rec.state, rec.message = "stopped", "Stopped before it started"
                changed = True
            elif rec.state == "running":
                rec.state, rec.message = "stopping", "Stopping after the current step…"
                job = self._jobs.get(run_id)
                if job is not None:
                    job.cancel()
                changed = True
            else:
                changed = False
            if changed:
                self._save(force=True)
                self._changed.notify_all()
        if changed:
            self._notify(self._runs[run_id])
            self._pump()

    def resume(self, run_id: str, n_steps: int | None = None) -> RunRecord:
        """Continue a stopped, interrupted or finished run; ``n_steps`` extends it.

        Raises ``ValueError`` with the reason if the saved state cannot be continued.
        """
        with self._lock:
            rec = self._runs[run_id]
            if rec.state not in RESTARTABLE_STATES:
                raise ValueError("This run is still active.")
            cfg = self._load_config(rec)
            if n_steps is not None and n_steps != cfg.generator.n_steps:
                cfg = cfg.model_copy(
                    update={
                        "generator": cfg.generator.model_copy(
                            update={"n_steps": int(n_steps)}
                        )
                    }
                )
            store = CheckpointStore(Path(rec.output_dir))
            status = store.status()
            if status is None:
                if rec.state == "completed" or n_steps is not None:
                    raise ValueError(
                        "This run has no checkpoint, so it cannot be extended."
                    )
                resume = False  # Nothing was saved yet: start it again from scratch.
            else:
                _, reason = store.compatible(cfg)
                if _ is None:
                    raise ValueError(reason)
                resume = True
                if (
                    cfg.generator.n_steps <= status.steps_done
                    and rec.state == "completed"
                ):
                    raise ValueError(
                        f"The run already has {status.steps_done} steps; "
                        "ask for more to extend it."
                    )
            save_config(cfg, rec.config_path)
            rec.resume = resume
            rec.state = "queued"
            rec.n_steps = cfg.generator.n_steps
            rec.steps_done = status.steps_done if status else 0
            rec.error = None
            rec.finished = None
            rec.message = "Waiting for a free slot"
            self._save(force=True)
        self._notify(rec)
        self._pump()
        return self.get(run_id)

    def remove(self, run_id: str, delete_files: bool = False) -> None:
        """Forget a run (never an active one); optionally delete its folder too."""
        with self._lock:
            rec = self._runs[run_id]
            if rec.active:
                raise ValueError("Stop the run before removing it.")
            del self._runs[run_id]
            self._logs.pop(run_id, None)
            self._save(force=True)
        if delete_files:
            import shutil

            shutil.rmtree(rec.output_dir, ignore_errors=True)
        self._notify(rec)  # Listeners see a record that is no longer in the list.

    def wait(self, run_id: str, timeout: float | None = None) -> bool:
        """Wait until the run is no longer queued or running (for scripts and tests)."""
        with self._changed:
            return self._changed.wait_for(
                lambda: run_id not in self._runs or not self._runs[run_id].active,
                timeout,
            )

    # ----------------------------------------------------------------- scheduling
    def _pump(self) -> None:
        """Start queued runs while the limits allow (oldest first)."""
        to_start: list[RunRecord] = []
        with self._lock:
            running = [
                r for r in self._runs.values() if r.state in ("running", "stopping")
            ]
            n_run = len(running)
            n_heavy = sum(1 for r in running if r.heavy)
            queued = sorted(
                (r for r in self._runs.values() if r.state == "queued"),
                key=lambda r: r.created,
            )
            for rec in queued:
                if n_run >= self.max_parallel:
                    break
                if rec.heavy and n_heavy >= self.max_heavy:
                    continue  # A lighter run behind it may still go.
                rec.state = "running"
                rec.started = time.time()
                rec.message = "Starting…"
                self._segment[rec.id] = (rec.steps_done, rec.started)
                n_run += 1
                n_heavy += 1 if rec.heavy else 0
                to_start.append(rec)
            if to_start:
                self._save(force=True)
        for rec in to_start:
            self._launch(rec)

    def _launch(self, rec: RunRecord) -> None:
        run_id = rec.id
        config_path = rec.config_path
        resume, triage = rec.resume, rec.run_triage

        def task(sink: EventSink, cancel: CancelToken) -> CampaignResult:
            return self._runner(config_path, sink, cancel, triage, resume)

        job: BackgroundJob[CampaignResult] = BackgroundJob(
            task,
            on_event=lambda event: self._on_event(run_id, event),
            on_done=lambda finished: self._on_done(run_id, finished),
            name=f"opendenovo-run-{run_id}",
        )
        with self._lock:
            self._jobs[run_id] = job
            if self._runs[run_id].state == "stopping":
                job.cancel()  # Stop was pressed before the thread existed.
        self._notify(rec)
        job.start()

    def _on_event(self, run_id: str, event: ProgressEvent) -> None:
        with self._lock:
            rec = self._runs.get(run_id)
            if rec is None:
                return
            rec.stage = event.stage.value
            if rec.state != "stopping":
                rec.message = event.message
            rec.overall = max(rec.overall, event.overall)
            step = event.data.get("step")
            if step is not None:
                rec.steps_done = int(step)
                rec.n_steps = int(event.data.get("total", rec.n_steps))
            log = self._logs.setdefault(run_id, deque(maxlen=_LOG_LINES))
            log.append(f"[{event.stage.value}] {event.message}")
            self._save()
        self._notify(rec)

    def _on_done(self, run_id: str, job: BackgroundJob[CampaignResult]) -> None:
        with self._lock:
            rec = self._runs.get(run_id)
            if rec is None:
                return
            rec.finished = time.time()
            if rec.started:
                rec.elapsed_before += rec.finished - rec.started
            rec.resume = False
            if job.state == "completed":
                rec.state, rec.overall, rec.message = "completed", 1.0, "Finished"
                result = job.result
                rec.report_html = result.report_html if result else None
            elif job.state == "cancelled":
                rec.state = "stopped"
                rec.message = "Stopped; Continue picks up where it left off"
            else:
                rec.state, rec.error = "failed", job.error
                rec.message = f"Failed: {job.error}"
            status = CheckpointStore(Path(rec.output_dir)).status()
            if status is not None:
                rec.steps_done = status.steps_done
            self._jobs.pop(run_id, None)
            self._segment.pop(run_id, None)
            self._logs.setdefault(run_id, deque(maxlen=_LOG_LINES)).append(
                f"[{rec.state}] {rec.message}"
            )
            self._save(force=True)
            self._changed.notify_all()
        self._notify(rec)
        self._pump()

    # -------------------------------------------------------------- persistence
    def _load_config(self, rec: RunRecord) -> PipelineConfig:
        try:
            data = yaml.safe_load(rec.config_path.read_text(encoding="utf-8"))
        except OSError as exc:
            raise ValueError(f"The run's settings file is missing: {exc}") from exc
        report = validate_config(data)
        if report.config is None:
            raise ConfigInvalid(report.errors)
        return report.config

    def _save(self, force: bool = False) -> None:
        now = time.time()
        if not force and now - self._last_save < 1.0:
            return  # Progress events can be frequent; state changes always save.
        self._last_save = now
        payload = {
            "version": _REGISTRY_VERSION,
            "runs": [r.model_dump(mode="json") for r in self._runs.values()],
        }
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.registry_path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=1)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, self.registry_path)

    def _load(self) -> None:
        try:
            data = json.loads(self.registry_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        for raw in data.get("runs", []):
            try:
                rec = RunRecord.model_validate(raw)
            except ValueError:
                continue
            if rec.state in ("running", "stopping"):
                # The application ended while it ran: it can be continued.
                rec.state = "interrupted"
                rec.message = "Interrupted when the application closed"
            elif rec.state == "queued":
                rec.state, rec.message = (
                    "stopped",
                    "Was waiting when the application closed",
                )
            self._runs[rec.id] = rec


__all__ = [
    "ACTIVE_STATES",
    "RunManager",
    "RunRecord",
    "RunState",
    "is_heavy",
    "unique_output_dir",
]
