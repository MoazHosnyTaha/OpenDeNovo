"""Run campaigns from a configuration, suggest settings, and run jobs in threads."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Generic, Literal, TypeVar

import yaml
from pydantic import BaseModel, Field

from opendenovo.automation.capabilities import Capabilities
from opendenovo.automation.events import EventSink, ProgressEvent, Stage, Status
from opendenovo.automation.models import AutoRequest, CampaignResult, Decision
from opendenovo.automation.service import AutoDesigner
from opendenovo.automation.stages import run_generation_stage, run_triage_stage
from opendenovo.config import PipelineConfig, save_config
from opendenovo.progress import CampaignCancelled, CancelToken
from opendenovo.service.schema import Problem, validate_config
from opendenovo.structure.rcsb import HttpClient

logger = logging.getLogger(__name__)

T = TypeVar("T")


class ConfigInvalid(ValueError):
    """The configuration has errors; ``problems`` lists them by field path."""

    def __init__(self, problems: list[Problem]) -> None:
        self.problems = problems
        lines = [f"{p.path or '(config)'}: {p.message}" for p in problems]
        super().__init__("Invalid configuration:\n" + "\n".join(lines))


# ------------------------------------------------------------------- run a config
_GENERATION_SHARE = 0.85  # Rest of the bar belongs to triage.


class _ConfigRun:
    """Emits events with a 0..1 overall bar for a generation (+ triage) run."""

    def __init__(
        self,
        out_dir: Path,
        sink: EventSink | None,
        with_triage: bool,
        append: bool = False,
    ) -> None:
        self._sink = sink
        self._log = (out_dir / "events.jsonl").open(
            "a" if append else "w", encoding="utf-8"
        )
        self._overall = 0.0
        self._share = _GENERATION_SHARE if with_triage else 1.0
        self._with_triage = with_triage

    def close(self) -> None:
        self._log.close()

    def emit(
        self,
        stage: Stage,
        status: Status,
        message: str,
        fraction: float | None = None,
        **data: Any,
    ) -> None:
        within = (
            fraction if fraction is not None else (1.0 if status == "done" else 0.0)
        )
        within = max(0.0, min(1.0, within))
        if stage is Stage.GENERATION:
            value = self._share * within
        elif stage is Stage.TRIAGE:
            value = self._share + (1.0 - self._share) * within
        elif stage is Stage.DONE and status == "done":
            value = 1.0
        else:
            value = self._overall
        self._overall = max(self._overall, value)  # Never moves backwards.
        event = ProgressEvent(stage, status, message, fraction, self._overall, data)
        self._log.write(event.to_json() + "\n")
        self._log.flush()
        if self._sink is not None:
            self._sink(event)


def _load_config(
    source: PipelineConfig | Mapping[str, Any] | str | Path,
) -> tuple[PipelineConfig, str]:
    if isinstance(source, PipelineConfig):
        return source, "object"
    report = validate_config(source if not isinstance(source, str) else source)
    if report.config is None:
        raise ConfigInvalid(report.errors)
    label = str(source) if isinstance(source, Path) else "dict"
    return report.config, label


def run_config(
    source: PipelineConfig | Mapping[str, Any] | str | Path,
    on_event: EventSink | None = None,
    cancel: CancelToken | None = None,
    run_triage: bool = True,
    resume: bool = False,
) -> CampaignResult:
    """Run generation (and triage) for any configuration, with events and Stop.

    ``resume=True`` continues the run saved in ``config.output_dir``: after a Stop or a
    crash it picks up at the last finished step, and a finished run can be *extended*
    by raising ``generator.n_steps`` (300 → 500 runs 200 more). Only the number of steps
    may change; anything else needs a new run.

    ``source`` is a validated config, a dict, YAML text, or a YAML file path. Outputs
    go to ``config.output_dir``; ``campaign.json`` and ``events.jsonl`` are written
    there exactly as for ``auto`` campaigns. Raises :class:`ConfigInvalid` for a bad
    configuration and ``CampaignCancelled`` when stopped.
    """
    cfg, origin = _load_config(source)
    token = cancel or CancelToken()
    out_dir = cfg.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = cfg.model_copy(update={"output_dir": out_dir})

    config_path = out_dir / "config.yaml"
    if not (isinstance(source, Path) and source.resolve() == config_path):
        save_config(cfg, config_path)

    run = _ConfigRun(out_dir, on_event, run_triage, append=resume)
    result = CampaignResult(
        status="failed",
        kind="config",
        pdb_id="",
        output_dir=str(out_dir),
        request={
            "source": origin,
            "project_name": cfg.project_name,
            "mode": cfg.mode.value,
        },
        config_path=str(config_path),
    )
    start = time.perf_counter()
    try:
        token.raise_if_cancelled()
        molecules_csv = run_generation_stage(cfg, result, run.emit, token, resume)
        token.raise_if_cancelled()
        if run_triage:
            run_triage_stage(cfg, result, run.emit, molecules_csv, out_dir / "triage")
        else:
            run.emit(Stage.TRIAGE, "skipped", "Triage disabled")
        result.status = "completed"
        run.emit(Stage.DONE, "done", "Run complete", 1.0, report=result.report_html)
        return result
    except CampaignCancelled:
        result.status = "cancelled"
        result.error = "Cancelled by user."
        run.emit(Stage.DONE, "error", "Run cancelled")
        raise
    except Exception as exc:
        result.status = "failed"
        result.error = f"{type(exc).__name__}: {exc}"
        run.emit(Stage.DONE, "error", result.error)
        raise
    finally:
        result.elapsed_seconds = round(time.perf_counter() - start, 2)
        (out_dir / "campaign.json").write_text(
            result.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        run.close()


# -------------------------------------------------------------------- suggestions
class SuggestResult(BaseModel):
    """The planner's proposal for a target: a full configuration plus the reasons."""

    output_dir: str
    config_path: str
    config: dict[str, Any]
    decisions: list[Decision] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    target: dict[str, Any] = Field(default_factory=dict)
    references: dict[str, Any] = Field(default_factory=dict)
    capabilities: dict[str, Any] = Field(default_factory=dict)


def suggest_config(
    request: AutoRequest,
    on_event: EventSink | None = None,
    cancel: CancelToken | None = None,
    http: HttpClient | None = None,
    capabilities: Capabilities | None = None,
) -> SuggestResult:
    """What ``auto`` would run, without generating: for an "Auto-suggest" button.

    It prepares the target and reference files under ``request.output_dir`` (the
    suggested configuration points at them) and returns the configuration as a dict
    that can fill a form, with a reason for every automatic choice.
    """
    designer = AutoDesigner(
        request, on_event=on_event, cancel=cancel, http=http, capabilities=capabilities
    )
    result = designer.plan_only()
    assert result.config_path is not None
    config = yaml.safe_load(Path(result.config_path).read_text(encoding="utf-8"))
    return SuggestResult(
        output_dir=result.output_dir,
        config_path=result.config_path,
        config=config,
        decisions=result.decisions,
        warnings=result.warnings,
        target=result.target,
        references=result.references,
        capabilities=result.capabilities,
    )


# ------------------------------------------------------------------ background job
JobState = Literal["pending", "running", "completed", "failed", "cancelled"]


class BackgroundJob(Generic[T]):
    """Runs a task in a worker thread with progress callbacks and Stop.

    Toolkit-neutral. ``on_event`` and ``on_done`` are called **from the worker
    thread**; a GUI must hand them to its own thread (for Qt, emit a signal). Errors
    never escape the thread: they are stored in :attr:`error` / :attr:`exception`.
    """

    def __init__(
        self,
        task: Callable[[EventSink, CancelToken], T],
        on_event: EventSink | None = None,
        on_done: Callable[[BackgroundJob[T]], None] | None = None,
        name: str = "opendenovo-job",
    ) -> None:
        self._task = task
        self._on_event = on_event
        self._on_done = on_done
        self._lock = threading.Lock()
        self._events: list[ProgressEvent] = []
        self._state: JobState = "pending"
        self.cancel_token = CancelToken()
        self.result: T | None = None
        self.error: str | None = None
        self.exception: BaseException | None = None
        self._finished = threading.Event()
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)

    # -- control
    def start(self) -> BackgroundJob[T]:
        with self._lock:
            if self._state != "pending":
                raise RuntimeError("Job was already started.")
            self._state = "running"
        self._thread.start()
        return self

    def cancel(self) -> None:
        """Ask the job to stop at its next checkpoint (between steps)."""
        self.cancel_token.cancel()

    def join(self, timeout: float | None = None) -> bool:
        """Wait for the job; True if it has finished."""
        return self._finished.wait(timeout)

    # -- inspection
    @property
    def state(self) -> JobState:
        with self._lock:
            return self._state

    @property
    def is_running(self) -> bool:
        return self.state == "running"

    @property
    def events(self) -> list[ProgressEvent]:
        """All events so far (a copy), for a panel opened after the job started."""
        with self._lock:
            return list(self._events)

    @property
    def progress(self) -> float:
        with self._lock:
            return self._events[-1].overall if self._events else 0.0

    # -- internals
    def _emit(self, event: ProgressEvent) -> None:
        with self._lock:
            self._events.append(event)
        if self._on_event is not None:
            try:
                self._on_event(event)
            except Exception:  # A GUI bug must not kill the run.
                logger.exception("Progress callback failed")

    def _run(self) -> None:
        try:
            self.result = self._task(self._emit, self.cancel_token)
            final: JobState = "completed"
        except CampaignCancelled:
            final = "cancelled"
            self.error = "Cancelled by user."
        except BaseException as exc:
            final = "failed"
            self.exception = exc
            self.error = str(exc) or type(exc).__name__
        with self._lock:
            self._state = final
        self._finished.set()
        if self._on_done is not None:
            try:
                self._on_done(self)
            except Exception:
                logger.exception("Completion callback failed")


def _job(
    task: Callable[[EventSink, CancelToken], T],
    on_event: EventSink | None,
    on_done: Callable[[BackgroundJob[T]], None] | None,
    name: str,
    start: bool,
) -> BackgroundJob[T]:
    job: BackgroundJob[T] = BackgroundJob(task, on_event, on_done, name)
    return job.start() if start else job


def auto_job(
    request: AutoRequest,
    on_event: EventSink | None = None,
    on_done: Callable[[BackgroundJob[CampaignResult]], None] | None = None,
    start: bool = True,
    **designer_kwargs: Any,
) -> BackgroundJob[CampaignResult]:
    """A PDB-driven ``auto`` campaign in a background thread."""

    def task(sink: EventSink, cancel: CancelToken) -> CampaignResult:
        return AutoDesigner(request, sink, cancel, **designer_kwargs).run()

    return _job(task, on_event, on_done, "opendenovo-auto", start)


def config_job(
    source: PipelineConfig | Mapping[str, Any] | str | Path,
    on_event: EventSink | None = None,
    on_done: Callable[[BackgroundJob[CampaignResult]], None] | None = None,
    run_triage: bool = True,
    start: bool = True,
    resume: bool = False,
) -> BackgroundJob[CampaignResult]:
    """A configuration run in a background thread."""

    def task(sink: EventSink, cancel: CancelToken) -> CampaignResult:
        return run_config(source, sink, cancel, run_triage, resume)

    return _job(task, on_event, on_done, "opendenovo-config", start)


def suggest_job(
    request: AutoRequest,
    on_event: EventSink | None = None,
    on_done: Callable[[BackgroundJob[SuggestResult]], None] | None = None,
    start: bool = True,
    **designer_kwargs: Any,
) -> BackgroundJob[SuggestResult]:
    """:func:`suggest_config` in a background thread (it downloads and prepares)."""

    def task(sink: EventSink, cancel: CancelToken) -> SuggestResult:
        return suggest_config(request, sink, cancel, **designer_kwargs)

    return _job(task, on_event, on_done, "opendenovo-suggest", start)


__all__ = [
    "BackgroundJob",
    "ConfigInvalid",
    "SuggestResult",
    "auto_job",
    "config_job",
    "run_config",
    "suggest_config",
    "suggest_job",
]
