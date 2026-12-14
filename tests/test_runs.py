"""Run manager: queue, limits, stop, continue, extend, persistence."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import pytest

from opendenovo.automation.events import ProgressEvent, Stage
from opendenovo.automation.models import CampaignResult
from opendenovo.generators.checkpoint import CheckpointStore
from opendenovo.progress import CampaignCancelled
from opendenovo.service import ConfigInvalid, default_config
from opendenovo.service.runs import RunManager, unique_output_dir


def _data(tmp_path: Path, **gen: Any) -> dict[str, Any]:
    ref = tmp_path / "ref.smi"
    ref.write_text("CC(=O)Oc1ccccc1C(=O)O aspirin\n", encoding="utf-8")
    data = default_config("lbdd")
    data["lbdd"]["reference_ligands_path"] = str(ref)
    data["lbdd"]["shape_engine"] = "rdkit_shape"
    data["scoring"] = [{"name": "qed", "weight": 1.0}]
    data["generator"].update(
        {"engine": "genetic_brics", "batch_size": 4, "n_steps": 3, **gen}
    )
    data["output_dir"] = "run"
    data["project_name"] = "demo"
    return data


class FakeRunner:
    """Stands in for ``run_config``: steps one at a time and honours Stop."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.gate = threading.Event()
        self.gate.set()
        self.started = threading.Semaphore(0)
        self.fail_with: str | None = None

    def __call__(self, source, emit, cancel, run_triage, resume) -> CampaignResult:  # noqa: ANN001
        import yaml

        cfg = yaml.safe_load(Path(source).read_text(encoding="utf-8"))
        total = cfg["generator"]["n_steps"]
        out = Path(cfg["output_dir"])
        store = CheckpointStore(out)
        done = (store.status().steps_done if store.status() else 0) if resume else 0
        self.calls.append(
            {"resume": resume, "total": total, "from": done, "triage": run_triage}
        )
        self.started.release()
        emit(ProgressEvent(Stage.GENERATION, "start", "go", 0.0, 0.0, {}))
        for step in range(done + 1, total + 1):
            self.gate.wait(5)
            if self.fail_with:
                raise RuntimeError(self.fail_with)
            _save_state(out, cfg, step)
            emit(
                ProgressEvent(
                    Stage.GENERATION,
                    "progress",
                    f"Step {step}/{total}",
                    step / total,
                    0.5 * step / total,
                    {"step": step, "total": total},
                )
            )
            if cancel.cancelled:
                raise CampaignCancelled
        return CampaignResult(
            status="completed",
            kind="config",
            pdb_id="",
            output_dir=str(out),
            request={},
            report_html=None,
        )


def _save_state(out: Path, cfg: dict[str, Any], step: int) -> None:
    from opendenovo.config import PipelineConfig
    from opendenovo.generators.checkpoint import fingerprint

    pc = PipelineConfig.model_validate(cfg)
    CheckpointStore(out).save_state(
        {
            "engine": cfg["generator"]["engine"],
            "fingerprint": fingerprint(pc),
            "step": step,
        }
    )


def _manager(tmp_path: Path, **kw: Any) -> tuple[RunManager, FakeRunner]:
    fake = FakeRunner()
    return RunManager(
        tmp_path / "runs.json", base_dir=tmp_path / "ws", runner=fake, **kw
    ), fake


def _wait(manager: RunManager, run_id: str, state: str, timeout: float = 5.0) -> None:
    end = time.time() + timeout
    while time.time() < end:
        if manager.get(run_id).state == state:
            return
        time.sleep(0.01)
    raise AssertionError(f"{run_id} is {manager.get(run_id).state}, wanted {state}")


def test_submit_runs_to_completion_and_records_progress(tmp_path: Path) -> None:
    manager, fake = _manager(tmp_path)
    seen: list[str] = []
    manager.subscribe(lambda rec: seen.append(rec.state))
    rec = manager.submit(_data(tmp_path))
    assert rec.name == "demo (lbdd)" and Path(rec.output_dir).parent == tmp_path / "ws"
    assert Path(rec.output_dir, "config.yaml").is_file()
    _wait(manager, rec.id, "completed")
    done = manager.get(rec.id)
    assert done.steps_done == 3 and done.overall == 1.0 and done.finished is not None
    assert "running" in seen and seen[-1] == "completed"
    assert any("Step 3/3" in line for line in manager.log_lines(rec.id))


def test_invalid_settings_are_rejected(tmp_path: Path) -> None:
    manager, _ = _manager(tmp_path)
    bad = _data(tmp_path)
    bad["generator"]["n_steps"] = 0
    with pytest.raises(ConfigInvalid):
        manager.submit(bad)
    assert manager.runs() == []


def test_two_runs_never_share_an_output_folder(tmp_path: Path) -> None:
    manager, fake = _manager(tmp_path)
    fake.gate.clear()
    a = manager.submit(_data(tmp_path))
    b = manager.submit(_data(tmp_path))
    assert a.output_dir != b.output_dir and b.output_dir.endswith("run-2")
    fake.gate.set()
    manager.wait(a.id)
    manager.wait(b.id)


def _heavy(tmp_path: Path, name: str) -> dict[str, Any]:
    receptor = tmp_path / "rec.pdbqt"
    receptor.write_text("REMARK\n", encoding="utf-8")
    data = default_config("sbdd")
    data["sbdd"]["receptor_path"] = str(receptor)
    data["generator"].update({"engine": "genetic_brics", "batch_size": 4, "n_steps": 3})
    data["output_dir"] = name
    return data


def test_limits_queue_runs(tmp_path: Path) -> None:
    manager, fake = _manager(tmp_path, max_parallel=2, max_heavy=1)
    fake.gate.clear()
    runs = [manager.submit(_data(tmp_path)) for _ in range(3)]
    assert [manager.get(r.id).state for r in runs] == ["running", "running", "queued"]
    manager.stop(runs[2].id)  # A queued run stops without ever starting.
    assert manager.get(runs[2].id).state == "stopped"
    fake.gate.set()
    for r in runs[:2]:
        _wait(manager, r.id, "completed")
    assert len(fake.calls) == 2


def test_docking_runs_share_the_gpu_one_at_a_time(tmp_path: Path) -> None:
    manager, fake = _manager(tmp_path, max_parallel=3, max_heavy=1)
    fake.gate.clear()
    first = manager.submit(_heavy(tmp_path, "h1"))
    second = manager.submit(_heavy(tmp_path, "h2"))
    light = manager.submit(_data(tmp_path))  # Not blocked by the queued heavy run.
    assert first.heavy and second.heavy and not light.heavy
    assert [manager.get(r.id).state for r in (first, second, light)] == [
        "running",
        "queued",
        "running",
    ]
    fake.gate.set()
    _wait(manager, second.id, "completed")  # Starts once the first one frees the GPU.
    assert [manager.get(r.id).state for r in (first, light)] == ["completed"] * 2


def test_stop_then_continue_resumes_from_the_checkpoint(tmp_path: Path) -> None:
    manager, fake = _manager(tmp_path)
    fake.gate.clear()
    rec = manager.submit(_data(tmp_path, n_steps=5))
    fake.started.acquire(timeout=5)
    manager.stop(rec.id)
    assert manager.get(rec.id).state == "stopping"
    fake.gate.set()
    _wait(manager, rec.id, "stopped")
    stopped = manager.get(rec.id)
    assert 1 <= stopped.steps_done < 5 and "Continue" in stopped.message
    assert manager.checkpoint_steps(rec.id) == stopped.steps_done

    manager.resume(rec.id)
    _wait(manager, rec.id, "completed")
    assert (
        fake.calls[-1]["resume"] is True
        and fake.calls[-1]["from"] == stopped.steps_done
    )
    assert manager.get(rec.id).steps_done == 5


def test_a_finished_run_can_be_extended(tmp_path: Path) -> None:
    manager, fake = _manager(tmp_path)
    rec = manager.submit(_data(tmp_path, n_steps=3))
    _wait(manager, rec.id, "completed")
    with pytest.raises(ValueError, match="ask for more"):
        manager.resume(rec.id)
    manager.resume(rec.id, n_steps=6)
    _wait(manager, rec.id, "completed")
    assert fake.calls[-1] == {"resume": True, "total": 6, "from": 3, "triage": True}
    assert manager.get(rec.id).n_steps == 6 and manager.get(rec.id).steps_done == 6


def test_changed_settings_cannot_continue_a_checkpoint(tmp_path: Path) -> None:
    manager, fake = _manager(tmp_path)
    rec = manager.submit(_data(tmp_path))
    _wait(manager, rec.id, "completed")
    import yaml

    cfg = yaml.safe_load(
        Path(rec.output_dir, "config.yaml").read_text(encoding="utf-8")
    )
    cfg["generator"]["batch_size"] = 9
    Path(rec.output_dir, "config.yaml").write_text(
        yaml.safe_dump(cfg), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="settings changed"):
        manager.resume(rec.id, n_steps=10)


def test_failures_are_recorded_and_can_be_retried(tmp_path: Path) -> None:
    manager, fake = _manager(tmp_path)
    fake.fail_with = "docking exploded"
    rec = manager.submit(_data(tmp_path))
    _wait(manager, rec.id, "failed")
    failed = manager.get(rec.id)
    assert "docking exploded" in (failed.error or "") and failed.steps_done == 0
    fake.fail_with = None
    manager.resume(rec.id)  # No checkpoint yet, so it starts over.
    _wait(manager, rec.id, "completed")
    assert fake.calls[-1]["resume"] is False


def test_runs_survive_a_restart_and_interrupted_ones_can_continue(
    tmp_path: Path,
) -> None:
    manager, fake = _manager(tmp_path)
    fake.gate.clear()
    rec = manager.submit(_data(tmp_path, n_steps=4))
    fake.started.acquire(timeout=5)
    # Pretend the application died now: a new manager reads the saved list.
    fake.gate.set()
    manager.wait(rec.id)
    raw = (tmp_path / "runs.json").read_text(encoding="utf-8")
    assert rec.id in raw

    import json

    data = json.loads(raw)
    data["runs"][0]["state"] = "running"  # What an unfinished run looks like on disk.
    (tmp_path / "runs.json").write_text(json.dumps(data), encoding="utf-8")
    fresh, fake2 = _manager(tmp_path)
    again = fresh.get(rec.id)
    assert again.state == "interrupted" and "Interrupted" in again.message
    assert fresh.active_runs() == []
    fresh.resume(rec.id)
    _wait(fresh, rec.id, "completed")
    assert fake2.calls[-1]["resume"] is True


def test_remove_forgets_a_run_but_never_an_active_one(tmp_path: Path) -> None:
    manager, fake = _manager(tmp_path)
    fake.gate.clear()
    rec = manager.submit(_data(tmp_path))
    with pytest.raises(ValueError, match="Stop"):
        manager.remove(rec.id)
    fake.gate.set()
    _wait(manager, rec.id, "completed")
    manager.remove(rec.id, delete_files=True)
    assert manager.runs() == [] and not Path(rec.output_dir).exists()
    assert (tmp_path / "runs.json").is_file()


def test_eta_follows_this_sessions_pace(tmp_path: Path) -> None:
    manager, fake = _manager(tmp_path)
    fake.gate.clear()
    rec = manager.submit(_data(tmp_path, n_steps=10))
    fake.started.acquire(timeout=5)
    assert manager.eta_seconds(rec.id) is None  # No step finished yet.
    fake.gate.set()
    manager.wait(rec.id)
    assert manager.eta_seconds(rec.id) is None  # Finished runs have no ETA.
    assert manager.elapsed(rec.id) > 0


def test_unique_output_dir_skips_taken_and_non_empty_folders(tmp_path: Path) -> None:
    base = tmp_path / "x"
    assert unique_output_dir(base, set()) == base
    base.mkdir()
    assert unique_output_dir(base, set()) == base  # Empty folder is fine to use.
    (base / "f").write_text("1")
    assert unique_output_dir(base, set()).name == "x-2"
    assert (
        unique_output_dir(tmp_path / "y", {str((tmp_path / "y").resolve())}).name
        == "y-2"
    )


def test_real_engine_stop_continue_and_extend(tmp_path: Path) -> None:
    """The manager with the real pipeline: stop, continue, then extend."""
    import csv

    manager = RunManager(tmp_path / "runs.json", base_dir=tmp_path / "ws")
    stopped_once: list[bool] = []

    def stop_at_two(rec: Any) -> None:
        if rec.steps_done == 2 and rec.state == "running" and not stopped_once:
            stopped_once.append(True)
            manager.stop(rec.id)

    manager.subscribe(stop_at_two)
    rec = manager.submit(_data(tmp_path, n_steps=5), run_triage=False)
    _wait(manager, rec.id, "stopped", timeout=60)
    assert manager.get(rec.id).steps_done == 2
    csv_path = Path(rec.output_dir, "generated_molecules.csv")
    with csv_path.open(encoding="utf-8") as h:
        assert {int(r["step"]) for r in csv.DictReader(h)} == {1, 2}

    manager.resume(rec.id)
    _wait(manager, rec.id, "completed", timeout=60)
    manager.resume(rec.id, n_steps=7)  # Extend a finished run.
    _wait(manager, rec.id, "completed", timeout=60)
    with csv_path.open(encoding="utf-8") as h:
        assert {int(r["step"]) for r in csv.DictReader(h)} == set(range(1, 8))
    log = "\n".join(manager.log_lines(rec.id))
    assert "Resuming from step 2 of 5" in log and "Resuming from step 5 of 7" in log
