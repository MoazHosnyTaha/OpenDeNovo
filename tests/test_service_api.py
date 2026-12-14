"""The UI-agnostic service API used by front-ends."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from rdkit import Chem
from tests.conftest import FakeHttp
from tests.test_poses import ASPIRIN, _embedded, _pdbqt_model

from opendenovo.automation import AutoRequest, Capabilities, ProgressEvent, Stage
from opendenovo.progress import CampaignCancelled, CancelToken
from opendenovo.reporting.html import export_triaged_csv
from opendenovo.service import (
    FIELD_META,
    BackgroundJob,
    ConfigInvalid,
    auto_job,
    config_form_schema,
    config_job,
    default_config,
    depict_smiles,
    inspect_structure,
    list_campaigns,
    load_hits,
    pose_molblock,
    prepare_structure,
    run_config,
    suggest_config,
    suggest_job,
    validate_config,
)
from opendenovo.service.schema import all_config_models
from opendenovo.structure import prepare as prepare_module
from opendenovo.triage.filters import TriagedMolecule


def _caps(**kw: Any) -> Capabilities:
    base: dict[str, Any] = {
        "cuda": False,
        "gpu_name": None,
        "unidock": None,
        "obabel": None,
        "gnina": None,
        "plip": None,
        "aizynthcli": None,
        "reinvent": None,
        "reinvent_prior": None,
        "roshambo": False,
    }
    base.update(kw)
    return Capabilities(**base)


def _lbdd_config(tmp_path: Path, **over: Any) -> dict[str, Any]:
    refs = tmp_path / "refs.smi"
    refs.write_text("CC(=O)Oc1ccccc1C(=O)O aspirin\nCC(C)Cc1ccc(C(C)C(=O)O)cc1 ibu\n")
    cfg: dict[str, Any] = {
        "project_name": "svc",
        "output_dir": str(tmp_path / "run"),
        "mode": "lbdd",
        "device": "cpu",
        "n_jobs": 1,
        "lbdd": {"reference_ligands_path": str(refs), "shape_engine": "rdkit_shape"},
        "generator": {"engine": "genetic_brics", "batch_size": 6, "n_steps": 3},
        "scoring": [
            {"name": "rdkit_shape", "weight": 1.0},
            {"name": "qed", "weight": 1.0},
        ],
        "triage": {"top_k_report": 5},
    }
    cfg.update(over)
    return cfg


# ----------------------------------------------------------------------- schema
def test_every_config_field_has_form_metadata_and_nothing_is_stale() -> None:
    containers = {"prep", "generator", "sbdd", "lbdd", "triage", "scoring"}  # Sections.
    expected = {
        f"{model.__name__}.{name}"
        for model in all_config_models()
        for name in model.model_fields
        if not (model.__name__ == "PipelineConfig" and name in containers)
    }
    missing = expected - set(FIELD_META)
    stale = set(FIELD_META) - expected
    assert not missing, f"Add form metadata for: {sorted(missing)}"
    assert not stale, (
        f"Remove metadata for fields that no longer exist: {sorted(stale)}"
    )
    for key, meta in FIELD_META.items():
        assert meta.label and meta.help and meta.group, key


def test_form_schema_describes_fields_for_a_generated_form() -> None:
    schema = config_form_schema()
    json.dumps(schema)  # Must be plain JSON.
    assert schema["modes"] == ["sbdd", "lbdd", "hybrid"]
    sections = {s["id"]: s for s in schema["sections"]}
    assert list(sections) == ["project", "prep", "sbdd", "lbdd", "generator", "triage"]
    assert (
        sections["sbdd"]["modes"] == ["sbdd", "hybrid"] and sections["sbdd"]["required"]
    )
    assert sections["lbdd"]["modes"] == ["lbdd", "hybrid"]
    assert not sections["prep"]["required"]

    fields = {f["path"]: f for s in schema["sections"] for f in s["fields"]}
    box = fields["sbdd.box_center"]
    assert (box["kind"], box["item_kind"], box["length"], box["unit"]) == (
        "tuple",
        "float",
        3,
        "Å",
    )
    assert box["required"] and box["default"] is None
    ph = fields["prep.ph_min"]
    assert (ph["kind"], ph["min"], ph["max"], ph["default"]) == (
        "float",
        0.0,
        14.0,
        6.8,
    )
    engine = fields["generator.engine"]
    assert engine["kind"] == "choice" and engine["choices"] == [
        "reinvent4",
        "genetic_brics",
    ]
    assert fields["generator.prior_model"]["nullable"]
    assert fields["generator.prior_model"]["applies_when"] == {
        "generator.engine": ["reinvent4"]
    }
    assert fields["generator.mutation_rate"]["advanced"]
    assert fields["triage.pareto_objectives"]["kind"] == "list"
    assert fields["project_name" if "project_name" in fields else "mode"]["help"]
    assert fields["mode"]["choices"] == ["sbdd", "lbdd", "hybrid"]
    assert fields["generator.n_steps"]["min"] == 1
    assert fields["generator.timeout_seconds"]["nullable"]

    scoring = schema["scoring"]
    assert scoring["min_items"] == 1
    assert {"unidock", "qed", "sa_score", "rdkit_shape"} <= set(scoring["available"])
    comp = {f["name"]: f for f in scoring["fields"]}
    assert set(comp) == {"name", "weight", "transform", "low", "high", "params"}
    assert comp["transform"]["choices"] == [
        "identity",
        "linear",
        "sigmoid",
        "reverse_sigmoid",
    ]
    assert comp["weight"]["exclusive_min"] == 0.0
    assert schema["aggregation"]["choices"] == ["weighted_sum", "geometric_mean"]


@pytest.mark.parametrize("mode", ["sbdd", "lbdd", "hybrid"])
def test_default_config_is_valid_and_has_the_right_sections(mode: str) -> None:
    data = default_config(mode)
    assert data["mode"] == mode
    assert ("sbdd" in data) == (mode in ("sbdd", "hybrid"))
    assert ("lbdd" in data) == (mode in ("lbdd", "hybrid"))
    report = validate_config(data)
    assert report.ok and report.config is not None
    # A blank form is runnable only after files are chosen: say so, as warnings.
    assert any("no file chosen" in p.message for p in report.warnings)
    json.dumps(data)
    with pytest.raises(ValueError):
        default_config("nonsense")


# -------------------------------------------------------------------- validation
def _paths(report: Any) -> dict[str, str]:
    return {p.path: p.message for p in report.errors}


def test_validation_reports_errors_by_field_path_without_raising() -> None:
    data = default_config("sbdd")
    data["prep"]["ph_min"] = 20
    data["scoring"][0]["weight"] = 0
    data["bogus"] = 1
    del data["sbdd"]["box_center"]
    report = validate_config(data)
    assert not report.ok and report.config is None
    errors = _paths(report)
    assert (
        "prep.ph_min" in errors and "less than or equal to 14" in errors["prep.ph_min"]
    )
    assert "scoring[0].weight" in errors
    assert "bogus" in errors and "sbdd.box_center" in errors
    json.dumps(report.to_dict())


def test_cross_field_rules_attach_to_the_whole_config() -> None:
    data = default_config("sbdd")
    data["prep"]["ph_min"], data["prep"]["ph_max"] = 9.0, 5.0
    report = validate_config(data)
    assert any("ph_min must be less" in p.message for p in report.errors)
    data = default_config("lbdd")
    data["mode"] = "hybrid"
    assert any("requires an 'sbdd'" in p.message for p in validate_config(data).errors)


def test_semantic_checks_beyond_the_schema(tmp_path: Path) -> None:
    data = default_config("lbdd")
    data["scoring"].append({"name": "magic", "weight": 1})
    data["triage"]["run_gnina"] = True
    data["triage"]["run_retrosynthesis"] = True
    errors = _paths(validate_config(data))
    assert "Unknown scorer 'magic'" in errors["scoring[2].name"]
    assert "needs an sbdd section" in errors["triage.run_gnina"]
    assert "AiZynthFinder config" in errors["triage.aizynth_config_path"]

    data = default_config("lbdd")
    data["scoring"].append({"name": "unidock", "weight": 1})
    assert "needs an sbdd section" in _paths(validate_config(data))["scoring"]

    ok = _lbdd_config(tmp_path)
    ok["generator"]["engine"] = "genetic_brics"
    report = validate_config(ok)
    assert report.ok
    assert not [p for p in report.warnings if p.path.startswith("lbdd")]  # File exists.
    ok["lbdd"]["reference_ligands_path"] = str(tmp_path / "gone.smi")
    gone = [p for p in validate_config(ok).warnings if p.path.startswith("lbdd")]
    assert gone and "not found" in gone[0].message


def test_validation_accepts_yaml_text_and_files_and_rejects_junk(
    tmp_path: Path,
) -> None:
    import yaml

    data = _lbdd_config(tmp_path)
    text = yaml.safe_dump(data)
    assert validate_config(text).ok
    path = tmp_path / "c.yaml"
    path.write_text(text)
    assert validate_config(path).ok
    assert not validate_config(tmp_path / "none.yaml").ok
    assert "Invalid YAML" in validate_config("a: [unclosed").problems[0].message
    assert "mapping" in validate_config("- just\n- a list").problems[0].message
    assert not validate_config("").ok


# --------------------------------------------------------------------- run_config
def test_run_config_runs_generation_and_triage_with_events(tmp_path: Path) -> None:
    events: list[ProgressEvent] = []
    result = run_config(_lbdd_config(tmp_path), on_event=events.append)
    out = Path(result.output_dir)
    assert result.status == "completed" and result.kind == "config"
    assert result.generation["unique_molecules"] > 0
    for rel in (
        "campaign.json",
        "events.jsonl",
        "config.yaml",
        "generated_molecules.csv",
    ):
        assert (out / rel).is_file(), rel
    assert (out / "triage" / "triaged_hits.csv").is_file()

    overall = [e.overall for e in events]
    assert overall == sorted(overall) and overall[-1] == 1.0
    steps = [e.data["step"] for e in events if "step" in e.data]
    assert steps == [1, 2, 3]
    assert events[-1].stage is Stage.DONE and events[-1].status == "done"
    assert any(e.stage is Stage.TRIAGE and e.status == "done" for e in events)
    manifest = json.loads((out / "campaign.json").read_text())
    assert manifest["kind"] == "config" and manifest["status"] == "completed"
    assert len((out / "events.jsonl").read_text().splitlines()) == len(events)


def test_run_config_without_triage_and_from_a_file(tmp_path: Path) -> None:
    import yaml

    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(_lbdd_config(tmp_path)))
    events: list[ProgressEvent] = []
    result = run_config(path, on_event=events.append, run_triage=False)
    assert result.status == "completed" and result.triage is None
    assert not (Path(result.output_dir) / "triage").exists()
    assert any(e.stage is Stage.TRIAGE and e.status == "skipped" for e in events)
    assert events[-1].overall == 1.0


def test_run_config_rejects_invalid_configuration_before_doing_anything(
    tmp_path: Path,
) -> None:
    bad = _lbdd_config(tmp_path)
    bad["generator"]["n_steps"] = 0
    with pytest.raises(ConfigInvalid) as err:
        run_config(bad)
    assert any(p.path == "generator.n_steps" for p in err.value.problems)
    assert "generator.n_steps" in str(err.value)
    assert not (tmp_path / "run").exists()


def test_run_config_cancellation_is_recorded(tmp_path: Path) -> None:
    token = CancelToken()

    def stop_after_first_step(event: ProgressEvent) -> None:
        if event.data.get("step") == 1:
            token.cancel()

    cfg = _lbdd_config(tmp_path)
    cfg["generator"]["n_steps"] = 8
    with pytest.raises(CampaignCancelled):
        run_config(cfg, on_event=stop_after_first_step, cancel=token)
    manifest = json.loads((tmp_path / "run" / "campaign.json").read_text())
    assert manifest["status"] == "cancelled"
    assert not (tmp_path / "run" / "triage").exists()


# ---------------------------------------------------------------- BackgroundJob
def test_background_job_success_collects_events_and_calls_back() -> None:
    seen: list[ProgressEvent] = []
    done: list[BackgroundJob[int]] = []

    def task(emit: Any, cancel: CancelToken) -> int:
        emit(ProgressEvent(Stage.GENERATION, "start", "go", 0.0, 0.1))
        emit(ProgressEvent(Stage.GENERATION, "progress", "half", 0.5, 0.5))
        return 7

    job = BackgroundJob(task, on_event=seen.append, on_done=done.append)
    assert job.state == "pending" and not job.is_running
    assert job.start() is job
    assert job.join(10)
    assert job.state == "completed" and job.result == 7 and job.error is None
    assert (
        [e.message for e in job.events] == ["go", "half"] == [e.message for e in seen]
    )
    assert job.progress == 0.5
    assert done == [job]
    with pytest.raises(RuntimeError):
        job.start()


def test_background_job_failure_is_captured_not_raised() -> None:
    def boom(emit: Any, cancel: CancelToken) -> None:
        raise RuntimeError("docking exploded")

    job = BackgroundJob(boom).start()
    assert job.join(10)
    assert job.state == "failed" and job.error == "docking exploded"
    assert isinstance(job.exception, RuntimeError) and job.result is None


def test_background_job_can_be_cancelled() -> None:
    started = threading.Event()

    def loop(emit: Any, cancel: CancelToken) -> None:
        started.set()
        while True:
            cancel.raise_if_cancelled()
            time.sleep(0.01)

    job = BackgroundJob(loop).start()
    assert started.wait(5) and job.is_running
    assert not job.join(0.05)
    job.cancel()
    assert job.join(5)
    assert job.state == "cancelled" and "Cancelled" in (job.error or "")


def test_a_failing_callback_does_not_kill_the_job() -> None:
    def bad_listener(event: ProgressEvent) -> None:
        raise ValueError("UI bug")

    def task(emit: Any, cancel: CancelToken) -> str:
        emit(ProgressEvent(Stage.PLAN, "start", "x"))
        return "ok"

    job = BackgroundJob(task, on_event=bad_listener, on_done=lambda j: 1 / 0).start()
    assert job.join(10) and job.state == "completed" and job.result == "ok"


def test_config_job_runs_a_real_config_in_a_thread(tmp_path: Path) -> None:
    events: list[ProgressEvent] = []
    job = config_job(_lbdd_config(tmp_path), on_event=events.append)
    assert job.join(120)
    assert job.state == "completed" and job.result.status == "completed"
    assert events and events[-1].stage is Stage.DONE
    assert config_job({"mode": "lbdd"}, start=False).state == "pending"
    bad = config_job({"mode": "lbdd"})
    assert bad.join(10) and bad.state == "failed"
    assert isinstance(bad.exception, ConfigInvalid)


# ----------------------------------------------------- suggest / prepare / auto job
def test_suggest_config_returns_a_fillable_form_with_reasons(
    fake_http: FakeHttp, tmp_path: Path
) -> None:
    request = AutoRequest(
        pdb="1ABC", output_dir=tmp_path / "s", preset="quick", n_steps=2, batch_size=4
    )
    suggestion = suggest_config(request, http=fake_http, capabilities=_caps())
    cfg = suggestion.config
    assert cfg["mode"] == "lbdd" and cfg["generator"]["n_steps"] == 2
    assert not (tmp_path / "s" / "generation").exists()  # Nothing generated.
    assert {d.name for d in suggestion.decisions} >= {
        "mode",
        "generator",
        "binding_site",
    }
    assert suggestion.target["ligand"]["key"] == "TOL:A:100"
    json.loads(suggestion.model_dump_json())
    # The suggestion is itself a valid, runnable configuration.
    report = validate_config(cfg)
    assert report.ok, report.errors
    job = suggest_job(request, http=fake_http, capabilities=_caps(), start=False)
    assert job.state == "pending"


def test_prepare_structure_runs_only_the_target_step(
    fake_http: FakeHttp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake(receptor_pdb: Path, receptor_pdbqt: Path, **_: object) -> bool:
        receptor_pdbqt.write_text("ATOM\n")
        return True

    monkeypatch.setattr(prepare_module, "convert_receptor_to_pdbqt", fake)
    events: list[ProgressEvent] = []
    out = prepare_structure(
        AutoRequest(pdb="1ABC", output_dir=tmp_path / "t", ligand="TOL"),
        on_event=events.append,
        http=fake_http,
        capabilities=_caps(obabel="/fake/obabel"),
    )
    assert out["target"]["ligand"]["key"] == "TOL:A:100"
    assert len(out["target"]["box_center"]) == 3
    assert {d["name"] for d in out["decisions"]} == {"binding_site", "docking_box"}
    folder = Path(out["output_dir"])
    assert (folder / "target" / "target.json").is_file()
    assert (folder / "target" / "receptor_clean.pdb").is_file()
    assert not (folder / "campaign.json").exists()
    assert not (folder / "references").exists()
    assert {e.stage for e in events} == {Stage.STRUCTURE}


def test_inspect_structure_is_exposed(fake_http: FakeHttp, tmp_path: Path) -> None:
    info = inspect_structure("1ABC", cache_dir=tmp_path, http=fake_http)
    assert info["recommended_site"] == "TOL:A:100"


def test_auto_job_wraps_the_campaign(fake_http: FakeHttp, tmp_path: Path) -> None:
    request = AutoRequest(
        pdb="1ABC", output_dir=tmp_path / "a", preset="quick", n_steps=2, batch_size=4
    )
    job = auto_job(request, http=fake_http, capabilities=_caps())
    assert job.join(180)
    assert job.state == "completed" and job.result.status == "completed"
    assert job.progress == 1.0


# ------------------------------------------------------------------------ results
def _write_campaign(folder: Path, **fields: Any) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    data = {"status": "completed", "pdb_id": "1ABC", "output_dir": str(folder)}
    data.update(fields)
    path = folder / "campaign.json"
    path.write_text(json.dumps(data))
    return path


def test_list_campaigns_summarises_sorts_and_survives_damage(tmp_path: Path) -> None:
    old = _write_campaign(tmp_path / "old", status="failed", error="boom")
    os.utime(old, (1_000_000, 1_000_000))
    _write_campaign(
        tmp_path / "group" / "new",
        decisions=[{"name": "mode", "value": "hybrid", "reason": "r"}],
        generation={"unique_molecules": 50, "best_score": 0.61},
        triage={"final_passed": 12},
        elapsed_seconds=3.5,
    )
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / "campaign.json").write_text("{not json")
    (tmp_path / "empty").mkdir()
    deep = tmp_path / "a" / "b" / "c"
    _write_campaign(deep)  # Deeper than max_depth: not listed.

    rows = list_campaigns(tmp_path)
    by_name = {r["name"]: r for r in rows}
    assert set(by_name) == {"old", "new", "broken"}
    assert by_name["new"]["mode"] == "hybrid" and by_name["new"]["hits"] == 12
    assert by_name["new"]["unique_molecules"] == 50
    assert by_name["old"]["status"] == "failed" and by_name["old"]["error"] == "boom"
    assert by_name["broken"]["status"] == "unreadable"
    assert rows[-1]["name"] == "old"  # Oldest last.
    assert list_campaigns(tmp_path / "nope") == []
    assert len(list_campaigns(tmp_path, max_depth=4)) == 4


def _rec(smiles: str, raw: float, qed: float, passed: bool, pose: Path | None = None):
    rec = TriagedMolecule(smiles, smiles, "", raw_score=raw, qed=qed, sa_score=2.5)
    rec.passed_all = passed
    rec.passed_stage1 = passed
    rec.rejection_reason = None if passed else "qed_too_low"
    rec.pose_path = str(pose) if pose else None
    rec.plip_interactions = ["HBond:MET109", "Hydrophobic:LEU83"]
    rec.component_scores = {"unidock_raw": -9.5 + raw}
    return rec


@pytest.fixture
def hits_dir(tmp_path: Path) -> Path:
    triage = tmp_path / "camp" / "triage"
    recs = [
        _rec("CCO", 0.9, 0.5, True),
        _rec("CCN", 0.5, 0.7, True),
        _rec("CCC", 0.7, 0.2, False),
        _rec("CCCl", 0.6, 0.6, True),
    ]
    export_triaged_csv(recs, triage / "triaged_hits.csv")
    (triage / "triaged_hits.sdf").write_text("")
    return tmp_path / "camp"


def test_load_hits_returns_typed_rows_from_any_path_form(hits_dir: Path) -> None:
    for path in (
        hits_dir,
        hits_dir / "triage",
        hits_dir / "triage" / "triaged_hits.csv",
    ):
        table = load_hits(path)
        assert table["total"] == 3  # Rejected row filtered out.
    table = load_hits(hits_dir)
    row = table["rows"][0]
    assert row["canonical_smiles"] == "CCO" and row["passed_all"] is True
    assert isinstance(row["raw_score"], float) and row["docking_affinity"] == -8.6
    assert row["pareto_rank"] is None and row["rejection_reason"] is None
    assert row["plip_interactions"] == ["HBond:MET109", "Hydrophobic:LEU83"]
    assert row["pose_path"] is None and row["passed_gnina"] is None
    assert (
        table["sdf_path"].endswith("triaged_hits.sdf") and table["report_path"] is None
    )
    assert load_hits(hits_dir, only_passed=False)["total"] == 4


def test_load_hits_sorts_and_pages(hits_dir: Path) -> None:
    best_dock = load_hits(hits_dir, sort_by="docking_affinity")
    assert [r["canonical_smiles"] for r in best_dock["rows"]] == ["CCN", "CCCl", "CCO"]
    by_qed = load_hits(hits_dir, sort_by="qed")  # Descending by default.
    assert [r["canonical_smiles"] for r in by_qed["rows"]] == ["CCN", "CCCl", "CCO"]
    asc = load_hits(hits_dir, sort_by="qed", descending=False)
    assert asc["rows"][0]["canonical_smiles"] == "CCO"
    page = load_hits(hits_dir, sort_by="docking_affinity", offset=1, limit=1)
    assert page["total"] == 3 and [r["canonical_smiles"] for r in page["rows"]] == [
        "CCCl"
    ]
    with pytest.raises(KeyError, match="Unknown column"):
        load_hits(hits_dir, sort_by="nope")
    with pytest.raises(FileNotFoundError):
        load_hits(hits_dir / "missing")


def test_depiction_and_pose_block_for_viewers(tmp_path: Path) -> None:
    assert depict_smiles(ASPIRIN).lstrip().startswith(
        "<?xml"
    ) or "<svg" in depict_smiles(ASPIRIN)
    assert "Invalid SMILES" in depict_smiles("not_a_smiles")
    pose = tmp_path / "p.pdbqt"
    pose.write_text(_pdbqt_model(_embedded(ASPIRIN), -8.5))
    block = pose_molblock(pose, ASPIRIN)
    assert block is not None
    mol = Chem.MolFromMolBlock(block, removeHs=False)
    assert mol is not None and mol.GetNumConformers() == 1
    assert pose_molblock(tmp_path / "none.pdbqt", ASPIRIN) is None
    assert pose_molblock(pose, "CCO") is None
