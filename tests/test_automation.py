import json
from pathlib import Path

import pytest
from tests.conftest import FakeHttp

from opendenovo.automation import (
    AutoDesigner,
    AutoError,
    AutoRequest,
    Capabilities,
    ProgressEvent,
    Stage,
    detect_capabilities,
    inspect_structure,
)
from opendenovo.automation.events import STAGE_WEIGHTS, overall_progress
from opendenovo.automation.service import _select_diverse
from opendenovo.cli import main
from opendenovo.config import load_config
from opendenovo.pipeline import build_composite_scorer
from opendenovo.progress import CampaignCancelled, CancelToken
from opendenovo.structure import prepare as prepare_module
from opendenovo.structure import rcsb as rcsb_module
from opendenovo.structure.rcsb import KnownActive


def _caps(**overrides: object) -> Capabilities:
    base = {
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
    base.update(overrides)
    return Capabilities(**base)  # type: ignore[arg-type]


def _fast_request(tmp_path: Path, **kw: object) -> AutoRequest:
    params = {
        "pdb": "1ABC",
        "output_dir": tmp_path / "campaign",
        "preset": "quick",
        "n_steps": 2,
        "batch_size": 6,
        "seed": 7,
    }
    params.update(kw)
    return AutoRequest(**params)  # type: ignore[arg-type]


@pytest.fixture
def stub_pdbqt(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pretend Open Babel produced a receptor PDBQT (the tool may be absent in CI)."""

    def fake(receptor_pdb: Path, receptor_pdbqt: Path, **_: object) -> bool:
        receptor_pdbqt.write_text("ATOM      1  C   ALA A   1\n", encoding="utf-8")
        return True

    monkeypatch.setattr(prepare_module, "convert_receptor_to_pdbqt", fake)


# ---------------------------------------------------------------- models & events
def test_request_requires_pdb_and_exposes_schema() -> None:
    schema = AutoRequest.model_json_schema()
    assert schema["required"] == ["pdb"]
    assert {"preset", "mode", "device", "engine", "ligand", "chain"} <= set(
        schema["properties"]
    )
    with pytest.raises(ValueError):
        AutoRequest()  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="offline"):
        AutoRequest(pdb="1AQ1", offline=True)
    with pytest.raises(ValueError):
        AutoRequest(pdb="1AQ1", surprise=True)  # type: ignore[call-arg]


def test_stage_weights_and_overall_progress_are_consistent() -> None:
    assert sum(STAGE_WEIGHTS.values()) == pytest.approx(1.0)
    seen = [overall_progress(s, f) for s in Stage for f in (0.0, 0.5, 1.0)]
    assert seen[0] == 0.0
    assert all(0.0 <= v <= 1.0 for v in seen)
    assert overall_progress(Stage.GENERATION, 0.0) < overall_progress(
        Stage.GENERATION, 1.0
    )
    event = ProgressEvent(Stage.PLAN, "done", "x", 1.0, 0.5, {"k": 1})
    assert json.loads(event.to_json())["stage"] == "plan"


def test_cancel_token() -> None:
    token = CancelToken()
    token.raise_if_cancelled()
    token.cancel()
    with pytest.raises(CampaignCancelled):
        token.raise_if_cancelled()


def test_detect_capabilities_never_raises() -> None:
    caps = detect_capabilities({"unidock": "/definitely/not/here"})
    assert isinstance(caps.cuda, bool)
    assert "unidock" in caps.to_dict()
    assert isinstance(caps.can_dock, bool)


# --------------------------------------------------------------------- inspection
def test_inspect_structure_for_gui_site_picker(
    fake_http: FakeHttp, tmp_path: Path
) -> None:
    info = inspect_structure("1ABC", cache_dir=tmp_path, http=fake_http)
    assert info["pdb_id"] == "1ABC"
    assert info["title"] == "SYNTHETIC TOLUENE COMPLEX"
    assert info["recommended_site"] == "TOL:A:100"
    assert info["sites"][0]["resname"] == "TOL"
    assert "A" in info["chains"]


def test_inspect_local_file_needs_no_network(synthetic_pdb_file: Path) -> None:
    info = inspect_structure(str(synthetic_pdb_file), offline=True)
    assert info["recommended_site"] == "TOL:A:100"
    assert info["title"] == ""


# ------------------------------------------------------------------ select_diverse
def test_select_diverse_prefers_dissimilar_molecules() -> None:
    actives = [
        KnownActive("c1ccccc1CC", 9.0, "A"),
        KnownActive("c1ccccc1CCC", 8.9, "B"),  # Near-duplicate of A.
        KnownActive("O=C(O)C1CCNCC1", 8.0, "C"),  # Very different.
    ]
    picked = _select_diverse(actives, 2, anchor_smiles="c1ccccc1C")
    assert [a.chembl_id for a in picked] == ["C", "A"] or picked[0].chembl_id == "C"
    assert _select_diverse(actives, 0, None) == []


# ----------------------------------------------------------------------- full run
def test_full_campaign_from_pdb_id_lbdd_fallback(
    fake_http: FakeHttp, tmp_path: Path
) -> None:
    events: list[ProgressEvent] = []
    designer = AutoDesigner(
        _fast_request(tmp_path),
        on_event=events.append,
        http=fake_http,
        capabilities=_caps(),
    )
    result = designer.run()

    assert result.status == "completed"
    out = Path(result.output_dir)
    for rel in (
        "target/receptor_clean.pdb",
        "target/cocrystal_ligand.sdf",
        "references/known_actives.smi",
        "references/shape_references.sdf",
        "references/generator_seeds.smi",
        "config.yaml",
        "campaign.json",
        "events.jsonl",
        "generation/generated_molecules.csv",
        "triage/triaged_hits.csv",
        "triage/triage_report.html",
    ):
        assert (out / rel).is_file(), rel

    # Decisions are explained, and match what was actually configured.
    decisions = {d.name: d for d in result.decisions}
    assert decisions["mode"].value == "lbdd"
    assert "Uni-Dock" in decisions["mode"].reason
    assert decisions["generator"].value == "genetic_brics"
    assert decisions["binding_site"].value == "TOL:A:100"
    cfg = load_config(out / "config.yaml")
    assert cfg.mode.value == "lbdd" and cfg.generator.n_steps == 2
    names = [s.name for s in cfg.scoring]
    assert "sa_score" in names and "qed" in names and "rdkit_shape" in names

    # References came from ChEMBL (deduplicated) plus the co-crystal ligand.
    assert result.references["n_chembl_actives"] == 4
    smi = (out / "references/known_actives.smi").read_text().splitlines()
    assert smi[0].endswith("TOL_cocrystal") and len(smi) == 5

    # Events: monotonic progress, per-step generation updates, terminal DONE event.
    overall = [e.overall for e in events]
    assert overall == sorted(overall)
    steps = [
        e.data["step"]
        for e in events
        if e.stage is Stage.GENERATION and "step" in e.data
    ]
    assert steps == [1, 2]
    assert events[-1].stage is Stage.DONE and events[-1].overall == 1.0
    logged = [
        json.loads(line) for line in (out / "events.jsonl").read_text().splitlines()
    ]
    assert len(logged) == len(events)

    # The manifest round-trips as JSON (what a GUI would load).
    manifest = json.loads((out / "campaign.json").read_text())
    assert (
        manifest["status"] == "completed" and manifest["triage"]["stage1_passed"] >= 0
    )
    assert result.report_html and Path(result.report_html).is_file()


def test_plan_only_stops_before_generation(fake_http: FakeHttp, tmp_path: Path) -> None:
    result = AutoDesigner(
        _fast_request(tmp_path), http=fake_http, capabilities=_caps()
    ).plan_only()
    assert result.status == "planned"
    assert not (Path(result.output_dir) / "generation").exists()
    assert result.config_path and Path(result.config_path).is_file()


def test_chembl_failure_degrades_to_cocrystal_with_warning(tmp_path: Path) -> None:
    result = AutoDesigner(
        _fast_request(tmp_path),
        http=FakeHttp(fail_chembl=True),
        capabilities=_caps(),
    ).plan_only()
    assert result.status == "planned"
    assert result.references["n_chembl_actives"] == 0
    assert result.references["n_known_actives"] == 1
    assert any("ChEMBL" in w for w in result.warnings)


def test_cancellation_stops_midway_and_is_recorded(
    fake_http: FakeHttp, tmp_path: Path
) -> None:
    token = CancelToken()

    def cancel_on_first_step(event: ProgressEvent) -> None:
        if event.stage is Stage.GENERATION and event.status == "progress":
            token.cancel()

    designer = AutoDesigner(
        _fast_request(tmp_path, n_steps=5),
        on_event=cancel_on_first_step,
        cancel=token,
        http=fake_http,
        capabilities=_caps(),
    )
    with pytest.raises(CampaignCancelled):
        designer.run()
    manifest = json.loads((tmp_path / "campaign" / "campaign.json").read_text())
    assert manifest["status"] == "cancelled"
    assert not (tmp_path / "campaign" / "triage").exists()


# ----------------------------------------------------------------------- planning
def test_hybrid_plan_calibrates_docking_range(
    fake_http: FakeHttp,
    tmp_path: Path,
    stub_pdbqt: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(AutoDesigner, "_preflight_docking", lambda *_a, **_k: -9.0)
    caps = _caps(unidock="/fake/unidock", obabel="/fake/obabel", gnina="/fake/gnina")
    result = AutoDesigner(
        _fast_request(tmp_path), http=fake_http, capabilities=caps
    ).plan_only()
    decisions = {d.name: d for d in result.decisions}
    assert decisions["mode"].value == "hybrid"
    assert decisions["docking_score_range"].value == "-11.0 .. -5.0 kcal/mol"

    cfg = load_config(result.config_path)
    dock = next(s for s in cfg.scoring if s.name == "unidock")
    assert (dock.low, dock.high) == (-11.0, -5.0)
    assert cfg.sbdd is not None and cfg.sbdd.unidock_executable == "/fake/unidock"
    # GNINA re-docks (score_only would silently score unrelated conformers).
    assert cfg.triage.run_gnina and cfg.triage.gnina_mode == "dock"
    assert not cfg.triage.run_plip  # PLIP not installed.
    # The generated config is runnable: every scorer builds from it.
    scorer = build_composite_scorer(cfg)
    assert {type(s).__name__ for s in scorer.scorers} >= {
        "UniDockScorer",
        "RDKitShapePharmacophoreScorer",
    }


@pytest.mark.parametrize("mode", ["sbdd", "hybrid"])
def test_explicit_docking_mode_without_working_docking_is_an_error(
    fake_http: FakeHttp, tmp_path: Path, mode: str
) -> None:
    designer = AutoDesigner(
        _fast_request(tmp_path, mode=mode), http=fake_http, capabilities=_caps()
    )
    with pytest.raises(AutoError, match="preflight"):
        designer.plan_only()
    assert (
        json.loads((tmp_path / "campaign" / "campaign.json").read_text())["status"]
        == "failed"
    )


def test_explicit_reinvent_without_installation_is_an_error(
    fake_http: FakeHttp, tmp_path: Path
) -> None:
    designer = AutoDesigner(
        _fast_request(tmp_path, engine="reinvent4"),
        http=fake_http,
        capabilities=_caps(),
    )
    with pytest.raises(AutoError, match="reinvent"):
        designer.plan_only()


def test_auto_engine_uses_reinvent_only_when_fully_available(
    fake_http: FakeHttp, tmp_path: Path
) -> None:
    caps = _caps(
        cuda=True, gpu_name="GPU 0", reinvent="/x/reinvent", reinvent_prior="/x/p"
    )
    result = AutoDesigner(
        _fast_request(tmp_path), http=fake_http, capabilities=caps
    ).plan_only()
    decisions = {d.name: d for d in result.decisions}
    assert decisions["generator"].value == "reinvent4"
    assert decisions["device"].value == "cuda"
    cfg = load_config(result.config_path)
    assert cfg.generator.prior_model == Path("/x/p")


def test_no_objective_available_is_a_clear_error(
    synthetic_pdb_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Offline, no template, no Open Babel: the ligand cannot be rebuilt, there is no
    # receptor PDBQT, hence neither docking nor reference ligands.
    monkeypatch.setattr(prepare_module, "find_obabel", lambda *_a, **_k: None)
    request = AutoRequest(
        pdb=str(synthetic_pdb_file), offline=True, output_dir=tmp_path / "o"
    )
    with pytest.raises(AutoError, match="Neither docking nor reference"):
        AutoDesigner(request, capabilities=_caps()).plan_only()


def test_invalid_pdb_id_fails_cleanly(tmp_path: Path) -> None:
    from opendenovo.structure.prepare import StructureError

    with pytest.raises(StructureError, match="not a valid PDB ID"):
        AutoDesigner(
            AutoRequest(pdb="zzzzzz", output_dir=tmp_path / "o"),
            capabilities=_caps(),
        ).plan_only()


# --------------------------------------------------------------------------- CLI
def test_cli_list_sites_json(
    synthetic_pdb_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        ["auto", str(synthetic_pdb_file), "--list-sites", "--json", "--offline"]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["type"] == "structure" and payload["recommended_site"] == "TOL:A:100"


def test_cli_list_sites_human(
    synthetic_pdb_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["auto", str(synthetic_pdb_file), "--list-sites", "--offline"]) == 0
    out = capsys.readouterr().out
    assert "TOL:A:100" in out and "*" in out


def test_cli_auto_json_event_stream(
    fake_http: FakeHttp,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(rcsb_module, "UrllibClient", lambda *a, **k: fake_http)
    code = main(
        [
            "auto", "1ABC", "--out", str(tmp_path / "cli"), "--preset", "quick",
            "--steps", "1", "--batch", "4", "--plan-only", "--json",
        ]
    )  # fmt: skip
    assert code == 0
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines() if x.strip()]
    assert all(line["type"] in {"event", "result"} for line in lines)
    assert lines[0]["type"] == "event" and lines[-1]["type"] == "result"
    assert lines[-1]["status"] == "planned"
    assert lines[-1]["decisions"]


def test_cli_auto_bad_id_exits_2_without_traceback(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["auto", "nonsense", "--list-sites"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("error:") and "not a valid PDB ID" in err


def test_cli_doctor_and_version(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["doctor"]) == 0
    assert "Available modes:" in capsys.readouterr().out
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0


def test_triage_note_names_the_real_reason_gnina_is_skipped(
    fake_http: FakeHttp,
    tmp_path: Path,
    stub_pdbqt: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(AutoDesigner, "_preflight_docking", lambda *_a, **_k: -9.0)
    docking_only = _caps(unidock="/fake/unidock", obabel="/fake/obabel")
    result = AutoDesigner(
        _fast_request(tmp_path), http=fake_http, capabilities=docking_only
    ).plan_only()
    note = {d.name: d.value for d in result.decisions}["triage"]
    assert "GNINA skipped (not installed)" in note and "no docking" not in note


def test_triage_note_for_ligand_based_mode_with_gnina_installed(
    fake_http: FakeHttp, tmp_path: Path
) -> None:
    result = AutoDesigner(
        _fast_request(tmp_path), http=fake_http, capabilities=_caps(gnina="/g")
    ).plan_only()
    note = {d.name: d.value for d in result.decisions}["triage"]
    assert "ligand-based mode has no docked poses" in note
