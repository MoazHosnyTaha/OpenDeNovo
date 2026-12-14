"""Guided parameter choices and workflow definitions (UI-free)."""

from __future__ import annotations

from typing import Any

import pytest

from opendenovo.automation import Capabilities
from opendenovo.service import (
    Context,
    config_form_schema,
    default_config,
    describe_config,
    recommend,
    recommended_config,
    suggest_workflow,
    validate_config,
    workflow_steps,
)
from opendenovo.service.recommendations import STEPS, WORKFLOWS, recommended_paths

_CONTEXTS = [
    Context(),
    Context(
        cuda=True, has_reinvent=True, engine="reinvent4", has_gnina=True, has_plip=True
    ),
    Context(mode="lbdd", can_dock=False),
    Context(mode="sbdd", cuda=True, has_roshambo=True, cpu_count=2),
]


def _fields() -> dict[str, dict[str, Any]]:
    out = {f["path"]: f for s in config_form_schema()["sections"] for f in s["fields"]}
    return out


def test_every_catalogued_path_is_a_real_config_field() -> None:
    fields = _fields()
    for path in recommended_paths():
        assert path in fields, path


@pytest.mark.parametrize("ctx", _CONTEXTS)
def test_recommendations_are_well_formed_for_any_machine(ctx: Context) -> None:
    for path in recommended_paths():
        rec = recommend(path, ctx)
        assert rec is not None and rec.path == path
        assert rec.why and len(rec.options) >= (1 if path == "n_jobs" else 2)
        assert rec.option_for(rec.recommended) is not None, path
        assert all(o.label and o.note for o in rec.options)
        values = [o.value for o in rec.options]
        assert len({repr(v) for v in values}) == len(values), path


@pytest.mark.parametrize("ctx", _CONTEXTS)
def test_every_option_is_a_valid_value_for_its_field(ctx: Context) -> None:
    mode = "hybrid" if ctx.mode == "hybrid" else ctx.mode
    for path in recommended_paths():
        if path.startswith("sbdd.") and mode == "lbdd":
            continue
        if path.startswith("lbdd.") and mode == "sbdd":
            continue
        if mode == "lbdd" and path in ("triage.run_gnina", "triage.run_plip"):
            continue  # Those need a receptor by design.
        for option in recommend(path, ctx).options:  # type: ignore[union-attr]
            data = default_config(mode if mode != "hybrid" else "hybrid")
            parent, _, name = path.rpartition(".")
            (data[parent] if parent else data)[name] = option.value
            report = validate_config(data)
            assert path not in {p.path for p in report.errors}, (path, option)


def test_unknown_field_has_no_recommendation() -> None:
    assert recommend("generator.learning_rate", Context()) is None
    assert recommend("nope", Context()) is None


def test_recommendations_follow_the_machine() -> None:
    assert recommend("device", Context(cuda=True)).recommended == "cuda"
    assert recommend("device", Context(cuda=False)).recommended == "cpu"
    both = Context(cuda=True, has_reinvent=True)
    assert recommend("generator.engine", both).recommended == "reinvent4"
    assert (
        recommend("generator.engine", Context(cuda=True)).recommended == "genetic_brics"
    )
    assert (
        recommend("generator.engine", Context(has_reinvent=True)).recommended
        == "genetic_brics"
    )
    assert (
        recommend(
            "lbdd.shape_engine", Context(cuda=True, has_roshambo=True)
        ).recommended
        == "roshambo"
    )
    assert recommend("lbdd.shape_engine", Context()).recommended == "rdkit_shape"
    assert recommend("triage.run_gnina", Context(has_gnina=True)).recommended is True
    assert (
        recommend("triage.run_gnina", Context(has_gnina=True, mode="lbdd")).recommended
        is False
    )
    assert recommend("triage.run_plip", Context()).recommended is False
    assert recommend("n_jobs", Context(cpu_count=16)).recommended == 8
    assert recommend("n_jobs", Context(cpu_count=1)).recommended == 1


def test_step_counts_depend_on_the_engine() -> None:
    ga = recommend("generator.n_steps", Context(engine="genetic_brics"))
    rl = recommend("generator.n_steps", Context(engine="reinvent4"))
    assert ga.recommended == 30 and rl.recommended == 100
    assert 300 in [o.value for o in ga.options] and 500 in [o.value for o in rl.options]
    assert (
        recommend("generator.batch_size", Context(engine="reinvent4")).recommended == 64
    )
    assert recommend("generator.batch_size", Context()).recommended == 48


def test_recommended_config_is_a_valid_configuration_for_each_workflow() -> None:
    for mode in ("sbdd", "lbdd", "hybrid"):
        ctx = Context(mode=mode, cuda=True, has_reinvent=True, engine="reinvent4")
        data = default_config(mode)
        for path, value in recommended_config(ctx).items():
            parent, _, name = path.rpartition(".")
            target = data.get(parent) if parent else data
            if target is not None:
                target[name] = value
        report = validate_config(data)
        assert not [p for p in report.errors], (mode, report.errors)


def test_workflow_steps_are_ordered_and_complete() -> None:
    for mode, info in WORKFLOWS.items():
        steps = workflow_steps(mode)
        ids = [s.id for s in steps]
        assert ids[0] == "setup" and ids[-1] == "review"
        assert ("docking" in ids) == (mode in ("sbdd", "hybrid"))
        assert ("references" in ids) == (mode in ("lbdd", "hybrid"))
        assert "generator" in ids and "objectives" in ids and "filters" in ids
        assert tuple(ids) == info.steps
    with pytest.raises(ValueError):
        workflow_steps("magic")


def test_every_config_section_is_reachable_through_some_step() -> None:
    covered = {s for step in STEPS.values() for s in step.sections}
    assert covered == {s["id"] for s in config_form_schema()["sections"]}


def test_suggest_workflow_depends_on_docking_tools() -> None:
    assert suggest_workflow(Context(can_dock=True))[0] == "hybrid"
    mode, why = suggest_workflow(Context(can_dock=False))
    assert mode == "lbdd" and "Uni-Dock" in why


def test_context_from_capabilities() -> None:
    caps = Capabilities(
        cuda=True,
        gpu_name="RTX",
        unidock="/u",
        obabel="/o",
        gnina="/g",
        plip=None,
        aizynthcli=None,
        reinvent="/r",
        reinvent_prior=None,
        roshambo=True,
    )
    ctx = Context.from_capabilities(caps, "sbdd", "reinvent4")
    assert (ctx.cuda, ctx.can_dock, ctx.has_gnina, ctx.has_plip, ctx.has_reinvent) == (
        True,
        True,
        True,
        False,
        True,
    )
    assert Context.from_capabilities(None, "lbdd").mode == "lbdd"


def test_describe_config_summarises_a_run() -> None:
    data = default_config("hybrid")
    data["generator"].update(engine="genetic_brics", n_steps=30, batch_size=48)
    rows = describe_config(data)
    flat = {(g, k): v for g, k, v in rows}
    assert flat[("Run", "Workflow")] == "Hybrid"
    assert "1,440" in flat[("Generator", "Steps × batch")]
    assert flat[("Docking", "Receptor")] == "not chosen"
    assert "unidock (0.5)" in flat[("Objectives", "Objectives (weight)")]
    lbdd_only = default_config("lbdd")
    assert not any(g == "Docking" for g, _, _ in describe_config(lbdd_only))
