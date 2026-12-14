"""Stop, resume and extend: checkpoints of the generation stage."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import pytest

from opendenovo.config import DesignMode, PipelineConfig
from opendenovo.generators import BricsGeneticGenerator, Reinvent4Generator
from opendenovo.generators.checkpoint import CheckpointStore, fingerprint, inspect_run
from opendenovo.pipeline import PipelineRunner, build_composite_scorer
from opendenovo.progress import CampaignCancelled
from opendenovo.service import run_config


def _cfg(tmp_path: Path, n_steps: int = 4, **generator: Any) -> PipelineConfig:
    tmp_path.mkdir(parents=True, exist_ok=True)
    ref = tmp_path / "ref.smi"
    ref.write_text("CC(=O)Oc1ccccc1C(=O)O aspirin\n", encoding="utf-8")
    return PipelineConfig.model_validate(
        {
            "output_dir": tmp_path / "out",
            "mode": DesignMode.LBDD,
            "device": "cpu",
            "n_jobs": 1,
            "random_seed": 7,
            "lbdd": {"reference_ligands_path": ref, "shape_engine": "rdkit_shape"},
            "scoring": [{"name": "qed", "weight": 1.0}],
            "generator": {
                "engine": "genetic_brics",
                "batch_size": 6,
                "n_steps": n_steps,
                **generator,
            },
        }
    )


def _csv_steps(path: Path) -> list[int]:
    with path.open(encoding="utf-8") as handle:
        return [int(row["step"]) for row in csv.DictReader(handle)]


def _stop_after(n: int):
    def hook(step: int, total: int) -> None:
        if step >= n:
            raise CampaignCancelled

    return hook


def test_fingerprint_ignores_only_the_length_of_the_run(tmp_path: Path) -> None:
    base = _cfg(tmp_path, n_steps=4)
    assert fingerprint(base) == fingerprint(_cfg(tmp_path, n_steps=9))
    assert fingerprint(base) != fingerprint(_cfg(tmp_path, n_steps=4, batch_size=7))
    assert fingerprint(base) != fingerprint(
        base.model_copy(update={"random_seed": 8}, deep=True)
    )


def test_a_stopped_run_keeps_its_results_and_resumes_where_it_stopped(
    tmp_path: Path,
) -> None:
    cfg = _cfg(tmp_path, n_steps=4)
    with pytest.raises(CampaignCancelled):
        PipelineRunner(cfg, on_step=_stop_after(2)).run()

    out = cfg.output_dir
    assert sorted(set(_csv_steps(out / "generated_molecules.csv"))) == [1, 2]
    status = inspect_run(out)
    assert (
        status is not None
        and status.steps_done == 2
        and status.engine == "genetic_brics"
    )

    seen: list[int] = []
    summary = PipelineRunner(
        cfg, on_step=lambda s, t: seen.append(s), resume=True
    ).run()
    assert seen == [3, 4]
    assert sorted(set(_csv_steps(out / "generated_molecules.csv"))) == [1, 2, 3, 4]
    assert summary.total_generated == 4 * 6
    assert inspect_run(out).steps_done == 4  # type: ignore[union-attr]


def test_resuming_gives_the_same_molecules_as_one_uninterrupted_run(
    tmp_path: Path,
) -> None:
    straight = _cfg(tmp_path / "a", n_steps=5)
    PipelineRunner(straight).run()

    split = _cfg(tmp_path / "b", n_steps=5)
    with pytest.raises(CampaignCancelled):
        PipelineRunner(split, on_step=_stop_after(2)).run()
    PipelineRunner(split, resume=True).run()

    def smiles(cfg: PipelineConfig) -> list[str]:
        with (cfg.output_dir / "generated_molecules.csv").open(encoding="utf-8") as h:
            return sorted(r["smiles"] for r in csv.DictReader(h))

    assert smiles(straight) == smiles(split)


def test_a_finished_run_can_be_extended_with_more_steps(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, n_steps=3)
    PipelineRunner(cfg).run()
    longer = _cfg(tmp_path, n_steps=5)
    seen: list[int] = []
    PipelineRunner(longer, on_step=lambda s, t: seen.append(s), resume=True).run()
    assert seen == [4, 5]
    assert sorted(set(_csv_steps(longer.output_dir / "generated_molecules.csv"))) == [
        1,
        2,
        3,
        4,
        5,
    ]


def test_resuming_a_finished_run_without_more_steps_does_no_new_work(
    tmp_path: Path,
) -> None:
    cfg = _cfg(tmp_path, n_steps=2)
    PipelineRunner(cfg).run()
    seen: list[int] = []
    PipelineRunner(cfg, on_step=lambda s, t: seen.append(s), resume=True).run()
    assert seen == []


def test_resume_refuses_changed_settings_or_a_missing_checkpoint(
    tmp_path: Path,
) -> None:
    cfg = _cfg(tmp_path, n_steps=2)
    with pytest.raises(ValueError, match="no checkpoint"):
        PipelineRunner(cfg, resume=True).run()
    PipelineRunner(cfg).run()
    with pytest.raises(ValueError, match="settings changed"):
        PipelineRunner(_cfg(tmp_path, n_steps=4, batch_size=9), resume=True).run()


def test_a_fresh_run_discards_an_old_checkpoint(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, n_steps=3)
    PipelineRunner(cfg).run()
    seen: list[int] = []
    PipelineRunner(cfg, on_step=lambda s, t: seen.append(s)).run()
    assert seen == [1, 2, 3]
    assert len(CheckpointStore(cfg.output_dir).load_records()) == 3 * 6


def test_a_crash_between_records_and_state_does_not_double_count(
    tmp_path: Path,
) -> None:
    cfg = _cfg(tmp_path, n_steps=3)
    with pytest.raises(CampaignCancelled):
        PipelineRunner(cfg, on_step=_stop_after(2)).run()
    store = CheckpointStore(cfg.output_dir)
    # Simulate dying after step 3's results were written but before its state was.
    ghost = store.load_records()[-1]
    ghost.step = 3
    store.append_records([ghost])
    with store.records_path.open("a", encoding="utf-8") as handle:
        handle.write('{"step": 3, "smi')  # A torn line.
    PipelineRunner(cfg, resume=True).run()
    steps = _csv_steps(cfg.output_dir / "generated_molecules.csv")
    assert steps.count(3) == 6


def test_run_config_stop_then_resume_then_extend(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, n_steps=3)
    from opendenovo.progress import CancelToken

    token = CancelToken()

    def emit(event: Any) -> None:
        if event.data.get("step") == 2:
            token.cancel()

    with pytest.raises(CampaignCancelled):
        run_config(cfg, emit, token, run_triage=False)
    assert inspect_run(cfg.output_dir).steps_done == 2  # type: ignore[union-attr]

    events: list[Any] = []
    result = run_config(cfg, events.append, run_triage=False, resume=True)
    assert result.status == "completed"
    assert (
        events[0].data["step"] == 2 and "Resuming from step 2 of 3" in events[0].message
    )
    assert events[0].overall > 0.5  # The bar does not start from zero again.

    longer = cfg.model_copy(
        update={"generator": cfg.generator.model_copy(update={"n_steps": 5})}
    )
    events.clear()
    run_config(longer, events.append, run_triage=False, resume=True)
    assert [e.data["step"] for e in events if e.data.get("step")][-1] == 5
    log = (cfg.output_dir / "events.jsonl").read_text(encoding="utf-8")
    assert log.count("Resuming from step") == 2  # The log keeps the whole history.


def test_genetic_generator_state_is_json_roundtrippable(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, n_steps=2)
    gen = BricsGeneticGenerator(cfg)
    scorer = build_composite_scorer(cfg)
    gen.run(scorer, cfg.output_dir)
    state = CheckpointStore(cfg.output_dir).load_state()
    assert state is not None and state["step"] == 2 and state["population"]
    assert gen.rng.getstate()[1] == tuple(state["rng"][1])  # type: ignore[index]


# ---------------------------------------------------------------------------- REINVENT
def _reinvent_cfg(tmp_path: Path, n_steps: int = 100) -> PipelineConfig:
    return _cfg(tmp_path, n_steps=n_steps, engine="reinvent4", batch_size=64)


def test_reinvent_toml_continues_from_an_earlier_agent_checkpoint(
    tmp_path: Path,
) -> None:
    cfg = _reinvent_cfg(tmp_path, n_steps=500)
    gen = Reinvent4Generator(cfg, write_toml_only=True)
    fresh = gen.render_toml(tmp_path / "r.yaml", tmp_path / "o")
    assert "use_checkpoint = false" in fresh and "max_steps = 500" in fresh
    assert (
        "agent_stage1.chkpt" in fresh
        and 'agent_file = "priors/reinvent.prior"' in fresh
    )

    chk = tmp_path / "o" / "agent_stage1.chkpt"
    more = gen.render_toml(
        tmp_path / "r.yaml", tmp_path / "o", continue_from=chk, n_steps=200, segment=2
    )
    assert "use_checkpoint = true" in more and "max_steps = 200" in more
    assert f'agent_file = "{chk.resolve()}"' in more
    assert 'prior_file = "priors/reinvent.prior"' in more
    assert "agent_stage2.chkpt" in more and "reinvent4_run_part2" in more


def test_reinvent_resume_needs_a_matching_checkpoint(tmp_path: Path) -> None:
    cfg = _reinvent_cfg(tmp_path, n_steps=200)
    gen = Reinvent4Generator(cfg)
    with pytest.raises(ValueError, match="no checkpoint"):
        gen.run(None, cfg.output_dir, resume=True)  # type: ignore[arg-type]

    store = CheckpointStore(cfg.output_dir)
    store.save_state(
        {
            "engine": "reinvent4",
            "fingerprint": fingerprint(cfg),
            "step": 100,
            "segment": 1,
            "chkpt_file": str(cfg.output_dir / "agent_stage1.chkpt"),
        }
    )
    with pytest.raises(ValueError, match="agent checkpoint"):
        gen.run(None, cfg.output_dir, resume=True)  # type: ignore[arg-type]

    done = _reinvent_cfg(tmp_path, n_steps=100)  # Already as long as it was asked for.
    assert Reinvent4Generator(done).run(None, done.output_dir, resume=True) == []  # type: ignore[arg-type]


def test_same_seed_gives_the_same_molecules(tmp_path: Path) -> None:
    """Reproducibility: BRICS building must not draw from the global RNG."""
    runs = []
    for name in ("a", "b"):
        cfg = _cfg(tmp_path / name, n_steps=3)
        PipelineRunner(cfg).run()
        with (cfg.output_dir / "generated_molecules.csv").open(encoding="utf-8") as h:
            runs.append(sorted((r["step"], r["smiles"]) for r in csv.DictReader(h)))
    assert runs[0] == runs[1]
