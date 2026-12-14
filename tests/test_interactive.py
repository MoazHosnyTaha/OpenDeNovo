from pathlib import Path

from rich.console import Console

from opendenovo.config import DesignMode, load_config
from opendenovo.interactive import InteractiveWizard


def test_interactive_wizard_single_lbdd_save_only(tmp_path: Path) -> None:
    out_yaml = tmp_path / "lbdd_wizard.yaml"
    answers = iter(
        [
            "single",  # workflow
            "demo_lbdd",  # project_name
            str(tmp_path / "out"),  # output_dir
            "lbdd",  # mode
            "cpu",  # device
            "4",  # n_jobs
            "42",  # random_seed
            "6.4",  # ph_min
            "8.4",  # ph_max
            "genetic_brics",  # engine
            "0.35",  # mutation_rate
            "12",  # batch_size
            "5",  # n_steps
            "4",  # scaffold_memory_limit
            "known_actives.sdf",  # reference_ligands_path
            "roshambo",  # shape_engine
            "y",  # use_pharmacophore
            "y",  # scaffold_novelty_penalty
            "n",  # train_qsar
            "geometric_mean",  # aggregation
            "0.5",  # weight.roshambo
            "0.3",  # weight.scaffold_novelty
            "0.2",  # weight.qed
            "0.15",  # weight.sa_score
            "y",  # filter_pains
            "y",  # filter_brenk
            "4.5",  # max_sa_score
            "0.35",  # min_qed
            "n",  # run_gnina
            "n",  # run_plip
            "n",  # run_retrosynthesis
            "20",  # top_k_report
            str(out_yaml),  # config_save_path
            "save_only",  # next_action
        ]
    )

    console = Console(record=True, width=100)
    wizard = InteractiveWizard(console=console, input_fn=lambda _: next(answers))
    exit_code = wizard.run()

    assert exit_code == 0
    assert out_yaml.is_file()
    cfg = load_config(out_yaml)
    assert cfg.project_name == "demo_lbdd"
    assert cfg.mode == DesignMode.LBDD
    assert cfg.generator.engine == "genetic_brics"
    assert cfg.generator.n_steps == 5
    rendered = console.export_text()
    assert "Recommended:" in rendered
    assert "OpenDeNovo Campaign Summary" in rendered


def test_interactive_wizard_benchmark_save_only(tmp_path: Path) -> None:
    suite_yaml = tmp_path / "suite_interactive.yaml"
    answers = iter(
        [
            "benchmark",  # workflow
            "custom_suite",  # suite_name
            str(tmp_path / "bench_out"),  # output_dir
            "42, 137",  # seeds
            "20",  # override_n_steps
            "32",  # override_batch_size
            "y",  # run_triage
            "y",  # generate_figures
            "cuda",  # device
            "parp1, cox2",  # targets
            "sbdd, hybrid",  # modes
            str(suite_yaml),  # suite_yaml_path
            "n",  # launch_now
        ]
    )

    console = Console(record=True, width=100)
    wizard = InteractiveWizard(console=console, input_fn=lambda _: next(answers))
    exit_code = wizard.run()

    assert exit_code == 0
    assert suite_yaml.is_file()
    text = suite_yaml.read_text(encoding="utf-8")
    assert "custom_suite" in text
    assert "parp1" in text
    assert "cox2" in text


# ------------------------------------------------------------------ review regressions
import re  # noqa: E402
from typing import get_args  # noqa: E402

import pytest  # noqa: E402

from opendenovo import interactive as interactive_module  # noqa: E402
from opendenovo.automation import AutoRequest, CampaignResult  # noqa: E402
from opendenovo.benchmarking import load_benchmark_suite  # noqa: E402
from opendenovo.config import GeneratorConfig, LBDDConfig  # noqa: E402

_PROMPT = re.compile(r"→ (?:Enter|Choose|Enable) (.+?)(?: \(x, y, z\))?\??\[/bold")


def scripted(overrides: dict[str, str], seen: list[str] | None = None):
    """Answer prompts by parameter name; anything unscripted accepts the default."""

    def answer(prompt: str) -> str:
        match = _PROMPT.search(prompt)
        name = match.group(1).strip() if match else prompt
        if seen is not None:
            seen.append(name)
        return overrides.get(name, "")

    return answer


def _quiet() -> Console:
    return Console(record=True, width=100, file=open("/dev/null", "w"))  # noqa: SIM115


def _lbdd_overrides(tmp_path: Path, **extra: str) -> dict[str, str]:
    base = {
        "workflow": "single",
        "output_dir": str(tmp_path / "out"),
        "mode": "lbdd",
        "device": "cpu",
        "generator.engine": "genetic_brics",
        "config_save_path": str(tmp_path / "wizard.yaml"),
    }
    base.update(extra)
    return base


@pytest.mark.parametrize(
    "shape_engine", get_args(LBDDConfig.model_fields["shape_engine"].annotation)
)
def test_every_shape_engine_menu_option_yields_a_valid_runnable_config(
    tmp_path: Path, shape_engine: str
) -> None:
    ov = _lbdd_overrides(tmp_path, **{"lbdd.shape_engine": shape_engine})
    assert InteractiveWizard(console=_quiet(), input_fn=scripted(ov)).run() == 0
    cfg = load_config(tmp_path / "wizard.yaml")
    assert cfg.lbdd is not None and cfg.lbdd.shape_engine == shape_engine
    sa = next(c for c in cfg.scoring if c.name == "sa_score")
    assert sa.weight == 0.15 and sa.transform == "reverse_sigmoid"
    assert (
        shape_engine in {s.name for s in cfg.scoring} or shape_engine == "rdkit_shape"
    )


@pytest.mark.parametrize(
    "gen_mode", get_args(GeneratorConfig.model_fields["generation_mode"].annotation)
)
def test_every_generation_mode_menu_option_validates(
    tmp_path: Path, gen_mode: str
) -> None:
    ov = _lbdd_overrides(
        tmp_path,
        **{
            "device": "cuda",
            "generator.engine": "reinvent4",
            "generation_mode": gen_mode,
        },
    )
    assert InteractiveWizard(console=_quiet(), input_fn=scripted(ov)).run() == 0
    assert load_config(tmp_path / "wizard.yaml").generator.generation_mode == gen_mode


def test_menu_offers_exactly_the_schema_options() -> None:
    for model, field, desc in (
        (GeneratorConfig, "generation_mode", interactive_module._GEN_MODE_DESC),
        (LBDDConfig, "shape_engine", interactive_module._SHAPE_ENGINE_DESC),
    ):
        offered = [
            k for k, _ in interactive_module._choices_from_schema(model, field, desc)
        ]
        assert offered == list(get_args(model.model_fields[field].annotation))
        assert set(desc) <= set(offered)  # No description for a non-existent option.


def test_zero_weight_is_rejected_at_the_prompt_not_after_40_questions(
    tmp_path: Path,
) -> None:
    calls = {"n": 0}
    base = scripted(_lbdd_overrides(tmp_path))

    def answer(prompt: str) -> str:
        if "weight.roshambo" in prompt:
            calls["n"] += 1
            return "0" if calls["n"] == 1 else "0.4"
        return base(prompt)

    console = _quiet()
    assert InteractiveWizard(console=console, input_fn=answer).run() == 0
    assert calls["n"] == 2  # Re-asked once, then accepted.
    assert "Must be >=" in console.export_text()
    assert all(s.weight > 0 for s in load_config(tmp_path / "wizard.yaml").scoring)


@pytest.mark.parametrize("exc", [EOFError, KeyboardInterrupt])
def test_quitting_midway_exits_cleanly_without_traceback(
    exc: type[BaseException],
) -> None:
    def quit_now(prompt: str) -> str:
        raise exc

    console = _quiet()
    assert InteractiveWizard(console=console, input_fn=quit_now).run() == 130
    assert "cancelled" in console.export_text().lower()


def test_answers_are_remembered_as_defaults_when_a_section_is_reasked() -> None:
    wizard = InteractiveWizard(
        console=_quiet(), input_fn=scripted({"project_name": "keepme"})
    )
    assert wizard.ask_str("project_name", "x", "y", default="d") == "keepme"
    wizard._input_fn = lambda _p: ""  # User just presses Enter on the retry.
    assert wizard.ask_str("project_name", "x", "y", default="d") == "keepme"
    wizard._memory["n"] = 7
    assert wizard.ask_int("n", "x", "y", default=1) == 7


def test_missing_binary_and_path_are_flagged_not_silently_accepted() -> None:
    console = _quiet()
    wizard = InteractiveWizard(console=console, input_fn=scripted({}))
    exe = wizard.ask_executable(
        "x.exe", "e", "r", binary="surely-not-a-real-binary-xyz"
    )
    assert exe == "surely-not-a-real-binary-xyz"
    wizard.ask_path("p", "e", "r", default="/no/such/file.pdbqt")
    text = console.export_text()
    assert "was not found on PATH" in text and "does not exist" in text


def test_benchmark_wizard_cpu_uses_cpu_configs_with_resolvable_paths(
    tmp_path: Path,
) -> None:
    suite_path = tmp_path / "nested" / "suite.yaml"
    ov = {
        "workflow": "benchmark",
        "output_dir": str(tmp_path / "bench"),
        "device": "cpu",
        "targets": "parp1, cox2",
        "modes": "sbdd, lbdd",
        "suite_yaml_path": str(suite_path),
        "launch_now": "n",
    }
    assert InteractiveWizard(console=_quiet(), input_fn=scripted(ov)).run() == 0
    suite = load_benchmark_suite(suite_path)
    assert [t.name for t in suite.targets] == ["parp1", "cox2"]
    for target in suite.targets:
        assert set(target.modes) == {DesignMode.LBDD}  # No CPU sbdd config exists.
        for rel in target.modes.values():
            assert rel.name == "lbdd_cpu.yaml"
            assert (suite_path.parent / rel).resolve().is_file()
        assert target.reference_actives_path is not None
        assert (suite_path.parent / target.reference_actives_path).resolve().is_file()


def test_benchmark_wizard_aborts_when_nothing_is_runnable(tmp_path: Path) -> None:
    ov = {
        "workflow": "benchmark",
        "device": "cpu",
        "targets": "parp1",
        "modes": "sbdd",  # No CPU variant of sbdd exists.
        "suite_yaml_path": str(tmp_path / "s.yaml"),
    }
    console = _quiet()
    assert InteractiveWizard(console=console, input_fn=scripted(ov)).run() == 2
    assert "No runnable target/mode" in console.export_text()
    assert not (tmp_path / "s.yaml").exists()


def test_auto_workflow_hands_a_validated_request_to_the_service(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, AutoRequest] = {}

    class FakeDesigner:
        def __init__(self, request: AutoRequest, on_event=None, **_: object) -> None:
            captured["request"] = request
            self.on_event = on_event

        def run(self) -> CampaignResult:
            return CampaignResult(
                status="completed", pdb_id="1AQ1", output_dir=str(tmp_path), request={}
            )

    monkeypatch.setattr(interactive_module, "AutoDesigner", FakeDesigner)
    ov = {
        "workflow": "auto",
        "pdb": "1aq1",
        "preset": "quick",
        "mode": "hybrid",
        "ligand": "STU",
        "output_dir": str(tmp_path / "o"),
    }
    assert InteractiveWizard(console=_quiet(), input_fn=scripted(ov)).run() == 0
    req = captured["request"]
    assert (req.pdb, req.preset, req.mode, req.ligand) == (
        "1aq1",
        "quick",
        "hybrid",
        "STU",
    )
    assert req.use_chembl is True and req.output_dir == tmp_path / "o"
