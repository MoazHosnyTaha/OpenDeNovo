"""Curated choices with a recommendation and a reason, for guided parameter entry.

UI-free: a front-end shows the options as buttons (plus a "custom value" box) and
marks the recommended one. Recommendations depend on the machine (GPU, installed
tools) and on the other settings (workflow, generator engine).
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from opendenovo.automation.capabilities import Capabilities


@dataclass(frozen=True, slots=True)
class Option:
    label: str
    value: Any
    note: str  # What this choice means / when it is right.


@dataclass(frozen=True, slots=True)
class Recommendation:
    path: str
    options: tuple[Option, ...]
    recommended: Any  # The value of the recommended option.
    why: str  # Why this one, for this machine and workflow.

    def option_for(self, value: Any) -> Option | None:
        for opt in self.options:
            if _same(opt.value, value):
                return opt
        return None


@dataclass(slots=True)
class Context:
    """What the recommendations depend on."""

    mode: str = "hybrid"
    engine: str = "genetic_brics"
    cuda: bool = False
    can_dock: bool = True
    has_reinvent: bool = False
    has_gnina: bool = False
    has_plip: bool = False
    has_aizynth: bool = False
    has_roshambo: bool = False
    cpu_count: int = field(default_factory=lambda: os.cpu_count() or 4)

    @classmethod
    def from_capabilities(
        cls,
        caps: Capabilities | None,
        mode: str = "hybrid",
        engine: str = "genetic_brics",
    ) -> Context:
        if caps is None:
            return cls(mode=mode, engine=engine)
        return cls(
            mode=mode,
            engine=engine,
            cuda=caps.cuda,
            can_dock=caps.can_dock,
            has_reinvent=caps.reinvent is not None,
            has_gnina=caps.gnina is not None,
            has_plip=caps.plip is not None,
            has_aizynth=caps.aizynthcli is not None,
            has_roshambo=caps.roshambo,
        )


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, int | float) and isinstance(b, int | float):
        return abs(float(a) - float(b)) < 1e-9
    return a == b


def _opts(*items: tuple[str, Any, str]) -> tuple[Option, ...]:
    return tuple(Option(*i) for i in items)


def _yes_no(yes: str, no: str) -> tuple[Option, ...]:
    return _opts(("Yes", True, yes), ("No", False, no))


def _rec(
    path: str, options: tuple[Option, ...], recommended: Any, why: str
) -> Recommendation:
    return Recommendation(path, options, recommended, why)


# Each rule: Context -> Recommendation.
def _device(c: Context) -> Recommendation:
    return _rec(
        "device",
        _opts(
            ("GPU (CUDA)", "cuda", "Much faster docking, shape scoring and REINVENT."),
            ("CPU only", "cpu", "Works anywhere, slower."),
        ),
        "cuda" if c.cuda else "cpu",
        "An NVIDIA GPU was found."
        if c.cuda
        else "No NVIDIA GPU was found on this computer.",
    )


def _n_jobs(c: Context) -> Recommendation:
    half = max(1, c.cpu_count // 2)
    most = max(1, c.cpu_count - 1)
    light = min(2, most)
    candidates = (
        (f"Light ({light})", light, "Leaves the computer responsive for other work."),
        (f"Half of the cores ({half})", half, "Good balance."),
        (f"Most cores ({most})", most, "Fastest; the computer may feel slow."),
    )
    seen: set[int] = set()
    options = []
    for text, value, note in candidates:  # Small machines: drop duplicates.
        if value not in seen:
            seen.add(value)
            options.append(Option(text, value, note))
    return _rec(
        "n_jobs",
        tuple(options),
        half,
        f"This computer has {c.cpu_count} CPU threads; half keeps it usable while running.",
    )


def _engine(c: Context) -> Recommendation:
    use_rl = c.has_reinvent and c.cuda
    return _rec(
        "generator.engine",
        _opts(
            (
                "REINVENT 4 (neural)",
                "reinvent4",
                "Learns a generative model during the run; best quality, needs REINVENT, a prior model and a GPU.",
            ),
            (
                "Genetic (BRICS)",
                "genetic_brics",
                "Evolves molecules by recombining fragments; no extra install, runs anywhere.",
            ),
        ),
        "reinvent4" if use_rl else "genetic_brics",
        "REINVENT and a GPU are available."
        if use_rl
        else "REINVENT 4 or a GPU is missing here, so the built-in genetic generator is the safe choice.",
    )


def _steps(c: Context) -> Recommendation:
    if c.engine == "reinvent4":
        opts = _opts(
            ("Quick (20)", 20, "Smoke test, minutes."),
            ("Standard (100)", 100, "Balanced campaign."),
            ("Thorough (250)", 250, "Publication-grade depth."),
            ("Extended (500)", 500, "Very long; only if the score is still rising."),
        )
        std = 100
    else:
        opts = _opts(
            ("Quick (5)", 5, "Smoke test, minutes."),
            ("Standard (30)", 30, "Balanced campaign."),
            ("Thorough (100)", 100, "Publication-grade depth."),
            ("Extended (300)", 300, "Very long; only if the score is still rising."),
        )
        std = 30
    return _rec(
        "generator.n_steps",
        opts,
        std,
        "Standard is a good first run. You can continue a finished run later and add "
        "more steps, so start small.",
    )


def _batch(c: Context) -> Recommendation:
    if c.engine == "reinvent4":
        opts = _opts(
            ("Small (32)", 32, "Faster steps."),
            ("Standard (64)", 64, "Balanced."),
            ("Large (128)", 128, "Broader exploration per step; more GPU memory."),
        )
        std = 64
    else:
        opts = _opts(
            ("Small (16)", 16, "Faster steps."),
            ("Standard (48)", 48, "Balanced."),
            ("Large (96)", 96, "Broader exploration per step; slower docking."),
        )
        std = 48
    return _rec(
        "generator.batch_size",
        opts,
        std,
        "Docking time grows with the batch size, so Standard keeps each step short.",
    )


def _scoring_function(c: Context) -> Recommendation:
    return _rec(
        "sbdd.scoring_function",
        _opts(
            ("Vina", "vina", "The most widely used and validated scoring function."),
            ("Vinardo", "vinardo", "Re-parameterised Vina; sometimes ranks better."),
            ("AD4", "ad4", "AutoDock4 force field; slowest."),
        ),
        "vina",
        "Vina is the standard choice and the easiest to compare with the literature.",
    )


def _search_mode(c: Context) -> Recommendation:
    return _rec(
        "sbdd.search_mode",
        _opts(
            ("Fast", "fast", "Quickest, least thorough pose search."),
            ("Balanced", "balance", "Good speed and accuracy."),
            ("Detailed", "detail", "Most thorough search, slowest."),
        ),
        "balance",
        "Thousands of molecules are docked per run, so Balanced avoids very long steps.",
    )


def _exhaustiveness(c: Context) -> Recommendation:
    return _rec(
        "sbdd.exhaustiveness",
        _opts(
            ("Screening (8)", 8, "Fast; fine for ranking many molecules."),
            ("Careful (16)", 16, "More reliable poses; about twice as slow."),
            ("Very careful (32)", 32, "Best poses; use for a short list only."),
        ),
        8,
        "Generation docks thousands of molecules. Keep it low here and re-dock the "
        "shortlist more carefully afterwards.",
    )


def _num_modes(c: Context) -> Recommendation:
    return _rec(
        "sbdd.num_modes",
        _opts(
            ("Best pose only (1)", 1, "Smallest output."),
            ("Top 3", 3, "Lets triage inspect alternatives."),
            ("Top 9", 9, "Largest output."),
        ),
        3,
        "A few alternative poses help judge whether the top pose is a stable binding mode.",
    )


def _shape_engine(c: Context) -> Recommendation:
    gpu = c.has_roshambo and c.cuda
    return _rec(
        "lbdd.shape_engine",
        _opts(
            (
                "ROSHAMBO (GPU)",
                "roshambo",
                "Fast 3D shape and colour overlay; needs the package and a GPU.",
            ),
            ("RDKit shape", "rdkit_shape", "Runs on any computer; slower."),
        ),
        "roshambo" if gpu else "rdkit_shape",
        "ROSHAMBO and a GPU are available."
        if gpu
        else "ROSHAMBO or a GPU is missing, so the RDKit implementation is used.",
    )


def _use_pharmacophore(c: Context) -> Recommendation:
    return _rec(
        "lbdd.use_pharmacophore",
        _yes_no(
            "Reward matching chemical features, not just shape.", "Shape overlap only."
        ),
        True,
        "Matching features (donors, acceptors, rings) usually separates real actives better than shape alone.",
    )


def _novelty(c: Context) -> Recommendation:
    return _rec(
        "lbdd.scaffold_novelty_penalty",
        _yes_no(
            "Penalise copies of the reference scaffolds.",
            "Allow close analogues of the references.",
        ),
        True,
        "De-novo design should propose new chemotypes, not re-discover the reference ligands.",
    )


def _min_qed(c: Context) -> Recommendation:
    return _rec(
        "triage.min_qed",
        _opts(
            ("Lenient (0.25)", 0.25, "Keep more molecules."),
            ("Balanced (0.35)", 0.35, "Removes clearly non-drug-like molecules."),
            ("Strict (0.5)", 0.5, "Only very drug-like molecules."),
        ),
        0.35,
        "Docking favours large molecules, so a moderate drug-likeness floor keeps the list realistic.",
    )


def _max_sa(c: Context) -> Recommendation:
    return _rec(
        "triage.max_sa_score",
        _opts(
            ("Strict (3.5)", 3.5, "Only easy-to-make molecules."),
            ("Balanced (4.5)", 4.5, "Reasonable to synthesise."),
            ("Lenient (6.0)", 6.0, "Allows complex molecules."),
        ),
        4.5,
        "Generators drift towards hard-to-make molecules; 4.5 filters the worst without being harsh.",
    )


def _lipinski(c: Context) -> Recommendation:
    return _rec(
        "triage.lipinski_max_violations",
        _opts(
            ("None (0)", 0, "Strict rule of five."),
            ("One allowed (1)", 1, "Common practice."),
            ("Two allowed (2)", 2, "Beyond-rule-of-five space."),
        ),
        1,
        "One violation is the usual tolerance for oral drug candidates.",
    )


def _gnina(c: Context) -> Recommendation:
    on = c.has_gnina and c.mode in ("sbdd", "hybrid")
    return _rec(
        "triage.run_gnina",
        _yes_no(
            "Re-score top poses with a CNN: a second opinion on binding.",
            "Skip the second opinion.",
        ),
        on,
        "GNINA is installed."
        if on
        else "GNINA is not installed (or this workflow has no receptor), so it is off.",
    )


def _plip(c: Context) -> Recommendation:
    on = c.has_plip and c.mode in ("sbdd", "hybrid")
    return _rec(
        "triage.run_plip",
        _yes_no(
            "Profile H-bonds, hydrophobic contacts and π-stacking of top poses.",
            "Skip interaction profiling.",
        ),
        on,
        "PLIP is installed."
        if on
        else "PLIP is not installed (or this workflow has no receptor), so it is off.",
    )


def _retro(c: Context) -> Recommendation:
    return _rec(
        "triage.run_retrosynthesis",
        _yes_no(
            "Check that a synthesis route exists (needs an AiZynthFinder config).",
            "Skip the route check.",
        ),
        False,
        "Route search is slow and needs its own model files; turn it on for a final shortlist.",
    )


def _top_report(c: Context) -> Recommendation:
    return _rec(
        "triage.top_k_report",
        _opts(
            ("10", 10, "Short report."),
            ("25", 25, "Balanced."),
            ("50", 50, "Long report."),
        ),
        25,
        "Twenty-five structures fit a report page set and are enough to choose compounds from.",
    )


def _top_rescore(c: Context) -> Recommendation:
    return _rec(
        "triage.top_k_rescore",
        _opts(
            ("20", 20, "Quick."),
            ("50", 50, "Balanced."),
            ("100", 100, "Thorough, slower."),
        ),
        50,
        "Re-scoring is the slow part of triage; rescoring the top 50 covers the realistic shortlist.",
    )


_RULES: dict[str, Callable[[Context], Recommendation]] = {
    "device": _device,
    "n_jobs": _n_jobs,
    "generator.engine": _engine,
    "generator.n_steps": _steps,
    "generator.batch_size": _batch,
    "sbdd.scoring_function": _scoring_function,
    "sbdd.search_mode": _search_mode,
    "sbdd.exhaustiveness": _exhaustiveness,
    "sbdd.num_modes": _num_modes,
    "lbdd.shape_engine": _shape_engine,
    "lbdd.use_pharmacophore": _use_pharmacophore,
    "lbdd.scaffold_novelty_penalty": _novelty,
    "triage.min_qed": _min_qed,
    "triage.max_sa_score": _max_sa,
    "triage.lipinski_max_violations": _lipinski,
    "triage.run_gnina": _gnina,
    "triage.run_plip": _plip,
    "triage.run_retrosynthesis": _retro,
    "triage.top_k_report": _top_report,
    "triage.top_k_rescore": _top_rescore,
}


def recommend(path: str, context: Context) -> Recommendation | None:
    """Curated options for a config field path, or None when it has no catalogue entry."""
    rule = _RULES.get(path)
    if rule is None:
        return None
    rec = rule(context)
    return Recommendation(path, rec.options, rec.recommended, rec.why)


def recommended_paths() -> list[str]:
    return list(_RULES)


def recommended_config(context: Context) -> dict[str, Any]:
    """``{path: recommended value}`` for every catalogued field (for 'apply all')."""
    return {p: _RULES[p](context).recommended for p in _RULES}


# ----------------------------------------------------------------------- workflows
@dataclass(frozen=True, slots=True)
class WorkflowInfo:
    mode: str
    title: str
    tagline: str
    needs: str
    best_when: str
    steps: tuple[str, ...]


WORKFLOWS: dict[str, WorkflowInfo] = {
    "sbdd": WorkflowInfo(
        "sbdd",
        "Structure-based",
        "Design molecules that fit a protein pocket.",
        "A protein structure (PDB ID or file) with a known binding site; Uni-Dock and Open Babel.",
        "You have a good crystal structure and want molecules scored by docking.",
        ("setup", "target", "docking", "generator", "objectives", "filters", "review"),
    ),
    "lbdd": WorkflowInfo(
        "lbdd",
        "Ligand-based",
        "Design molecules similar in shape and features to known actives.",
        "A file of known active ligands (or let the planner fetch them from ChEMBL).",
        "You have known actives but no reliable structure, or want fast scoring without docking.",
        (
            "setup",
            "target",
            "references",
            "generator",
            "objectives",
            "filters",
            "review",
        ),
    ),
    "hybrid": WorkflowInfo(
        "hybrid",
        "Hybrid",
        "Combine pocket fit with similarity to known actives.",
        "Both a protein structure and known actives; Uni-Dock and Open Babel.",
        "You have both; combining two independent signals gives the most robust ranking.",
        (
            "setup",
            "target",
            "docking",
            "references",
            "generator",
            "objectives",
            "filters",
            "review",
        ),
    ),
}


@dataclass(frozen=True, slots=True)
class StepInfo:
    id: str
    title: str
    blurb: str
    sections: tuple[str, ...] = ()  # Config sections whose fields the step shows.


STEPS: dict[str, StepInfo] = {
    "setup": StepInfo(
        "setup",
        "Setup",
        "Name the project, choose where it is saved and how much of this computer to use.",
        ("project",),
    ),
    "target": StepInfo(
        "target",
        "Target",
        "Start from a PDB ID or file, or skip this and choose files yourself in the next steps.",
    ),
    "docking": StepInfo(
        "docking", "Docking", "How molecules are docked into the receptor.", ("sbdd",)
    ),
    "references": StepInfo(
        "references",
        "Known actives",
        "Reference ligands that new molecules should resemble.",
        ("lbdd",),
    ),
    "generator": StepInfo(
        "generator",
        "Generator",
        "How new molecules are proposed, and how long to run.",
        ("generator",),
    ),
    "objectives": StepInfo(
        "objectives", "Objectives", "What the generator tries to maximise."
    ),
    "filters": StepInfo(
        "filters",
        "Filters",
        "Molecule preparation and the filters hits must pass.",
        ("prep", "triage"),
    ),
    "review": StepInfo("review", "Review & run", "Check everything, then start."),
}


def workflow_steps(mode: str) -> list[StepInfo]:
    """Ordered wizard steps for a workflow."""
    if mode not in WORKFLOWS:
        raise ValueError(f"Unknown workflow '{mode}'.")
    return [STEPS[s] for s in WORKFLOWS[mode].steps]


def suggest_workflow(context: Context) -> tuple[str, str]:
    """(mode, reason) best suited to this computer."""
    if context.can_dock:
        return (
            "hybrid",
            "Docking tools are installed, and combining docking with known actives is the most robust.",
        )
    return (
        "lbdd",
        "Docking tools (Uni-Dock, Open Babel) are not installed here, so structure-based scoring is unavailable.",
    )
