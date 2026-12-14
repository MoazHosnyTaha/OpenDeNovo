"""The in-app guide: what OpenDeNovo is, how to use it, and which settings to pick.

UI-free: sections are HTML fragments using a handful of classes (``note``, ``tbl``)
that the front-end styles. The best-settings tables are generated from the same
catalogue the Workflow page uses, so the guide cannot drift from the app.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from typing import Any

from opendenovo import __version__
from opendenovo.interactions import KIND_LABELS, THRESHOLDS
from opendenovo.service.recommendations import (
    WORKFLOWS,
    Context,
    recommend,
    recommended_paths,
)


@dataclass(frozen=True, slots=True)
class Section:
    id: str
    title: str
    blurb: str
    html: str

    def text(self) -> str:
        return re.sub(r"<[^>]+>", " ", html.unescape(self.html))


_LABELS = {
    "device": "Compute device",
    "n_jobs": "CPU workers",
    "generator.engine": "Generator",
    "generator.n_steps": "Generation steps",
    "generator.batch_size": "Molecules per step",
    "sbdd.scoring_function": "Docking scoring function",
    "sbdd.search_mode": "Docking search mode",
    "sbdd.exhaustiveness": "Docking exhaustiveness",
    "sbdd.num_modes": "Poses kept per molecule",
    "lbdd.shape_engine": "Shape engine",
    "lbdd.use_pharmacophore": "Use pharmacophore similarity",
    "lbdd.scaffold_novelty_penalty": "Penalise repeated scaffolds",
    "triage.min_qed": "Minimum QED",
    "triage.max_sa_score": "Maximum SA score",
    "triage.lipinski_max_violations": "Rule-of-five violations allowed",
    "triage.run_gnina": "Re-score with GNINA",
    "triage.run_plip": "Profile interactions with PLIP",
    "triage.run_retrosynthesis": "Retrosynthesis check",
    "triage.top_k_report": "Molecules in the report",
    "triage.top_k_rescore": "Molecules re-scored",
}


def _label(path: str) -> str:
    return _LABELS.get(path) or path.split(".")[-1].replace("_", " ").capitalize()


def _show(value: Any) -> str:
    if isinstance(value, bool):
        return "Yes" if value else "No"
    return html.escape(str(value))


def best_settings_html() -> str:
    """Recommended values for a GPU workstation and for a CPU-only computer."""
    gpu = Context(
        mode="hybrid",
        cuda=True,
        has_reinvent=True,
        has_gnina=True,
        has_plip=True,
        has_aizynth=True,
        has_roshambo=True,
        engine="reinvent4",
    )
    cpu = Context(mode="hybrid", cuda=False, engine="genetic_brics")
    rows = []
    for path in recommended_paths():
        a, b = recommend(path, gpu), recommend(path, cpu)
        if a is None or b is None:
            continue
        why = (
            html.escape(b.why)
            if a.why == b.why
            else f"<b>With a GPU:</b> {html.escape(a.why)}<br><b>Without:</b> {html.escape(b.why)}"
        )
        rows.append(
            f"<tr><td><b>{html.escape(_label(path))}</b></td>"
            f"<td>{_show(a.recommended)}</td><td>{_show(b.recommended)}</td><td>{why}</td></tr>"
        )
    return (
        "<p>These are the values the Workflow page marks <i>Recommended</i>. They depend on "
        "your computer and on the choices you made earlier, so the page may suggest something "
        "slightly different for your run.</p>"
        "<table class='tbl'><tr><th>Setting</th><th>GPU workstation</th><th>CPU only</th><th>Why</th></tr>"
        + "".join(rows)
        + "</table>"
    )


def _workflows_html() -> str:
    parts = []
    for info in WORKFLOWS.values():
        parts.append(
            f"<h3>{html.escape(info.title)}</h3><p>{html.escape(info.tagline)}</p>"
            f"<ul><li><b>Needs:</b> {html.escape(info.needs)}</li>"
            f"<li><b>Choose it when:</b> {html.escape(info.best_when)}</li></ul>"
        )
    return "".join(parts)


def _interactions_html() -> str:
    t = THRESHOLDS
    return (
        "<table class='tbl'><tr><th>Interaction</th><th>What is checked</th></tr>"
        f"<tr><td>{KIND_LABELS['hbond']}</td><td>A donor and an acceptor within {t['hbond']} Å "
        "(heavy-atom distance). Blue dashed line.</td></tr>"
        f"<tr><td>{KIND_LABELS['hydrophobic']}</td><td>Non-polar ligand carbon and a "
        f"hydrophobic side-chain carbon within {t['hydrophobic']} Å; one is shown per residue. Grey.</td></tr>"
        f"<tr><td>{KIND_LABELS['pi_stack']}</td><td>Aromatic ring centres within {t['pi_stack']} Å, "
        f"either parallel (planes within {t['pi_parallel_angle']:.0f}°, offset up to "
        f"{t['pi_parallel_offset']} Å) or T-shaped (planes at least {t['pi_t_angle']:.0f}° apart). Green.</td></tr>"
        f"<tr><td>{KIND_LABELS['salt_bridge']}</td><td>A formally charged ligand atom and an oppositely "
        f"charged side chain within {t['salt_bridge']} Å. Pink.</td></tr></table>"
        "<p>These are geometric rules on the docked pose. They do not need hydrogens on the protein, "
        "ignore water and metal ions, and say nothing about energy. Treat them as a guide to what to "
        "look at, not as proof of binding.</p>"
    )


_GLOSSARY = (
    (
        "Docking energy",
        "The score a docking program gives a pose, in kcal/mol. More negative means a better predicted fit. It is an estimate, not a measured affinity.",
    ),
    (
        "Re-docked reference",
        "The co-crystal ligand docked again with the same settings. If designed molecules score near or below it, they fit at least as well as a known binder, by this method.",
    ),
    (
        "QED",
        "Quantitative Estimate of Drug-likeness, 0 to 1. Higher resembles known oral drugs more.",
    ),
    (
        "SA score",
        "Synthetic Accessibility, 1 (easy) to 10 (hard to make). Below about 4.5 is usually reasonable.",
    ),
    (
        "Rule of five",
        "Lipinski's guideline for oral drugs: molecular weight ≤ 500, logP ≤ 5, ≤ 5 H-bond donors, ≤ 10 acceptors.",
    ),
    (
        "PAINS",
        "Substructures that often give false positives in assays. Molecules containing them are removed by default.",
    ),
    (
        "Brenk alerts",
        "Substructures that are reactive, toxic or otherwise unwelcome in leads.",
    ),
    (
        "Pareto front",
        "The molecules that no other molecule beats on every objective at once. Useful when objectives pull in different directions.",
    ),
    (
        "Scaffold",
        "The ring-and-linker core of a molecule (Murcko scaffold). Many scaffolds means chemically varied hits.",
    ),
    (
        "Tanimoto similarity",
        "Overlap of two fingerprints, 0 to 1. Above about 0.7 usually means close analogues; below 0.4 means structurally different.",
    ),
    (
        "BRICS",
        "A set of rules for cutting molecules at drug-like bonds and gluing fragments back together; the genetic generator is built on it.",
    ),
    (
        "Reinforcement learning",
        "REINVENT's way of learning: the model proposes molecules, gets scores, and shifts toward higher-scoring chemistry.",
    ),
    (
        "Checkpoint",
        "A saved state of a run (every step) that lets you stop, continue later, or add more steps.",
    ),
    (
        "Exhaustiveness",
        "How hard docking searches for poses. Higher is more thorough and slower.",
    ),
)


def _glossary_html() -> str:
    return (
        "<dl>"
        + "".join(
            f"<dt><b>{html.escape(term)}</b></dt><dd>{html.escape(text)}</dd>"
            for term, text in _GLOSSARY
        )
        + "</dl>"
    )


def sections() -> list[Section]:
    """All guide sections, in reading order."""
    return [
        Section(
            "overview",
            "What OpenDeNovo is",
            "A desktop tool for designing new drug-like molecules.",
            f"""
<p>OpenDeNovo designs <b>new molecules</b> for a drug target instead of searching a library
of molecules that already exist. You describe the target; the program proposes molecules,
rates each one, learns from the ratings, and finally keeps only the candidates that pass
drug-likeness and safety-alert filters. It then helps you look at the winners, draw
publication figures, and write a Word report.</p>
<p>Version {html.escape(__version__)}. Everything runs on your computer; nothing is uploaded
(only the optional PDB and ChEMBL look-ups use the internet).</p>
""",
        ),
        Section(
            "why",
            "Why use it",
            "What it adds over running the tools by hand.",
            """
<ul>
<li><b>One workflow instead of many tools.</b> Target preparation, docking, generation, scoring,
filtering and reporting are connected, so you do not move files between programs.</li>
<li><b>Guided choices.</b> Every setting shows a recommended value and the reason, tuned to your
computer (GPU, installed tools). You can still type any value.</li>
<li><b>Three ways to design.</b> Structure-based, ligand-based or hybrid, chosen to match what you have.</li>
<li><b>Runs you can stop and extend.</b> Progress is saved at every step: stop a run, continue it
tomorrow, or take a 300-step run to 500 steps without starting over.</li>
<li><b>Results you can publish.</b> Twelve figures with journal-style formatting (PNG, SVG, PDF),
an interactive 3D view of how each hit sits in the pocket, and a Word report whose methods
describe what was actually run, with references.</li>
<li><b>Open and inspectable.</b> The settings of every run are saved as a plain file next to its results,
so you can repeat or share it.</li>
</ul>
<p class='note'>It is a design and prioritisation aid. Its scores are computational estimates; promising
molecules still need synthesis and testing.</p>
""",
        ),
        Section(
            "how",
            "How it works",
            "From target to ranked candidates.",
            """
<ol>
<li><b>Target.</b> A PDB ID or file is cleaned, the binding site is found from the co-crystal ligand
and a docking box is placed around it (structure-based and hybrid).</li>
<li><b>Generate.</b> A generator proposes batches of molecules. The <i>genetic</i> generator recombines
and mutates fragments (fast, runs anywhere). <i>REINVENT 4</i> is a neural model that learns from scores
(stronger, best with a GPU).</li>
<li><b>Score.</b> Each molecule gets a score from your objectives, e.g. docking energy, shape similarity to
known actives, drug-likeness and synthetic accessibility, combined by weights.</li>
<li><b>Triage.</b> Molecules are filtered (QED, SA, rule of five, PAINS and Brenk alerts), ranked on a
Pareto front, and optionally re-scored with GNINA, checked with PLIP, or tested for a synthesis route.</li>
<li><b>Review.</b> Look at hits, figures and 3D poses; write the report.</li>
</ol>
"""
            + _workflows_html(),
        ),
        Section(
            "start",
            "Quick start",
            "Your first run in a few minutes.",
            """
<ol>
<li>Open <b>Dashboard</b> and choose a workspace folder (where runs are saved).</li>
<li>Type a PDB ID such as <code>1AQ1</code> in Quick start, or open <b>Workflow</b> and choose a workflow.</li>
<li>Step through the pages. Each setting offers choices; the <b>Recommended</b> one is pre-selected,
or type your own value. The Review page lists problems that would stop a run.</li>
<li>Press <b>Run</b>. The <b>Runs</b> page shows progress, a live log, and Stop / Continue / Add steps.</li>
<li>When it is done, open <b>Results</b> for hits, figures and the 3D viewer, then <b>Report</b> for the Word file.</li>
</ol>
<p>A short test run first (for example 20 steps) tells you quickly whether tools and settings are right;
you can extend it afterwards instead of starting over.</p>
<p>From a terminal: <code>opendenovo auto 1AQ1</code> does the whole workflow with recommended settings.</p>
""",
        ),
        Section(
            "settings",
            "Best settings",
            "Recommended values and why.",
            best_settings_html()
            + """
<h3>Rules of thumb</h3>
<ul>
<li><b>Steps and batch size</b> set how many molecules are scored: steps × batch. A few hundred steps is a
good first campaign; thousands give diminishing returns unless the score is still climbing in the
<i>Score progression</i> figure.</li>
<li><b>Docking is the slow part.</b> Use a faster search mode while exploring, a more thorough one for the final hits.</li>
<li><b>Weights</b> say what matters. Equal weights are a fair start; raise the weight of an objective
that the hits neglect.</li>
<li><b>Filters</b> too strict leave nothing; too loose leave noise. If fewer than a few dozen molecules pass,
relax QED or SA slightly.</li>
<li><b>Seed.</b> Keep the same seed to repeat a run as closely as possible; change it to explore different molecules.</li>
</ul>
""",
        ),
        Section(
            "runs",
            "Runs, Stop, Continue, Extend",
            "How checkpoints work.",
            """
<p>Every step of a run is saved in its folder (<code>checkpoints/</code>). That makes three things possible:</p>
<ul>
<li><b>Stop</b> ends the run cleanly after the current step. Everything done so far is kept and the hits
found so far are exported.</li>
<li><b>Continue</b> picks up where the run stopped (or after a crash or closing the app).</li>
<li><b>Add steps</b> raises the step count of a finished run, e.g. 300 to 500, and generates only the extra
200 steps, continuing from the saved population.</li>
</ul>
<p class='note'>Continuing requires the same settings that affect the chemistry (objectives, generator,
docking). Step count, run folder, CPU workers and device can change. If something incompatible changed,
the app tells you what differs, and you can start a new run instead.</p>
<p>REINVENT 4 continues in segments from its last saved agent; this is best-effort and cannot interrupt
a segment mid-way, so Stop may take until the segment ends.</p>
""",
        ),
        Section(
            "results",
            "Reading the results",
            "Hits, figures and the 3D viewer.",
            """
<h3>Hits</h3>
<p>The table lists molecules that passed every filter, best first. Click a column to sort; select a molecule to
copy its SMILES or save its docked pose.</p>
<h3>Figures</h3>
<p>Twelve figures are available; those a run cannot support (for example docking plots in a ligand-based run)
are greyed out with the reason. Choose PNG for slides, SVG or PDF for journals (text stays editable) and
300 or 600 dpi for print.</p>
<h3>3D viewer</h3>
<p>Pick a hit to see the protein pocket, the docked molecule (indigo sticks), the co-crystal ligand as a faint orange ghost
and dashed lines for interactions. Drag to rotate, scroll to zoom. Use <i>Save image</i> for a PNG or
<i>Save interactive page</i> for an HTML file anyone can open in a browser.</p>
"""
            + _interactions_html(),
        ),
        Section(
            "limits",
            "Limitations",
            "What the scores can and cannot tell you.",
            """
<ul>
<li>A docking energy is not a binding affinity. Differences under about 1 kcal/mol are within the noise of the method.</li>
<li>The protein is rigid and water is ignored.</li>
<li>Generators can exploit the scoring function (finding molecules that score well but are unrealistic).
Check the 3D poses and the structures, not only the numbers.</li>
<li>Synthetic accessibility and retrosynthesis predictions are guides; a chemist should judge feasibility.</li>
<li>Known actives bias ligand-based and hybrid designs toward chemistry similar to them.</li>
<li>Results depend on the quality of the input structure. Check that the binding site and ligand in the PDB entry are what you intend.</li>
</ul>
""",
        ),
        Section(
            "trouble",
            "Troubleshooting",
            "Common problems.",
            """
<table class='tbl'>
<tr><th>Problem</th><th>What to do</th></tr>
<tr><td>Workflow page says docking is unavailable</td><td>Install Uni-Dock and Open Babel so that <code>unidock</code> and <code>obabel</code> run from the same environment (the Dashboard lists what was found), or choose the ligand-based workflow.</td></tr>
<tr><td>REINVENT is not offered</td><td>Install REINVENT 4 and make sure the <code>reinvent</code> command works in the same environment; the genetic generator needs nothing extra.</td></tr>
<tr><td>3D viewer says Qt WebEngine is missing</td><td>Install the full PySide6 package: <code>python -m pip install PySide6</code>.</td></tr>
<tr><td>3D viewer is blank</td><td>The graphics driver may lack WebGL. Use <i>Save interactive page</i> and open it in a browser.</td></tr>
<tr><td>Report button is disabled</td><td>Install python-docx: <code>python -m pip install python-docx</code>.</td></tr>
<tr><td>Too few hits</td><td>Relax QED or SA a little, add steps, or check that objectives are not in conflict.</td></tr>
<tr><td>Cannot continue a run</td><td>Settings that change the chemistry differ from the saved run. Start a new run or restore the old settings.</td></tr>
<tr><td>A run is marked <i>interrupted</i></td><td>The app was closed during it. Press Continue.</td></tr>
</table>
""",
        ),
        Section(
            "glossary",
            "Glossary",
            "Terms used in the app.",
            _glossary_html(),
        ),
        Section(
            "credits",
            "Credits",
            "Software this tool builds on.",
            """
<p>OpenDeNovo uses and builds on RDKit, REINVENT 4, Uni-Dock, AutoDock Vina, GNINA, PLIP, AiZynthFinder,
Meeko, Open Babel, Matplotlib and Qt (PySide6). The 3D viewer uses 3Dmol.js (BSD 3-clause licence,
David Koes and contributors), bundled with the app. Each project has its own licence and citation;
the Word report lists the references for the tools your run actually used.</p>
""",
        ),
    ]


def search(query: str) -> list[Section]:
    """Sections matching every word of ``query`` (all of them when it is empty)."""
    words = [w for w in re.split(r"\s+", query.lower().strip()) if w]
    everything = sections()
    if not words:
        return everything

    def score(sec: Section) -> int:
        title, body = sec.title.lower(), sec.text().lower() + " " + sec.blurb.lower()
        if not all(w in title or w in body for w in words):
            return 0
        return 1 + sum(10 for w in words if w in title)

    ranked = [(score(s), i, s) for i, s in enumerate(everything)]
    return [s for sc, _i, s in sorted(ranked, key=lambda t: (-t[0], t[1])) if sc]


__all__ = ["Section", "best_settings_html", "search", "sections"]
