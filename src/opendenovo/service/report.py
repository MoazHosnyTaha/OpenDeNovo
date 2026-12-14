"""A Word report of a finished run: summary, methods, results, figures, references.

Every sentence is written from the run's own files (``config.yaml``,
``campaign.json``, the hits table), so the methods describe what was really run, with
the real parameter values. Only tools the run actually used are cited.

The citations are compiled by this module; check them against the original papers
before submitting a manuscript (the report says so, too).
"""

from __future__ import annotations

import io
import platform
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import yaml
from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from rdkit import Chem, rdBase
from rdkit.Chem import Draw

from opendenovo import __version__
from opendenovo.service.figures import (
    FigureUnavailable,
    RunData,
    figure_catalogue,
    load_run_data,
    make_figure,
    render_png,
)

ACCENT = RGBColor(0x4F, 0x46, 0xE5)
MUTED = RGBColor(0x5B, 0x63, 0x73)

#: Short reference list. Keys are used by the methods text; only cited ones are printed.
REFERENCES: dict[str, str] = {
    "rdkit": "Landrum, G. RDKit: Open-source cheminformatics. https://www.rdkit.org",
    "brics": "Degen, J.; Wegscheid-Gerlach, C.; Zaliani, A.; Rarey, M. On the Art of Compiling and Using 'Drug-Like' Chemical Fragment Spaces. ChemMedChem 2008, 3, 1503-1507.",
    "reinvent4": "Loeffler, H. H.; He, J.; Tibo, A.; et al. Reinvent 4: Modern AI-driven generative molecule design. J. Cheminform. 2024, 16, 20.",
    "vina": "Trott, O.; Olson, A. J. AutoDock Vina: improving the speed and accuracy of docking with a new scoring function, efficient optimization, and multithreading. J. Comput. Chem. 2010, 31, 455-461.",
    "unidock": "Yu, Y.; Cai, C.; Wang, J.; Bo, Z.; Zhu, Z.; Zheng, H. Uni-Dock: GPU-Accelerated Docking Enables Ultralarge Virtual Screening. J. Chem. Theory Comput. 2023, 19, 3336-3345.",
    "vinardo": "Quiroga, R.; Villarreal, M. A. Vinardo: A Scoring Function Based on Autodock Vina Improves Scoring, Docking, and Virtual Screening. PLoS ONE 2016, 11, e0155183.",
    "meeko": "Meeko: preparation of small molecules for AutoDock. https://github.com/forlilab/Meeko",
    "qed": "Bickerton, G. R.; Paolini, G. V.; Besnard, J.; Muresan, S.; Hopkins, A. L. Quantifying the chemical beauty of drugs. Nat. Chem. 2012, 4, 90-98.",
    "sa": "Ertl, P.; Schuffenhauer, A. Estimation of synthetic accessibility score of drug-like molecules based on molecular complexity and fragment contributions. J. Cheminform. 2009, 1, 8.",
    "lipinski": "Lipinski, C. A.; Lombardo, F.; Dominy, B. W.; Feeney, P. J. Experimental and computational approaches to estimate solubility and permeability in drug discovery and development settings. Adv. Drug Deliv. Rev. 1997, 23, 3-25.",
    "veber": "Veber, D. F.; Johnson, S. R.; Cheng, H.-Y.; Smith, B. R.; Ward, K. W.; Kopple, K. D. Molecular properties that influence the oral bioavailability of drug candidates. J. Med. Chem. 2002, 45, 2615-2623.",
    "pains": "Baell, J. B.; Holloway, G. A. New substructure filters for removal of pan assay interference compounds (PAINS) from screening libraries and for their exclusion in bioassays. J. Med. Chem. 2010, 53, 2719-2740.",
    "brenk": "Brenk, R.; Schipani, A.; James, D.; et al. Lessons learnt from assembling screening libraries for drug discovery for neglected diseases. ChemMedChem 2008, 3, 435-444.",
    "ecfp": "Rogers, D.; Hahn, M. Extended-connectivity fingerprints. J. Chem. Inf. Model. 2010, 50, 742-754.",
    "murcko": "Bemis, G. W.; Murcko, M. A. The properties of known drugs. 1. Molecular frameworks. J. Med. Chem. 1996, 39, 2887-2893.",
    "gnina": "McNutt, A. T.; Francoeur, P.; Aggarwal, R.; et al. GNINA 1.0: molecular docking with deep learning. J. Cheminform. 2021, 13, 43.",
    "plip": "Salentin, S.; Schreiber, S.; Haupt, V. J.; Adasme, M. F.; Schroeder, M. PLIP: fully automated protein-ligand interaction profiler. Nucleic Acids Res. 2015, 43, W443-W447.",
    "aizynth": "Genheden, S.; Thakkar, A.; Chadimova, V.; Reymond, J.-L.; Engkvist, O.; Bjerrum, E. AiZynthFinder: a fast, robust and flexible open-source software for retrosynthetic planning. J. Cheminform. 2020, 12, 70.",
    "pdb": "Berman, H. M.; Westbrook, J.; Feng, Z.; et al. The Protein Data Bank. Nucleic Acids Res. 2000, 28, 235-242.",
    "matplotlib": "Hunter, J. D. Matplotlib: A 2D graphics environment. Comput. Sci. Eng. 2007, 9, 90-95.",
    "3dmol": "Rego, N.; Koes, D. 3Dmol.js: molecular visualization with WebGL. Bioinformatics 2015, 31, 1322-1324.",
}


class Citations:
    """Numbers references in the order they are first cited."""

    def __init__(self) -> None:
        self.order: list[str] = []

    def __call__(self, *keys: str) -> str:
        numbers: list[int] = []
        for key in keys:
            if key not in REFERENCES:
                raise KeyError(key)
            if key not in self.order:
                self.order.append(key)
            numbers.append(self.order.index(key) + 1)
        return "[" + ", ".join(str(n) for n in sorted(numbers)) + "]"

    def entries(self) -> list[tuple[int, str]]:
        return [(i + 1, REFERENCES[k]) for i, k in enumerate(self.order)]


@dataclass(slots=True)
class ReportOptions:
    title: str = ""
    author: str = ""
    top_hits: int = 10
    figure_ids: list[str] | None = None  # None = every figure the run supports
    dpi: int = 300
    include_interactions: bool = True
    include_config: bool = True
    notes: str = ""


@dataclass(slots=True)
class ReportParts:
    """The report as plain text, before it is laid out (also what the tests read)."""

    summary: list[str] = field(default_factory=list)
    introduction: list[str] = field(default_factory=list)
    methods: list[tuple[str, list[str]]] = field(default_factory=list)
    results: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)


# ----------------------------------------------------------------------------- helpers
def _get(data: dict[str, Any], path: str, default: Any = None) -> Any:
    node: Any = data
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return default if node is None else node


def _load_config(folder: Path) -> dict[str, Any]:
    path = folder / "config.yaml"
    if not path.is_file():
        return {}
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return {}


def _num(value: Any, digits: int = 2) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "-"


_OBJECTIVE_NAMES = {
    "raw_score": "the composite score",
    "neg_sa_score": "synthetic accessibility",
    "qed": "QED",
    "docking_affinity": "docking energy",
    "neg_docking_affinity": "docking energy",
}


def _objective_names(names: list[Any]) -> list[str]:
    seen: list[str] = []
    for name in names:
        nice = _OBJECTIVE_NAMES.get(str(name), str(name).replace("_", " "))
        if nice not in seen:
            seen.append(nice)
    return seen


def _join(items: list[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


# ----------------------------------------------------------------------- written parts
def write_parts(
    config: dict[str, Any], data: RunData, cite: Citations, n_hits: int = 10
) -> ReportParts:
    """The prose of the report, from the run's configuration and results."""
    mode = str(config.get("mode") or data.mode or "")
    generator = config.get("generator") or {}
    engine = str(generator.get("engine", ""))
    triage = config.get("triage") or {}
    summary = data.summary
    gen = summary.get("generation") or {}
    tri = summary.get("triage") or {}
    docked = data.docked()
    project = str(config.get("project_name") or data.name or "this project")
    parts = ReportParts()

    # ---- summary
    unique = gen.get("unique_molecules")
    parts.summary.append(
        f"The {_mode_name(mode)} design campaign '{project}' generated "
        f"{gen.get('total_generated', '?')} molecules, of which {unique if unique is not None else '?'} "
        f"were unique and {gen.get('unique_scaffolds', '?')} distinct Murcko scaffolds"
        f"{cite('murcko')}. {tri.get('final_passed', len(data.hits))} molecules passed all "
        f"property, alert and (where used) docking filters."
    )
    if docked:
        best = min(docked, key=lambda r: r["docking_affinity"])
        sentence = f"The best docking energy among the hits is {best['docking_affinity']:.1f} kcal/mol"
        if data.redock is not None:
            sentence += f", compared with {data.redock:.1f} kcal/mol for the re-docked co-crystal ligand"
        parts.summary.append(sentence + ".")
    if gen.get("best_score") is not None:
        parts.summary.append(
            f"The highest composite score reached was {_num(gen.get('best_score'), 3)} "
            f"(mean of the ten best: {_num(gen.get('mean_top10_score'), 3)})."
        )

    # ---- introduction
    parts.introduction.append(
        "De novo design builds new molecules for a target instead of searching a fixed "
        "library. A generator proposes molecules, a set of scoring objectives rates them, "
        "and the generator is steered toward better-rated chemistry; the best candidates "
        "are then filtered for drug-likeness, structural alerts and, optionally, "
        "re-scored with independent methods."
    )
    if mode == "sbdd":
        parts.introduction.append(
            "This campaign was structure-based: molecules were rated by docking into the "
            "binding site of the target protein."
        )
    elif mode == "lbdd":
        parts.introduction.append(
            "This campaign was ligand-based: molecules were rated by their similarity in "
            "shape and pharmacophore to known active compounds."
        )
    else:
        parts.introduction.append(
            "This campaign was hybrid: molecules were rated both by docking into the "
            "target and by similarity to known active compounds."
        )

    # ---- methods
    parts.methods = _methods(config, data, cite, mode, engine, triage)

    # ---- results
    unique_best = len({r["canonical_smiles"] for r in data.hits})
    parts.results.append(
        f"Generation produced {gen.get('total_generated', '?')} molecules with a validity "
        f"of {_pct(gen.get('validity'))}, a uniqueness of {_pct(gen.get('uniqueness'))} and an "
        f"internal diversity (mean pairwise Tanimoto distance) of {_num(gen.get('internal_diversity'), 2)}."
    )
    if tri:
        parts.results.append(
            f"{tri.get('stage1_passed', '?')} molecules passed the property and alert filters; "
            f"{tri.get('pareto_front1', '?')} lie on the first Pareto front; "
            f"{tri.get('final_passed', '?')} passed every filter. Their mean QED is "
            f"{_num(tri.get('mean_qed'))} and their mean synthetic accessibility score is "
            f"{_num(tri.get('mean_sa_score'))}."
        )
    if docked:
        energies = sorted(r["docking_affinity"] for r in docked)
        parts.results.append(
            f"Docking energies of the {len(energies)} docked hits range from {energies[0]:.1f} to "
            f"{energies[-1]:.1f} kcal/mol (median {energies[len(energies) // 2]:.1f})."
        )
    if unique_best:
        parts.results.append(
            f"The {min(n_hits, unique_best)} best-ranked molecules are listed in Table 1."
        )

    # ---- limitations
    parts.limitations = [
        "Scores are computational estimates. A docking energy is not a measured binding "
        "affinity, and rank order between molecules with similar energies is not reliable.",
        "Generated molecules are suggestions; they have not been synthesised or tested. "
        "Synthetic accessibility scores and retrosynthesis predictions are guides, not guarantees.",
        "The receptor is treated as rigid and water molecules and ions are ignored during docking.",
    ]
    if engine == "genetic_brics":
        parts.limitations.append(
            "The genetic generator recombines BRICS fragments, so it explores chemistry "
            "close to what the fragments permit; the reinforcement-learning generator "
            "explores more freely but is slower."
        )
    if not config.get("sbdd"):
        parts.limitations.append(
            "No protein structure was used, so nothing in this campaign accounts for the "
            "shape or chemistry of the binding site."
        )
    if triage.get("run_retrosynthesis") is not True:
        parts.limitations.append(
            "Retrosynthetic feasibility was not assessed in this run."
        )
    return parts


def _mode_name(mode: str) -> str:
    return {"sbdd": "structure-based", "lbdd": "ligand-based", "hybrid": "hybrid"}.get(
        mode, mode
    )


def _pct(value: Any) -> str:
    try:
        return f"{100 * float(value):.1f}%"
    except (TypeError, ValueError):
        return "-"


def _methods(
    config: dict[str, Any],
    data: RunData,
    cite: Citations,
    mode: str,
    engine: str,
    triage: dict[str, Any],
) -> list[tuple[str, list[str]]]:
    sections: list[tuple[str, list[str]]] = []
    seed = config.get("random_seed", "?")

    # Target
    sbdd = config.get("sbdd")
    if sbdd:
        pdb_id = (data.summary.get("pdb_id") or "").strip()
        target = [
            (
                f"The target structure was taken from the Protein Data Bank (entry {pdb_id}){cite('pdb')} "
                if pdb_id
                else "The target structure was supplied as a prepared receptor file "
            )
            + "and cleaned of water molecules, alternative conformations and non-protein groups "
            f"before docking; receptor files were prepared for docking with Meeko{cite('meeko')}.",
            f"The search box was centred at ({', '.join(f'{float(v):.1f}' for v in sbdd.get('box_center', []))}) Å "
            f"with edge lengths of ({', '.join(f'{float(v):.0f}' for v in sbdd.get('box_size', []))}) Å.",
        ]
        if data.cocrystal_smiles or data.redock is not None:
            target.append(
                "The co-crystallised ligand was re-docked as a control"
                + (
                    f" and scored {data.redock:.1f} kcal/mol"
                    if data.redock is not None
                    else ""
                )
                + "; this value is the reference against which the designed molecules are compared."
            )
        sections.append(("Target preparation", target))
    lbdd = config.get("lbdd")
    if lbdd:
        shape = lbdd.get("shape_engine", "")
        refs = (
            f"{len(data.actives)} known active compounds"
            if data.actives
            else "known active compounds"
        )
        text = f"Ligand-based objectives used {refs} as references. "
        if shape == "rdkit_shape":
            text += (
                f"Shape overlap was computed with the RDKit shape tools{cite('rdkit')}."
            )
        else:
            text += f"Shape overlap was computed with {shape}."
        if lbdd.get("use_pharmacophore", True):
            text += " Pharmacophore similarity was included."
        sections.append(("Known actives", [text]))

    # Generation
    generator = config.get("generator") or {}
    steps, batch = generator.get("n_steps"), generator.get("batch_size")
    if engine == "reinvent4":
        gen_text = (
            f"Molecules were generated with REINVENT 4{cite('reinvent4')}, a recurrent "
            f"generative model refined by reinforcement learning. The agent was trained for "
            f"{steps} steps with {batch} molecules per step "
            f"(learning rate {generator.get('learning_rate')}), "
            f"in '{generator.get('generation_mode', 'denovo')}' mode."
        )
    else:
        gen_text = (
            f"Molecules were generated with a genetic algorithm that recombines and mutates "
            f"fragments obtained by the BRICS rules{cite('brics')} using RDKit{cite('rdkit')}. "
            f"The population evolved for {steps} generations with {batch} molecules per "
            f"generation (mutation rate {generator.get('mutation_rate')})."
        )
    gen_text2 = (
        f"The random seed was {seed}. Molecules were standardised and checked for validity "
        f"with RDKit{'' if engine != 'reinvent4' else cite('rdkit')}; duplicates were counted once."
    )
    sections.append(("Molecule generation", [gen_text, gen_text2]))

    # Scoring
    components = config.get("scoring") or []
    if components:
        names = [
            f"{c.get('name')} (weight {float(c.get('weight', 1)):g})"
            for c in components
        ]
        text = (
            f"Each molecule was rated by combining {len(components)} objectives "
            f"({_join(names)}) as a {str(config.get('aggregation', 'weighted_sum')).replace('_', ' ')}. "
            "Each objective was scaled to the range 0 to 1 before combining."
        )
        extra: list[str] = []
        used = {str(c.get("name")) for c in components}
        if "qed" in used:
            extra.append(
                f"QED is the quantitative estimate of drug-likeness{cite('qed')}."
            )
        if "sa_score" in used or "sa" in used:
            extra.append(
                f"Synthetic accessibility was estimated with the SA score{cite('sa')} (1 = easy, 10 = hard)."
            )
        sections.append(("Scoring", [text, *extra]))

    # Docking
    if sbdd:
        engine_name = {
            "unidock": f"Uni-Dock{cite('unidock')}",
            "gnina": f"GNINA{cite('gnina')}",
        }.get(str(sbdd.get("docking_engine")), str(sbdd.get("docking_engine")))
        function = str(sbdd.get("scoring_function", "vina"))
        function_cite = {"vina": cite("vina"), "vinardo": cite("vinardo")}.get(
            function, ""
        )
        sections.append(
            (
                "Docking",
                [
                    f"Molecules were docked with {engine_name} using the {function} scoring "
                    f"function{function_cite}, the '{sbdd.get('search_mode')}' search mode, "
                    f"exhaustiveness {sbdd.get('exhaustiveness')} and up to {sbdd.get('num_modes')} "
                    "poses per molecule. The best pose of each molecule was kept; "
                    "energies are in kcal/mol, more negative meaning a better predicted fit."
                ],
            )
        )

    # Triage
    filters = [
        f"QED of at least {triage.get('min_qed')}",
        f"SA score of at most {triage.get('max_sa_score')}",
        f"at most {triage.get('lipinski_max_violations')} "
        f"violation{'' if triage.get('lipinski_max_violations') == 1 else 's'} "
        f"of the rule of five{cite('lipinski')}",
    ]
    if triage.get("veber_compliant"):
        filters.append(
            f"Veber's criteria for rotatable bonds and polar surface area{cite('veber')}"
        )
    alerts = [
        label
        for label, key, ref in (
            ("PAINS", "filter_pains", "pains"),
            ("Brenk", "filter_brenk", "brenk"),
        )
        if triage.get(key)
    ]
    text = f"The generated molecules were filtered to keep those with {_join(filters)}."
    if alerts:
        text += (
            " Molecules matching "
            + _join(
                [
                    f"{a} alerts{cite(k)}"
                    for a, k in (("PAINS", "pains"), ("Brenk", "brenk"))
                    if a in alerts
                ]
            )
            + " were removed."
        )
    text += (
        " The remaining molecules were ranked by Pareto dominance over "
        f"{_join(_objective_names(triage.get('pareto_objectives', []))) or 'the configured objectives'}."
    )
    second: list[str] = []
    if triage.get("run_gnina"):
        second.append(
            f"The best {triage.get('top_k_rescore')} molecules were re-scored with GNINA{cite('gnina')} "
            f"({triage.get('gnina_mode')} mode, minimum CNN score {triage.get('gnina_min_cnn_score')})."
        )
    if triage.get("run_plip"):
        second.append(f"Protein-ligand contacts were profiled with PLIP{cite('plip')}.")
    if triage.get("run_retrosynthesis"):
        second.append(
            f"Retrosynthetic routes were searched with AiZynthFinder{cite('aizynth')} "
            f"(up to {triage.get('aizynth_max_steps')} steps) for the best "
            f"{triage.get('top_k_retrosynthesis')} molecules."
        )
    sections.append(("Filtering and ranking", [text, *second]))

    # Analysis
    analysis = [
        f"Chemical similarity used Morgan fingerprints{cite('ecfp')} and the Tanimoto coefficient. "
        f"Figures were drawn with Matplotlib{cite('matplotlib')}."
    ]
    if data.docked() and sbdd:
        analysis.append(
            "Protein-ligand interactions in the top poses were detected geometrically: hydrogen "
            "bonds (donor-acceptor heavy-atom distance up to 3.5 Å), hydrophobic contacts (carbon "
            "pairs up to 4.0 Å), π-stacking (ring centroids up to 5.5 Å, parallel or T-shaped) and "
            "salt bridges (charged groups up to 4.0 Å). Structures were viewed with "
            f"3Dmol.js{cite('3dmol')}."
        )
    sections.append(("Analysis", analysis))
    return sections


# ------------------------------------------------------------------------ docx layout
def _shade(cell: Any, hex_fill: str) -> None:
    props = cell._tc.get_or_add_tcPr()
    shading = OxmlElement("w:shd")
    shading.set(qn("w:val"), "clear")
    shading.set(qn("w:color"), "auto")
    shading.set(qn("w:fill"), hex_fill)
    props.append(shading)


def _page_number(paragraph: Any) -> None:
    run = paragraph.add_run()
    for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
        if kind:
            element = OxmlElement("w:fldChar")
            element.set(qn("w:fldCharType"), kind)
        else:
            element = OxmlElement("w:instrText")
            element.set(qn("xml:space"), "preserve")
            element.text = text
        run._r.append(element)


def _style(doc: Any) -> None:
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.15
    for name, size in (("Heading 1", 16), ("Heading 2", 13), ("Heading 3", 11.5)):
        style = doc.styles[name]
        style.font.name = "Calibri"
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = ACCENT
        style.paragraph_format.space_before = Pt(14 if name == "Heading 1" else 10)
        style.paragraph_format.keep_with_next = True


def _paragraphs(doc: Any, texts: list[str]) -> None:
    for text in texts:
        doc.add_paragraph(text)


def _caption(doc: Any, label: str, number: int, text: str) -> None:
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.space_after = Pt(10)
    head = paragraph.add_run(f"{label} {number}. ")
    head.bold = True
    head.font.size = Pt(9.5)
    body = paragraph.add_run(text)
    body.font.size = Pt(9.5)
    body.font.color.rgb = MUTED


def _structure_png(smiles: str) -> bytes | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    image = Draw.MolToImage(mol, size=(360, 260))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _hits_table(doc: Any, rows: list[dict[str, Any]]) -> None:
    headers = ["#", "Structure", "Score", "Docking (kcal/mol)", "QED", "SA", "MW"]
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for cell, text in zip(table.rows[0].cells, headers, strict=True):
        cell.text = ""
        run = cell.paragraphs[0].add_run(text)
        run.bold = True
        run.font.size = Pt(9)
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        _shade(cell, "4F46E5")
    for rank, row in enumerate(rows, 1):
        cells = table.add_row().cells
        values = [
            str(rank),
            None,
            _num(row.get("raw_score"), 3),
            _num(row.get("docking_affinity"), 1)
            if row.get("docking_affinity") is not None
            else "-",
            _num(row.get("qed")),
            _num(row.get("sa_score")),
            _num(row.get("mw"), 0),
        ]
        for cell, value in zip(cells, values, strict=True):
            cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
            if value is not None:
                cell.text = value
                for run in cell.paragraphs[0].runs:
                    run.font.size = Pt(9)
        png = _structure_png(row["canonical_smiles"])
        if png:
            cells[1].paragraphs[0].add_run().add_picture(
                io.BytesIO(png), width=Inches(1.45)
            )
    table.autofit = False
    widths = [0.4, 1.75, 0.8, 1.0, 0.6, 0.6, 0.65]
    for column, width in zip(table.columns, widths, strict=True):
        column.width = Inches(width)
    for row in table.rows:
        for cell, width in zip(row.cells, widths, strict=True):
            cell.width = Inches(width)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER


def _interactions_for(
    data: RunData, rows: list[dict[str, Any]]
) -> list[tuple[int, str, list[Any]]]:
    """(rank, smiles, interactions) of the best poses that exist on disk."""
    from opendenovo.interactions import analyze_pose, read_protein
    from opendenovo.poses import pose_to_mol
    from opendenovo.scoring.sbdd import find_pose
    from opendenovo.service.viewer import find_receptor

    receptor = find_receptor(data.folder)
    if receptor is None:
        return []
    atoms = read_protein(receptor)
    found: list[tuple[int, str, list[Any]]] = []
    for rank, row in enumerate(rows, 1):
        pose = find_pose(data.folder / "docked_poses", row["canonical_smiles"])
        mol = pose_to_mol(pose, row["canonical_smiles"]) if pose else None
        if mol is not None:
            found.append((rank, row["canonical_smiles"], analyze_pose(mol, atoms)))
    return found


def _version_rows() -> list[tuple[str, str]]:
    rows = [
        ("OpenDeNovo", __version__),
        ("Python", platform.python_version()),
        ("RDKit", rdBase.rdkitVersion),
        ("Platform", f"{platform.system()} {platform.release()}"),
    ]
    for name in ("numpy", "matplotlib", "scipy", "docx"):
        try:
            module = __import__(name)
            rows.append(
                (
                    "python-docx" if name == "docx" else name,
                    str(getattr(module, "__version__", "?")),
                )
            )
        except ImportError:
            continue
    return rows


def build_report(
    folder: str | Path,
    out_path: str | Path,
    options: ReportOptions | None = None,
    progress: Callable[[str], None] | None = None,
) -> Path:
    """Write the Word report of the run in ``folder`` to ``out_path``."""
    opts = options or ReportOptions()
    folder = Path(folder)
    say = progress or (lambda _msg: None)
    data = load_run_data(folder)
    if not data.summary and not data.hits and not data.molecules:
        raise FileNotFoundError(f"No results found in {folder}")
    config = _load_config(folder)
    cite = Citations()
    project = str(config.get("project_name") or data.name or folder.name)
    title = opts.title or f"De novo design report: {project}"

    say("Writing text")
    parts = write_parts(config, data, cite, opts.top_hits)
    doc = Document()
    _style(doc)
    section = doc.sections[0]
    section.left_margin = section.right_margin = Inches(1.0)
    section.top_margin = section.bottom_margin = Inches(0.9)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer.add_run(f"{project} · OpenDeNovo {__version__} · page ")
    _page_number(footer)
    doc.core_properties.title = title
    doc.core_properties.author = opts.author or "OpenDeNovo"
    doc.core_properties.subject = "De novo molecular design"

    # Title block
    heading = doc.add_paragraph()
    run = heading.add_run(title)
    run.bold = True
    run.font.size = Pt(24)
    run.font.color.rgb = ACCENT
    byline = doc.add_paragraph()
    pieces = [
        f"{_mode_name(str(config.get('mode', data.mode)))} campaign",
        date.today().isoformat(),
    ]
    if opts.author:
        pieces.insert(0, opts.author)
    meta = byline.add_run(" · ".join(pieces))
    meta.font.color.rgb = MUTED

    doc.add_heading("Summary", 1)
    _paragraphs(doc, parts.summary)
    if opts.notes.strip():
        doc.add_paragraph(opts.notes.strip())

    doc.add_heading("1. Introduction", 1)
    _paragraphs(doc, parts.introduction)

    doc.add_heading("2. Methods", 1)
    for number, (name, paragraphs) in enumerate(parts.methods, 1):
        doc.add_heading(f"2.{number} {name}", 2)
        _paragraphs(doc, paragraphs)

    doc.add_heading("3. Results", 1)
    _paragraphs(doc, parts.results)
    hits = [r for r in data.hits if r.get("passed_all")] or data.hits
    seen: set[str] = set()
    top: list[dict[str, Any]] = []
    for row in hits:
        if row["canonical_smiles"] not in seen:
            seen.add(row["canonical_smiles"])
            top.append(row)
        if len(top) >= opts.top_hits:
            break
    if top:
        say("Adding hits table")
        doc.add_heading("3.1 Top-ranked molecules", 2)
        _hits_table(doc, top)
        _caption(
            doc,
            "Table",
            1,
            "Best-ranked molecules after filtering. Score is the composite objective (0-1, higher is better); "
            "docking energies are in kcal/mol (more negative is better); QED 0-1 (higher is more drug-like); "
            "SA is the synthetic accessibility score (1 easy to 10 hard); MW in Da.",
        )

    if opts.include_interactions and top and config.get("sbdd"):
        say("Analysing interactions")
        listing = _interactions_for(data, top[:3])
        if listing:
            doc.add_heading("3.2 Binding-site interactions of the best poses", 2)
            from opendenovo.interactions import KIND_LABELS

            table = doc.add_table(rows=1, cols=4)
            table.style = "Table Grid"
            for cell, text in zip(
                table.rows[0].cells,
                ["Molecule", "Residue", "Interaction", "Distance (Å)"],
                strict=True,
            ):
                cell.text = ""
                r = cell.paragraphs[0].add_run(text)
                r.bold = True
                r.font.size = Pt(9)
            for rank, _smiles, interactions in listing:
                for item in interactions:
                    cells = table.add_row().cells
                    for cell, text in zip(
                        cells,
                        [
                            f"#{rank}",
                            item.residue,
                            KIND_LABELS[item.kind],
                            f"{item.distance:.1f}",
                        ],
                        strict=True,
                    ):
                        cell.text = text
                        for r in cell.paragraphs[0].runs:
                            r.font.size = Pt(9)
            _caption(
                doc,
                "Table",
                2,
                "Interactions found geometrically between the three best-ranked molecules and the protein "
                "(distance cut-offs in Methods). They are descriptive and not an energy decomposition.",
            )

    # Figures
    catalogue = {spec.id: (spec, why) for spec, why in figure_catalogue(data)}
    wanted = (
        opts.figure_ids
        if opts.figure_ids is not None
        else [i for i, (_, w) in catalogue.items() if w is None]
    )
    figure_number = 0
    first = True
    for figure_id in wanted:
        spec_why = catalogue.get(figure_id)
        if spec_why is None or spec_why[1] is not None:
            continue
        spec = spec_why[0]
        say(f"Drawing {spec.title}")
        try:
            fig = make_figure(figure_id, data)
        except FigureUnavailable:
            continue
        if first:
            doc.add_heading("3.3 Figures", 2)
            first = False
        figure_number += 1
        width = min(fig.get_size_inches()[0], 6.4)
        doc.add_picture(io.BytesIO(render_png(fig, dpi=opts.dpi)), width=Inches(width))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        _caption(doc, "Figure", figure_number, f"{spec.title}. {spec.caption}")

    doc.add_heading("4. Limitations", 1)
    for text in parts.limitations:
        doc.add_paragraph(text, style="List Bullet")

    doc.add_heading("5. Reproducibility", 1)
    doc.add_paragraph(
        f"Random seed {config.get('random_seed', '?')}. The complete configuration is in the "
        f"appendix and in {folder / 'config.yaml'}; running it with the same inputs and versions "
        "repeats the campaign (docking and GPU kernels can differ slightly between machines)."
    )
    table = doc.add_table(rows=0, cols=2)
    table.style = "Table Grid"
    for name, version in _version_rows():
        cells = table.add_row().cells
        cells[0].text, cells[1].text = name, version
        for cell in cells:
            for r in cell.paragraphs[0].runs:
                r.font.size = Pt(9)

    doc.add_heading("References", 1)
    for number, text in cite.entries():
        paragraph = doc.add_paragraph(f"[{number}] {text}")
        paragraph.paragraph_format.left_indent = Inches(0.3)
        paragraph.paragraph_format.first_line_indent = Inches(-0.3)
        paragraph.paragraph_format.space_after = Pt(3)
        for r in paragraph.runs:
            r.font.size = Pt(9.5)
    note = doc.add_paragraph(
        "Reference details are compiled automatically. Please check them against the original "
        "publications before submitting a manuscript."
    )
    note.runs[0].italic = True
    note.runs[0].font.size = Pt(9)
    note.runs[0].font.color.rgb = MUTED

    if opts.include_config and config:
        doc.add_page_break()
        doc.add_heading("Appendix: configuration", 1)
        block = doc.add_paragraph()
        code = block.add_run(
            yaml.safe_dump(config, sort_keys=False, default_flow_style=False)
        )
        code.font.name = "Consolas"
        code.font.size = Pt(8)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    say("Saving")
    doc.save(str(out))
    return out


__all__ = [
    "REFERENCES",
    "Citations",
    "ReportOptions",
    "ReportParts",
    "build_report",
    "write_parts",
]
