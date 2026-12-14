"""Publication-style figures of a finished run (UI-free; matplotlib ``Figure`` objects).

Every figure is built from the files a run leaves behind (``generated_molecules.csv``,
``triage/triaged_hits.csv``, ``campaign.json``, the known actives of the config), so
figures can be made for any finished or stopped run, also from an earlier session.

Typical use::

    data = load_run_data(folder)
    for spec, why_not in figure_catalogue(data):
        ...
    fig = make_figure("score_progression", data)
    save_figure(fig, "fig1.png", dpi=600)
"""

from __future__ import annotations

import csv
import io
import json
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import (
    QED,
    Crippen,
    Descriptors,
    Draw,
    Lipinski,
    rdFingerprintGenerator,
    rdMolDescriptors,
)

from opendenovo.service.results import _find_molecules_csv, load_hits

#: Okabe–Ito colour-blind-safe palette.
BLUE, ORANGE, GREEN, PINK, GOLD, SKY, VERMILION, GREY = (
    "#0072B2",
    "#E69F00",
    "#009E73",
    "#CC79A7",
    "#F0A800",
    "#56B4E9",
    "#D55E00",
    "#6b7280",
)

_STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "legend.frameon": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "svg.fonttype": "none",  # Editable text in vector files.
    "pdf.fonttype": 42,
}

SINGLE = 3.4  # inches: one journal column
DOUBLE = 7.0  # two columns
TOP_POSES = 30  # hits whose poses feed the interaction figure
MAX_RESIDUES = 20


class FigureUnavailable(Exception):
    """The run does not have the data this figure needs."""


@dataclass(slots=True)
class FigureSpec:
    id: str
    title: str
    caption: str


@dataclass(slots=True)
class RunData:
    """What the figures read, loaded once."""

    folder: Path
    name: str = ""
    mode: str = ""
    molecules: list[dict[str, Any]] = field(default_factory=list)
    hits: list[dict[str, Any]] = field(default_factory=list)
    actives: list[str] = field(default_factory=list)
    redock: float | None = None
    cocrystal_smiles: str | None = None
    summary: dict[str, Any] = field(default_factory=dict)

    def docked(self) -> list[dict[str, Any]]:
        return [r for r in self.hits if r.get("docking_affinity") is not None]


# --------------------------------------------------------------------------- loading
_REDOCK = re.compile(r"re-?dock[^()]*\((-?\d+(?:\.\d+)?)\s*kcal", re.I)


def _read_actives(path: Path) -> list[str]:
    smiles: list[str] = []
    try:
        if path.suffix.lower() == ".sdf":
            with rdBase.BlockLogs():
                for mol in Chem.SDMolSupplier(str(path)):
                    if mol is not None:
                        smiles.append(Chem.MolToSmiles(mol))
        else:
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#"):
                    smiles.append(line.split()[0])
    except OSError:
        return []
    return smiles


def load_run_data(path: str | Path) -> RunData:
    """Read a run folder (the output directory of a run or campaign)."""
    folder = Path(path)
    data = RunData(folder=folder, name=folder.name)

    manifest = folder / "campaign.json"
    if manifest.is_file():
        try:
            data.summary = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data.summary = {}
    request = data.summary.get("request") or {}
    data.name = request.get("project_name") or data.summary.get("pdb_id") or folder.name
    for decision in data.summary.get("decisions", []):
        found = _REDOCK.search(str(decision.get("reason", "")))
        if found:
            data.redock = float(found.group(1))
    target = data.summary.get("target") or {}
    data.cocrystal_smiles = target.get("reference_smiles")

    config: dict[str, Any] = {}
    config_path = folder / "config.yaml"
    if config_path.is_file():
        try:
            config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError):
            config = {}
    data.mode = str(config.get("mode") or request.get("mode") or "")
    ref = (config.get("lbdd") or {}).get("reference_ligands_path")
    if ref:
        for candidate in (Path(ref), folder / ref):
            if candidate.is_file():
                data.actives = _read_actives(candidate)
                break

    mol_csv = _find_molecules_csv(folder)
    if mol_csv is not None:
        with mol_csv.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                try:
                    data.molecules.append(
                        {
                            "step": int(float(row["step"])),
                            "score": float(row["raw_score"]),
                            "smiles": row.get("canonical_smiles")
                            or row.get("smiles", ""),
                            "scaffold": row.get("scaffold", ""),
                        }
                    )
                except (KeyError, TypeError, ValueError):
                    continue
    try:
        data.hits = load_hits(folder, only_passed=False)["rows"]
    except FileNotFoundError:
        data.hits = []
    return data


# ------------------------------------------------------------------------- helpers
def _props(smiles: str) -> dict[str, float] | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return {
        "mw": Descriptors.MolWt(mol),
        "logp": Crippen.MolLogP(mol),
        "tpsa": rdMolDescriptors.CalcTPSA(mol),
        "hbd": float(Lipinski.NumHDonors(mol)),
        "hba": float(Lipinski.NumHAcceptors(mol)),
        "qed": float(QED.qed(mol)),
    }


def _fingerprints(smiles: list[str]) -> tuple[list[Any], list[int]]:
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps, kept = [], []
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            fps.append(gen.GetFingerprint(mol))
            kept.append(i)
    return fps, kept


def _need(condition: bool, reason: str) -> None:
    if not condition:
        raise FigureUnavailable(reason)


def _panel(ax: Any, letter: str) -> None:
    ax.text(-0.14, 1.06, letter, transform=ax.transAxes, fontsize=10, fontweight="bold")


def _unique_best(data: RunData) -> list[dict[str, Any]]:
    best: dict[str, dict[str, Any]] = {}
    for row in data.molecules:
        smi = row["smiles"]
        if smi and (smi not in best or row["score"] > best[smi]["score"]):
            best[smi] = row
    return list(best.values())


# ------------------------------------------------------------------------- figures
def _score_progression(data: RunData) -> Figure:
    _need(bool(data.molecules), "no generated molecules")
    by_step: dict[int, list[float]] = {}
    for row in data.molecules:
        by_step.setdefault(row["step"], []).append(row["score"])
    steps = sorted(by_step)
    _need(len(steps) >= 2, "needs at least two generation steps")
    best = np.array([max(by_step[s]) for s in steps])
    mean = np.array([np.mean(by_step[s]) for s in steps])
    lo = np.array([np.percentile(by_step[s], 25) for s in steps])
    hi = np.array([np.percentile(by_step[s], 75) for s in steps])
    fig = Figure(figsize=(SINGLE * 1.35, SINGLE))
    ax = fig.add_subplot(111)
    ax.fill_between(
        steps, lo, hi, color=BLUE, alpha=0.18, lw=0, label="Interquartile range"
    )
    ax.plot(steps, mean, color=BLUE, lw=1.4, label="Mean")
    ax.plot(
        steps, np.maximum.accumulate(best), color=VERMILION, lw=1.4, label="Best so far"
    )
    ax.set_xlabel("Generation step")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel("Score (0–1)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def _score_distribution(data: RunData) -> Figure:
    unique = _unique_best(data)
    _need(len(unique) >= 5, "needs generated molecules")
    scores = np.array([r["score"] for r in unique])
    fig = Figure(figsize=(SINGLE * 1.35, SINGLE))
    ax = fig.add_subplot(111)
    bins = np.linspace(scores.min(), scores.max(), 31) if np.ptp(scores) > 0 else 10
    ax.hist(
        scores,
        bins=bins,
        color=SKY,
        edgecolor="white",
        lw=0.4,
        label="All unique molecules",
    )
    passed = {r["canonical_smiles"] for r in data.hits if r.get("passed_all")}
    hit_scores = [r["score"] for r in unique if r["smiles"] in passed]
    if hit_scores:
        ax.hist(
            hit_scores,
            bins=bins,
            color=VERMILION,
            edgecolor="white",
            lw=0.4,
            label="Final hits",
        )
    ax.set_xlabel("Score (0–1)")
    ax.set_ylabel("Molecules")
    ax.legend()
    fig.tight_layout()
    return fig


def _docking_distribution(data: RunData) -> Figure:
    docked = data.docked()
    _need(len(docked) >= 5, "no docking energies (docking was not part of this run)")
    energy = np.array([r["docking_affinity"] for r in docked], dtype=float)
    fig = Figure(figsize=(SINGLE * 1.35, SINGLE))
    ax = fig.add_subplot(111)
    ax.hist(energy, bins=30, color=BLUE, edgecolor="white", lw=0.4)
    if data.redock is not None:
        ax.axvline(data.redock, color=VERMILION, ls="--", lw=1.2)
        ax.text(
            data.redock,
            ax.get_ylim()[1] * 0.97,
            " co-crystal\n re-dock",
            color=VERMILION,
            fontsize=7,
            va="top",
            ha="left",
        )
    ax.set_xlabel("Docking energy (kcal/mol); more negative is better")
    ax.set_ylabel("Molecules")
    fig.tight_layout()
    return fig


_PROPERTY_PANELS = (
    ("mw", "Molecular weight (Da)"),
    ("logp", "logP"),
    ("tpsa", "TPSA (Å²)"),
    ("hbd", "H-bond donors"),
    ("hba", "H-bond acceptors"),
    ("qed", "QED"),
)


def _property_distributions(data: RunData) -> Figure:
    passed = [r for r in data.hits if r.get("passed_all")] or data.hits
    _need(len(passed) >= 5, "no triaged molecules")
    actives = [p for s in data.actives if (p := _props(s)) is not None]
    fig = Figure(figsize=(DOUBLE, DOUBLE * 0.62))
    for i, (key, title) in enumerate(_PROPERTY_PANELS):
        ax = fig.add_subplot(2, 3, i + 1)
        values = np.array(
            [r[key] for r in passed if r.get(key) is not None], dtype=float
        )
        if values.size == 0:
            ax.set_visible(False)
            continue
        pool = [values] + ([np.array([a[key] for a in actives])] if actives else [])
        edges = np.histogram_bin_edges(np.concatenate(pool), bins=18)
        ax.hist(
            values,
            bins=edges,
            density=True,
            color=BLUE,
            alpha=0.75,
            lw=0,
            label="Designed hits",
        )
        if actives:
            ax.hist(
                [a[key] for a in actives],
                bins=edges,
                density=True,
                histtype="step",
                color=VERMILION,
                lw=1.4,
                label="Known actives",
            )
        ax.set_xlabel(title)
        ax.set_yticks([])
        if i == 0:
            ax.legend()
        _panel(ax, "abcdef"[i])
    fig.tight_layout()
    return fig


def _chemical_space(data: RunData) -> Figure:
    from sklearn.decomposition import PCA

    rows = [r for r in data.hits if r.get("passed_all")] or data.hits
    _need(len(rows) >= 10, "needs at least 10 triaged molecules")
    rows = rows[:2000]
    smiles = [r["canonical_smiles"] for r in rows] + list(data.actives)
    fps, kept = _fingerprints(smiles)
    _need(len(fps) >= 10, "molecules could not be read")
    matrix = np.zeros((len(fps), 2048), dtype=np.float32)
    for i, fp in enumerate(fps):
        arr = np.zeros((2048,), dtype=np.int8)
        DataStructs.ConvertToNumpyArray(fp, arr)
        matrix[i] = arr
    pca = PCA(n_components=2, random_state=0)
    xy = pca.fit_transform(matrix)
    n_hits = sum(1 for k in kept if k < len(rows))
    fig = Figure(figsize=(SINGLE * 1.5, SINGLE * 1.25))
    ax = fig.add_subplot(111)
    scores = np.array(
        [rows[k]["raw_score"] for k in kept if k < len(rows)], dtype=float
    )
    pts = ax.scatter(
        xy[:n_hits, 0], xy[:n_hits, 1], c=scores, cmap="viridis", s=9, lw=0, alpha=0.85
    )
    if len(kept) > n_hits:
        ax.scatter(
            xy[n_hits:, 0],
            xy[n_hits:, 1],
            marker="*",
            s=90,
            c=VERMILION,
            edgecolor="black",
            lw=0.5,
            label="Known actives",
            zorder=3,
        )
        ax.legend(loc="best")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.0f}% of variance)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.0f}% of variance)")
    fig.colorbar(pts, ax=ax, label="Score", fraction=0.046, pad=0.03)
    fig.tight_layout()
    return fig


def _similarity(data: RunData) -> Figure:
    _need(bool(data.actives), "no known actives to compare with")
    rows = [r for r in data.hits if r.get("passed_all")] or data.hits
    _need(len(rows) >= 5, "no triaged molecules")
    hit_fps, _ = _fingerprints([r["canonical_smiles"] for r in rows])
    act_fps, _ = _fingerprints(data.actives)
    _need(bool(hit_fps) and bool(act_fps), "molecules could not be read")
    best = np.array(
        [max(DataStructs.BulkTanimotoSimilarity(fp, act_fps)) for fp in hit_fps]
    )
    fig = Figure(figsize=(SINGLE * 1.35, SINGLE))
    ax = fig.add_subplot(111)
    ax.hist(best, bins=np.linspace(0, 1, 26), color=GREEN, edgecolor="white", lw=0.4)
    ax.axvline(float(np.median(best)), color="black", ls="--", lw=1)
    ax.text(
        float(np.median(best)),
        ax.get_ylim()[1] * 0.97,
        f" median {np.median(best):.2f}",
        va="top",
        fontsize=7,
    )
    ax.set_xlabel("Highest Tanimoto similarity to a known active (Morgan, r = 2)")
    ax.set_ylabel("Designed molecules")
    fig.tight_layout()
    return fig


def _scaffold_diversity(data: RunData) -> Figure:
    rows = [r for r in data.hits if r.get("passed_all")] or data.hits
    _need(len(rows) >= 5, "no triaged molecules")
    counts = Counter(r["scaffold"] for r in rows if r.get("scaffold"))
    top = counts.most_common(15)
    fig = Figure(figsize=(DOUBLE, SINGLE))
    ax = fig.add_subplot(121)
    ax.bar(range(1, len(top) + 1), [c for _, c in top], color=BLUE)
    total = sum(counts.values())
    ax2 = ax.twinx()
    ax2.plot(
        range(1, len(top) + 1),
        np.cumsum([c for _, c in top]) / total * 100,
        color=VERMILION,
        marker="o",
        ms=3,
        lw=1.2,
    )
    ax2.set_ylabel("Cumulative share (%)", color=VERMILION)
    ax2.spines["right"].set_visible(True)
    ax2.set_ylim(0, 100)
    ax.set_xlabel("Scaffold rank")
    ax.set_ylabel("Hits")
    ax.set_title(f"{len(counts)} scaffolds among {total} hits", fontsize=8)
    _panel(ax, "a")
    ax_b = fig.add_subplot(122)
    seen: set[str] = set()
    steps = sorted({r["step"] for r in data.molecules})
    cumulative = []
    for s in steps:
        seen.update(
            r["scaffold"] for r in data.molecules if r["step"] == s and r["scaffold"]
        )
        cumulative.append(len(seen))
    if len(steps) >= 2:
        ax_b.plot(steps, cumulative, color=GREEN, lw=1.4)
    ax_b.set_xlabel("Generation step")
    ax_b.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax_b.set_ylabel("Distinct scaffolds found")
    _panel(ax_b, "b")
    fig.tight_layout()
    return fig


def _pareto(data: RunData) -> Figure:
    rows = [r for r in data.hits if r.get("passed_stage1") and r.get("qed") is not None]
    _need(len(rows) >= 5, "no molecules passed the property filters")
    qed = np.array([r["qed"] for r in rows])
    sa = np.array([r["sa_score"] for r in rows])
    front = np.array([r.get("pareto_rank") == 1 for r in rows])
    fig = Figure(figsize=(SINGLE * 1.35, SINGLE * 1.1))
    ax = fig.add_subplot(111)
    ax.scatter(
        qed[~front], sa[~front], s=9, c=SKY, lw=0, alpha=0.8, label="Other molecules"
    )
    if front.any():
        ax.scatter(
            qed[front],
            sa[front],
            s=22,
            c=VERMILION,
            edgecolor="black",
            lw=0.4,
            label="Pareto front",
            zorder=3,
        )
    ax.set_xlabel("QED (higher is better)")
    ax.set_ylabel("Synthetic accessibility (lower is easier)")
    ax.invert_yaxis()
    ax.legend()
    fig.tight_layout()
    return fig


def _funnel(data: RunData) -> Figure:
    _need(bool(data.molecules) or bool(data.hits), "no results")
    stages: list[tuple[str, int]] = []
    if data.molecules:
        stages.append(("Generated", len(data.molecules)))
        stages.append(
            (
                "Unique molecules",
                len({r["smiles"] for r in data.molecules if r["smiles"]}),
            )
        )
    if data.hits:
        stages.append(
            (
                "Passed property filters",
                sum(1 for r in data.hits if r.get("passed_stage1")),
            )
        )
        for key, name in (
            ("passed_gnina", "GNINA rescoring"),
            ("passed_plip", "Key interactions (PLIP)"),
            ("passed_retro", "Retrosynthesis"),
        ):
            if any(r.get(key) is not None for r in data.hits):
                stages.append((name, sum(1 for r in data.hits if r.get(key))))
        stages.append(("Final hits", sum(1 for r in data.hits if r.get("passed_all"))))
    fig = Figure(figsize=(SINGLE * 1.6, SINGLE * 0.5 + 0.32 * len(stages)))
    ax = fig.add_subplot(111)
    counts = [c for _, c in stages]
    colours = [BLUE] * (len(stages) - 1) + [VERMILION]
    ys = np.arange(len(stages))[::-1]
    ax.barh(ys, counts, color=colours, height=0.65)
    top = max(counts) or 1
    for y, (_, c) in zip(ys, stages, strict=True):
        ax.text(c + top * 0.01, y, f"{c:,}", va="center", fontsize=7)
    ax.set_yticks(ys, [n for n, _ in stages])
    ax.set_xlabel("Molecules")
    ax.set_xlim(0, top * 1.15)
    fig.tight_layout()
    return fig


def _top_grid(data: RunData) -> Figure:
    rows = [r for r in data.hits if r.get("passed_all")] or data.hits
    _need(len(rows) >= 1, "no triaged molecules")
    rows = rows[:12]
    mols, legends = [], []
    for i, r in enumerate(rows, 1):
        mol = Chem.MolFromSmiles(r["canonical_smiles"])
        if mol is None:
            continue
        mols.append(mol)
        label = f"{i}. score {r['raw_score']:.2f}"
        if r.get("docking_affinity") is not None:
            label += f", {r['docking_affinity']:.1f} kcal/mol"
        legends.append(label)
    _need(bool(mols), "molecules could not be read")
    options = Draw.MolDrawOptions()
    options.legendFontSize = 24
    image = Draw.MolsToGridImage(
        mols,
        molsPerRow=4,
        subImgSize=(360, 300),
        legends=legends,
        drawOptions=options,
    )
    fig = Figure(figsize=(DOUBLE, DOUBLE * 0.26 * ((len(mols) + 3) // 4) + 0.1))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.imshow(np.asarray(image))
    ax.axis("off")
    return fig


def _docking_vs_properties(data: RunData) -> Figure:
    from scipy.stats import spearmanr

    docked = [r for r in data.docked() if r.get("qed") is not None]
    _need(len(docked) >= 8, "no docking energies (docking was not part of this run)")
    energy = np.array([r["docking_affinity"] for r in docked], dtype=float)
    fig = Figure(figsize=(DOUBLE, SINGLE * 0.95))
    for i, (key, title) in enumerate(
        (
            ("qed", "QED"),
            ("sa_score", "Synthetic accessibility"),
            ("mw", "Molecular weight (Da)"),
        )
    ):
        ax = fig.add_subplot(1, 3, i + 1)
        x = np.array([r[key] for r in docked], dtype=float)
        ax.scatter(x, energy, s=8, c=BLUE, lw=0, alpha=0.6)
        rho = spearmanr(x, energy).statistic
        ax.text(0.04, 0.05, f"ρ = {rho:.2f}", transform=ax.transAxes, fontsize=7)
        ax.set_xlabel(title)
        if i == 0:
            ax.set_ylabel("Docking energy (kcal/mol)")
        _panel(ax, "abc"[i])
    fig.tight_layout()
    return fig


def _interaction_frequency(data: RunData) -> Figure:
    from opendenovo.interactions import KIND_LABELS, KINDS, analyze_pose, read_protein
    from opendenovo.poses import pose_to_mol
    from opendenovo.scoring.sbdd import find_pose
    from opendenovo.service.viewer import find_receptor

    receptor = find_receptor(data.folder)
    _need(receptor is not None, "no protein structure (ligand-based run)")
    assert receptor is not None
    atoms = read_protein(receptor)
    rows = [r for r in data.hits if r.get("passed_all")] or data.hits
    counts: dict[str, Counter[str]] = {}
    poses = 0
    for row in rows[:TOP_POSES]:
        pose = find_pose(data.folder / "docked_poses", row["canonical_smiles"])
        mol = pose_to_mol(pose, row["canonical_smiles"]) if pose else None
        if mol is None:
            continue
        poses += 1
        seen = {(i.residue, i.kind) for i in analyze_pose(mol, atoms)}
        for residue, kind in seen:
            counts.setdefault(residue, Counter())[kind] += 1
    _need(poses >= 3, "fewer than three docked poses were kept")
    _need(bool(counts), "no interactions were found")

    def number(residue: str) -> int:
        return int("".join(c for c in residue if c.isdigit()) or 0)

    top = sorted(counts, key=lambda r: -sum(counts[r].values()))[:MAX_RESIDUES]
    top.sort(key=number)
    matrix = np.array(
        [[100.0 * counts[r][k] / poses for k in KINDS] for r in top], dtype=float
    )
    fig = Figure(figsize=(SINGLE * 1.15, 0.9 + 0.2 * len(top)))
    ax = fig.add_subplot(1, 1, 1)
    image = ax.imshow(matrix, aspect="auto", cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(len(KINDS)))
    ax.set_xticklabels([KIND_LABELS[k] for k in KINDS], rotation=30, ha="right")
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            if matrix[i, j] > 0:
                ax.text(
                    j,
                    i,
                    f"{matrix[i, j]:.0f}",
                    ha="center",
                    va="center",
                    fontsize=6,
                    color="white" if matrix[i, j] > 55 else "black",
                )
    bar = fig.colorbar(image, ax=ax, fraction=0.06, pad=0.03)
    bar.set_label(f"% of {poses} top poses")
    ax.set_title("Interactions with the binding site", fontsize=8)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------- catalogue
_BUILDERS: dict[str, tuple[FigureSpec, Callable[[RunData], Figure]]] = {}


def _register(spec: FigureSpec, fn: Callable[[RunData], Figure]) -> None:
    _BUILDERS[spec.id] = (spec, fn)


for _spec, _fn in (
    (
        FigureSpec(
            "score_progression",
            "Score progression",
            "Score of the designed molecules over the generation steps: mean with interquartile range, and the best score found so far.",
        ),
        _score_progression,
    ),
    (
        FigureSpec(
            "score_distribution",
            "Score distribution",
            "Distribution of the composite score over all unique generated molecules; final hits highlighted.",
        ),
        _score_distribution,
    ),
    (
        FigureSpec(
            "docking_distribution",
            "Docking energy distribution",
            "Docking energies of the triaged molecules. The dashed line marks the re-docked co-crystal ligand, the reference the search is calibrated against.",
        ),
        _docking_distribution,
    ),
    (
        FigureSpec(
            "property_distributions",
            "Property distributions",
            "Physicochemical properties of the designed hits compared with the known actives.",
        ),
        _property_distributions,
    ),
    (
        FigureSpec(
            "chemical_space",
            "Chemical space",
            "Principal-component projection of Morgan fingerprints of the designed hits (coloured by score) and the known actives (stars).",
        ),
        _chemical_space,
    ),
    (
        FigureSpec(
            "similarity",
            "Similarity to known actives",
            "Highest Tanimoto similarity of each designed molecule to any known active: low values mean structurally novel.",
        ),
        _similarity,
    ),
    (
        FigureSpec(
            "scaffold_diversity",
            "Scaffold diversity",
            "(a) Most frequent Murcko scaffolds among the hits and their cumulative share. (b) Distinct scaffolds found as generation proceeds.",
        ),
        _scaffold_diversity,
    ),
    (
        FigureSpec(
            "pareto",
            "Pareto front",
            "Drug-likeness (QED) against synthetic accessibility for molecules that passed the property filters; the non-dominated front is highlighted.",
        ),
        _pareto,
    ),
    (
        FigureSpec(
            "funnel",
            "Filter funnel",
            "Number of molecules remaining after each stage of generation and triage.",
        ),
        _funnel,
    ),
    (
        FigureSpec(
            "top_grid",
            "Top molecules",
            "Structures of the best-ranked hits with their score and docking energy.",
        ),
        _top_grid,
    ),
    (
        FigureSpec(
            "docking_vs_properties",
            "Docking energy vs properties",
            "Docking energy against QED, synthetic accessibility and molecular weight, with Spearman correlations.",
        ),
        _docking_vs_properties,
    ),
    (
        FigureSpec(
            "interaction_frequency",
            "Binding-site interactions",
            "How often each binding-site residue makes a hydrogen bond, hydrophobic contact, π-stack or salt bridge with the top docked poses.",
        ),
        _interaction_frequency,
    ),
):
    _register(_spec, _fn)


def _has_poses(data: RunData) -> bool:
    poses = data.folder / "docked_poses"
    return poses.is_dir() and any(poses.iterdir())


def _why_not(figure_id: str, data: RunData) -> str | None:
    """Cheap check whether a figure has the data it needs (no drawing)."""
    hits = [r for r in data.hits if r.get("passed_all")] or data.hits
    docked = [r for r in data.docked() if r.get("qed") is not None]
    steps = {r["step"] for r in data.molecules}
    checks: dict[str, tuple[bool, str]] = {
        "score_progression": (len(steps) >= 2, "needs at least two generation steps"),
        "score_distribution": (len(data.molecules) >= 5, "no generated molecules"),
        "docking_distribution": (
            len(data.docked()) >= 5,
            "no docking energies (docking was not part of this run)",
        ),
        "property_distributions": (len(hits) >= 5, "no triaged molecules"),
        "chemical_space": (len(hits) >= 10, "needs at least 10 triaged molecules"),
        "similarity": (
            bool(data.actives) and len(hits) >= 5,
            "needs known actives and triaged molecules",
        ),
        "scaffold_diversity": (len(hits) >= 5, "no triaged molecules"),
        "pareto": (
            sum(1 for r in data.hits if r.get("passed_stage1")) >= 5,
            "no molecules passed the property filters",
        ),
        "funnel": (bool(data.molecules or data.hits), "no results"),
        "top_grid": (bool(hits), "no triaged molecules"),
        "docking_vs_properties": (
            len(docked) >= 8,
            "no docking energies (docking was not part of this run)",
        ),
        "interaction_frequency": (
            _has_poses(data),
            "no docked poses were kept (needs a docking run with a protein)",
        ),
    }
    ok, reason = checks.get(figure_id, (True, ""))
    return None if ok else reason


def figure_catalogue(data: RunData) -> list[tuple[FigureSpec, str | None]]:
    """Every figure with ``None`` if it can be made for this run, else the reason."""
    return [(spec, _why_not(spec.id, data)) for spec, _fn in _BUILDERS.values()]


def make_figure(figure_id: str, data: RunData) -> Figure:
    """Build one figure; raises :class:`FigureUnavailable` if the data is missing."""
    if figure_id not in _BUILDERS:
        raise KeyError(f"Unknown figure '{figure_id}'. Known: {', '.join(_BUILDERS)}")
    with rc_context(_STYLE):
        return _BUILDERS[figure_id][1](data)


def figure_spec(figure_id: str) -> FigureSpec:
    return _BUILDERS[figure_id][0]


def render_png(fig: Figure, dpi: int = 110) -> bytes:
    """The figure as PNG bytes (for an on-screen preview)."""
    buffer = io.BytesIO()
    with rc_context(_STYLE):
        fig.savefig(buffer, format="png", dpi=dpi)
    return buffer.getvalue()


def save_figure(fig: Figure, path: str | Path, dpi: int = 300) -> Path:
    """Write ``fig`` as PNG, SVG or PDF (from the file extension)."""
    out = Path(path)
    if out.suffix.lower() not in {".png", ".svg", ".pdf"}:
        raise ValueError("Figures can be saved as .png, .svg or .pdf")
    out.parent.mkdir(parents=True, exist_ok=True)
    with rc_context(_STYLE):
        fig.savefig(out, dpi=dpi, bbox_inches="tight")
    return out


def export_all(
    data: RunData, folder: str | Path, fmt: str = "png", dpi: int = 300
) -> list[Path]:
    """Save every figure the run supports into ``folder``; returns the files."""
    written: list[Path] = []
    for spec, why_not in figure_catalogue(data):
        if why_not is None:
            written.append(
                save_figure(
                    make_figure(spec.id, data), Path(folder) / f"{spec.id}.{fmt}", dpi
                )
            )
    return written


__all__ = [
    "FigureSpec",
    "FigureUnavailable",
    "RunData",
    "export_all",
    "figure_catalogue",
    "figure_spec",
    "load_run_data",
    "make_figure",
    "render_png",
    "save_figure",
]
