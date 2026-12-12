"""Benchmark metrics aggregation and manuscript table exporters (CSV/MD/LaTeX)."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

_MODE_ORDER = {"sbdd": 0, "lbdd": 1, "hybrid": 2}


@dataclass(slots=True)
class BenchmarkRow:
    """Complete quantitative evaluation row for one (target, mode, seed) run."""

    target: str
    mode: str
    generator_engine: str
    seed: int

    # Generative performance
    total_generated: int
    valid_count: int
    unique_count: int
    validity: float
    uniqueness: float
    internal_diversity: float

    # Scaffold exploration & novelty vs. known target actives
    unique_scaffolds: int
    novel_scaffolds: int
    novel_scaffold_rate: float

    # Triage & medicinal chemistry quality
    stage1_passed_count: int
    stage1_pass_rate: float
    pareto_front1_count: int
    mean_qed: float
    mean_sa_score: float

    # Reward & physics/CNN affinity metrics
    best_composite_score: float
    mean_top10_score: float
    best_unidock_affinity: float | None = None
    mean_unidock_affinity: float | None = None
    mean_gnina_affinity: float | None = None
    mean_gnina_cnn_score: float | None = None

    # Retrosynthetic feasibility
    aizynth_solved_rate: float | None = None

    # Computational cost & throughput
    generation_seconds: float = 0.0
    triage_seconds: float = 0.0
    total_runtime_seconds: float = 0.0
    molecules_per_second: float = 0.0


def _murcko_scaffold_smiles(mol: Chem.Mol) -> str | None:
    scaf = MurckoScaffold.GetScaffoldForMol(Chem.RemoveHs(mol))
    if scaf is None or scaf.GetNumAtoms() == 0:
        return None
    return Chem.MolToSmiles(scaf, canonical=True)


def load_reference_scaffolds(path: Path | None) -> set[str]:
    """Load canonical Murcko scaffolds from reference actives (.sdf, .smi, .csv)."""
    if path is None or not path.is_file():
        return set()

    mols: list[Chem.Mol] = []
    suffix = path.suffix.lower()
    if suffix in {".sdf", ".mol"}:
        supplier = Chem.SDMolSupplier(str(path), removeHs=False)
        mols = [m for m in supplier if m is not None]
    elif suffix == ".csv":
        with path.open("r", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                smi = (row.get("smiles") or row.get("SMILES") or "").strip()
                mol = Chem.MolFromSmiles(smi) if smi else None
                if mol is not None:
                    mols.append(mol)
    else:
        for line in path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            mol = Chem.MolFromSmiles(stripped.split()[0])
            if mol is not None:
                mols.append(mol)

    scaffolds: set[str] = set()
    for mol in mols:
        scaf = _murcko_scaffold_smiles(mol)
        if scaf is not None:
            scaffolds.add(scaf)
    return scaffolds


def compute_novel_scaffolds(
    smiles_list: Sequence[str],
    reference_scaffolds: set[str],
) -> tuple[int, int, float]:
    """Return (unique_scaffolds, novel_scaffolds, novel_scaffold_rate)."""
    found: set[str] = set()
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        scaf = _murcko_scaffold_smiles(mol)
        if scaf is not None:
            found.add(scaf)
    if not found:
        return 0, 0, 0.0
    novel = found - reference_scaffolds
    return len(found), len(novel), round(len(novel) / len(found), 4)


def extract_unidock_affinities(
    molecules_csv: Path,
) -> tuple[float | None, float | None]:
    """Extract (best_affinity, mean_affinity) in kcal/mol from generated CSV."""
    if not molecules_csv.is_file():
        return None, None
    energies: list[float] = []
    with molecules_csv.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            return None, None
        col = None
        for candidate in ("unidock_raw", "unidock_affinity", "docking_score"):
            if candidate in reader.fieldnames:
                col = candidate
                break
        if col is None:
            return None, None
        for row in reader:
            raw = (row.get(col) or "").strip()
            if not raw:
                continue
            try:
                val = float(raw)
            except ValueError:
                continue
            if np.isfinite(val):
                energies.append(val)
    if not energies:
        return None, None
    return round(float(min(energies)), 3), round(float(np.mean(energies)), 3)


def _mean_std(values: Sequence[float | None]) -> tuple[float | None, float | None]:
    clean = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not clean:
        return None, None
    mean_v = float(np.mean(clean))
    std_v = float(np.std(clean, ddof=1)) if len(clean) > 1 else 0.0
    return mean_v, std_v


def aggregate_by_target_mode(rows: Sequence[BenchmarkRow]) -> list[dict[str, Any]]:
    """Aggregate benchmark runs by (target, mode) with mean and SD across seeds."""
    grouped: dict[tuple[str, str], list[BenchmarkRow]] = {}
    target_order: dict[str, int] = {}
    for row in rows:
        if row.target not in target_order:
            target_order[row.target] = len(target_order)
        grouped.setdefault((row.target, row.mode.lower()), []).append(row)

    sorted_keys = sorted(
        grouped,
        key=lambda k: (target_order[k[0]], _MODE_ORDER.get(k[1], 99), k[1]),
    )

    metric_fields = (
        "validity",
        "uniqueness",
        "internal_diversity",
        "unique_scaffolds",
        "novel_scaffolds",
        "novel_scaffold_rate",
        "stage1_pass_rate",
        "mean_qed",
        "mean_sa_score",
        "best_composite_score",
        "mean_top10_score",
        "best_unidock_affinity",
        "mean_unidock_affinity",
        "mean_gnina_affinity",
        "mean_gnina_cnn_score",
        "aizynth_solved_rate",
        "generation_seconds",
        "triage_seconds",
        "total_runtime_seconds",
        "molecules_per_second",
    )

    summary_rows: list[dict[str, Any]] = []
    for target, mode in sorted_keys:
        bucket = grouped[(target, mode)]
        entry: dict[str, Any] = {
            "target": target,
            "mode": mode,
            "n_seeds": len(bucket),
            "generator_engine": bucket[0].generator_engine,
        }
        for field_name in metric_fields:
            vals = [getattr(r, field_name) for r in bucket]
            mean_v, std_v = _mean_std(vals)
            entry[f"{field_name}_mean"] = mean_v
            entry[f"{field_name}_std"] = std_v
        summary_rows.append(entry)
    return summary_rows


def export_benchmark_csv(rows: Sequence[BenchmarkRow], path: Path) -> Path:
    """Write per-seed raw benchmark rows to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return path
    fieldnames = list(asdict(rows[0]).keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))
    return path


def _fmt(
    mean_v: float | None,
    std_v: float | None,
    n_seeds: int,
    decimals: int = 2,
    pct: bool = False,
    latex: bool = False,
) -> str:
    if mean_v is None:
        return "---" if latex else "—"
    scale = 100.0 if pct else 1.0
    m = mean_v * scale
    s = (std_v or 0.0) * scale
    suffix = r"\%" if (pct and latex) else ("%" if pct else "")
    pm = r" \pm " if latex else " ± "
    if n_seeds > 1:
        body = f"{m:.{decimals}f}{pm}{s:.{decimals}f}{suffix}"
        return f"${body}$" if latex else body
    return f"{m:.{decimals}f}{suffix}"


def _pick_affinity(entry: dict[str, Any]) -> tuple[float | None, float | None]:
    if entry["mean_gnina_affinity_mean"] is not None:
        return entry["mean_gnina_affinity_mean"], entry["mean_gnina_affinity_std"]
    return entry["mean_unidock_affinity_mean"], entry["mean_unidock_affinity_std"]


def export_manuscript_markdown_table(
    rows: Sequence[BenchmarkRow],
    path: Path,
) -> Path:
    """Export aggregated manuscript comparison table in GitHub-flavored Markdown."""
    path.parent.mkdir(parents=True, exist_ok=True)
    agg = aggregate_by_target_mode(rows)
    headers = [
        "Target",
        "Mode",
        "Validity",
        "Uniqueness",
        "IntDiv1",
        "Novel Scaffolds",
        "QED",
        "SA",
        "Affinity (kcal/mol)",
        "GNINA CNN",
        "AiZynth Solved",
        "Runtime (s)",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join([":---", ":---"] + ["---:"] * (len(headers) - 2)) + " |",
    ]
    for e in agg:
        n = e["n_seeds"]
        aff_m, aff_s = _pick_affinity(e)
        novel_cnt = _fmt(e["novel_scaffolds_mean"], e["novel_scaffolds_std"], n, 1)
        novel_pct = _fmt(
            e["novel_scaffold_rate_mean"],
            e["novel_scaffold_rate_std"],
            n,
            1,
            pct=True,
        )
        novel_str = f"{novel_cnt} ({novel_pct})"
        cols = [
            str(e["target"]).upper(),
            str(e["mode"]).upper(),
            _fmt(e["validity_mean"], e["validity_std"], n, 1, pct=True),
            _fmt(e["uniqueness_mean"], e["uniqueness_std"], n, 1, pct=True),
            _fmt(e["internal_diversity_mean"], e["internal_diversity_std"], n, 3),
            novel_str,
            _fmt(e["mean_qed_mean"], e["mean_qed_std"], n, 3),
            _fmt(e["mean_sa_score_mean"], e["mean_sa_score_std"], n, 2),
            _fmt(aff_m, aff_s, n, 2),
            _fmt(e["mean_gnina_cnn_score_mean"], e["mean_gnina_cnn_score_std"], n, 3),
            _fmt(
                e["aizynth_solved_rate_mean"],
                e["aizynth_solved_rate_std"],
                n,
                1,
                pct=True,
            ),
            _fmt(
                e["total_runtime_seconds_mean"],
                e["total_runtime_seconds_std"],
                n,
                1,
            ),
        ]
        lines.append("| " + " | ".join(cols) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def export_manuscript_latex_table(
    rows: Sequence[BenchmarkRow],
    path: Path,
    caption: str = (
        "Head-to-head benchmark of SBDD, LBDD, and Hybrid modes in OpenDeNovo "
        "across public targets."
    ),
    label: str = "tab:opendenovo_benchmark",
) -> Path:
    """Export a Springer Nature / Journal of Cheminformatics booktabs LaTeX table."""
    path.parent.mkdir(parents=True, exist_ok=True)
    agg = aggregate_by_target_mode(rows)

    header_row = (
        r"Target & Mode & Validity & Uniqueness & IntDiv$_1$ & Novel Scaf. "
        r"& QED & SA & Affinity (kcal/mol) & GNINA CNN & AiZynth & Time (s) \\"
    )
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrrrrrrrrr}",
        r"\toprule",
        header_row,
        r"\midrule",
    ]
    prev_target: str | None = None
    for e in agg:
        n = e["n_seeds"]
        target_lbl = str(e["target"]).upper().replace("_", r"\_")
        if prev_target is not None and target_lbl != prev_target:
            lines.append(r"\addlinespace")
        prev_target = target_lbl

        aff_m, aff_s = _pick_affinity(e)
        cols = [
            target_lbl,
            str(e["mode"]).upper(),
            _fmt(e["validity_mean"], e["validity_std"], n, 1, pct=True, latex=True),
            _fmt(e["uniqueness_mean"], e["uniqueness_std"], n, 1, pct=True, latex=True),
            _fmt(
                e["internal_diversity_mean"],
                e["internal_diversity_std"],
                n,
                3,
                latex=True,
            ),
            _fmt(
                e["novel_scaffold_rate_mean"],
                e["novel_scaffold_rate_std"],
                n,
                1,
                pct=True,
                latex=True,
            ),
            _fmt(e["mean_qed_mean"], e["mean_qed_std"], n, 3, latex=True),
            _fmt(e["mean_sa_score_mean"], e["mean_sa_score_std"], n, 2, latex=True),
            _fmt(aff_m, aff_s, n, 2, latex=True),
            _fmt(
                e["mean_gnina_cnn_score_mean"],
                e["mean_gnina_cnn_score_std"],
                n,
                3,
                latex=True,
            ),
            _fmt(
                e["aizynth_solved_rate_mean"],
                e["aizynth_solved_rate_std"],
                n,
                1,
                pct=True,
                latex=True,
            ),
            _fmt(
                e["total_runtime_seconds_mean"],
                e["total_runtime_seconds_std"],
                n,
                1,
                latex=True,
            ),
        ]
        lines.append(" & ".join(cols) + r" \\")

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table*}",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
