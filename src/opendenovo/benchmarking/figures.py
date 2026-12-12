"""Publication-grade Matplotlib figures (300-DPI PNG + vector SVG) for benchmarks."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from opendenovo.benchmarking.metrics import BenchmarkRow, aggregate_by_target_mode

# Okabe-Ito colorblind-safe palette
_MODE_COLORS = {
    "sbdd": "#0072B2",
    "lbdd": "#E69F00",
    "hybrid": "#009E73",
}
_MODE_LABELS = {
    "sbdd": "SBDD",
    "lbdd": "LBDD",
    "hybrid": "Hybrid",
}
_TARGET_MARKERS = ("o", "s", "^", "D", "P", "v")


def _save_fig(fig: Figure, out_dir: Path, stem: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    FigureCanvasAgg(fig)
    png_path = out_dir / f"{stem}.png"
    svg_path = out_dir / f"{stem}.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(svg_path, bbox_inches="tight", facecolor="white")
    return [png_path, svg_path]


def _style_axis(ax: Any) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.45)
    ax.set_axisbelow(True)


def _group_lookup(
    agg: Sequence[dict[str, Any]],
) -> tuple[list[str], list[str], dict[tuple[str, str], dict[str, Any]]]:
    targets = list(dict.fromkeys(str(e["target"]) for e in agg))
    modes = [
        m for m in ("sbdd", "lbdd", "hybrid") if any(str(e["mode"]) == m for e in agg)
    ]
    for e in agg:
        m = str(e["mode"])
        if m not in modes:
            modes.append(m)
    lookup = {(str(e["target"]), str(e["mode"])): e for e in agg}
    return targets, modes, lookup


def _plot_grouped_bars(
    ax: Any,
    targets: Sequence[str],
    modes: Sequence[str],
    lookup: dict[tuple[str, str], dict[str, Any]],
    mean_key: str,
    std_key: str,
    title: str,
    ylabel: str,
    scale: float = 1.0,
    ylim: tuple[float, float] | None = None,
) -> None:
    x = np.arange(len(targets), dtype=np.float64)
    n_modes = max(1, len(modes))
    bar_w = min(0.26, 0.78 / n_modes)

    for m_idx, mode in enumerate(modes):
        offset = (m_idx - (n_modes - 1) / 2.0) * bar_w
        means: list[float] = []
        stds: list[float] = []
        for target in targets:
            entry = lookup.get((target, mode))
            mv = entry.get(mean_key) if entry else None
            sv = entry.get(std_key) if entry else None
            means.append(float(mv) * scale if mv is not None else 0.0)
            stds.append(float(sv) * scale if sv is not None else 0.0)

        has_err = any(s > 0 for s in stds)
        ax.bar(
            x + offset,
            means,
            width=bar_w * 0.92,
            yerr=stds if has_err else None,
            capsize=3 if has_err else 0,
            color=_MODE_COLORS.get(mode, "#64748b"),
            edgecolor="#1e293b",
            linewidth=0.6,
            label=_MODE_LABELS.get(mode, mode.upper()),
        )

    ax.set_xticks(x)
    ax.set_xticklabels([t.upper() for t in targets], fontsize=9, fontweight="bold")
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_title(title, fontsize=10, fontweight="bold", pad=8)
    if ylim is not None:
        ax.set_ylim(*ylim)
    _style_axis(ax)


def _plot_mode_comparison(
    agg: Sequence[dict[str, Any]],
    out_dir: Path,
) -> list[Path]:
    targets, modes, lookup = _group_lookup(agg)
    fig = Figure(figsize=(10.5, 7.2))
    axes = fig.subplots(2, 2)

    _plot_grouped_bars(
        axes[0, 0],
        targets,
        modes,
        lookup,
        mean_key="mean_top10_score_mean",
        std_key="mean_top10_score_std",
        title="A. Top-10 Composite Reward",
        ylabel="Mean Top-10 Score",
        ylim=(0.0, 1.05),
    )
    _plot_grouped_bars(
        axes[0, 1],
        targets,
        modes,
        lookup,
        mean_key="internal_diversity_mean",
        std_key="internal_diversity_std",
        title="B. Internal Chemical Diversity",
        ylabel="IntDiv1 (1 - Mean Tanimoto)",
        ylim=(0.0, 1.05),
    )
    _plot_grouped_bars(
        axes[1, 0],
        targets,
        modes,
        lookup,
        mean_key="novel_scaffold_rate_mean",
        std_key="novel_scaffold_rate_std",
        title="C. Novel Murcko Scaffold Rate",
        ylabel="Novel Scaffolds (%)",
        scale=100.0,
        ylim=(0.0, 108.0),
    )
    _plot_grouped_bars(
        axes[1, 1],
        targets,
        modes,
        lookup,
        mean_key="stage1_pass_rate_mean",
        std_key="stage1_pass_rate_std",
        title="D. Drug-Likeness Triage Pass Rate",
        ylabel="Stage 1 Pass Rate (%)",
        scale=100.0,
        ylim=(0.0, 108.0),
    )

    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.99),
            ncol=len(modes),
            frameon=False,
            fontsize=10,
        )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    return _save_fig(fig, out_dir, "fig1_mode_comparison")


def _plot_affinity_and_synthesis(
    agg: Sequence[dict[str, Any]],
    out_dir: Path,
) -> list[Path]:
    targets, modes, lookup = _group_lookup(agg)
    fig = Figure(figsize=(12.0, 4.0))
    axes = fig.subplots(1, 3)

    has_gnina = any(e["mean_gnina_affinity_mean"] is not None for e in agg)
    has_unidock = any(e["mean_unidock_affinity_mean"] is not None for e in agg)
    if has_gnina:
        _plot_grouped_bars(
            axes[0],
            targets,
            modes,
            lookup,
            mean_key="mean_gnina_affinity_mean",
            std_key="mean_gnina_affinity_std",
            title="A. GNINA Binding Affinity",
            ylabel="Affinity (kcal/mol, lower = better)",
        )
    elif has_unidock:
        _plot_grouped_bars(
            axes[0],
            targets,
            modes,
            lookup,
            mean_key="mean_unidock_affinity_mean",
            std_key="mean_unidock_affinity_std",
            title="A. Uni-Dock Binding Affinity",
            ylabel="Affinity (kcal/mol, lower = better)",
        )
    else:
        _plot_grouped_bars(
            axes[0],
            targets,
            modes,
            lookup,
            mean_key="best_composite_score_mean",
            std_key="best_composite_score_std",
            title="A. Best Composite Score",
            ylabel="Best Reward",
            ylim=(0.0, 1.05),
        )

    _plot_grouped_bars(
        axes[1],
        targets,
        modes,
        lookup,
        mean_key="mean_sa_score_mean",
        std_key="mean_sa_score_std",
        title="B. Synthetic Accessibility",
        ylabel="Mean SA Score (lower = easier)",
        ylim=(0.0, 6.5),
    )

    has_retro = any(e["aizynth_solved_rate_mean"] is not None for e in agg)
    if has_retro:
        _plot_grouped_bars(
            axes[2],
            targets,
            modes,
            lookup,
            mean_key="aizynth_solved_rate_mean",
            std_key="aizynth_solved_rate_std",
            title="C. AiZynthFinder Route Solved",
            ylabel="Solved Routes (%)",
            scale=100.0,
            ylim=(0.0, 108.0),
        )
    else:
        _plot_grouped_bars(
            axes[2],
            targets,
            modes,
            lookup,
            mean_key="mean_qed_mean",
            std_key="mean_qed_std",
            title="C. Drug-Likeness (QED)",
            ylabel="Mean QED",
            ylim=(0.0, 1.05),
        )

    handles, labels = axes[1].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=len(modes),
            frameon=False,
            fontsize=10,
        )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    return _save_fig(fig, out_dir, "fig2_affinity_and_synthesis")


def _plot_runtime_throughput(
    agg: Sequence[dict[str, Any]],
    out_dir: Path,
) -> list[Path]:
    targets, modes, lookup = _group_lookup(agg)
    fig = Figure(figsize=(10.5, 4.2))
    axes = fig.subplots(1, 2)

    labels_x: list[str] = []
    gen_vals: list[float] = []
    tri_vals: list[float] = []
    for target in targets:
        for mode in modes:
            entry = lookup.get((target, mode))
            if entry is None:
                continue
            labels_x.append(f"{target.upper()}\n{mode.upper()}")
            gen_vals.append(float(entry["generation_seconds_mean"] or 0.0))
            tri_vals.append(float(entry["triage_seconds_mean"] or 0.0))

    x = np.arange(len(labels_x), dtype=np.float64)
    axes[0].bar(
        x,
        gen_vals,
        color="#2563eb",
        edgecolor="#1e293b",
        linewidth=0.6,
        label="Generation",
    )
    axes[0].bar(
        x,
        tri_vals,
        bottom=gen_vals,
        color="#0d9488",
        edgecolor="#1e293b",
        linewidth=0.6,
        label="Triage + Report",
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels_x, fontsize=8)
    axes[0].set_ylabel("Wall-Clock Time (s)", fontsize=9)
    axes[0].set_title("A. Runtime Breakdown", fontsize=10, fontweight="bold", pad=8)
    axes[0].legend(frameon=False, fontsize=8.5)
    _style_axis(axes[0])

    _plot_grouped_bars(
        axes[1],
        targets,
        modes,
        lookup,
        mean_key="molecules_per_second_mean",
        std_key="molecules_per_second_std",
        title="B. End-to-End Throughput",
        ylabel="Molecules / Second",
    )
    axes[1].legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig3_runtime_throughput")


def _plot_quality_landscape(
    agg: Sequence[dict[str, Any]],
    out_dir: Path,
) -> list[Path]:
    targets, modes, lookup = _group_lookup(agg)
    fig = Figure(figsize=(6.8, 5.0))
    ax = fig.subplots(1, 1)

    for t_idx, target in enumerate(targets):
        marker = _TARGET_MARKERS[t_idx % len(_TARGET_MARKERS)]
        for mode in modes:
            entry = lookup.get((target, mode))
            if entry is None:
                continue
            sa = entry["mean_sa_score_mean"]
            qed = entry["mean_qed_mean"]
            novel = entry["novel_scaffolds_mean"] or 1.0
            if sa is None or qed is None:
                continue
            size = float(np.clip(55.0 + 18.0 * novel, 60.0, 420.0))
            ax.scatter(
                sa,
                qed,
                s=size,
                c=_MODE_COLORS.get(mode, "#64748b"),
                marker=marker,
                edgecolors="#0f172a",
                linewidths=0.9,
                alpha=0.88,
                label=f"{target.upper()} ({_MODE_LABELS.get(mode, mode.upper())})",
            )

    ax.set_xlabel("Mean SA Score (lower = easier synthesis)", fontsize=9.5)
    ax.set_ylabel("Mean QED (higher = more drug-like)", fontsize=9.5)
    ax.set_title(
        "Chemical Quality vs. Synthesis Trade-Off (size = novel scaffolds)",
        fontsize=10,
        fontweight="bold",
        pad=10,
    )
    ax.set_ylim(0.0, 1.05)
    _style_axis(ax)
    ax.legend(
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        frameon=False,
        fontsize=8,
    )
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig4_quality_pareto_landscape")


def generate_benchmark_figures(
    rows: Sequence[BenchmarkRow],
    out_dir: Path,
) -> list[Path]:
    """Generate all 4 publication figures (PNG 300 DPI + SVG) from benchmark rows."""
    if not rows:
        return []
    agg = aggregate_by_target_mode(rows)
    created: list[Path] = []
    created.extend(_plot_mode_comparison(agg, out_dir))
    created.extend(_plot_affinity_and_synthesis(agg, out_dir))
    created.extend(_plot_runtime_throughput(agg, out_dir))
    created.extend(_plot_quality_landscape(agg, out_dir))
    return created
