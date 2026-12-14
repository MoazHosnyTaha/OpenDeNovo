"""Stage 4: Publication-ready self-contained HTML dashboard and hit exporters."""

from __future__ import annotations

import csv
import html
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdFingerprintGenerator
from rdkit.Chem.Draw import rdMolDraw2D
from sklearn.decomposition import PCA

from opendenovo.poses import pose_energy, pose_to_mol

if TYPE_CHECKING:
    from opendenovo.triage.filters import TriagedMolecule


def mol_to_svg(smiles: str, width: int = 230, height: int = 150) -> str:
    """Render an inline 2D RDKit SVG depiction suitable for HTML5 embedding."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return '<div class="svg-placeholder">Invalid SMILES</div>'
    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    opts = drawer.drawOptions()
    opts.clearBackground = False
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol)
    drawer.FinishDrawing()
    raw_svg = drawer.GetDrawingText()
    idx = raw_svg.find("<svg")
    return raw_svg[idx:] if idx != -1 else raw_svg


def render_pca_svg(
    records: Sequence[TriagedMolecule],
    width: int = 520,
    height: int = 340,
) -> str:
    """Project ECFP4 chemical space via 2D PCA and render an inline SVG plot."""
    fp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    valid_recs: list[TriagedMolecule] = []
    fps: list[np.ndarray] = []
    for rec in records[:400]:
        mol = Chem.MolFromSmiles(rec.canonical_smiles)
        if mol is not None:
            fps.append(fp_gen.GetFingerprintAsNumPy(mol).astype(np.float32))
            valid_recs.append(rec)

    if len(fps) < 3:
        return (
            f'<svg width="{width}" height="{height}" '
            'xmlns="http://www.w3.org/2000/svg">'
            '<rect width="100%" height="100%" fill="#f8fafc" rx="8"/>'
            '<text x="50%" y="50%" text-anchor="middle" fill="#64748b" '
            'font-size="13">Need at least 3 molecules for PCA projection</text></svg>'
        )

    x_mat = np.vstack(fps)
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(x_mat)
    var = pca.explained_variance_ratio_ * 100.0

    return _scatter_svg(
        xs=coords[:, 0],
        ys=coords[:, 1],
        records=valid_recs,
        x_label=f"PC1 ({var[0]:.1f}% var.)",
        y_label=f"PC2 ({var[1]:.1f}% var.)",
        title="Chemical Space (ECFP4 PCA)",
        width=width,
        height=height,
        connect_pareto=False,
    )


def render_pareto_svg(
    records: Sequence[TriagedMolecule],
    width: int = 520,
    height: int = 340,
) -> str:
    """Render SA Score vs. Composite Score with Pareto Front 1 highlighted."""
    if not records:
        return (
            f'<svg width="{width}" height="{height}" '
            'xmlns="http://www.w3.org/2000/svg">'
            '<rect width="100%" height="100%" fill="#f8fafc" rx="8"/>'
            '<text x="50%" y="50%" text-anchor="middle" fill="#64748b" '
            'font-size="13">No molecules available for Pareto plot</text></svg>'
        )

    xs = np.array([r.sa_score for r in records], dtype=np.float64)
    ys = np.array([r.raw_score for r in records], dtype=np.float64)
    return _scatter_svg(
        xs=xs,
        ys=ys,
        records=records,
        x_label="SA Score (lower = easier synthesis)",
        y_label="Composite Reward (higher = better)",
        title="Multi-Objective Pareto Front",
        width=width,
        height=height,
        connect_pareto=True,
    )


def _scatter_svg(
    xs: np.ndarray,
    ys: np.ndarray,
    records: Sequence[TriagedMolecule],
    x_label: str,
    y_label: str,
    title: str,
    width: int,
    height: int,
    connect_pareto: bool,
) -> str:
    pad_l, pad_r, pad_t, pad_b = 58, 22, 36, 46
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    x_min, x_max = float(np.min(xs)), float(np.max(xs))
    y_min, y_max = float(np.min(ys)), float(np.max(ys))
    x_span = max(x_max - x_min, 1e-6)
    y_span = max(y_max - y_min, 1e-6)
    x_min -= 0.06 * x_span
    x_max += 0.06 * x_span
    y_min -= 0.06 * y_span
    y_max += 0.06 * y_span

    def map_x(val: float) -> float:
        return pad_l + (val - x_min) / (x_max - x_min) * plot_w

    def map_y(val: float) -> float:
        return pad_t + plot_h - (val - y_min) / (y_max - y_min) * plot_h

    parts: list[str] = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" '
        'xmlns="http://www.w3.org/2000/svg" role="img">',
        f'<rect width="{width}" height="{height}" fill="#ffffff" rx="8" '
        'stroke="#e2e8f0"/>',
        f'<text x="{width / 2:.1f}" y="22" text-anchor="middle" '
        'font-size="13" font-weight="600" fill="#0f172a">'
        f"{html.escape(title)}</text>",
    ]

    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        gx = pad_l + frac * plot_w
        gy = pad_t + (1.0 - frac) * plot_h
        xv = x_min + frac * (x_max - x_min)
        yv = y_min + frac * (y_max - y_min)
        parts.append(
            f'<line x1="{gx:.1f}" y1="{pad_t}" x2="{gx:.1f}" '
            f'y2="{pad_t + plot_h}" stroke="#f1f5f9" stroke-width="1"/>'
        )
        parts.append(
            f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{pad_l + plot_w}" '
            f'y2="{gy:.1f}" stroke="#f1f5f9" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{gx:.1f}" y="{pad_t + plot_h + 16}" text-anchor="middle" '
            f'font-size="10" fill="#64748b">{xv:.2f}</text>'
        )
        parts.append(
            f'<text x="{pad_l - 8}" y="{gy + 3:.1f}" text-anchor="end" '
            f'font-size="10" fill="#64748b">{yv:.2f}</text>'
        )

    parts.append(
        f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" '
        'fill="none" stroke="#cbd5e1" stroke-width="1"/>'
    )

    if connect_pareto:
        front_pts = sorted(
            (
                (float(xs[i]), float(ys[i]))
                for i, r in enumerate(records)
                if r.pareto_rank == 1
            ),
            key=lambda pt: pt[0],
        )
        if len(front_pts) >= 2:
            poly = " ".join(f"{map_x(px):.1f},{map_y(py):.1f}" for px, py in front_pts)
            parts.append(
                f'<polyline points="{poly}" fill="none" stroke="#0d9488" '
                'stroke-width="2" stroke-dasharray="4 3" opacity="0.85"/>'
            )

    for idx, rec in enumerate(records):
        px = map_x(float(xs[idx]))
        py = map_y(float(ys[idx]))
        if rec.pareto_rank == 1 and rec.passed_all:
            color, radius, opacity = "#0d9488", 5.0, "0.95"
        elif rec.passed_all:
            color, radius, opacity = "#2563eb", 3.8, "0.80"
        else:
            color, radius, opacity = "#94a3b8", 2.8, "0.45"
        tip = html.escape(
            f"{rec.canonical_smiles} | score={rec.raw_score:.3f} | "
            f"QED={rec.qed:.2f} | SA={rec.sa_score:.2f}"
        )
        parts.append(
            f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{radius}" fill="{color}" '
            f'opacity="{opacity}"><title>{tip}</title></circle>'
        )

    parts.append(
        f'<text x="{pad_l + plot_w / 2:.1f}" y="{height - 10}" text-anchor="middle" '
        f'font-size="11" fill="#334155">{html.escape(x_label)}</text>'
    )
    parts.append(
        f'<text x="15" y="{pad_t + plot_h / 2:.1f}" text-anchor="middle" '
        f'font-size="11" fill="#334155" '
        f'transform="rotate(-90 15 {pad_t + plot_h / 2:.1f})">'
        f"{html.escape(y_label)}</text>"
    )
    parts.append("</svg>")
    return "\n".join(parts)


def _fmt(value: float | None) -> str | float:
    return "" if value is None else round(value, 3)


def export_triaged_csv(records: Sequence[TriagedMolecule], path: Path) -> None:
    """Export all triaged molecules with Stage 1-3 annotations to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "canonical_smiles",
        "scaffold",
        "raw_score",
        "pareto_rank",
        "passed_all",
        "passed_stage1",
        "rejection_reason",
        "docking_affinity",
        "pose_path",
        "qed",
        "sa_score",
        "mw",
        "logp",
        "tpsa",
        "hbd",
        "hba",
        "rotatable_bonds",
        "lipinski_violations",
        "veber_pass",
        "pains_alert",
        "brenk_alert",
        "gnina_affinity",
        "gnina_cnn_score",
        "gnina_cnn_affinity",
        "passed_gnina",
        "plip_interactions",
        "passed_plip",
        "retro_solved",
        "retro_steps",
        "retro_score",
        "retro_precursors_in_stock",
        "passed_retro",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            writer.writerow(
                {
                    "canonical_smiles": rec.canonical_smiles,
                    "scaffold": rec.scaffold,
                    "raw_score": round(rec.raw_score, 6),
                    "pareto_rank": rec.pareto_rank,
                    "passed_all": rec.passed_all,
                    "passed_stage1": rec.passed_stage1,
                    "rejection_reason": rec.rejection_reason or "",
                    "docking_affinity": _fmt(docking_affinity(rec)),
                    "pose_path": rec.pose_path or "",
                    "qed": rec.qed,
                    "sa_score": rec.sa_score,
                    "mw": rec.mw,
                    "logp": rec.logp,
                    "tpsa": rec.tpsa,
                    "hbd": rec.hbd,
                    "hba": rec.hba,
                    "rotatable_bonds": rec.rotatable_bonds,
                    "lipinski_violations": rec.lipinski_violations,
                    "veber_pass": rec.veber_pass,
                    "pains_alert": rec.pains_alert,
                    "brenk_alert": rec.brenk_alert,
                    "gnina_affinity": rec.gnina_affinity,
                    "gnina_cnn_score": rec.gnina_cnn_score,
                    "gnina_cnn_affinity": rec.gnina_cnn_affinity,
                    "passed_gnina": rec.passed_gnina,
                    "plip_interactions": ";".join(rec.plip_interactions),
                    "passed_plip": rec.passed_plip,
                    "retro_solved": rec.retro_solved,
                    "retro_steps": rec.retro_steps,
                    "retro_score": rec.retro_score,
                    "retro_precursors_in_stock": ";".join(
                        rec.retro_precursors_in_stock
                    ),
                    "passed_retro": rec.passed_retro,
                }
            )


def docking_affinity(rec: TriagedMolecule) -> float | None:
    """Docking energy (kcal/mol): the scored value, else read from the pose file."""
    value = rec.component_scores.get("unidock_raw")
    if value is not None:
        return float(value)
    return pose_energy(rec.pose_path)


def export_triaged_sdf(
    records: Sequence[TriagedMolecule],
    path: Path,
    top_k: int = 50,
    random_seed: int = 42,
) -> int:
    """Export top passing hits to 3D SDF (reusing docked pose if present)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    passing = [r for r in records if r.passed_all][:top_k]
    writer = Chem.SDWriter(str(path))
    written = 0

    for idx, rec in enumerate(passing):
        mol = pose_to_mol(rec.pose_path, rec.canonical_smiles)
        pose_source = "docked" if mol is not None else "embedded"
        if mol is None:
            base = Chem.MolFromSmiles(rec.canonical_smiles)
            if base is None:
                continue
            mol = Chem.AddHs(base)
            params = AllChem.ETKDGv3()
            params.randomSeed = random_seed
            if AllChem.EmbedMolecule(mol, params) != 0:
                params.useRandomCoords = True
                if AllChem.EmbedMolecule(mol, params) != 0:
                    continue

        mol.SetProp("_Name", f"OpenDeNovo_Hit_{idx + 1:03d}")
        mol.SetProp("Canonical_SMILES", rec.canonical_smiles)
        mol.SetProp("Pose_Source", pose_source)  # docked pose vs. fresh conformer
        affinity = docking_affinity(rec)
        if affinity is not None:
            mol.SetProp("Docking_Affinity_kcal_mol", f"{affinity:.3f}")
        mol.SetProp("Composite_Score", f"{rec.raw_score:.4f}")
        mol.SetProp("QED", f"{rec.qed:.4f}")
        mol.SetProp("SA_Score", f"{rec.sa_score:.4f}")
        if rec.pareto_rank is not None:
            mol.SetProp("Pareto_Rank", str(rec.pareto_rank))
        if rec.gnina_cnn_score is not None:
            mol.SetProp("GNINA_CNN_Score", f"{rec.gnina_cnn_score:.4f}")
        if rec.plip_interactions:
            mol.SetProp("PLIP_Interactions", ";".join(rec.plip_interactions))
        if rec.retro_solved is not None:
            mol.SetProp("Retro_Solved", str(rec.retro_solved))
        if rec.retro_steps is not None:
            mol.SetProp("Retro_Steps", str(rec.retro_steps))

        writer.write(mol)
        written += 1

    writer.close()
    return written


def generate_html_report(
    records: Sequence[TriagedMolecule],
    summary: dict[str, Any],
    out_html: Path,
    top_k: int = 25,
) -> Path:
    """Write a self-contained HTML5 dashboard with SVG depictions and plots."""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    pca_svg = render_pca_svg(records)
    pareto_svg = render_pareto_svg(records)

    top_hits = [r for r in records if r.passed_all][:top_k]
    if not top_hits:
        top_hits = list(records[:top_k])

    cards_html: list[str] = []
    for rank, rec in enumerate(top_hits, start=1):
        svg_2d = mol_to_svg(rec.canonical_smiles)
        badges: list[str] = []
        if rec.pareto_rank == 1:
            badges.append('<span class="badge badge-teal">Pareto Front 1</span>')
        elif rec.pareto_rank is not None:
            badges.append(
                f'<span class="badge badge-blue">Front {rec.pareto_rank}</span>'
            )
        affinity = docking_affinity(rec)
        if affinity is not None:
            badges.append(
                f'<span class="badge badge-blue">Dock {affinity:.1f} kcal/mol</span>'
            )
        if rec.gnina_cnn_score is not None:
            badges.append(
                f'<span class="badge badge-indigo">CNN {rec.gnina_cnn_score:.2f}</span>'
            )
        if rec.retro_solved is True:
            step_lbl = (
                f" ({rec.retro_steps} steps)" if rec.retro_steps is not None else ""
            )
            badges.append(
                f'<span class="badge badge-green">Route Solved{step_lbl}</span>'
            )
        elif rec.retro_solved is False:
            badges.append('<span class="badge badge-amber">Route Unsolved</span>')

        plip_str = (
            ", ".join(rec.plip_interactions[:5]) if rec.plip_interactions else "—"
        )
        gnina_str = (
            f"{rec.gnina_affinity:.2f} kcal/mol"
            if rec.gnina_affinity is not None
            else "—"
        )
        cards_html.append(
            f"""
            <div class="hit-card">
              <div class="hit-header">
                <span class="hit-rank">#{rank}</span>
                <div class="badges">{"".join(badges)}</div>
              </div>
              <div class="mol-svg">{svg_2d}</div>
              <div class="smiles-box" title="{html.escape(rec.canonical_smiles)}">
                {html.escape(rec.canonical_smiles)}
              </div>
              <div class="metrics-grid">
                <div><span>Score</span><strong>{rec.raw_score:.3f}</strong></div>
                <div><span>QED</span><strong>{rec.qed:.3f}</strong></div>
                <div><span>SA</span><strong>{rec.sa_score:.2f}</strong></div>
                <div><span>MW</span><strong>{rec.mw:.1f}</strong></div>
                <div><span>LogP</span><strong>{rec.logp:.2f}</strong></div>
                <div><span>TPSA</span><strong>{rec.tpsa:.1f}</strong></div>
              </div>
              <div class="extra-meta">
                <div><strong>GNINA:</strong> {html.escape(gnina_str)}</div>
                <div><strong>PLIP:</strong> {html.escape(plip_str)}</div>
              </div>
            </div>
            """
        )

    retro_rate = summary.get("retrosynthesis_solved_rate")
    retro_display = f"{retro_rate * 100:.1f}%" if retro_rate is not None else "Skipped"
    project = html.escape(str(summary.get("project_name", "OpenDeNovo")))
    mode = html.escape(str(summary.get("mode", "hybrid")).upper())

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>OpenDeNovo Triage Report — {project}</title>
<style>
  :root {{
    --bg: #f8fafc; --card: #ffffff; --text: #0f172a; --muted: #64748b;
    --border: #e2e8f0; --teal: #0d9488; --blue: #2563eb;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 28px; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    line-height: 1.45;
  }}
  .container {{ max-width: 1240px; margin: 0 auto; }}
  header {{
    display: flex; justify-content: space-between; align-items: baseline;
    border-bottom: 2px solid var(--border); padding-bottom: 14px; margin-bottom: 22px;
  }}
  h1 {{ margin: 0; font-size: 1.6rem; }}
  .subtitle {{ color: var(--muted); font-size: 0.92rem; }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 14px; margin-bottom: 24px;
  }}
  .kpi {{
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 14px 16px;
  }}
  .kpi-label {{ color: var(--muted); font-size: 0.78rem; text-transform: uppercase; }}
  .kpi-val {{ font-size: 1.5rem; font-weight: 700; margin-top: 4px; }}
  .downloads {{
    margin-bottom: 22px; font-size: 0.9rem; color: var(--muted);
  }}
  .downloads a {{
    display: inline-block; margin-right: 12px; padding: 6px 12px;
    border: 1px solid var(--border); border-radius: 6px; background: var(--card);
    color: var(--blue); text-decoration: none; font-weight: 600;
  }}
  .plots-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr));
    gap: 18px; margin-bottom: 28px;
  }}
  .plot-card {{
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 12px;
  }}
  .legend {{
    font-size: 0.8rem; color: var(--muted); margin-top: 8px; text-align: center;
  }}
  .dot {{
    display: inline-block; width: 9px; height: 9px; border-radius: 50%;
    margin: 0 4px 0 10px;
  }}
  .hits-grid {{
    display: grid; grid-template-columns: repeat(auto-fill, minmax(275px, 1fr));
    gap: 16px;
  }}
  .hit-card {{
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 14px; display: flex; flex-direction: column; gap: 8px;
  }}
  .hit-header {{ display: flex; justify-content: space-between; align-items: center; }}
  .hit-rank {{ font-weight: 700; color: var(--text); }}
  .badges {{ display: flex; flex-wrap: wrap; gap: 4px; justify-content: flex-end; }}
  .badge {{
    font-size: 0.7rem; font-weight: 600; padding: 2px 7px; border-radius: 999px;
  }}
  .badge-teal {{ background: #ccfbf1; color: #115e59; }}
  .badge-blue {{ background: #dbeafe; color: #1e40af; }}
  .badge-indigo {{ background: #e0e7ff; color: #3730a3; }}
  .badge-green {{ background: #dcfce7; color: #166534; }}
  .badge-amber {{ background: #fef3c7; color: #92400e; }}
  .mol-svg {{ display: flex; justify-content: center; background: #fcfcfd; }}
  .smiles-box {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.74rem;
    color: #334155; background: #f1f5f9; padding: 5px 7px; border-radius: 5px;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }}
  .metrics-grid {{
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px;
    font-size: 0.78rem; text-align: center;
  }}
  .metrics-grid div {{
    background: #f8fafc; border-radius: 6px; padding: 4px;
  }}
  .metrics-grid span {{ display: block; color: var(--muted); font-size: 0.68rem; }}
  .extra-meta {{ font-size: 0.76rem; color: var(--muted); }}
</style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <h1>OpenDeNovo Automated Triage Dashboard</h1>
      <div class="subtitle">Project: <strong>{project}</strong> | Mode: {mode}</div>
    </div>
    <div class="subtitle">Self-contained HTML5 Report</div>
  </header>

  <section class="kpi-grid">
    <div class="kpi">
      <div class="kpi-label">Input Unique</div>
      <div class="kpi-val">{summary.get("unique_input_count", 0)}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Stage 1 Passed</div>
      <div class="kpi-val">{summary.get("stage1_passed_count", 0)}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Pareto Front 1</div>
      <div class="kpi-val">{summary.get("pareto_front1_count", 0)}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Final Prioritized</div>
      <div class="kpi-val">{summary.get("final_passed_count", 0)}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Mean QED / SA</div>
      <div class="kpi-val">{summary.get("mean_qed", 0.0):.2f} /
        {summary.get("mean_sa_score", 0.0):.2f}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">AiZynth Solved</div>
      <div class="kpi-val">{retro_display}</div>
    </div>
  </section>

  <div class="downloads">
    <strong>Exports:</strong>
    <a href="triaged_hits.csv">triaged_hits.csv</a>
    <a href="triaged_hits.sdf">triaged_hits.sdf</a>
    <a href="triage_summary.json">triage_summary.json</a>
  </div>

  <section class="plots-grid">
    <div class="plot-card">
      {pca_svg}
      <div class="legend">
        <span class="dot" style="background:#0d9488"></span>Pareto Front 1
        <span class="dot" style="background:#2563eb"></span>Passed Filter
        <span class="dot" style="background:#94a3b8"></span>Filtered Out
      </div>
    </div>
    <div class="plot-card">
      {pareto_svg}
      <div class="legend">
        <span class="dot" style="background:#0d9488"></span>Pareto Front 1
        <span class="dot" style="background:#2563eb"></span>Passed Filter
        <span class="dot" style="background:#94a3b8"></span>Filtered Out
      </div>
    </div>
  </section>

  <h2>Top Prioritized Candidates ({len(top_hits)})</h2>
  <section class="hits-grid">
    {"".join(cards_html)}
  </section>
</div>
</body>
</html>
"""
    out_html.write_text(doc, encoding="utf-8")
    return out_html
