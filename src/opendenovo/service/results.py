"""Read finished campaigns back as plain data for a results view."""

from __future__ import annotations

import csv
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rdkit import Chem

from opendenovo.poses import pose_to_mol
from opendenovo.reporting.html import mol_to_svg

_BOOL_COLUMNS = {
    "passed_all",
    "passed_stage1",
    "veber_pass",
    "pains_alert",
    "brenk_alert",
    "passed_gnina",
    "passed_plip",
    "retro_solved",
    "passed_retro",
}
_LIST_COLUMNS = {"plip_interactions", "retro_precursors_in_stock"}
_TEXT_COLUMNS = {"canonical_smiles", "scaffold", "rejection_reason", "pose_path"}


def _summarize(campaign_json: Path) -> dict[str, Any]:
    folder = campaign_json.parent
    stamp = datetime.fromtimestamp(campaign_json.stat().st_mtime, UTC).isoformat()
    base: dict[str, Any] = {"path": str(folder), "name": folder.name, "modified": stamp}
    try:
        data = json.loads(campaign_json.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {**base, "status": "unreadable", "error": "campaign.json is damaged"}
    decisions = {d.get("name"): d.get("value") for d in data.get("decisions", [])}
    triage = data.get("triage") or {}
    generation = data.get("generation") or {}
    request = data.get("request") or {}
    return {
        **base,
        "status": data.get("status", "unknown"),
        "kind": data.get("kind", "auto"),
        "pdb_id": data.get("pdb_id", ""),
        "project_name": request.get("project_name") or data.get("pdb_id", ""),
        "mode": decisions.get("mode") or request.get("mode"),
        "elapsed_seconds": data.get("elapsed_seconds", 0.0),
        "unique_molecules": generation.get("unique_molecules"),
        "best_score": generation.get("best_score"),
        "hits": triage.get("final_passed"),
        "report_html": data.get("report_html"),
        "error": data.get("error"),
    }


def list_campaigns(root: str | Path, max_depth: int = 2) -> list[dict[str, Any]]:
    """Campaigns found under ``root`` (newest first), one summary dict each.

    A campaign is any folder holding a ``campaign.json``. Damaged files are listed
    with ``status: "unreadable"`` instead of being skipped or raising.
    """
    root = Path(root)
    if not root.is_dir():
        return []
    found: list[Path] = []

    def walk(folder: Path, depth: int) -> None:
        candidate = folder / "campaign.json"
        if candidate.is_file():
            found.append(candidate)
            return  # Do not look inside a campaign (it has nested outputs).
        if depth >= max_depth:
            return
        try:
            children = sorted(p for p in folder.iterdir() if p.is_dir())
        except OSError:
            return
        for child in children:
            walk(child, depth + 1)

    walk(root, 0)
    summaries = [_summarize(p) for p in found]
    return sorted(summaries, key=lambda s: s["modified"], reverse=True)


def _coerce(column: str, value: str) -> Any:
    if column in _LIST_COLUMNS:
        return [v for v in value.split(";") if v]
    if value == "":
        return None
    if column in _BOOL_COLUMNS:
        return value.strip().lower() == "true"
    if column in _TEXT_COLUMNS:
        return value
    try:
        number = float(value)
    except ValueError:
        return value
    return int(number) if number.is_integer() and "." not in value else number


def _find_hits_csv(path: Path) -> Path:
    if path.is_file():
        return path
    for candidate in (
        path / "triage" / "triaged_hits.csv",
        path / "triaged_hits.csv",
    ):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"No triaged_hits.csv found in {path}")


def load_hits(
    path: str | Path,
    only_passed: bool = True,
    sort_by: str | None = None,
    descending: bool | None = None,
    offset: int = 0,
    limit: int | None = None,
) -> dict[str, Any]:
    """Triaged hits as typed rows.

    ``path`` is a campaign folder, its ``triage`` folder, or the CSV itself.
    Rows are in triage order (best first) unless ``sort_by`` names a column; missing
    values sort last. ``total`` counts all matching rows before paging.
    """
    csv_path = _find_hits_csv(Path(path))
    with csv_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = list(reader.fieldnames or [])
        rows = [
            {col: _coerce(col, raw.get(col) or "") for col in columns} for raw in reader
        ]
    if only_passed and "passed_all" in columns:
        rows = [r for r in rows if r["passed_all"]]
    if sort_by is not None:
        if sort_by not in columns:
            raise KeyError(f"Unknown column '{sort_by}'. Columns: {', '.join(columns)}")
        # Docking energy sorts best-first ascending; scores/QED descending.
        desc = (
            descending
            if descending is not None
            else sort_by
            in {
                "raw_score",
                "qed",
                "gnina_cnn_score",
                "gnina_cnn_affinity",
            }
        )
        present = [r for r in rows if r[sort_by] is not None]
        absent = [r for r in rows if r[sort_by] is None]
        present.sort(key=lambda r: r[sort_by], reverse=desc)
        rows = present + absent
    total = len(rows)
    stop = None if limit is None else offset + limit
    rows = rows[offset:stop]
    folder = csv_path.parent
    sdf = folder / "triaged_hits.sdf"
    report = folder / "triage_report.html"
    return {
        "columns": columns,
        "rows": rows,
        "total": total,
        "csv_path": str(csv_path),
        "sdf_path": str(sdf) if sdf.is_file() else None,
        "report_path": str(report) if report.is_file() else None,
    }


def _find_molecules_csv(campaign: Path) -> Path | None:
    manifest = campaign / "campaign.json"
    if manifest.is_file():
        try:
            recorded = (
                json.loads(manifest.read_text(encoding="utf-8")).get("generation") or {}
            ).get("molecules_csv")
        except (OSError, ValueError):
            recorded = None
        if recorded and Path(recorded).is_file():
            return Path(recorded)
    for candidate in (
        campaign / "generated_molecules.csv",
        campaign / "generation" / "generated_molecules.csv",
    ):
        if candidate.is_file():
            return candidate
    return None


def load_score_history(path: str | Path) -> dict[str, list[float]]:
    """Per-step best and mean score of a campaign's generation (for progress charts).

    Returns ``{"best": [...], "mean": [...]}`` indexed by step order; empty lists when
    the generation table is missing.
    """
    csv_path = _find_molecules_csv(Path(path))
    if csv_path is None:
        return {"best": [], "mean": []}
    by_step: dict[int, list[float]] = {}
    with csv_path.open(encoding="utf-8", newline="") as handle:
        for rec in csv.DictReader(handle):
            try:
                step = int(float(rec["step"]))
                score = float(rec["raw_score"])
            except (KeyError, TypeError, ValueError):
                continue
            by_step.setdefault(step, []).append(score)
    steps = sorted(by_step)
    return {
        "best": [max(by_step[s]) for s in steps],
        "mean": [sum(by_step[s]) / len(by_step[s]) for s in steps],
    }


def depict_smiles(smiles: str, width: int = 230, height: int = 150) -> str:
    """2D structure drawing as SVG text (for table cells and cards)."""
    return mol_to_svg(smiles, width, height)


def pose_molblock(pose_path: str | Path | None, smiles: str) -> str | None:
    """A docked pose as a MOL block (for a 3D viewer), or None if unavailable."""
    mol = pose_to_mol(pose_path, smiles)
    return Chem.MolToMolBlock(mol) if mol is not None else None
