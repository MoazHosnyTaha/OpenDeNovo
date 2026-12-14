"""Plain-language summary of a configuration (for review screens and reports)."""

from __future__ import annotations

from typing import Any

_MODE_NAMES = {"sbdd": "Structure-based", "lbdd": "Ligand-based", "hybrid": "Hybrid"}


def _get(data: dict[str, Any], path: str, default: Any = None) -> Any:
    node: Any = data
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def _nums(values: Any) -> str:
    return ", ".join(f"{float(v):g}" for v in values) if values else "-"


def describe_config(data: dict[str, Any]) -> list[tuple[str, str, str]]:
    """``[(group, label, value)]`` describing what a run with ``data`` will do."""
    mode = str(data.get("mode", "hybrid"))
    rows: list[tuple[str, str, str]] = [
        ("Run", "Workflow", _MODE_NAMES.get(mode, mode)),
        ("Run", "Project", str(data.get("project_name", ""))),
        ("Run", "Output folder", str(data.get("output_dir", ""))),
        (
            "Run",
            "Device",
            f"{data.get('device', 'cpu')}, {data.get('n_jobs', 1)} CPU workers",
        ),
    ]
    steps = _get(data, "generator.n_steps")
    batch = _get(data, "generator.batch_size")
    engine = _get(data, "generator.engine", "")
    total = (
        f" (up to {int(steps) * int(batch):,} molecules scored)"
        if steps and batch
        else ""
    )
    rows.append(("Generator", "Engine", str(engine)))
    rows.append(("Generator", "Steps × batch", f"{steps} × {batch}{total}"))
    if "sbdd" in data:
        rows += [
            (
                "Docking",
                "Receptor",
                str(_get(data, "sbdd.receptor_path") or "not chosen"),
            ),
            ("Docking", "Box centre (Å)", _nums(_get(data, "sbdd.box_center"))),
            ("Docking", "Box size (Å)", _nums(_get(data, "sbdd.box_size"))),
            (
                "Docking",
                "Settings",
                f"{_get(data, 'sbdd.scoring_function')}, "
                f"{_get(data, 'sbdd.search_mode')} search, "
                f"exhaustiveness {_get(data, 'sbdd.exhaustiveness')}",
            ),
        ]
    if "lbdd" in data:
        rows += [
            (
                "Known actives",
                "File",
                str(_get(data, "lbdd.reference_ligands_path") or "not chosen"),
            ),
            ("Known actives", "Shape engine", str(_get(data, "lbdd.shape_engine"))),
        ]
    objectives = [
        f"{c.get('name')} ({c.get('weight', 1):g})" for c in data.get("scoring", [])
    ]
    rows.append(
        ("Objectives", "Combined by", f"{data.get('aggregation', 'weighted_sum')}")
    )
    rows.append(("Objectives", "Objectives (weight)", ", ".join(objectives) or "none"))
    t = data.get("triage", {})
    rows += [
        (
            "Filters",
            "Drug-likeness",
            f"QED ≥ {t.get('min_qed')}, SA ≤ {t.get('max_sa_score')}, "
            f"Lipinski violations ≤ {t.get('lipinski_max_violations')}",
        ),
        (
            "Filters",
            "Alerts",
            f"PAINS {'on' if t.get('filter_pains') else 'off'}, "
            f"Brenk {'on' if t.get('filter_brenk') else 'off'}",
        ),
        (
            "Filters",
            "Second opinion",
            ", ".join(
                name
                for name, key in (
                    ("GNINA", "run_gnina"),
                    ("PLIP", "run_plip"),
                    ("retrosynthesis", "run_retrosynthesis"),
                )
                if t.get(key)
            )
            or "none",
        ),
    ]
    return rows
