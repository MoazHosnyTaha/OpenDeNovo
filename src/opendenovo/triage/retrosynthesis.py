"""Stage 3 triage: parallel AiZynthFinder retrosynthetic route verification."""

from __future__ import annotations

import csv
import gzip
import json
import logging
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rdkit import Chem

from opendenovo._proc import run_command
from opendenovo.config import TriageConfig
from opendenovo.triage.filters import TriagedMolecule

logger = logging.getLogger(__name__)


def _canonicalize(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol, canonical=True) if mol is not None else smiles.strip()


def _extract_in_stock_precursors(tree: dict[str, Any]) -> list[str]:
    """Recursively collect purchasable leaf precursor SMILES from a route tree."""
    leaves: list[str] = []
    stack = [tree]
    while stack:
        node = stack.pop()
        if not isinstance(node, dict):
            continue
        children = node.get("children") or []
        if not children and node.get("type") == "mol" and node.get("in_stock"):
            smi = str(node.get("smiles") or "").strip()
            if smi:
                leaves.append(smi)
        else:
            stack.extend(children)
    return sorted(set(leaves))


def parse_aizynth_output(path: Path) -> dict[str, dict[str, Any]]:
    """Parse AiZynthFinder JSON/JSON.GZ or CSV output into canonical SMILES map."""
    if not path.is_file():
        return {}

    suffixes = [s.lower() for s in path.suffixes]
    if suffixes and suffixes[-1] == ".csv":
        return _parse_aizynth_csv(path)

    if suffixes[-2:] == [".json", ".gz"] or (suffixes and suffixes[-1] == ".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            raw = json.load(handle)
    else:
        raw = json.loads(path.read_text(encoding="utf-8"))

    records: list[dict[str, Any]] = []
    if isinstance(raw, list):
        records = [r for r in raw if isinstance(r, dict)]
    elif isinstance(raw, dict):
        if "data" in raw and isinstance(raw["data"], list):
            records = [r for r in raw["data"] if isinstance(r, dict)]
        elif "target" in raw and isinstance(raw["target"], list):
            keys = list(raw.keys())
            n = len(raw["target"])
            for i in range(n):
                records.append({k: raw[k][i] for k in keys if i < len(raw[k])})
        elif "target" in raw:
            records = [raw]

    out: dict[str, dict[str, Any]] = {}
    for entry in records:
        smi = str(entry.get("target") or entry.get("smiles") or "").strip()
        if not smi:
            continue
        canonical = _canonicalize(smi)
        solved = bool(entry.get("is_solved", False))
        steps_raw = entry.get("number_of_steps")
        steps = int(steps_raw) if steps_raw is not None else None
        score_raw = entry.get("top_score")
        score = float(score_raw) if score_raw is not None else None

        precursors: list[str] = []
        trees = entry.get("trees")
        if isinstance(trees, list) and trees:
            precursors = _extract_in_stock_precursors(trees[0])
        elif isinstance(entry.get("precursors_in_stock"), list):
            precursors = [str(p) for p in entry["precursors_in_stock"]]

        out[canonical] = {
            "is_solved": solved,
            "number_of_steps": steps,
            "top_score": score,
            "precursors_in_stock": precursors,
        }
    return out


def _parse_aizynth_csv(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            smi = (row.get("target") or row.get("smiles") or "").strip()
            if not smi:
                continue
            canonical = _canonicalize(smi)
            solved_str = str(row.get("is_solved", "")).strip().lower()
            solved = solved_str in {"true", "1", "yes"}
            steps_val = row.get("number_of_steps")
            score_val = row.get("top_score")
            precursors_raw = (row.get("precursors_in_stock") or "").strip()
            precursors = (
                [p.strip() for p in precursors_raw.split(";") if p.strip()]
                if precursors_raw
                else []
            )
            out[canonical] = {
                "is_solved": solved,
                "number_of_steps": int(float(steps_val)) if steps_val else None,
                "top_score": float(score_val) if score_val else None,
                "precursors_in_stock": precursors,
            }
    return out


class AiZynthFinderRunner:
    """Runs parallel AiZynthFinder retrosynthesis on top-K triaged candidates."""

    def __init__(self, triage_config: TriageConfig) -> None:
        self.triage = triage_config

    def build_command(self, smiles_file: Path, output_file: Path) -> list[str]:
        """Build parallel aizynthcli command."""
        if self.triage.aizynth_config_path is None:
            raise ValueError(
                "triage.aizynth_config_path must be set when run_retrosynthesis=True."
            )
        return [
            self.triage.aizynth_executable,
            "--config",
            str(self.triage.aizynth_config_path),
            "--smiles",
            str(smiles_file),
            "--output",
            str(output_file),
            "--nproc",
            str(self.triage.aizynth_nproc),
        ]

    def _run_aizynth(self, cmd: list[str]) -> subprocess.CompletedProcess[str]:
        return run_command(
            cmd, timeout=self.triage.tool_timeout_seconds, label="AiZynthFinder"
        )

    def evaluate(self, records: Sequence[TriagedMolecule]) -> float:
        """Run retrosynthesis in-place on top-K hits and return solved fraction."""
        if self.triage.aizynth_config_path is None:
            raise ValueError(
                "triage.aizynth_config_path is required when run_retrosynthesis=True."
            )
        if not self.triage.aizynth_config_path.is_file():
            raise FileNotFoundError(
                f"AiZynthFinder config not found: {self.triage.aizynth_config_path}"
            )
        if shutil.which(self.triage.aizynth_executable) is None:
            raise FileNotFoundError(
                f"AiZynthFinder executable '{self.triage.aizynth_executable}' "
                "not found in PATH."
            )

        candidates = [r for r in records if r.passed_all][
            : self.triage.top_k_retrosynthesis
        ]
        if not candidates:
            return 0.0

        with tempfile.TemporaryDirectory(prefix="opendenovo_aizynth_") as tmp:
            work_dir = Path(tmp)
            smi_file = work_dir / "targets.smi"
            smi_file.write_text(
                "\n".join(r.canonical_smiles for r in candidates) + "\n",
                encoding="utf-8",
            )
            out_file = work_dir / "aizynth_out.json.gz"
            cmd = self.build_command(smi_file, out_file)
            proc = self._run_aizynth(cmd)
            if proc.returncode != 0:
                logger.warning(
                    "AiZynthFinder exited with code %s: %s",
                    proc.returncode,
                    proc.stderr.strip(),
                )
                return 0.0

            parsed = parse_aizynth_output(out_file)
            solved_count = 0
            for rec in candidates:
                info = parsed.get(rec.canonical_smiles)
                if info is None:
                    rec.retro_solved = False
                    rec.passed_retro = not self.triage.require_solved_route
                else:
                    is_solved = bool(info["is_solved"])
                    steps = info["number_of_steps"]
                    within_steps = (
                        steps is None or steps <= self.triage.aizynth_max_steps
                    )
                    rec.retro_solved = is_solved
                    rec.retro_steps = steps
                    rec.retro_score = info["top_score"]
                    rec.retro_precursors_in_stock = list(info["precursors_in_stock"])
                    if is_solved:
                        solved_count += 1
                    passed = (is_solved and within_steps) or (
                        not self.triage.require_solved_route
                    )
                    rec.passed_retro = passed
                    if not passed:
                        rec.passed_all = False
                        rec.rejection_reason = (
                            rec.rejection_reason or "retrosynthesis_unsolved"
                        )

        return round(solved_count / len(candidates), 4)
