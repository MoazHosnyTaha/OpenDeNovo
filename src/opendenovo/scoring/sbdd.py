"""Structure-based de novo design (SBDD) docking scorer powered by Uni-Dock."""

from __future__ import annotations

import hashlib
import logging
import re
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem

from opendenovo._proc import run_command
from opendenovo.config import MoleculePrepConfig, TransformType
from opendenovo.prep.molecule import MoleculePreparer
from opendenovo.scoring.base import BaseScorer, ScorerRegistry

logger = logging.getLogger(__name__)

POSE_SUFFIXES = (".pdbqt", ".sdf")


def pose_key(smiles: str) -> str:
    """Stable file stem identifying a molecule's saved docking pose.

    Derived from the RDKit canonical SMILES so that the docking scorer (which
    receives generator SMILES) and the triage stage (which holds canonical SMILES)
    agree on the file name without any shared state.
    """
    mol = Chem.MolFromSmiles(smiles)
    canonical = Chem.MolToSmiles(mol) if mol is not None else smiles
    return hashlib.sha1(canonical.encode("utf-8")).hexdigest()[:16]


def find_pose(poses_dir: str | Path | None, smiles: str) -> Path | None:
    """Return the saved docking pose for ``smiles`` in ``poses_dir`` if present."""
    if poses_dir is None:
        return None
    key = pose_key(smiles)
    for suffix in POSE_SUFFIXES:
        candidate = Path(poses_dir) / f"{key}{suffix}"
        if candidate.is_file():
            return candidate
    return None


_VINA_RESULT_RE = re.compile(r"REMARK\s+VINA\s+RESULT:\s*([+-]?\d+(?:\.\d+)?)")
_SDF_SCORE_PROPS = (
    "docking_score",
    "ENERGY",
    "minimizedAffinity",
    "score",
    "VINA_SCORE",
)


def _first_line(text: str) -> str:
    """First informative line of a tool's output (drops banners and boilerplate)."""
    for raw in text.splitlines():
        line = raw.strip()
        if line:
            return line.removeprefix("An error occurred:").strip() or line
    return "no error output"


def parse_pdbqt_affinity(path: Path) -> float | None:
    """Extract the top (lowest) binding energy in kcal/mol from a PDBQT file."""
    if not path.is_file():
        return None
    energies: list[float] = []
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            match = _VINA_RESULT_RE.search(line)
            if match:
                energies.append(float(match.group(1)))
    return min(energies) if energies else None


def parse_sdf_affinity(path: Path) -> float | None:
    """Extract the best docking energy in kcal/mol from a docked SDF file."""
    if not path.is_file():
        return None
    energies: list[float] = []
    supplier = Chem.SDMolSupplier(str(path), removeHs=False, sanitize=False)
    for mol in supplier:
        if mol is None:
            continue
        for prop in _SDF_SCORE_PROPS:
            if mol.HasProp(prop):
                raw_val = mol.GetProp(prop).strip().split()[0]
                try:
                    energies.append(float(raw_val))
                    break
                except ValueError:
                    continue
        else:
            if mol.HasProp("REMARK"):
                match = _VINA_RESULT_RE.search(mol.GetProp("REMARK"))
                if match:
                    energies.append(float(match.group(1)))
    return min(energies) if energies else None


def _mol_to_pdbqt(
    mol: Chem.Mol,
    sdf_path: Path,
    pdbqt_path: Path,
    obabel_executable: str = "obabel",
) -> bool:
    """Convert a 3D RDKit molecule to PDBQT via Meeko or Open Babel."""
    try:
        from meeko import MoleculePreparation, PDBQTWriterLegacy

        prep = MoleculePreparation()
        mol_setups = prep.prepare(mol)
        for setup in mol_setups:
            pdbqt_str, is_ok, _ = PDBQTWriterLegacy.write_string(setup)
            if is_ok and pdbqt_str:
                pdbqt_path.write_text(pdbqt_str, encoding="utf-8")
                return True
    except ImportError:
        pass
    except Exception as exc:
        logger.debug("Meeko conversion failed for %s: %s", sdf_path.name, exc)

    writer = Chem.SDWriter(str(sdf_path))
    writer.write(mol)
    writer.close()

    obabel_bin = shutil.which(obabel_executable)
    if obabel_bin is None:
        return False

    proc = run_command(
        [obabel_bin, str(sdf_path), "-O", str(pdbqt_path)],
        timeout=120,
        label="Open Babel",
    )
    return (
        proc.returncode == 0 and pdbqt_path.is_file() and pdbqt_path.stat().st_size > 0
    )


@ScorerRegistry.register("unidock")
class UniDockScorer(BaseScorer):
    """GPU-accelerated batch molecular docking scorer using Uni-Dock."""

    paradigm = "sbdd"

    def __init__(
        self,
        receptor_path: str | Path,
        box_center: Sequence[float],
        box_size: Sequence[float] = (20.0, 20.0, 20.0),
        scoring_function: str = "vina",
        search_mode: str = "balance",
        exhaustiveness: int = 8,
        num_modes: int = 3,
        unidock_executable: str = "unidock",
        obabel_executable: str = "obabel",
        ligand_format: str = "pdbqt",
        keep_poses_dir: str | Path | None = None,
        prep_config: MoleculePrepConfig | None = None,
        timeout_seconds: int = 3600,
        n_jobs: int = 1,
        transform: TransformType = TransformType.REVERSE_SIGMOID,
        low: float = -12.0,
        high: float = -5.0,
        **params: Any,
    ) -> None:
        super().__init__(transform=transform, low=low, high=high, **params)
        self.receptor_path = Path(receptor_path)
        self.box_center = tuple(float(v) for v in box_center)
        self.box_size = tuple(float(v) for v in box_size)
        if len(self.box_center) != 3 or len(self.box_size) != 3:
            raise ValueError("box_center and box_size must each have 3 coordinates.")
        self.scoring_function = scoring_function
        self.search_mode = search_mode
        self.exhaustiveness = int(exhaustiveness)
        self.num_modes = int(num_modes)
        self.unidock_executable = unidock_executable
        self.obabel_executable = obabel_executable
        self.ligand_format = ligand_format.lower()
        self.keep_poses_dir = Path(keep_poses_dir) if keep_poses_dir else None
        self.timeout_seconds = int(timeout_seconds)
        self.last_error: str | None = None
        self.n_jobs = max(1, int(n_jobs))
        prep_cfg = prep_config or MoleculePrepConfig(
            generate_3d=True,
            max_variants=1,
            filter_pains=False,
            mw_range=(50.0, 1200.0),
            logp_range=(-5.0, 10.0),
        )
        self.preparer = MoleculePreparer(prep_cfg)

    def build_command(self, ligand_index: Path, out_dir: Path) -> list[str]:
        """Construct the Uni-Dock CLI command for a batch ligand index."""
        cx, cy, cz = self.box_center
        sx, sy, sz = self.box_size
        return [
            self.unidock_executable,
            "--receptor",
            str(self.receptor_path),
            "--ligand_index",
            str(ligand_index),
            "--scoring",
            self.scoring_function,
            "--search_mode",
            self.search_mode,
            "--center_x",
            f"{cx:.4f}",
            "--center_y",
            f"{cy:.4f}",
            "--center_z",
            f"{cz:.4f}",
            "--size_x",
            f"{sx:.4f}",
            "--size_y",
            f"{sy:.4f}",
            "--size_z",
            f"{sz:.4f}",
            "--exhaustiveness",
            str(self.exhaustiveness),
            "--num_modes",
            str(self.num_modes),
            "--dir",
            str(out_dir),
        ]

    def _prepare_batch_files(
        self,
        smiles_list: Sequence[str],
        in_dir: Path,
    ) -> dict[int, Path]:
        """Prepare 3D ligand files (PDBQT or SDF) and return index -> path map."""
        ligand_files: dict[int, Path] = {}
        prepared = self.preparer.prepare_batch(smiles_list, n_jobs=self.n_jobs)

        for idx, rec in enumerate(prepared):
            if not rec.passed or not rec.mols_3d:
                continue
            mol_3d = rec.mols_3d[0]
            stem = f"lig_{idx:05d}"
            sdf_path = in_dir / f"{stem}.sdf"

            if self.ligand_format == "sdf":
                writer = Chem.SDWriter(str(sdf_path))
                writer.write(mol_3d)
                writer.close()
                ligand_files[idx] = sdf_path
            else:
                pdbqt_path = in_dir / f"{stem}.pdbqt"
                if _mol_to_pdbqt(
                    mol_3d,
                    sdf_path=sdf_path,
                    pdbqt_path=pdbqt_path,
                    obabel_executable=self.obabel_executable,
                ):
                    ligand_files[idx] = pdbqt_path
        return ligand_files

    def _run_unidock(self, cmd: list[str]) -> subprocess.CompletedProcess[str]:
        """Execute Uni-Dock subprocess."""
        return run_command(cmd, timeout=self.timeout_seconds, label="Uni-Dock")

    def _locate_output(
        self, out_dir: Path, input_file: Path
    ) -> tuple[Path, float] | None:
        """Locate Uni-Dock's output for an input ligand and parse its best energy."""
        stem = input_file.stem
        for cand in (out_dir / f"{stem}_out.pdbqt", out_dir / f"{stem}.pdbqt"):
            energy = parse_pdbqt_affinity(cand)
            if energy is not None:
                return cand, energy
        for cand in (out_dir / f"{stem}_out.sdf", out_dir / f"{stem}.sdf"):
            energy = parse_sdf_affinity(cand)
            if energy is not None:
                return cand, energy
        return None

    def _extract_energy(self, out_dir: Path, input_file: Path) -> float | None:
        """Locate and parse Uni-Dock output file for a given input ligand."""
        found = self._locate_output(out_dir, input_file)
        return found[1] if found else None

    def _score_batch(self, smiles_list: Sequence[str]) -> np.ndarray:
        scores = np.full(len(smiles_list), np.nan, dtype=np.float64)
        if not self.receptor_path.is_file():
            raise FileNotFoundError(
                f"Receptor file not found for UniDockScorer: {self.receptor_path}"
            )
        if shutil.which(self.unidock_executable) is None:
            raise FileNotFoundError(
                f"Uni-Dock executable '{self.unidock_executable}' not found in PATH."
            )

        with tempfile.TemporaryDirectory(prefix="opendenovo_unidock_") as tmp_dir:
            work_dir = Path(tmp_dir)
            in_dir = work_dir / "ligands_in"
            out_dir = work_dir / "docked_out"
            in_dir.mkdir(parents=True, exist_ok=True)
            out_dir.mkdir(parents=True, exist_ok=True)

            ligand_files = self._prepare_batch_files(smiles_list, in_dir)
            if not ligand_files:
                return scores

            index_file = work_dir / "ligand_index.txt"
            index_file.write_text(
                "\n".join(str(p) for p in ligand_files.values()) + "\n",
                encoding="utf-8",
            )

            cmd = self.build_command(index_file, out_dir)
            proc = self._run_unidock(cmd)
            if proc.returncode != 0:
                self.last_error = _first_line(proc.stderr or proc.stdout)
                logger.warning(
                    "Uni-Dock exited with code %s: %s", proc.returncode, self.last_error
                )
                logger.debug("Full Uni-Dock stderr:\n%s", proc.stderr)
                return scores

            if self.keep_poses_dir is not None:
                self.keep_poses_dir.mkdir(parents=True, exist_ok=True)
            for idx, lig_path in ligand_files.items():
                found = self._locate_output(out_dir, lig_path)
                if found is None:
                    continue
                pose_file, energy = found
                scores[idx] = energy
                if self.keep_poses_dir is not None:
                    # Name by molecule, not by per-batch ligand index: batch indices
                    # restart at 0 every call, so index-named poses overwrote each
                    # other and could never be matched back to a molecule.
                    dest = self.keep_poses_dir / (
                        pose_key(smiles_list[idx]) + pose_file.suffix
                    )
                    for stale in POSE_SUFFIXES:  # Drop a pose in the other format.
                        (self.keep_poses_dir / (dest.stem + stale)).unlink(
                            missing_ok=True
                        )
                    shutil.copy2(pose_file, dest)

        return scores
