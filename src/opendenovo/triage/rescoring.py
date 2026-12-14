"""Stage 2 triage: GNINA 1.3 CNN re-scoring and PLIP interaction filtering."""

from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import AllChem

from opendenovo._proc import run_command
from opendenovo.config import SBDDConfig, TriageConfig
from opendenovo.scoring.sbdd import find_pose
from opendenovo.triage.filters import TriagedMolecule

logger = logging.getLogger(__name__)


def _embed_fallback_3d(smiles: str, random_seed: int = 42) -> Chem.Mol | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol_3d = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = random_seed
    params.useSmallRingTorsions = True
    if AllChem.EmbedMolecule(mol_3d, params) != 0:
        params.useRandomCoords = True
        if AllChem.EmbedMolecule(mol_3d, params) != 0:
            return None
    if AllChem.MMFFHasAllMoleculeParams(mol_3d):
        AllChem.MMFFOptimizeMolecule(mol_3d, mmffVariant="MMFF94s", maxIters=200)
    else:
        AllChem.UFFOptimizeMolecule(mol_3d, maxIters=200)
    return mol_3d


def parse_gnina_sdf(path: Path) -> tuple[float | None, float | None, float | None]:
    """Parse (minimizedAffinity, CNNscore, CNNaffinity) for best pose in GNINA SDF."""
    if not path.is_file():
        return None, None, None

    best_tuple: tuple[float | None, float | None, float | None] = (None, None, None)
    best_cnn = -1.0
    supplier = Chem.SDMolSupplier(str(path), removeHs=False, sanitize=False)
    for mol in supplier:
        if mol is None:
            continue
        aff = (
            float(mol.GetProp("minimizedAffinity"))
            if mol.HasProp("minimizedAffinity")
            else None
        )
        cnn_s = float(mol.GetProp("CNNscore")) if mol.HasProp("CNNscore") else None
        cnn_a = (
            float(mol.GetProp("CNNaffinity")) if mol.HasProp("CNNaffinity") else None
        )
        rank_val = cnn_s if cnn_s is not None else (-aff if aff is not None else -1.0)
        if rank_val > best_cnn:
            best_cnn = rank_val
            best_tuple = (aff, cnn_s, cnn_a)
    return best_tuple


def attach_poses(records: Sequence[TriagedMolecule], poses_dir: Path | None) -> int:
    """Link each record to the Uni-Dock pose saved for that exact molecule.

    Returns the number of newly linked records.
    """
    if poses_dir is None:
        return 0
    linked = 0
    for rec in records:
        if rec.pose_path:
            continue
        pose = find_pose(poses_dir, rec.canonical_smiles)
        if pose is not None:
            rec.pose_path = str(pose)
            linked += 1
    return linked


class GninaRescorer:
    """Re-scores or re-docks top hits with GNINA 1.3 CNN scoring."""

    def __init__(
        self,
        sbdd_config: SBDDConfig,
        triage_config: TriageConfig,
        poses_dir: Path | None = None,
        random_seed: int = 42,
    ) -> None:
        self.sbdd = sbdd_config
        self.triage = triage_config
        self.poses_dir = poses_dir
        self.random_seed = random_seed

    def build_command(
        self, ligand_file: Path, out_sdf: Path, mode: str | None = None
    ) -> list[str]:
        """Construct the GNINA 1.3 CLI command."""
        mode = mode or self.triage.gnina_mode
        cmd = [
            self.triage.gnina_executable,
            "-r",
            str(self.sbdd.receptor_path),
            "-l",
            str(ligand_file),
            "--cnn_scoring",
            self.triage.gnina_cnn_scoring,
            "-o",
            str(out_sdf),
            "--seed",
            str(self.random_seed),
        ]
        if mode == "score_only":
            cmd.append("--score_only")
        elif mode == "minimize":
            cmd.append("--minimize")
        else:
            cx, cy, cz = self.sbdd.box_center
            sx, sy, sz = self.sbdd.box_size
            cmd.extend(
                [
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
                    str(self.sbdd.exhaustiveness),
                    "--num_modes",
                    str(self.sbdd.num_modes),
                ]
            )
        return cmd

    def _run_gnina(self, cmd: list[str]) -> subprocess.CompletedProcess[str]:
        return run_command(cmd, timeout=self.triage.tool_timeout_seconds, label="GNINA")

    @staticmethod
    def _strip_pdbqt_models(src: Path, dest: Path) -> Path:
        """Extract only the first pose without MODEL/ENDMDL tags for GNINA."""
        lines: list[str] = []
        in_first_model = False
        saw_model = False
        for line in src.read_text(encoding="utf-8", errors="ignore").splitlines(
            keepends=True
        ):
            tag = line.strip()
            if tag.startswith("MODEL"):
                if saw_model:
                    break
                saw_model = True
                in_first_model = True
                continue
            if tag.startswith("ENDMDL"):
                if in_first_model:
                    break
                continue
            lines.append(line)
        dest.write_text("".join(lines), encoding="utf-8")
        return dest

    def _resolve_ligand_input(
        self,
        rec: TriagedMolecule,
        idx: int,
        work_dir: Path,
    ) -> tuple[Path, str] | None:
        """Return ``(ligand_file, effective_mode)`` for one record.

        ``score_only``/``minimize`` are only meaningful on a pose that already sits in
        the pocket. Without a saved docking pose the freshly embedded conformer is at
        an arbitrary location, so scoring it in place yields meaningless numbers;
        those records are docked instead.
        """
        mode = self.triage.gnina_mode
        if mode != "dock" and rec.pose_path and Path(rec.pose_path).is_file():
            pose_file = Path(rec.pose_path)
            if pose_file.suffix.lower() == ".pdbqt":
                return (
                    self._strip_pdbqt_models(
                        pose_file, work_dir / f"hit_{idx:05d}_model1.pdbqt"
                    ),
                    mode,
                )
            return pose_file, mode

        mol_3d = _embed_fallback_3d(rec.canonical_smiles, random_seed=self.random_seed)
        if mol_3d is None:
            return None
        sdf_path = work_dir / f"hit_{idx:05d}_in.sdf"
        writer = Chem.SDWriter(str(sdf_path))
        writer.write(mol_3d)
        writer.close()
        if mode != "dock":
            logger.warning(
                "No saved docking pose for %s; docking with GNINA instead of '%s'.",
                rec.canonical_smiles,
                mode,
            )
        return sdf_path, "dock"

    def rescore(
        self,
        records: Sequence[TriagedMolecule],
        output_poses_dir: Path | None = None,
    ) -> None:
        """Evaluate top-K Stage 1 passing records with GNINA 1.3 in-place."""
        if not self.sbdd.receptor_path.is_file():
            raise FileNotFoundError(
                f"Receptor not found for GNINA: {self.sbdd.receptor_path}"
            )
        if shutil.which(self.triage.gnina_executable) is None:
            raise FileNotFoundError(
                f"GNINA executable '{self.triage.gnina_executable}' not found in PATH."
            )

        candidates = [r for r in records if r.passed_stage1][
            : self.triage.top_k_rescore
        ]
        if not candidates:
            return
        attach_poses(candidates, self.poses_dir)

        with tempfile.TemporaryDirectory(prefix="opendenovo_gnina_") as tmp:
            work_dir = Path(tmp)
            for idx, rec in enumerate(candidates):
                resolved = self._resolve_ligand_input(rec, idx, work_dir)
                if resolved is None:
                    rec.passed_gnina = False
                    rec.passed_all = False
                    continue
                lig_in, mode = resolved

                out_sdf = work_dir / f"hit_{idx:05d}_gnina.sdf"
                cmd = self.build_command(lig_in, out_sdf, mode)
                proc = self._run_gnina(cmd)
                if proc.returncode != 0:
                    logger.warning(
                        "GNINA failed for %s: %s",
                        rec.canonical_smiles,
                        proc.stderr.strip(),
                    )
                    rec.passed_gnina = False
                    rec.passed_all = False
                    continue

                aff, cnn_score, cnn_aff = parse_gnina_sdf(out_sdf)
                rec.gnina_affinity = aff
                rec.gnina_cnn_score = cnn_score
                rec.gnina_cnn_affinity = cnn_aff

                if output_poses_dir is not None and out_sdf.is_file():
                    output_poses_dir.mkdir(parents=True, exist_ok=True)
                    dest = output_poses_dir / out_sdf.name
                    shutil.copy2(out_sdf, dest)
                    rec.pose_path = str(dest)

                passed = (
                    cnn_score is not None
                    and cnn_score >= self.triage.gnina_min_cnn_score
                )
                rec.passed_gnina = passed
                if not passed:
                    rec.passed_all = False
                    rec.rejection_reason = rec.rejection_reason or "gnina_cnn_below_min"


_PLIP_TAG_MAP = {
    "hydrogen_bond": "HBond",
    "hydrophobic_interaction": "Hydrophobic",
    "salt_bridge": "SaltBridge",
    "pi_stack": "PiStacking",
    "pi_cation_interaction": "PiCation",
    "halogen_bond": "HalogenBond",
    "water_bridge": "WaterBridge",
    "metal_complex": "MetalComplex",
}


def parse_plip_xml(xml_path: Path) -> list[str]:
    """Parse PLIP report.xml into sorted interaction tags like 'HBond:MET109'."""
    if not xml_path.is_file():
        return []
    tree = ET.parse(xml_path)
    root = tree.getroot()
    found: set[str] = set()

    for tag_name, label in _PLIP_TAG_MAP.items():
        for elem in root.iter(tag_name):
            restype = (elem.findtext("restype") or "").strip().upper()
            resnr = (elem.findtext("resnr") or "").strip()
            if restype and resnr:
                found.add(f"{label}:{restype}{resnr}")
    return sorted(found)


def _matches_required_interactions(
    observed: Sequence[str],
    required: Sequence[str],
) -> bool:
    """Check if observed PLIP tags satisfy all required constraints."""
    if not required:
        return True
    obs_upper = [o.upper() for o in observed]
    obs_residues = {o.split(":", 1)[1] for o in obs_upper if ":" in o}

    for req in required:
        token = req.strip().upper()
        if not token:
            continue
        if ":" in token:
            if token not in obs_upper:
                return False
        elif token not in obs_residues:
            return False
    return True


def _write_complex_pdb(
    receptor_path: Path,
    ligand_path: Path,
    out_complex_pdb: Path,
) -> bool:
    """Merge receptor PDB/PDBQT and ligand SDF/PDB into one PDB complex for PLIP."""
    rec_lines: list[str] = []
    with receptor_path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if line.startswith(("ATOM", "HETATM", "TER")):
                rec_lines.append(line[:66].rstrip() + "\n")

    lig_pdb_block = ""
    suffix = ligand_path.suffix.lower()
    if suffix == ".sdf":
        supplier = Chem.SDMolSupplier(str(ligand_path), removeHs=False, sanitize=False)
        mols = [m for m in supplier if m is not None]
        if not mols:
            return False
        lig_pdb_block = Chem.MolToPDBBlock(mols[0])
    else:
        lig_pdb_block = ligand_path.read_text(encoding="utf-8", errors="ignore")

    lig_lines = [
        line[:66].rstrip() + "\n"
        for line in lig_pdb_block.splitlines()
        if line.startswith(("ATOM", "HETATM"))
    ]
    if not rec_lines or not lig_lines:
        return False

    with out_complex_pdb.open("w", encoding="utf-8") as handle:
        handle.writelines(rec_lines)
        handle.write("TER\n")
        for line in lig_lines:
            fixed = "HETATM" + line[6:17] + "LIG" + line[20:]
            handle.write(fixed)
        handle.write("END\n")
    return True


class PlipInteractionFilter:
    """Profiles protein-ligand interactions via PLIP and enforces key contacts."""

    def __init__(
        self,
        sbdd_config: SBDDConfig,
        triage_config: TriageConfig,
    ) -> None:
        self.sbdd = sbdd_config
        self.triage = triage_config

    def _run_plip(
        self,
        complex_pdb: Path,
        out_dir: Path,
    ) -> subprocess.CompletedProcess[str]:
        cmd = [
            self.triage.plip_executable,
            "-f",
            str(complex_pdb),
            "-x",
            "-o",
            str(out_dir),
        ]
        return run_command(cmd, timeout=self.triage.tool_timeout_seconds, label="PLIP")

    def filter_interactions(self, records: Sequence[TriagedMolecule]) -> None:
        """Run PLIP on pose-bearing records and check required_interactions."""
        if not self.sbdd.receptor_path.is_file():
            raise FileNotFoundError(
                f"Receptor not found for PLIP: {self.sbdd.receptor_path}"
            )
        if shutil.which(self.triage.plip_executable) is None:
            raise FileNotFoundError(
                f"PLIP executable '{self.triage.plip_executable}' not found in PATH."
            )

        candidates = [r for r in records if r.passed_all and r.pose_path][
            : self.triage.top_k_rescore
        ]
        if not candidates:
            return

        with tempfile.TemporaryDirectory(prefix="opendenovo_plip_") as tmp:
            work_dir = Path(tmp)
            for idx, rec in enumerate(candidates):
                assert rec.pose_path is not None
                pose_file = Path(rec.pose_path)
                if not pose_file.is_file():
                    rec.passed_plip = False
                    rec.passed_all = False
                    continue

                hit_dir = work_dir / f"plip_{idx:05d}"
                hit_dir.mkdir(parents=True, exist_ok=True)
                complex_pdb = hit_dir / "complex.pdb"
                if not _write_complex_pdb(
                    self.sbdd.receptor_path, pose_file, complex_pdb
                ):
                    rec.passed_plip = False
                    rec.passed_all = False
                    continue

                proc = self._run_plip(complex_pdb, hit_dir)
                if proc.returncode != 0:
                    logger.warning(
                        "PLIP failed for %s: %s",
                        rec.canonical_smiles,
                        proc.stderr.strip(),
                    )
                    rec.passed_plip = False
                    rec.passed_all = False
                    continue

                interactions = parse_plip_xml(hit_dir / "report.xml")
                rec.plip_interactions = interactions
                ok = _matches_required_interactions(
                    interactions, self.triage.required_interactions
                )
                rec.passed_plip = ok
                if not ok:
                    rec.passed_all = False
                    rec.rejection_reason = (
                        rec.rejection_reason or "missing_plip_interaction"
                    )
