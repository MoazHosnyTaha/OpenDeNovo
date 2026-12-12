"""Ligand-based de novo design (LBDD) scorers: 3D shape, pharmacophore, QSAR."""

from __future__ import annotations

import csv
import logging
import pickle
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, rdFingerprintGenerator, rdMolAlign, rdShapeHelpers
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from opendenovo.config import TransformType
from opendenovo.scoring.base import BaseScorer, ScorerRegistry

logger = logging.getLogger(__name__)


def _embed_3d_mol(mol: Chem.Mol, random_seed: int = 42) -> Chem.Mol | None:
    """Generate a single deterministic 3D conformer if none is present."""
    if mol.GetNumConformers() > 0:
        return Chem.Mol(mol)
    mol_3d = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = random_seed
    params.useSmallRingTorsions = True
    status = AllChem.EmbedMolecule(mol_3d, params)
    if status != 0:
        params.useRandomCoords = True
        status = AllChem.EmbedMolecule(mol_3d, params)
    if status != 0:
        return None
    if AllChem.MMFFHasAllMoleculeParams(mol_3d):
        AllChem.MMFFOptimizeMolecule(mol_3d, mmffVariant="MMFF94s", maxIters=200)
    else:
        AllChem.UFFOptimizeMolecule(mol_3d, maxIters=200)
    return mol_3d


def _load_reference_molecules(
    path: str | Path,
    require_3d: bool = True,
    random_seed: int = 42,
) -> list[Chem.Mol]:
    """Load reference active ligands from an SDF or SMILES file."""
    ref_path = Path(path)
    if not ref_path.is_file():
        raise FileNotFoundError(f"Reference ligand file not found: {ref_path}")

    raw_mols: list[Chem.Mol] = []
    suffix = ref_path.suffix.lower()
    if suffix in {".sdf", ".mol"}:
        supplier = Chem.SDMolSupplier(str(ref_path), removeHs=False)
        raw_mols = [m for m in supplier if m is not None]
    else:
        for line in ref_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            smi = stripped.split()[0]
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                raw_mols.append(mol)

    if not require_3d:
        return raw_mols

    mols_3d: list[Chem.Mol] = []
    for mol in raw_mols:
        embedded = _embed_3d_mol(mol, random_seed=random_seed)
        if embedded is not None:
            mols_3d.append(embedded)
    if not mols_3d:
        raise ValueError(f"No valid 3D reference ligands loaded from {ref_path}")
    return mols_3d


def _morgan_feature_fp(mol: Chem.Mol, fp_size: int = 2048) -> Any:
    """Compute feature-based (pharmacophoric) Morgan fingerprint (FCFP4)."""
    inv_gen = rdFingerprintGenerator.GetMorganFeatureAtomInvGen()
    fp_gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=2,
        fpSize=fp_size,
        atomInvariantsGenerator=inv_gen,
    )
    return fp_gen.GetFingerprint(Chem.RemoveHs(mol))


def _morgan_ecfp4_array(
    smiles_list: Sequence[str],
    fp_size: int = 2048,
) -> tuple[np.ndarray, list[int]]:
    """Convert SMILES into an ECFP4 numpy feature matrix for QSAR models."""
    fp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=fp_size)
    rows: list[np.ndarray] = []
    valid_idx: list[int] = []
    for idx, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        rows.append(fp_gen.GetFingerprintAsNumPy(mol).astype(np.float32))
        valid_idx.append(idx)
    if not rows:
        return np.empty((0, fp_size), dtype=np.float32), []
    return np.vstack(rows), valid_idx


@ScorerRegistry.register("rdkit_shape")
class RDKitShapePharmacophoreScorer(BaseScorer):
    """Pure-RDKit CPU 3D shape (O3A + ShapeTanimoto) and pharmacophore scorer."""

    paradigm = "lbdd"

    def __init__(
        self,
        reference_ligands_path: str | Path,
        shape_weight: float = 0.5,
        pharmacophore_weight: float = 0.5,
        random_seed: int = 42,
        transform: TransformType = TransformType.IDENTITY,
        low: float = 0.0,
        high: float = 1.0,
        **params: Any,
    ) -> None:
        super().__init__(transform=transform, low=low, high=high, **params)
        self.reference_ligands_path = Path(reference_ligands_path)
        total_w = float(shape_weight) + float(pharmacophore_weight)
        if total_w <= 0:
            raise ValueError("shape_weight + pharmacophore_weight must be positive.")
        self.shape_weight = float(shape_weight) / total_w
        self.pharmacophore_weight = float(pharmacophore_weight) / total_w
        self.random_seed = int(random_seed)

        self._ref_mols = _load_reference_molecules(
            self.reference_ligands_path,
            require_3d=True,
            random_seed=self.random_seed,
        )
        self._ref_no_hs = [Chem.RemoveHs(m) for m in self._ref_mols]
        self._ref_pharma_fps = [_morgan_feature_fp(m) for m in self._ref_mols]

    def _score_single(self, smiles: str) -> float:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return float("nan")
        probe_3d = _embed_3d_mol(mol, random_seed=self.random_seed)
        if probe_3d is None:
            return float("nan")

        probe_pharma = _morgan_feature_fp(probe_3d)
        best_combo = 0.0
        for ref_3d, ref_no_hs, ref_fp in zip(
            self._ref_mols, self._ref_no_hs, self._ref_pharma_fps, strict=True
        ):
            aligned = Chem.Mol(probe_3d)
            o3a = rdMolAlign.GetO3A(aligned, ref_3d)
            o3a.Align()
            aligned_no_hs = Chem.RemoveHs(aligned)
            shape_dist = rdShapeHelpers.ShapeTanimotoDist(ref_no_hs, aligned_no_hs)
            shape_sim = float(np.clip(1.0 - shape_dist, 0.0, 1.0))

            pharma_sim = float(DataStructs.TanimotoSimilarity(probe_pharma, ref_fp))
            combo = (
                self.shape_weight * shape_sim + self.pharmacophore_weight * pharma_sim
            )
            best_combo = max(best_combo, combo)
        return best_combo

    def _score_batch(self, smiles_list: Sequence[str]) -> np.ndarray:
        return np.asarray(
            [self._score_single(smi) for smi in smiles_list], dtype=np.float64
        )


@ScorerRegistry.register("roshambo")
class RoshamboScorer(BaseScorer):
    """GPU 3D shape + color alignment via ROSHAMBO with RDKit CPU fallback."""

    paradigm = "lbdd"

    def __init__(
        self,
        reference_ligands_path: str | Path,
        device: str = "cuda",
        gpu_id: int = 0,
        use_color: bool = True,
        n_confs: int = 0,
        fallback_to_rdkit: bool = True,
        random_seed: int = 42,
        transform: TransformType = TransformType.IDENTITY,
        low: float = 0.0,
        high: float = 1.0,
        **params: Any,
    ) -> None:
        super().__init__(transform=transform, low=low, high=high, **params)
        self.reference_ligands_path = Path(reference_ligands_path)
        self.device = device
        self.gpu_id = int(gpu_id)
        self.use_color = bool(use_color)
        self.n_confs = int(n_confs)
        self.fallback_to_rdkit = bool(fallback_to_rdkit)
        self.random_seed = int(random_seed)
        self.last_backend: str = "uninitialized"
        self._rdkit_fallback: RDKitShapePharmacophoreScorer | None = None

    def _get_fallback(self) -> RDKitShapePharmacophoreScorer:
        if self._rdkit_fallback is None:
            self._rdkit_fallback = RDKitShapePharmacophoreScorer(
                reference_ligands_path=self.reference_ligands_path,
                shape_weight=0.5,
                pharmacophore_weight=0.5 if self.use_color else 0.0,
                random_seed=self.random_seed,
            )
        return self._rdkit_fallback

    @staticmethod
    def _parse_roshambo_csv(csv_path: Path, n_mols: int) -> np.ndarray:
        scores = np.full(n_mols, np.nan, dtype=np.float64)
        if not csv_path.is_file():
            return scores
        with csv_path.open("r", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                mol_name = (row.get("Molecule") or row.get("Name") or "").strip()
                if not mol_name.startswith("mol_"):
                    continue
                try:
                    idx = int(mol_name.split("_")[1])
                except (IndexError, ValueError):
                    continue
                if not (0 <= idx < n_mols):
                    continue

                combo_val = row.get("ComboTanimoto") or row.get("TanimotoCombo")
                shape_val = row.get("ShapeTanimoto")
                if combo_val is not None:
                    # ComboTanimoto spans [0, 2]; normalize onto [0, 1].
                    scaled = float(combo_val) / 2.0
                elif shape_val is not None:
                    scaled = float(shape_val)
                else:
                    continue

                clipped = float(np.clip(scaled, 0.0, 1.0))
                if np.isnan(scores[idx]) or clipped > scores[idx]:
                    scores[idx] = clipped
        return scores

    def _run_roshambo_api(
        self,
        ref_sdf: Path,
        dataset_sdf: Path,
        work_dir: Path,
    ) -> Path:
        from roshambo.api import get_similarity_scores

        get_similarity_scores(
            ref_file=str(ref_sdf),
            dataset_files_pattern=str(dataset_sdf),
            ignore_hs=True,
            n_confs=self.n_confs,
            use_carbon_radii=True,
            color=self.use_color,
            sort_by="ComboTanimoto" if self.use_color else "ShapeTanimoto",
            write_to_file=True,
            gpu_id=self.gpu_id,
            working_dir=str(work_dir),
        )
        return work_dir / "roshambo.csv"

    def _score_batch(self, smiles_list: Sequence[str]) -> np.ndarray:
        if self.device != "cuda":
            if self.fallback_to_rdkit:
                self.last_backend = "rdkit_fallback"
                return self._get_fallback()._score_batch(smiles_list)
            raise RuntimeError(
                "RoshamboScorer requires CUDA or fallback_to_rdkit=True."
            )

        try:
            with tempfile.TemporaryDirectory(prefix="opendenovo_roshambo_") as tmp:
                work_dir = Path(tmp)
                ref_mols = _load_reference_molecules(
                    self.reference_ligands_path,
                    require_3d=True,
                    random_seed=self.random_seed,
                )
                ref_sdf = work_dir / "query.sdf"
                ref_writer = Chem.SDWriter(str(ref_sdf))
                ref_writer.write(ref_mols[0])
                ref_writer.close()

                dataset_sdf = work_dir / "dataset.sdf"
                ds_writer = Chem.SDWriter(str(dataset_sdf))
                for idx, smi in enumerate(smiles_list):
                    mol = Chem.MolFromSmiles(smi)
                    if mol is None:
                        continue
                    mol_3d = _embed_3d_mol(mol, random_seed=self.random_seed)
                    if mol_3d is not None:
                        mol_3d.SetProp("_Name", f"mol_{idx}")
                        ds_writer.write(mol_3d)
                ds_writer.close()

                csv_path = self._run_roshambo_api(ref_sdf, dataset_sdf, work_dir)
                self.last_backend = "roshambo_gpu"
                return self._parse_roshambo_csv(csv_path, len(smiles_list))
        except ImportError:
            if not self.fallback_to_rdkit:
                raise
            logger.info(
                "ROSHAMBO not installed; falling back to RDKit 3D shape/pharmacophore."
            )
            self.last_backend = "rdkit_fallback"
            return self._get_fallback()._score_batch(smiles_list)


@ScorerRegistry.register("scaffold_novelty")
class ScaffoldNoveltyScorer(BaseScorer):
    """Rewards Murcko scaffold hopping away from known reference actives."""

    paradigm = "lbdd"

    def __init__(
        self,
        reference_ligands_path: str | Path,
        exact_match_penalty: float = 0.0,
        transform: TransformType = TransformType.IDENTITY,
        low: float = 0.0,
        high: float = 1.0,
        **params: Any,
    ) -> None:
        super().__init__(transform=transform, low=low, high=high, **params)
        self.reference_ligands_path = Path(reference_ligands_path)
        self.exact_match_penalty = float(np.clip(exact_match_penalty, 0.0, 1.0))
        self._fp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

        ref_mols = _load_reference_molecules(
            self.reference_ligands_path, require_3d=False
        )
        self._ref_scaffolds: set[str] = set()
        self._ref_scaffold_fps: list[Any] = []
        for mol in ref_mols:
            scaf_mol = MurckoScaffold.GetScaffoldForMol(Chem.RemoveHs(mol))
            if scaf_mol is not None and scaf_mol.GetNumAtoms() > 0:
                scaf_smi = Chem.MolToSmiles(scaf_mol, canonical=True)
                if scaf_smi not in self._ref_scaffolds:
                    self._ref_scaffolds.add(scaf_smi)
                    self._ref_scaffold_fps.append(self._fp_gen.GetFingerprint(scaf_mol))

    def _score_batch(self, smiles_list: Sequence[str]) -> np.ndarray:
        scores = np.full(len(smiles_list), np.nan, dtype=np.float64)
        for idx, smi in enumerate(smiles_list):
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            scaf_mol = MurckoScaffold.GetScaffoldForMol(mol)
            if scaf_mol is None or scaf_mol.GetNumAtoms() == 0:
                scores[idx] = 0.5
                continue
            scaf_smi = Chem.MolToSmiles(scaf_mol, canonical=True)
            if scaf_smi in self._ref_scaffolds:
                scores[idx] = self.exact_match_penalty
                continue
            if not self._ref_scaffold_fps:
                scores[idx] = 1.0
                continue
            fp = self._fp_gen.GetFingerprint(scaf_mol)
            sims = DataStructs.BulkTanimotoSimilarity(fp, self._ref_scaffold_fps)
            scores[idx] = float(np.clip(1.0 - max(sims), 0.0, 1.0))
        return scores


@ScorerRegistry.register("qsar")
class QSARScorer(BaseScorer):
    """Automated RandomForest QSAR surrogate scorer trained on ECFP4 fingerprints."""

    paradigm = "lbdd"

    def __init__(
        self,
        dataset_path: str | Path | None = None,
        model_path: str | Path | None = None,
        task: str = "classification",
        smiles_col: str = "smiles",
        target_col: str = "activity",
        n_estimators: int = 100,
        random_seed: int = 42,
        transform: TransformType = TransformType.IDENTITY,
        low: float = 0.0,
        high: float = 1.0,
        **params: Any,
    ) -> None:
        super().__init__(transform=transform, low=low, high=high, **params)
        if dataset_path is None and model_path is None:
            raise ValueError(
                "QSARScorer requires either 'dataset_path' or 'model_path'."
            )
        self.task = task
        self.smiles_col = smiles_col
        self.target_col = target_col
        self.n_estimators = int(n_estimators)
        self.random_seed = int(random_seed)

        if model_path is not None:
            with Path(model_path).open("rb") as handle:
                self.model = pickle.load(handle)
        else:
            assert dataset_path is not None
            self.model = self._train_from_csv(Path(dataset_path))

    def _train_from_csv(self, csv_path: Path) -> Any:
        if not csv_path.is_file():
            raise FileNotFoundError(f"QSAR dataset not found: {csv_path}")
        smiles: list[str] = []
        targets: list[float] = []
        with csv_path.open("r", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                smi = (row.get(self.smiles_col) or "").strip()
                raw_y = row.get(self.target_col)
                if not smi or raw_y is None:
                    continue
                smiles.append(smi)
                targets.append(float(raw_y))

        x_mat, valid_idx = _morgan_ecfp4_array(smiles)
        if len(valid_idx) < 4:
            raise ValueError("QSAR dataset requires at least 4 valid molecules.")
        y_vec = np.asarray([targets[i] for i in valid_idx], dtype=np.float64)

        if self.task == "classification":
            model = RandomForestClassifier(
                n_estimators=self.n_estimators,
                random_state=self.random_seed,
                n_jobs=1,
            )
            model.fit(x_mat, y_vec.astype(int))
            return model

        if self.task == "regression":
            model = RandomForestRegressor(
                n_estimators=self.n_estimators,
                random_state=self.random_seed,
                n_jobs=1,
            )
            model.fit(x_mat, y_vec)
            return model

        raise ValueError(f"Unsupported QSAR task: {self.task}")

    def _score_batch(self, smiles_list: Sequence[str]) -> np.ndarray:
        scores = np.full(len(smiles_list), np.nan, dtype=np.float64)
        x_mat, valid_idx = _morgan_ecfp4_array(smiles_list)
        if not valid_idx:
            return scores

        if self.task == "classification":
            probs = self.model.predict_proba(x_mat)
            classes = list(self.model.classes_)
            pos_col = classes.index(1) if 1 in classes else -1
            preds = probs[:, pos_col]
        else:
            preds = self.model.predict(x_mat)

        for local_i, orig_i in enumerate(valid_idx):
            scores[orig_i] = float(preds[local_i])
        return scores
