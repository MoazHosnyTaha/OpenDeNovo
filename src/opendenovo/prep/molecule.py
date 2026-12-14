"""Standardized molecule preparation pipeline using RDKit and Dimorphite-DL."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field

from dimorphite_dl import protonate_smiles
from rdkit import Chem, rdBase
from rdkit.Chem import QED, AllChem, Descriptors, FilterCatalog
from rdkit.Chem.MolStandardize import rdMolStandardize

from opendenovo.config import MoleculePrepConfig


@dataclass
class PreparedMolecule:
    """Output record for a single molecule processed by MoleculePreparer."""

    input_smiles: str
    canonical_smiles: str | None = None
    protonated_smiles: list[str] = field(default_factory=list)
    mols_3d: list[Chem.Mol] = field(default_factory=list)
    descriptors: dict[str, float] = field(default_factory=dict)
    passed: bool = False
    rejection_reason: str | None = None


class MoleculePreparer:
    """End-to-end ligand preparation for SBDD, LBDD, and hybrid workflows."""

    def __init__(self, config: MoleculePrepConfig | None = None) -> None:
        self.config = config or MoleculePrepConfig()
        self._largest_fragment = rdMolStandardize.LargestFragmentChooser()
        self._pains_catalog = self._build_pains_catalog()

    @staticmethod
    def _build_pains_catalog() -> FilterCatalog.FilterCatalog:
        params = FilterCatalog.FilterCatalogParams()
        params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
        return FilterCatalog.FilterCatalog(params)

    def _standardize(self, smiles: str) -> Chem.Mol | None:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        mol = rdMolStandardize.Cleanup(mol)
        mol = self._largest_fragment.choose(mol)
        Chem.SanitizeMol(mol)
        return mol

    @staticmethod
    def _compute_descriptors(mol: Chem.Mol) -> dict[str, float]:
        return {
            "mw": round(float(Descriptors.MolWt(mol)), 3),
            "logp": round(float(Descriptors.MolLogP(mol)), 3),
            "tpsa": round(float(Descriptors.TPSA(mol)), 3),
            "hbd": float(Descriptors.NumHDonors(mol)),
            "hba": float(Descriptors.NumHAcceptors(mol)),
            "rotatable_bonds": float(Descriptors.NumRotatableBonds(mol)),
            "qed": round(float(QED.qed(mol)), 4),
        }

    def _protonate(self, canonical_smiles: str) -> list[str]:
        states = protonate_smiles(
            canonical_smiles,
            ph_min=self.config.ph_min,
            ph_max=self.config.ph_max,
            precision=self.config.pka_precision,
            max_variants=self.config.max_variants,
        )
        valid_states = [s for s in states if Chem.MolFromSmiles(s) is not None]
        return valid_states or [canonical_smiles]

    def _embed_3d(self, smiles: str) -> Chem.Mol | None:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        mol_3d = Chem.AddHs(mol)

        params = AllChem.ETKDGv3()
        params.randomSeed = self.config.random_seed
        params.useSmallRingTorsions = True

        status = AllChem.EmbedMolecule(mol_3d, params)
        if status != 0:
            params.useRandomCoords = True
            status = AllChem.EmbedMolecule(mol_3d, params)
        if status != 0:
            return None

        if self.config.optimize_geometry:
            if AllChem.MMFFHasAllMoleculeParams(mol_3d):
                AllChem.MMFFOptimizeMolecule(
                    mol_3d, mmffVariant="MMFF94s", maxIters=200
                )
            else:
                AllChem.UFFOptimizeMolecule(mol_3d, maxIters=200)

        return mol_3d

    def prepare(self, smiles: str) -> PreparedMolecule:
        """Standardize, filter, protonate, and optionally embed a single SMILES.

        Generated molecules and protonation variants are often chemically invalid
        ("Can't kekulize mol"); those are rejected and reported through
        ``rejection_reason``. RDKit's own console messages are suppressed here so they
        do not flood the output, in the main process and in worker processes alike
        (log state is per process, so it cannot be silenced once from the parent).
        """
        with rdBase.BlockLogs():
            return self._prepare(smiles)

    def _prepare(self, smiles: str) -> PreparedMolecule:
        record = PreparedMolecule(input_smiles=smiles)

        try:
            mol = self._standardize(smiles)
        except Exception as exc:
            record.rejection_reason = f"standardization_error: {exc}"
            return record

        if mol is None:
            record.rejection_reason = "invalid_smiles"
            return record

        canonical = Chem.MolToSmiles(mol, canonical=True)
        record.canonical_smiles = canonical
        record.descriptors = self._compute_descriptors(mol)

        if self.config.filter_pains and self._pains_catalog.HasMatch(mol):
            record.rejection_reason = "pains_alert"
            return record

        mw_min, mw_max = self.config.mw_range
        if not (mw_min <= record.descriptors["mw"] <= mw_max):
            record.rejection_reason = "mw_out_of_range"
            return record

        logp_min, logp_max = self.config.logp_range
        if not (logp_min <= record.descriptors["logp"] <= logp_max):
            record.rejection_reason = "logp_out_of_range"
            return record

        record.protonated_smiles = self._protonate(canonical)

        if self.config.generate_3d:
            embedded: list[Chem.Mol] = []
            for state_smi in record.protonated_smiles:
                mol_3d = self._embed_3d(state_smi)
                if mol_3d is not None:
                    mol_3d.SetProp("Input_SMILES", smiles)
                    mol_3d.SetProp("Protonated_SMILES", state_smi)
                    for key, val in record.descriptors.items():
                        mol_3d.SetProp(key.upper(), str(val))
                    embedded.append(mol_3d)
            if not embedded:
                record.rejection_reason = "3d_embedding_failed"
                return record
            record.mols_3d = embedded

        record.passed = True
        return record

    def prepare_batch(
        self,
        smiles_list: Sequence[str],
        n_jobs: int = 1,
    ) -> list[PreparedMolecule]:
        """Prepare a batch of SMILES, optionally across ``n_jobs`` worker processes.

        Results keep input order. Parallelism only kicks in for batches large enough
        to amortize process start-up and silently falls back to sequential execution
        if a pool cannot be created.
        """
        smiles = list(smiles_list)
        workers = min(max(1, int(n_jobs)), len(smiles))
        if workers <= 1 or len(smiles) < _PARALLEL_MIN_BATCH:
            return [self.prepare(smi) for smi in smiles]
        try:
            with ProcessPoolExecutor(
                max_workers=workers,
                initializer=_init_worker,
                initargs=(self.config,),
            ) as pool:
                chunk = max(1, len(smiles) // (workers * 4))
                return list(pool.map(_prepare_in_worker, smiles, chunksize=chunk))
        except (OSError, BrokenProcessPool, PermissionError):
            return [self.prepare(smi) for smi in smiles]


_PARALLEL_MIN_BATCH = 8
_WORKER_PREPARER: MoleculePreparer | None = None


def _init_worker(config: MoleculePrepConfig) -> None:
    global _WORKER_PREPARER
    # Keep SD-style properties (descriptors, input SMILES) when mols cross processes.
    Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.AllProps)
    _WORKER_PREPARER = MoleculePreparer(config)


def _prepare_in_worker(smiles: str) -> PreparedMolecule:
    assert _WORKER_PREPARER is not None
    return _WORKER_PREPARER.prepare(smiles)
