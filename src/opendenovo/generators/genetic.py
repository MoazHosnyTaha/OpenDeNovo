"""Pure-RDKit evolutionary BRICS fragment de novo molecular generator."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import BRICS

from opendenovo.config import PipelineConfig
from opendenovo.generators.base import (
    BaseGenerator,
    DiversityFilter,
    GenerationRecord,
)
from opendenovo.generators.checkpoint import CheckpointStore, fingerprint
from opendenovo.progress import StepCallback
from opendenovo.scoring.base import CompositeScorer

DEFAULT_SEED_SMILES: tuple[str, ...] = (
    "CC(=O)Oc1ccccc1C(=O)O",
    "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    "COc1ccc2nc(S(=O)Cc3ncc(C)c(OC)c3C)[nH]c2c1",
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    "Cc1ccc(-c2cc(C(F)(F)F)nn2-c2ccc(S(N)(=O)=O)cc2)cc1",
    "O=C(O)c1ccccc1Nc1cccc(C(F)(F)F)c1",
    "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1",
    "Cc1nc2ccc(NC(=O)c3ccc(CN4CCN(C)CC4)cc3)cc2s1",
)

_SUBSTITUENTS: tuple[str, ...] = ("F", "Cl", "C", "OC", "N", "C(F)(F)F")


def _mutate_smiles(smiles: str, rng: random.Random) -> str | None:
    """Apply a conservative chemical mutation (atom swap or small substituent)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    rw = Chem.RWMol(mol)
    atoms = [a for a in rw.GetAtoms() if a.GetAtomicNum() in (6, 7, 8)]
    if not atoms:
        return None

    choice = rng.choice(["swap_hetero", "add_substituent"])
    if choice == "swap_hetero":
        target = rng.choice(atoms)
        if target.GetIsAromatic() and target.GetTotalNumHs() >= 1:
            if target.GetAtomicNum() == 6:
                target.SetAtomicNum(7)
            elif target.GetAtomicNum() == 7:
                target.SetAtomicNum(6)
    else:
        candidates = [
            a.GetIdx()
            for a in rw.GetAtoms()
            if a.GetAtomicNum() == 6 and a.GetTotalNumHs() >= 1
        ]
        if candidates:
            attach_idx = rng.choice(candidates)
            frag = Chem.MolFromSmiles(rng.choice(_SUBSTITUENTS))
            if frag is not None:
                combined = Chem.CombineMols(rw, frag)
                rw = Chem.RWMol(combined)
                rw.AddBond(attach_idx, mol.GetNumAtoms(), Chem.BondType.SINGLE)

    try:
        out = rw.GetMol()
        with rdBase.BlockLogs():  # Invalid mutations are expected; keep logs clean.
            Chem.SanitizeMol(out)
        return Chem.MolToSmiles(out, canonical=True)
    except Exception:
        return None


def _recombine_brics(
    parent_smiles: list[str],
    target_count: int,
    rng: random.Random,
) -> list[str]:
    """Generate novel offspring via BRICS fragmentation and recombination."""
    fragments: set[str] = set()
    for smi in parent_smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            fragments.update(BRICS.BRICSDecompose(mol))

    frag_mols = [Chem.MolFromSmiles(f) for f in sorted(fragments)]
    frag_mols = [m for m in frag_mols if m is not None]
    if not frag_mols:
        return []

    rng.shuffle(frag_mols)
    subset = frag_mols[: min(len(frag_mols), 24)]
    children: list[str] = []
    seen: set[str] = set()

    # ``scrambleReagents`` would shuffle with Python's global RNG and make runs with
    # the same seed differ; the fragments are already shuffled with our own RNG.
    builder = BRICS.BRICSBuild(subset, scrambleReagents=False)
    for mol in builder:
        try:
            with rdBase.BlockLogs():
                Chem.SanitizeMol(mol)
            smi = Chem.MolToSmiles(mol, canonical=True)
        except Exception:
            continue
        if smi not in seen:
            seen.add(smi)
            children.append(smi)
        if len(children) >= target_count:
            break
    return children


class BricsGeneticGenerator(BaseGenerator):
    """Lightweight, zero-weights RDKit evolutionary BRICS de novo optimizer."""

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.rng = random.Random(config.random_seed)
        self.diversity_filter = DiversityFilter(
            scaffold_memory_limit=config.generator.scaffold_memory_limit
        )

    def _load_initial_population(self) -> list[str]:
        seeds: list[str] = list(self.config.generator.seed_smiles)

        if self.config.generator.input_smiles_path is not None:
            path = self.config.generator.input_smiles_path
            if path.is_file():
                for line in path.read_text(encoding="utf-8").splitlines():
                    stripped = line.strip()
                    if stripped and not stripped.startswith("#"):
                        seeds.append(stripped.split()[0])

        if not seeds and self.config.lbdd is not None:
            ref_path = self.config.lbdd.reference_ligands_path
            if ref_path.is_file() and ref_path.suffix.lower() == ".sdf":
                supplier = Chem.SDMolSupplier(str(ref_path))
                for mol in supplier:
                    if mol is not None:
                        seeds.append(Chem.MolToSmiles(mol, canonical=True))

        if not seeds:
            seeds = list(DEFAULT_SEED_SMILES)

        canonical_seeds: list[str] = []
        for smi in seeds:
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                c_smi = Chem.MolToSmiles(mol, canonical=True)
                if c_smi not in canonical_seeds:
                    canonical_seeds.append(c_smi)
        return canonical_seeds or list(DEFAULT_SEED_SMILES)

    def _propose_batch(self, elites: list[str], batch_size: int) -> list[str]:
        n_mut = int(batch_size * self.config.generator.mutation_rate)
        n_brics = max(1, batch_size - n_mut)

        batch = _recombine_brics(elites, target_count=n_brics, rng=self.rng)
        attempts = 0
        while len(batch) < batch_size and attempts < batch_size * 5:
            attempts += 1
            parent = self.rng.choice(elites)
            mutated = _mutate_smiles(parent, self.rng)
            if mutated is not None and mutated not in batch:
                batch.append(mutated)

        if len(batch) < batch_size:
            for smi in elites:
                if smi not in batch:
                    batch.append(smi)
                if len(batch) >= batch_size:
                    break
        return batch[:batch_size]

    # ------------------------------------------------------------- checkpointing
    def _state(
        self, step: int, population: list[str], elite_pool: list[tuple[float, str]]
    ) -> dict[str, object]:
        version, internal, gauss = self.rng.getstate()
        return {
            "engine": "genetic_brics",
            "fingerprint": fingerprint(self.config),
            "step": step,
            "population": population,
            "elite_pool": [[score, smi] for score, smi in elite_pool],
            "rng": [version, list(internal), gauss],
            "diversity": self.diversity_filter.state_dict(),
        }

    def _restore(
        self, state: dict[str, object]
    ) -> tuple[int, list[str], list[tuple[float, str]]]:
        version, internal, gauss = state["rng"]  # type: ignore[misc]
        self.rng.setstate((version, tuple(internal), gauss))
        self.diversity_filter.load_state(state["diversity"])  # type: ignore[arg-type]
        elite = [(float(s), str(smi)) for s, smi in state["elite_pool"]]  # type: ignore[attr-defined]
        return int(state["step"]), list(state["population"]), elite  # type: ignore[call-overload,arg-type]

    def run(
        self,
        scorer: CompositeScorer,
        output_dir: Path,
        on_step: StepCallback | None = None,
        resume: bool = False,
    ) -> list[GenerationRecord]:
        output_dir.mkdir(parents=True, exist_ok=True)
        store = CheckpointStore(output_dir)
        batch_size = self.config.generator.batch_size
        n_steps = self.config.generator.n_steps

        records: list[GenerationRecord] = []
        elite_pool: list[tuple[float, str]] = []
        population = self._load_initial_population()
        first_step = 1

        status, reason = store.compatible(self.config) if resume else (None, "")
        if resume and status is None:
            raise ValueError(f"Cannot resume: {reason}")
        if status is not None:
            state = store.load_state()
            assert state is not None
            done, population, elite_pool = self._restore(state)
            # Anything written after the last checkpoint belongs to a step that will
            # be run again, so it must not be counted twice.
            records = store.load_records(max_step=done)
            first_step = done + 1
        else:
            store.clear()

        for step in range(first_step, n_steps + 1):
            batch = (
                population[:batch_size]
                if step == 1
                else self._propose_batch(
                    [smi for _, smi in elite_pool[: max(8, batch_size // 2)]]
                    or population,
                    batch_size=batch_size,
                )
            )

            scoring_result = scorer.score(batch)
            penalized, canonicals, scaffolds = self.diversity_filter.apply(
                batch, scoring_result.normalized_scores
            )
            comp_results = scoring_result.metadata.get("components", {})

            step_records: list[GenerationRecord] = []
            for idx, smi in enumerate(batch):
                comp_map: dict[str, float] = {}
                for comp_name, comp_res in comp_results.items():
                    comp_map[comp_name] = float(comp_res.normalized_scores[idx])
                    raw_val = float(comp_res.raw_scores[idx])
                    if np.isfinite(raw_val):
                        comp_map[f"{comp_name}_raw"] = raw_val
                rec = GenerationRecord(
                    step=step,
                    smiles=smi,
                    canonical_smiles=canonicals[idx],
                    scaffold=scaffolds[idx],
                    raw_score=float(scoring_result.normalized_scores[idx]),
                    penalized_score=float(penalized[idx]),
                    component_scores=comp_map,
                )
                step_records.append(rec)
                if rec.canonical_smiles:
                    elite_pool.append((rec.raw_score, rec.canonical_smiles))
            records.extend(step_records)

            best_by_smi: dict[str, float] = {}
            for sc, smi in elite_pool:
                if smi not in best_by_smi or sc > best_by_smi[smi]:
                    best_by_smi[smi] = sc
            elite_pool = sorted(
                ((sc, smi) for smi, sc in best_by_smi.items()),
                reverse=True,
            )[: max(32, batch_size)]

            # Results first, then the state that says the step is complete: a crash in
            # between only repeats this step (docking poses are cached).
            store.append_records(step_records)
            store.save_state(self._state(step, population, elite_pool))

            if on_step is not None:
                on_step(step, n_steps)

        return records
