"""PDB ID in, ranked and triaged de novo hits out.

``AutoDesigner`` is the single entry point any front-end (CLI, GUI, notebook, web
service) should call. It performs no printing and never reads stdin: it reports
progress through structured events, supports cooperative cancellation, and returns a
JSON-serializable :class:`CampaignResult`.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from opendenovo.automation.capabilities import Capabilities, detect_capabilities
from opendenovo.automation.events import (
    EventSink,
    ProgressEvent,
    Stage,
    Status,
    overall_progress,
)
from opendenovo.automation.models import (
    AutoError,
    AutoRequest,
    CampaignResult,
    Decision,
)
from opendenovo.automation.presets import PRESETS
from opendenovo.config import PipelineConfig, save_config
from opendenovo.generators.genetic import DEFAULT_SEED_SMILES
from opendenovo.pipeline import PipelineRunner
from opendenovo.progress import CampaignCancelled, CancelToken
from opendenovo.scoring.lbdd import _embed_3d_mol
from opendenovo.scoring.sbdd import UniDockScorer
from opendenovo.structure.prepare import (
    PreparedTarget,
    StructureError,
    find_ligand_sites,
    normalize_pdb_id,
    parse_pdb,
    prepare_target,
    select_ligand_site,
)
from opendenovo.structure.rcsb import (
    HttpClient,
    KnownActive,
    LookupFailed,
    fetch_chembl_actives,
    fetch_entry_title,
    fetch_ligand_smiles,
    fetch_pdb_text,
    fetch_uniprot_ids,
)
from opendenovo.triage import TriageRunner

logger = logging.getLogger(__name__)


def _load_structure(
    pdb: str,
    cache_dir: Path | None,
    http: HttpClient | None,
    offline: bool,
) -> tuple[str, str, str]:
    """Return ``(pdb_id, pdb_text, source)`` for an ID or a local file."""
    path = Path(pdb).expanduser()
    if path.is_file():
        stem = path.stem.upper()
        try:
            pdb_id = normalize_pdb_id(stem[:4])
        except StructureError:
            pdb_id = stem[:12] or "LOCAL"
        return pdb_id, path.read_text(encoding="utf-8", errors="ignore"), str(path)
    if offline:
        raise StructureError(f"Offline mode: PDB file not found: {pdb}")
    pdb_id = normalize_pdb_id(pdb)
    text, source = fetch_pdb_text(pdb_id, cache_dir=cache_dir, client=http)
    return pdb_id, text, source


def inspect_structure(
    pdb: str,
    cache_dir: Path | None = None,
    http: HttpClient | None = None,
    offline: bool = False,
) -> dict[str, Any]:
    """Lightweight structure summary for a "pick your binding site" screen."""
    pdb_id, text, source = _load_structure(pdb, cache_dir, http, offline)
    atoms = parse_pdb(text)
    sites = find_ligand_sites(atoms)
    recommended: str | None = None
    if sites:
        recommended = select_ligand_site(sites).key
    title = ""
    if not offline and Path(pdb).is_file() is False:
        try:
            title = fetch_entry_title(pdb_id, client=http)
        except LookupFailed:
            title = ""
    return {
        "pdb_id": pdb_id,
        "title": title,
        "source": source,
        "chains": sorted({a.chain for a in atoms if a.record == "ATOM"}),
        "sites": [s.to_dict() for s in sites],
        "recommended_site": recommended,
    }


def _select_diverse(
    actives: list[KnownActive], n: int, anchor_smiles: str | None
) -> list[KnownActive]:
    """Greedy MaxMin diversity pick from the most potent actives."""
    pool = actives[:60]
    if n <= 0 or not pool:
        return []
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    def fp(smi: str) -> Any:
        mol = Chem.MolFromSmiles(smi)
        return gen.GetFingerprint(mol) if mol is not None else None

    chosen_fps = []
    if anchor_smiles and (f := fp(anchor_smiles)) is not None:
        chosen_fps.append(f)
    pool_fps = [fp(a.smiles) for a in pool]
    chosen: list[KnownActive] = []
    remaining = [i for i, f in enumerate(pool_fps) if f is not None]
    while remaining and len(chosen) < n:
        if not chosen_fps:
            pick = remaining[0]
        else:
            pick = min(
                remaining,
                key=lambda i: max(
                    DataStructs.BulkTanimotoSimilarity(pool_fps[i], chosen_fps)
                ),
            )
        chosen.append(pool[pick])
        chosen_fps.append(pool_fps[pick])
        remaining.remove(pick)
    return chosen


class AutoDesigner:
    """Orchestrates a complete campaign from a PDB ID (or local PDB file)."""

    def __init__(
        self,
        request: AutoRequest,
        on_event: EventSink | None = None,
        cancel: CancelToken | None = None,
        http: HttpClient | None = None,
        capabilities: Capabilities | None = None,
    ) -> None:
        self.request = request
        self._sink = on_event
        self.cancel = cancel or CancelToken()
        self._http = http
        self._caps = capabilities
        self.decisions: list[Decision] = []
        self.warnings: list[str] = []
        self.out_dir: Path = Path()
        self._log_handle: Any = None
        self._preflight_error: str | None = None
        self._overall: float = 0.0

    # ------------------------------------------------------------------ events
    def _emit(
        self,
        stage: Stage,
        status: Status,
        message: str,
        fraction: float | None = None,
        **data: Any,
    ) -> None:
        within = (
            fraction if fraction is not None else (1.0 if status == "done" else 0.0)
        )
        # Progress never moves backwards: a warning (no fraction) emitted mid-stage
        # must not reset the bar, so keep the campaign-wide high-water mark.
        self._overall = max(self._overall, overall_progress(stage, within))
        event = ProgressEvent(
            stage=stage,
            status=status,
            message=message,
            fraction=fraction,
            overall=self._overall,
            data=data,
        )
        if self._log_handle is not None:
            self._log_handle.write(event.to_json() + "\n")
            self._log_handle.flush()
        if self._sink is not None:
            self._sink(event)

    def _warn(self, stage: Stage, message: str) -> None:
        self.warnings.append(message)
        self._emit(stage, "warning", message)

    def _decide(self, name: str, value: str, reason: str) -> None:
        self.decisions.append(Decision(name=name, value=value, reason=reason))

    # ------------------------------------------------------------------ stages
    def _stage_structure(self) -> PreparedTarget:
        req = self.request
        self._emit(Stage.STRUCTURE, "start", f"Loading structure {req.pdb}")
        cache = req.cache_dir or (self.out_dir / "input")
        pdb_id, text, source = _load_structure(req.pdb, cache, self._http, req.offline)
        self.pdb_id = pdb_id
        self._emit(Stage.STRUCTURE, "progress", f"Loaded {pdb_id} from {source}", 0.3)
        self.cancel.raise_if_cancelled()

        atoms = parse_pdb(text)
        sites = find_ligand_sites(atoms)
        site = select_ligand_site(sites, ligand=req.ligand, chain=req.chain)
        templates: dict[str, str] = {}
        if not req.offline:
            try:
                templates[site.resname] = fetch_ligand_smiles(
                    site.resname, client=self._http
                )
            except LookupFailed as exc:
                logger.info("No ligand template for %s: %s", site.resname, exc)

        target = prepare_target(
            text,
            self.out_dir / "target",
            pdb_id=pdb_id,
            source=source,
            chain=req.chain,
            ligand=req.ligand,
            box_padding=req.box_padding,
            ph=req.ph,
            template_smiles=templates,
            obabel_executable=self._caps.obabel
            if self._caps and self._caps.obabel
            else "obabel",
        )
        for w in target.warnings:
            self._warn(Stage.STRUCTURE, w)
        self._decide(
            "binding_site",
            target.ligand["key"],
            f"{target.ligand['protein_contacts']} protein atoms within 4.5 A of "
            f"{target.ligand['heavy_atoms']}-atom ligand "
            f"({'user-specified' if req.ligand else 'highest pocket engagement'}).",
        )
        self._decide(
            "docking_box",
            f"center={list(target.box_center)} size={list(target.box_size)}",
            f"Ligand extent + {req.box_padding} A padding per side.",
        )
        self._emit(
            Stage.STRUCTURE,
            "done",
            f"Receptor prepared; binding site {target.ligand['key']}",
            1.0,
            target=target.to_dict(),
        )
        return target

    def _stage_references(self, target: PreparedTarget) -> dict[str, Any]:
        req = self.request
        preset = PRESETS[req.preset]
        self._emit(Stage.REFERENCES, "start", "Collecting reference ligands")
        ref_dir = self.out_dir / "references"
        ref_dir.mkdir(parents=True, exist_ok=True)

        actives: list[KnownActive] = []
        source = "co-crystal ligand only"
        if req.use_chembl and not req.offline:
            try:
                accessions = fetch_uniprot_ids(self.pdb_id, client=self._http)
                self._emit(
                    Stage.REFERENCES, "progress", f"UniProt {accessions[0]}", 0.3
                )
                actives = fetch_chembl_actives(accessions[0], client=self._http)
                source = f"ChEMBL ({accessions[0]}) + co-crystal ligand"
            except LookupFailed as exc:
                self._warn(
                    Stage.REFERENCES,
                    f"ChEMBL known actives unavailable ({exc}); using the "
                    "co-crystal ligand only.",
                )
        self.cancel.raise_if_cancelled()

        smi_path = ref_dir / "known_actives.smi"
        lines: list[str] = []
        if target.reference_smiles:
            lines.append(
                f"{target.reference_smiles} {target.ligand['resname']}_cocrystal"
            )
        lines += [f"{a.smiles} {a.chembl_id}_pChEMBL{a.pchembl:.1f}" for a in actives]
        smi_path.write_text("\n".join(lines) + "\n" if lines else "", encoding="utf-8")

        # A GA seeded with one or two molecules has almost no diversity to recombine.
        # Top up with generic drug-like seeds (written to a separate file; the
        # novelty reference above stays pure).
        seeds_path = ref_dir / "generator_seeds.smi"
        seed_lines = list(lines)
        if len(seed_lines) < 16:
            seed_lines += [f"{smi} generic_seed" for smi in DEFAULT_SEED_SMILES]
        seeds_path.write_text("\n".join(seed_lines) + "\n", encoding="utf-8")

        sdf_path = ref_dir / "shape_references.sdf"
        writer = Chem.SDWriter(str(sdf_path))
        n_written = 0
        if target.reference_sdf is not None:
            for mol in Chem.SDMolSupplier(str(target.reference_sdf), removeHs=False):
                if mol is not None:
                    writer.write(mol)
                    n_written += 1
        for act in _select_diverse(
            actives, preset.shape_references - n_written, target.reference_smiles
        ):
            mol = Chem.MolFromSmiles(act.smiles)
            mol_3d = _embed_3d_mol(mol, self.request.seed) if mol is not None else None
            if mol_3d is not None:
                mol_3d.SetProp("_Name", act.chembl_id)
                writer.write(mol_3d)
                n_written += 1
        writer.close()

        info = {
            "source": source,
            "known_actives_smi": str(smi_path) if lines else None,
            "generator_seeds_smi": str(seeds_path),
            "shape_references_sdf": str(sdf_path) if n_written else None,
            "n_known_actives": len(lines),
            "n_chembl_actives": len(actives),
            "n_shape_references": n_written,
        }
        self._emit(
            Stage.REFERENCES,
            "done",
            f"{len(lines)} known ligands ({n_written} 3D shape references)",
            1.0,
            references=info,
        )
        return info

    def _preflight_docking(
        self, target: PreparedTarget, caps: Capabilities
    ) -> float | None:
        """Re-dock the co-crystal ligand to prove docking works and calibrate it."""
        if not (caps.can_dock and target.receptor_pdbqt and target.reference_smiles):
            return None
        self._emit(
            Stage.PLAN,
            "progress",
            "Validating docking by re-docking the co-crystal ligand",
            0.3,
        )
        try:
            scorer = UniDockScorer(
                receptor_path=target.receptor_pdbqt,
                box_center=target.box_center,
                box_size=target.box_size,
                unidock_executable=caps.unidock or "unidock",
                obabel_executable=caps.obabel or "obabel",
                timeout_seconds=600,
            )
            raw = float(scorer.score([target.reference_smiles]).raw_scores[0])
            self._preflight_error = scorer.last_error
        except Exception as exc:  # noqa: BLE001 - any failure means "docking unusable"
            self._preflight_error = f"{type(exc).__name__}: {exc}"
            return None
        if raw != raw or raw >= 0:  # NaN or non-binding -> unusable
            self._preflight_error = self._preflight_error or "no docking score returned"
            return None
        return raw

    def _stage_plan(
        self,
        target: PreparedTarget,
        refs: dict[str, Any],
        caps: Capabilities,
    ) -> PipelineConfig:
        req = self.request
        preset = PRESETS[req.preset]
        self._emit(Stage.PLAN, "start", "Choosing mode, engine and settings")

        has_refs = bool(refs.get("shape_references_sdf"))
        redock = self._preflight_docking(target, caps)
        can_dock = redock is not None

        if req.mode == "auto":
            if can_dock and has_refs:
                mode, why = (
                    "hybrid",
                    "docking validated and reference ligands available",
                )
            elif can_dock:
                mode, why = "sbdd", "docking validated; no reference ligands"
            elif has_refs:
                if caps.unidock is None:
                    reason = "Uni-Dock not found"
                elif caps.obabel is None:
                    reason = "Open Babel not found"
                elif target.receptor_pdbqt is None:
                    reason = "receptor PDBQT could not be built"
                else:
                    reason = (
                        "docking preflight failed "
                        f"({self._preflight_error or 'unknown error'})"
                    )
                mode, why = "lbdd", f"{reason}; using ligand-based scoring only"
                self._warn(Stage.PLAN, f"Structure-based docking disabled: {reason}.")
            else:
                raise AutoError(
                    "Neither docking nor reference ligands are available; cannot "
                    "build an objective. Install Uni-Dock and Open Babel, or enable "
                    "ChEMBL."
                )
        else:
            mode, why = req.mode, "requested explicitly"
            if mode in ("sbdd", "hybrid") and not can_dock:
                raise AutoError(
                    f"Mode '{mode}' needs working Uni-Dock + Open Babel docking, but "
                    "the co-crystal re-docking preflight did not succeed. Use "
                    "--mode lbdd/auto or fix the docking setup."
                )
            if mode in ("lbdd", "hybrid") and not has_refs:
                raise AutoError(f"Mode '{mode}' needs reference ligands; none found.")
        self._decide("mode", mode, why)

        device = (
            req.device if req.device != "auto" else ("cuda" if caps.cuda else "cpu")
        )
        self._decide(
            "device",
            device,
            "requested explicitly"
            if req.device != "auto"
            else (
                f"GPU detected ({caps.gpu_name})" if caps.cuda else "no GPU detected"
            ),
        )

        engine = req.engine
        if engine == "auto":
            if device == "cuda" and caps.reinvent and caps.reinvent_prior:
                engine, why_e = "reinvent4", "REINVENT 4 and its prior are installed"
            else:
                missing = (
                    "no GPU"
                    if device != "cuda"
                    else "REINVENT 4 executable not found"
                    if not caps.reinvent
                    else "no REINVENT prior file found (set --prior-model)"
                )
                engine, why_e = "genetic_brics", f"{missing}; using the RDKit BRICS GA"
        else:
            why_e = "requested explicitly"
            if engine == "reinvent4" and not (caps.reinvent and caps.reinvent_prior):
                raise AutoError(
                    "engine 'reinvent4' requires the reinvent executable and a "
                    "prior model (--prior-model or $REINVENT_PRIOR)."
                )
        self._decide("generator", engine, why_e)

        steps = req.n_steps or (
            preset.rl_steps if engine == "reinvent4" else preset.ga_steps
        )
        batch = req.batch_size or (
            preset.rl_batch if engine == "reinvent4" else preset.ga_batch
        )
        self._decide(
            "run_size",
            f"{steps} steps x {batch} molecules",
            f"'{req.preset}' preset for {engine}.",
        )

        shape_engine = (
            "roshambo" if (caps.roshambo and device == "cuda") else "rdkit_shape"
        )
        scoring: list[dict[str, Any]] = []
        # (docking, shape, novelty, qed, synthetic accessibility). SA is in the
        # objective so generation optimizes what the triage funnel later filters on.
        w = {
            "sbdd": (0.65, 0, 0, 0.20, 0.15),
            "lbdd": (0, 0.45, 0.25, 0.15, 0.15),
            "hybrid": (0.40, 0.20, 0.10, 0.15, 0.15),
        }[mode]
        if w[0]:
            if redock is not None:
                low = max(-16.0, min(-8.0, round(redock - 2.0, 1)))
                high = max(-8.0, min(-3.0, round(redock + 4.0, 1)))
                self._decide(
                    "docking_score_range",
                    f"{low} .. {high} kcal/mol",
                    f"Calibrated on co-crystal re-dock ({redock:.1f} kcal/mol).",
                )
            else:
                low, high = -12.0, -6.0
            scoring.append(
                {
                    "name": "unidock",
                    "weight": w[0],
                    "transform": "reverse_sigmoid",
                    "low": low,
                    "high": high,
                }
            )
        if w[1]:
            scoring.append({"name": shape_engine, "weight": w[1]})
        if w[2]:
            scoring.append(
                {
                    "name": "scaffold_novelty",
                    "weight": w[2],
                    "params": {"reference_ligands_path": refs["known_actives_smi"]},
                }
                if refs.get("known_actives_smi")
                else {"name": "scaffold_novelty", "weight": w[2]}
            )
        scoring.append({"name": "qed", "weight": w[3]})
        scoring.append(
            {
                "name": "sa_score",
                "weight": w[4],
                "transform": "reverse_sigmoid",
                "low": 2.0,
                "high": 7.0,
            }
        )

        use_gnina = bool(caps.gnina) and mode in ("sbdd", "hybrid")
        use_plip = bool(caps.plip) and use_gnina
        triage_notes = []
        if use_gnina:
            gnina_note = "GNINA CNN re-docking"
        elif not caps.gnina:
            gnina_note = "GNINA skipped (not installed)"
        else:
            gnina_note = "GNINA skipped (ligand-based mode has no docked poses)"
        triage_notes.append(gnina_note)
        triage_notes.append("PLIP profiling" if use_plip else "PLIP skipped")
        triage_notes.append("retrosynthesis skipped (needs an AiZynthFinder config)")
        self._decide("triage", "; ".join(triage_notes), "Based on installed tools.")

        sbdd_cfg = None
        if mode in ("sbdd", "hybrid"):
            assert target.receptor_pdbqt is not None
            sbdd_cfg = {
                "receptor_path": str(target.receptor_pdbqt.resolve()),
                "box_center": list(target.box_center),
                "box_size": list(target.box_size),
                "docking_engine": "unidock",
                "search_mode": preset.search_mode,
                "exhaustiveness": preset.exhaustiveness,
                "unidock_executable": caps.unidock,
                "obabel_executable": caps.obabel,
            }
        lbdd_cfg = None
        if mode in ("lbdd", "hybrid"):
            lbdd_cfg = {
                "reference_ligands_path": refs["shape_references_sdf"],
                "shape_engine": shape_engine,
                "use_pharmacophore": True,
                "scaffold_novelty_penalty": True,
            }

        generator: dict[str, Any] = {
            "engine": engine,
            "batch_size": batch,
            "n_steps": steps,
            "scaffold_memory_limit": 5,
        }
        generator["input_smiles_path"] = refs["generator_seeds_smi"]
        if engine == "reinvent4":
            generator["reinvent_executable"] = caps.reinvent
            generator["prior_model"] = caps.reinvent_prior

        payload: dict[str, Any] = {
            "project_name": f"{self.pdb_id}_{mode}",
            "output_dir": str(self.out_dir / "generation"),
            "mode": mode,
            "device": device,
            "n_jobs": req.n_jobs,
            "random_seed": req.seed,
            "prep": {
                "ph_min": max(0.0, req.ph - 1.0),
                "ph_max": min(14.0, req.ph + 1.0),
                "random_seed": req.seed,
            },
            "generator": generator,
            "sbdd": sbdd_cfg,
            "lbdd": lbdd_cfg,
            "triage": {
                "run_gnina": use_gnina,
                "gnina_executable": caps.gnina or "gnina",
                "gnina_mode": "dock",
                "top_k_rescore": preset.top_k_rescore,
                "run_plip": use_plip,
                "plip_executable": caps.plip or "plip",
                "top_k_report": preset.top_k_report,
            },
            "aggregation": "geometric_mean",
            "scoring": scoring,
        }
        cfg = PipelineConfig.model_validate(payload)
        save_config(cfg, self.out_dir / "config.yaml")
        self._emit(
            Stage.PLAN,
            "done",
            f"Plan ready: {mode.upper()} with {engine}",
            1.0,
            decisions=[d.model_dump() for d in self.decisions],
        )
        return cfg

    # --------------------------------------------------------------------- run
    def _default_out_dir(self) -> Path:
        if self.request.output_dir is not None:
            return self.request.output_dir
        name = (
            Path(self.request.pdb).stem.upper()
            if Path(self.request.pdb).is_file()
            else self.request.pdb.strip().upper()
        )
        return Path("outputs") / name

    def plan_only(self) -> CampaignResult:
        """Run structure/reference preparation and planning, but no generation."""
        return self._execute(generate=False)

    def run(self) -> CampaignResult:
        """Run the full campaign. Raises ``AutoError``/``StructureError`` on bad input
        and ``CampaignCancelled`` if cancelled; ``campaign.json`` records either way."""
        return self._execute(generate=True)

    def _execute(self, generate: bool) -> CampaignResult:
        start = time.perf_counter()
        self.out_dir = self._default_out_dir().resolve()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._log_handle = (self.out_dir / "events.jsonl").open("w", encoding="utf-8")
        self.pdb_id = self.request.pdb.strip().upper()
        result = CampaignResult(
            status="failed",
            pdb_id=self.pdb_id,
            output_dir=str(self.out_dir),
            request=json.loads(self.request.model_dump_json()),
        )
        try:
            self._emit(Stage.CAPABILITIES, "start", "Detecting tools and hardware")
            caps = self._caps or detect_capabilities(
                self.request.executables, self.request.prior_model
            )
            self._caps = caps
            result.capabilities = caps.to_dict()
            self._emit(
                Stage.CAPABILITIES,
                "done",
                "Environment detected",
                1.0,
                capabilities=caps.to_dict(),
            )
            self.cancel.raise_if_cancelled()

            target = self._stage_structure()
            result.pdb_id = self.pdb_id
            result.target = target.to_dict()
            self.cancel.raise_if_cancelled()

            refs = self._stage_references(target)
            result.references = refs
            self.cancel.raise_if_cancelled()

            cfg = self._stage_plan(target, refs, caps)
            result.config_path = str(self.out_dir / "config.yaml")
            result.decisions = self.decisions
            self.cancel.raise_if_cancelled()

            if not generate:
                result.status = "planned"
                return result

            self._run_generation(cfg, result)
            self.cancel.raise_if_cancelled()
            if self.request.run_triage:
                self._run_triage(cfg, result)
            else:
                self._emit(Stage.TRIAGE, "skipped", "Triage disabled by request")

            result.status = "completed"
            self._emit(
                Stage.DONE, "done", "Campaign complete", 1.0, report=result.report_html
            )
            return result
        except CampaignCancelled:
            result.status = "cancelled"
            result.error = "Cancelled by user."
            self._emit(Stage.DONE, "error", "Campaign cancelled")
            raise
        except Exception as exc:
            result.status = "failed"
            result.error = f"{type(exc).__name__}: {exc}"
            self._emit(Stage.DONE, "error", result.error)
            raise
        finally:
            result.warnings = list(self.warnings)
            result.decisions = self.decisions
            result.elapsed_seconds = round(time.perf_counter() - start, 2)
            (self.out_dir / "campaign.json").write_text(
                result.model_dump_json(indent=2) + "\n", encoding="utf-8"
            )
            self._log_handle.close()
            self._log_handle = None

    def _run_generation(self, cfg: PipelineConfig, result: CampaignResult) -> None:
        self._emit(
            Stage.GENERATION, "start", f"Generating molecules ({cfg.generator.engine})"
        )

        def on_step(step: int, total: int) -> None:
            self._emit(
                Stage.GENERATION,
                "progress",
                f"Step {step}/{total}",
                step / total,
                step=step,
                total=total,
            )
            self.cancel.raise_if_cancelled()

        summary = PipelineRunner(cfg, on_step=on_step).run()
        result.generation = {
            "total_generated": summary.total_generated,
            "unique_molecules": summary.unique_count,
            "unique_scaffolds": summary.unique_scaffolds,
            "validity": summary.validity,
            "uniqueness": summary.uniqueness,
            "internal_diversity": summary.internal_diversity,
            "best_score": summary.best_score,
            "mean_top10_score": summary.mean_top10_score,
            "molecules_csv": summary.molecules_csv,
        }
        self._emit(
            Stage.GENERATION,
            "done",
            f"{summary.unique_count} unique molecules, best score "
            f"{summary.best_score:.3f}",
            1.0,
            summary=result.generation,
        )
        self._molecules_csv = Path(summary.molecules_csv)

    def _run_triage(self, cfg: PipelineConfig, result: CampaignResult) -> None:
        self._emit(Stage.TRIAGE, "start", "Filtering and ranking hits")
        summary, _ = TriageRunner(cfg).run(
            molecules_csv=self._molecules_csv, output_dir=self.out_dir / "triage"
        )
        result.triage = {
            "stage1_passed": summary.stage1_passed_count,
            "pareto_front1": summary.pareto_front1_count,
            "final_passed": summary.final_passed_count,
            "mean_qed": summary.mean_qed,
            "mean_sa_score": summary.mean_sa_score,
            "gnina_passed": summary.gnina_passed_count,
            "plip_passed": summary.plip_passed_count,
        }
        result.report_html = summary.html_report_path
        result.top_hits_csv = summary.csv_path
        self._emit(
            Stage.TRIAGE,
            "done",
            f"{summary.final_passed_count} hits passed all filters",
            1.0,
            summary=result.triage,
        )
