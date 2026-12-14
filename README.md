# OpenDeNovo

Open-source Python framework for **structure-based (SBDD)**, **ligand-based (LBDD)** and
**hybrid** de novo drug design, with a one-command automatic mode: *give it a PDB ID, get
ranked candidate molecules*.

```bash
opendenovo auto 1AQ1          # download CDK2 + staurosporine, prepare, generate, triage
```

## Install

```bash
micromamba create -n opendenovo python=3.11 -y
micromamba activate opendenovo
pip install -e ".[dev]"
opendenovo doctor             # what is installed, and which modes it unlocks
```

Only RDKit/Python packages are required. Everything else is optional and detected at run
time; the automatic mode picks the best workflow your machine can actually run:

| Tool | Unlocks |
|---|---|
| Open Babel (`obabel`) | receptor PDBQT preparation, ligand bond-order recovery |
| Uni-Dock + CUDA GPU | docking: `sbdd` / `hybrid` modes |
| REINVENT 4 + prior + GPU | RL generator (otherwise a CPU BRICS genetic algorithm) |
| GNINA, PLIP, AiZynthFinder | triage re-docking, interaction profiling, retrosynthesis |

## Automatic mode (`opendenovo auto`)

```bash
opendenovo auto 5DS3 --out runs/parp1                   # PDB ID, fully automatic
opendenovo auto 3LN1 --ligand CEL:A --preset standard   # choose the binding site
opendenovo auto my_complex.pdb --offline                # local file, no network
opendenovo auto 1AQ1 --list-sites                       # inspect binding sites only
opendenovo auto 1AQ1 --plan-only                        # prepare + plan, no generation
```

Pipeline, with every automatic choice recorded as a `Decision` (name, value, reason):

1. **Capabilities**: detect GPU, Uni-Dock, Open Babel, GNINA, REINVENT, …
2. **Structure**: fetch the PDB (cached), rank ligand sites by *protein contacts within
   4.5 Å* (not atom count; cofactors such as HEM are deprioritised, additives/ions/glycans
   ignored), choose the lining chains, build the docking box, clean the receptor
   (waters, altlocs, MSE→MET), protonate to PDBQT at the requested pH.
3. **References**: recover the co-crystal ligand with correct bond orders (RCSB chemical
   component template, else Open Babel), fetch known actives from ChEMBL via UniProt
   (pChEMBL ≥ 6.5, deduplicated, diverse subset), write generator seeds + shape references.
4. **Plan**: *docking preflight* re-docks the co-crystal ligand to prove docking works and
   to calibrate the score range. Mode (`sbdd`/`hybrid`/`lbdd`), generator (REINVENT 4 or
   BRICS GA), scoring weights and run size are chosen from what works. If docking fails,
   `auto` falls back to LBDD and says why; an explicitly requested `sbdd`/`hybrid` fails
   loudly instead.
5. **Generate** and 6. **Triage** (SA/PAINS/Brenk filters, Pareto ranking, optional GNINA,
   PLIP, retrosynthesis) → HTML report.

Presets: `quick` (minutes), `standard`, `thorough`. Override with `--steps/--batch`.

### Output layout

```
runs/parp1/
  campaign.json        # machine-readable result: status, decisions, paths, metrics
  events.jsonl         # every progress event, one JSON object per line
  config.yaml          # the exact config used (re-run with `opendenovo run`)
  target/              # receptor_clean.pdb, receptor_prepared.pdbqt, cocrystal_ligand.sdf
  references/          # known_actives.smi, generator_seeds.smi, shape_references.sdf
  generation/          # generated_molecules.csv, run_summary.json,
                       # docked_poses/ (one PDBQT per molecule, named by SMILES hash)
  triage/              # triaged_hits.csv (incl. docking_affinity, pose_path),
                       # triaged_hits.sdf (docked poses, Docking_Affinity_kcal_mol),
                       # triage_report.html
```

## Building a GUI on top

The automatic mode is a UI-free service layer; the CLI is only one client of it.
Nothing prints or prompts inside the service, so a desktop or web GUI can drive it directly.

```python
from opendenovo import AutoDesigner, AutoRequest, inspect_structure
from opendenovo.progress import CancelToken

AutoRequest.model_json_schema()          # JSON Schema = the settings form
info = inspect_structure("1AQ1")         # chains, ligand sites, recommended site (site picker)

cancel = CancelToken()                   # call cancel.cancel() from a Stop button
designer = AutoDesigner(
    AutoRequest(pdb="1AQ1", output_dir="runs/cdk2", preset="standard"),
    on_event=lambda e: print(e.to_dict()),   # stage, status, message, fraction, overall, data
    cancel=cancel,
)
result = designer.run()                  # raises CampaignCancelled if cancelled
result.to_dict()                         # JSON-serialisable; also in campaign.json
```

* **Events**: `ProgressEvent(stage, status, message, fraction, overall, data)`; `overall` is
  a monotonic 0–1 value for a single progress bar. Stages: capabilities → structure →
  references → plan → generation → triage → done.
* **Cancellation**: cooperative via `CancelToken`; recorded as `status: "cancelled"`.
* **Errors**: `AutoError` / `StructureError` carry user-facing messages.
* **Desktop app**: `pip install "opendenovo[gui]"` then `opendenovo gui [config.yaml]`.
  A colourful app with light and dark themes and a left-hand rail of pages:
  * **Dashboard**: runs, best scores and what your computer can do.
  * **Workflow**: choose structure-based, ligand-based or hybrid, then step through
    parameter pages. Every setting offers choices with a *Recommended* one (and the
    reason, tuned to your GPU and installed tools) or a custom value.
  * **Runs**: every run as a card with progress, a live log, **Stop**, **Continue** and
    **Add steps** (take a 300-step run to 500 without starting over). Progress is
    checkpointed at every step, so a closed app or a crash can be continued too.
  * **Results**: hits table, twelve publication-style figures (PNG/SVG/PDF at 150–600 dpi)
    and a 3D viewer of each docked pose with hydrogen bonds, hydrophobic contacts,
    π-stacking and salt bridges (3Dmol.js is bundled; no network needed).
  * **Report**: a Word file with summary, methods written from the settings that were
    really used, results tables and figures, limitations, reproducibility details and
    references for the tools used (`pip install "opendenovo[report]"` without the GUI).
  * **About**: searchable guide with best settings and why, troubleshooting and a glossary.
  Configurations open and save as the same YAML the CLI uses.
* **Full control panel API** (`opendenovo.service`): `config_form_schema()` (every
  setting with label, help, unit, group, bounds, advanced flag and per-mode sections),
  `default_config(mode)`, `validate_config(data)` (errors by field path, never raises),
  `suggest_config(request)` (the planner's config with reasons, no generation),
  `run_config(config, on_event, cancel)` / `config_job(...)` / `auto_job(...)` (any
  configuration with progress events and Stop; `BackgroundJob` runs them in a thread),
  `prepare_structure(request)` (target step alone), and for results
  `list_campaigns(folder)`, `load_hits(path)`, `depict_smiles()`, `pose_molblock()`.
* **Shell integration**: `opendenovo auto … --json` streams the events as JSON lines and ends
  with `{"type": "result", …}`; `--list-sites --json` returns the site-picker payload;
  `opendenovo doctor` reports capabilities.

## Other commands

```bash
opendenovo wizard                         # interactive wizard (auto, single run, or benchmark)
opendenovo validate-config configs/example_hybrid.yaml
opendenovo run configs/example_lbdd.yaml  # classic YAML-driven run
opendenovo triage configs/example_triage.yaml
opendenovo benchmark benchmarks/suite_cpu_demo.yaml
opendenovo prep-ligands input.smi --config configs/example_hybrid.yaml --out prepared.sdf
```

Errors are printed as `error: …` (exit code 2); `--debug` shows the traceback; Ctrl-C exits
with 130. External tools run with timeouts (`sbdd.docking_timeout_seconds`,
`generator.timeout_seconds`, `triage.tool_timeout_seconds`).

## Development

```bash
ruff check src tests && ruff format --check src tests
pytest --cov=opendenovo --cov-report=term-missing
```

The version has a single source, `src/opendenovo/__init__.py`.
Network-dependent code (RCSB, ChEMBL) is tested against a fake HTTP client; GPU, GNINA,
PLIP, REINVENT and AiZynthFinder paths need those tools installed to be exercised for real.

## License

Apache License 2.0. See `LICENSE`.
