# OpenDeNovo Manuscript Benchmarking Harness

Reproducible benchmark suite comparing **SBDD-only**, **LBDD-only**, and **Hybrid** de novo drug design across three public pharmaceutical targets:

| Target | PDB ID | Co-Crystallized Ligand | Reference Actives (`known_actives.smi`) |
| :--- | :---: | :--- | :--- |
| **PARP-1** | `5DS3` | Olaparib | Olaparib, Rucaparib, Niraparib, Talazoparib, Veliparib |
| **COX-2** | `3LN1` | Celecoxib | Celecoxib, Rofecoxib, Etoricoxib, Valdecoxib, Meloxicam |
| **CDK2** | `1AQ1` | Staurosporine | Roscovitine, Dinaciclib, Flavopiridol, Palbociclib, Milciclib |

## 1. Quick CPU Reviewer Demo (< 1 Minute, No GPU Required)

Generates 3D reference SDF files locally and executes the full end-to-end benchmark harness, exporting CSV, JSON, Markdown, LaTeX tables, and 300-DPI PNG/SVG figures:

```bash
python benchmarks/prepare_targets.py --offline
opendenovo benchmark benchmarks/suite_cpu_demo.yaml
```

Outputs are written to `benchmarks/results/cpu_demo/`:
- `benchmark_results.csv` & `benchmark_results.json`
- `manuscript_table.md` & `manuscript_table.tex` (booktabs LaTeX)
- `figures/fig1_mode_comparison.{png,svg}`
- `figures/fig2_affinity_and_synthesis.{png,svg}`
- `figures/fig3_runtime_throughput.{png,svg}`
- `figures/fig4_quality_pareto_landscape.{png,svg}`

## 2. Full GPU Manuscript Benchmark (SBDD vs. LBDD vs. Hybrid, 3 Seeds)

Downloads the official RCSB PDB structures, strips solvents, auto-computes exact binding-site box centers from each co-crystallized ligand, converts receptors to PDBQT, and runs all 3 targets × 3 modes × 3 random seeds:

```bash
python benchmarks/prepare_targets.py
opendenovo benchmark benchmarks/suite_full_gpu.yaml
```

> **Optional Retrosynthesis & PLIP:** Enable `run_retrosynthesis: true` (pointing `aizynth_config_path` to your AiZynthFinder config) and `run_plip: true` inside each target YAML to include AiZynthFinder solved-route % and PLIP contact rates in the automated manuscript tables and figures.
