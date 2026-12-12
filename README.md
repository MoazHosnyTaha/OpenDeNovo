# OpenDeNovo

Unified, 100% open-source Python framework for **structure-based (SBDD)**, **ligand-based (LBDD)**, and **hybrid AI-driven** de novo drug design.

## Phase 1 Foundation Included

- **Modern Python packaging (`pyproject.toml`)** targeting Python 3.11–3.12 with Apache-2.0 licensing.
- **GitHub Actions CI (`.github/workflows/ci.yml`)** running Ruff linting, Black-compatible formatting checks, and `pytest` coverage across Python 3.11 and 3.12.
- **Strict master YAML configuration (`opendenovo.config`)** built on Pydantic v2 with mode-aware validation (`sbdd`, `lbdd`, `hybrid`).
- **Standardized scoring plugin API (`opendenovo.scoring.base`)** providing `BaseScorer`, `ScorerRegistry`, `CompositeScorer`, score normalization transforms (`identity`, `linear`, `sigmoid`, `reverse_sigmoid`), and built-in `QEDScorer`.
- **Shared molecule preparation backbone (`opendenovo.prep.molecule`)** combining RDKit standardization, largest-fragment desalting, PAINS/physicochemical filtering, Dimorphite-DL v2 physiological protonation, and deterministic ETKDGv3 3D conformer generation with MMFF94s/UFF minimization.
- **CLI entry point (`opendenovo`)** for config validation and ligand preparation to 3D SDF.

## Quickstart

```bash
micromamba create -n opendenovo python=3.11 -y
micromamba activate opendenovo

pip install -e ".[dev]"
ruff check src tests
ruff format --check src tests
pytest --cov=opendenovo --cov-report=term-missing
```

### CLI Examples

```bash
# Validate a master YAML configuration
opendenovo validate-config configs/example_hybrid.yaml

# Prepare SMILES into protonated 3D conformers (SDF)
opendenovo prep-ligands input.smi --config configs/example_hybrid.yaml --out outputs/prepared.sdf
```

## License

Licensed under the Apache License, Version 2.0. See `LICENSE` for details.
