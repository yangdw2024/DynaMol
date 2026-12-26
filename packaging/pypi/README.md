# DynaMol (Python CLI Launcher & Multiscale ML/MM SDK)

Python CLI launcher and hybrid ML/MM + OPV multiscale SDK for **DynaMol** — a clean-room classical molecular dynamics (MD) engine written in Rust + CUDA for organic photovoltaic (OPV) thin-film equilibration, solvent evaporation, enhanced sampling (`REMD` / `REST2` / `HREX` / `REUS` / `WHAM` / `MBAR` / `WT-MetaD`), and scientific verification against GROMACS 2026.3.

## Installation

```bash
pip install -U dynamol
# On PEP 668 externally-managed environments (Debian 12 / Ubuntu 24.04 / Homebrew macOS):
pipx install dynamol   # or: uv tool install dynamol
```

## CLI Usage

```bash
# Verify version & pre-fetch SHA-256-verified native binary (Win x64 / Linux x64 / macOS arm64 & x64)
dynamol --version
dynamol --download-only

# Analyze trajectories (.xtc or .dmtj) & run WHAM / MBAR / OPV kMC-TLT transport
dynamol analyze trajectory.xtc --top system.top --eq-skip 0.2 --csv-dir analysis_csv
```

## Python SDK & Hybrid ML/MM

```python
import dynamol
from dynamol import DynaMolEngine, MLMMForceServer, TopologyElementMapper

print("DynaMol SDK:", dynamol.__version__)
```

See [https://github.com/yangdw2024/DynaMol](https://github.com/yangdw2024/DynaMol) for CUDA GPU build instructions (`--features cuda`), validation benchmarks (`docs/VALIDATION.md`), and tutorials (`docs/TUTORIAL.md`).
