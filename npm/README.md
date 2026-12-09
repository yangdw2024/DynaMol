# @yangdw2024/dynamol

Cross-platform Node.js CLI wrapper for **DynaMol** — a clean-room Rust + CUDA classical molecular dynamics engine for OPV thin-film equilibration, solvent evaporation, and GROMACS-aligned verification.

## Installation

```bash
npm install -g @yangdw2024/dynamol
```

You also need the native `dynamol` binary available on `PATH` (or via `DYNAMOL_BIN`), installed via:

- **PyPI launcher**: `pip install dynamol && dynamol --download-only`
- **Cargo**: `cargo install dynamol-cli`
- **GitHub Releases**: [https://github.com/yangdw2024/DynaMol/releases/tag/v1.8.0](https://github.com/yangdw2024/DynaMol/releases/tag/v1.8.0)

## Usage

```bash
dynamol --version
dynamol analyze trajectory.xtc --top system.top --eq-skip 0.2 --csv-dir analysis_csv
```
