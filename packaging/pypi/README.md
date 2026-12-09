# DynaMol (Python CLI Launcher)

Python distribution wrapper for **DynaMol**, a clean-room classical molecular dynamics (MD) engine written in Rust + CUDA for organic photovoltaic (OPV) thin-film equilibration, solvent evaporation, and scientific verification against GROMACS.

## Installation

```bash
pip install dynamol
```

## Usage

```bash
# Prints installed launcher version
dynamol --version

# Pre-download & verify the native CPU binary for your platform from GitHub Releases
dynamol --download-only

# Run MD or trajectory analysis (for CUDA GPU builds, build with `--features cuda` or set DYNAMOL_BIN)
dynamol analyze trajectory.xtc --top system.top --eq-skip 0.2 --csv-dir analysis_csv
```

See [https://github.com/yangdw2024/DynaMol](https://github.com/yangdw2024/DynaMol) for CUDA build instructions, force-field coverage, and full benchmarks.
