# @yangdw2024/dynamol

Zero-dependency cross-platform Node.js CLI launcher & SDK for **DynaMol** — a clean-room Rust + CUDA classical molecular dynamics engine for OPV thin-film equilibration, solvent evaporation, enhanced sampling (`REMD` / `REST2` / `HREX` / `MBAR` / `WHAM` / `WT-MetaD`), hybrid `ML/MM`, and GROMACS 2026.3 verification.

## Zero-Friction Usage (`npx` — No Python or Rust Required)

```bash
npx @yangdw2024/dynamol --version
npx @yangdw2024/dynamol --help
```

On first invocation, `@yangdw2024/dynamol` automatically downloads the official prebuilt native binary for your platform (`windows-x86_64`, `linux-x86_64`, `macos-arm64`, or `macos-x86_64`) from [GitHub Releases](https://github.com/yangdw2024/DynaMol/releases), verifies its `SHA-256` against `SHA256SUMS.txt` fail-closed, and caches it locally.

## Global Installation

```bash
npm install -g @yangdw2024/dynamol
dynamol --download-only
dynamol analyze trajectory.xtc --top system.top --eq-skip 0.2 --csv-dir analysis_csv
```

> **CUDA GPU Acceleration**: Prebuilt binaries provide the multi-threaded `f64` CPU reference and analysis/transport/MBAR/WHAM engine. For NVIDIA CUDA GPU acceleration (`--device cuda --fast`), compile with `cargo install --git https://github.com/yangdw2024/DynaMol dynamol-cli --features cuda` and point `DYNAMOL_BIN` (or `PATH`) to the compiled binary.
