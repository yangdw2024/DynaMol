# @yangdw2024/dynamol

Zero-dependency cross-platform Node.js CLI launcher & SDK for **DynaMol** — a clean-room **Rust + CUDA** molecular dynamics engine for OPV thin-film equilibration, in-situ solvent evaporation, enhanced sampling (`REMD` / `REST2` / `HREX` / `REUS` → `MBAR` / `WHAM` / `WT-MetaD`), hybrid `PME-ML/MM`, and GROMACS 2026.3 verification.

- **Online Interactive Sandbox (Zero Install)**: <https://yangdw2024.github.io/DynaMol/demo.html>
- **Searchable User Manual (中文使用手册)**: <https://yangdw2024.github.io/DynaMol/manual.html>
- **GitHub Repository**: <https://github.com/yangdw2024/DynaMol>

## 60-Second Zero-File Quickstart (`npx` — No Python or Rust Required)

Works immediately in any empty directory:

```bash
# 1. Environment check + built-in f64 force-field self-test
npx @yangdw2024/dynamol doctor

# 2. One-click end-to-end MD simulation + CSV trajectory analysis demo
npx @yangdw2024/dynamol demo

# 3. Scaffold editable GROMACS (.gro / .top / .mdp) starter files into ./my_first_md
npx @yangdw2024/dynamol init my_first_md
```

On first invocation, `@yangdw2024/dynamol` automatically probes for NVIDIA GPUs (`nvidia-smi`), downloads the matching official prebuilt binary (`windows-x86_64-cuda` / `linux-x86_64-cuda` with bundled CUDA 12 runtime libs, or `-cpu` on CPU-only/macOS hosts) from [GitHub Releases](https://github.com/yangdw2024/DynaMol/releases), verifies its `SHA-256` against `SHA256SUMS.txt` fail-closed, and seamlessly falls back to the multi-core CPU build if host GPU drivers are unavailable.

## Global Installation & Subcommand Help

```bash
npm install -g @yangdw2024/dynamol

dynamol --help
dynamol run --help
dynamol analyze --help
dynamol transport --help
```

Environment overrides: `DYNAMOL_ACCEL=auto|cuda|cpu` (or `DYNAMOL_VARIANT`) to force binary variant selection; `DYNAMOL_BIN` (or `DYNAMOL_BINARY`) to use a custom locally compiled executable.
