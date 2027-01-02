<div align="center">

<img src="./docs/assets/icon.svg" width="82" height="82" alt="DynaMol Vector Icon" />

# DynaMol

**A `1.79 MB` clean-room Rust + CUDA molecular dynamics engine — GROMACS-compatible, self-contained GPU bundles, OPV evaporation & quantum transport in 30 seconds.**

[![CI](https://github.com/yangdw2024/DynaMol/actions/workflows/ci.yml/badge.svg)](https://github.com/yangdw2024/DynaMol/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/yangdw2024/DynaMol?color=0ea5e9&label=Release)](https://github.com/yangdw2024/DynaMol/releases)
[![PyPI](https://img.shields.io/pypi/v/dynamol?color=2563eb&label=PyPI)](https://pypi.org/project/dynamol/)
[![npm](https://img.shields.io/npm/v/@yangdw2024/dynamol?color=dc2626&label=npm)](https://www.npmjs.com/package/@yangdw2024/dynamol)
[![Crates.io](https://img.shields.io/crates/v/dynamol-cli?color=d97706&label=crates.io)](https://crates.io/crates/dynamol-cli)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yangdw2024/DynaMol/blob/main/notebooks/DynaMol_OPV_Quickstart_Colab.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-10b981.svg)](./LICENSE)

<p>
  <a href="https://yangdw2024.github.io/DynaMol/">Website</a> ·
  <a href="https://yangdw2024.github.io/DynaMol/demo.html">Live OPV Sandbox</a> ·
  <a href="https://yangdw2024.github.io/DynaMol/manual.html">Interactive Manual (中文)</a> ·
  <a href="./docs/TUTORIAL.md">Tutorial</a> ·
  <a href="./docs/VALIDATION.md">Benchmarks &amp; Validation</a> ·
  <a href="./paper/paper.md">JOSS Draft</a>
</p>

<p><strong>English</strong> · <a href="./README_ZH.md">简体中文</a></p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./docs/assets/hero-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="./docs/assets/hero-light.svg" />
  <img src="./docs/assets/hero-light.svg" width="920" alt="DynaMol v2.0.2 Clean-Room Architecture: Native GROMACS Inputs, Dual-Oracle f64 and CUDA Graph Core, Five Channels and OPV Ecosystem" />
</picture>

</div>

> **Scientific honesty notice (`v2.0.2`)**: `dynamol-cuda` executes within a single GPU's memory (multi-node MPI domain decomposition is not yet implemented; `dynamol-core::dd` is a single-point Z-slab prototype). `--3dc` and `--z-walls` require `cx = cy = 0` (`--anisotropic-xy` supported). Short accelerated evaporation runs (`1.0–1.5 ps`) validate engine parity and workflow wiring — quantitative device mobilities require multi-nanosecond annealing and first-principles DFT couplings (`opv.qc_couplings.v1`). See [`docs/VALIDATION.md`](./docs/VALIDATION.md) and [`FAILURE_LEDGER.md`](./FAILURE_LEDGER.md) (`OPEN = 0`).

---

## Out-of-the-Box in 10 Seconds (Real `v2.0.2` Capture)

No `.tpr` compiler, no CUDA Toolkit install, no sample files required. Double-click `DynaMol_QuickStart.bat` (Windows) or run `dynamol doctor && dynamol demo` in any empty folder:

<p align="center">
  <img src="./docs/media/demo.gif" width="900" alt="DynaMol v2.0.2 Live Demo: empty-folder doctor, demo CSV export, interactive OPV sandbox, offline manual, and 600 DPI figure" />
</p>

| Live 2D OPV Evaporation Sandbox | 12-Chapter Searchable Manual (Offline) | Dark/Light Bilingual Portal |
| :---: | :---: | :---: |
| [![Interactive OPV Sandbox](./docs/media/sandbox_demo.png)](https://yangdw2024.github.io/DynaMol/demo.html) | [![Offline 12-Chapter User Manual](./docs/media/manual_preview.png)](https://yangdw2024.github.io/DynaMol/manual.html) | [![DynaMol Website Portal](./docs/media/portal_preview.png)](https://yangdw2024.github.io/DynaMol/) |
| [Try in browser →](https://yangdw2024.github.io/DynaMol/demo.html) · visual `--evap-z` / `3dc` geometry guard & command builder | [Open manual →](https://yangdw2024.github.io/DynaMol/manual.html) · bundled in every Release ZIP/tarball | [Visit portal →](https://yangdw2024.github.io/DynaMol/) · interactive installer & 600 DPI gallery |

---

## Install in 30 Seconds

### Python (`pip`) · Node.js (`npx`) · Homebrew · Source (`cargo`)

```bash
# Recommended: auto-downloads & SHA-256 verifies the best binary (CUDA if NVIDIA GPU found, else CPU)
pip install -U dynamol
# On PEP 668 systems (Ubuntu 24.04 / Debian 12 / Homebrew macOS): pipx install dynamol

# Zero-install instant run via Node.js
npx @yangdw2024/dynamol doctor

# Homebrew (macOS / Linux)
brew install --formula https://github.com/yangdw2024/DynaMol/releases/latest/download/dynamol.rb

# Build from source (add --features cuda for NVIDIA GPU sm_80..sm_120)
cargo install dynamol-cli
```

> **Ask your AI Agent to install and smoke-test it for you**:
> ```text
> Install DynaMol (pip install -U dynamol), run `dynamol doctor` to verify CPU threads and optional NVIDIA CUDA GPU, then run `dynamol demo` in an empty folder and report the self-test runtime and generated CSV files.
> ```

### Direct GitHub Release Binaries (`v2.0.2`)

Every archive ships `SHA256SUMS.txt`, offline docs (`docs/manual.html`, `docs/TUTORIAL.md`), `examples/`, and one-click launchers (`DynaMol_QuickStart.bat` / `start_dynamol.sh`).

| Platform | Archive | Size | Architecture & GPU |
| :--- | :--- | ---: | :--- |
| **Windows x64 (CPU)** | [`dynamol-windows-x86_64-cpu.zip`](https://github.com/yangdw2024/DynaMol/releases/latest/download/dynamol-windows-x86_64-cpu.zip) | **1.79 MB** | Pure Rust multi-core `f64` AVX2/512 |
| **Windows x64 (CUDA 12)** | [`dynamol-windows-x86_64-cuda.zip`](https://github.com/yangdw2024/DynaMol/releases/latest/download/dynamol-windows-x86_64-cuda.zip) | **192.47 MB** | Bundled `cudart`/`cufft` DLLs (no Toolkit needed) |
| **Linux x64 (CPU)** | [`dynamol-linux-x86_64-cpu.tar.gz`](https://github.com/yangdw2024/DynaMol/releases/latest/download/dynamol-linux-x86_64-cpu.tar.gz) | **1.98 MB** | Pure Rust multi-core `f64` |
| **Linux x64 (CUDA 12)** | [`dynamol-linux-x86_64-cuda.tar.gz`](https://github.com/yangdw2024/DynaMol/releases/latest/download/dynamol-linux-x86_64-cuda.tar.gz) | **193.05 MB** | Self-contained `$ORIGIN/lib` CUDA 12 libs |
| **macOS Apple Silicon** | [`dynamol-macos-arm64-cpu.tar.gz`](https://github.com/yangdw2024/DynaMol/releases/latest/download/dynamol-macos-arm64-cpu.tar.gz) | **1.75 MB** | Native arm64 CPU |
| **macOS Intel** | [`dynamol-macos-x86_64-cpu.tar.gz`](https://github.com/yangdw2024/DynaMol/releases/latest/download/dynamol-macos-x86_64-cpu.tar.gz) | **1.93 MB** | Native x86_64 CPU |
| **Checksums & Brew** | [`SHA256SUMS.txt`](https://github.com/yangdw2024/DynaMol/releases/latest/download/SHA256SUMS.txt) · [`dynamol.rb`](https://github.com/yangdw2024/DynaMol/releases/latest/download/dynamol.rb) | — | Verification manifest & Homebrew formula |

> **Launcher controls**: Both `pip` and `npx` honor `DYNAMOL_VARIANT=auto|cuda|cpu` (alias `DYNAMOL_ACCEL`), `DYNAMOL_CACHE_DIR`, and `DYNAMOL_BIN`. Try without installing via the [**Live OPV Sandbox**](https://yangdw2024.github.io/DynaMol/demo.html) or [**Google Colab Free T4 GPU Notebook**](https://colab.research.google.com/github/yangdw2024/DynaMol/blob/main/notebooks/DynaMol_OPV_Quickstart_Colab.ipynb).

### First 3 Commands (Works in Any Empty Folder)

```bash
dynamol doctor         # Probe CPU/CUDA & run 3 built-in f64 self-tests (<150 ms)
dynamol demo           # Zero-file MD + streaming analytics (writes 9 Origin CSVs)
dynamol init my_md     # Scaffold editable .gro / .top / .mdp starter files
```

### 5-Line Python SDK (Evaporation → 2D Anneal → OPV Transport & Free Energy)

```python
from dynamol import Simulation, EvaporationProtocol, OPVTransportPipeline, ReplicaExchangeWorkflow

sim = Simulation("examples/opv_pm6_y6_fullatom/wet_film.gro", "examples/opv_pm6_y6_fullatom/system.top", device="auto", fast=True)
stages = sim.evaporate(EvaporationProtocol(evap_z_nm=5.6, evap_template="CF", evap_steps=1500, anneal_steps=600))
report = OPVTransportPipeline(stages["evap"].top_out, ndx="examples/opv_pm6_y6_fullatom/index.ndx", donor_group="Donor", acceptor_group="Acceptor").run(stages["anneal"].traj_out)
print(report.summary())
```

---

## Verified Benchmarks & Publication Figures

All measurements come from reproducible on-disk logs documented in [`docs/VALIDATION.md`](./docs/VALIDATION.md) (**NVIDIA RTX 5060 Ti `sm_120` + Ryzen 7 9700X**, cross-checked against double-precision **GROMACS 2026.3 `gmx_d`**, CUDA `gmx`, and **ORCA 6.1.1 B3LYP/def2-SVP**).

<p align="center">
  <img src="./docs/assets/bench_throughput_cuda.svg" width="920" alt="DynaMol v2.0.2 RTX 5060 Ti CUDA Graph Throughput and Speedups" />
</p>

<p align="center">
  <img src="./docs/assets/bench_parity_accuracy.svg" width="920" alt="DynaMol v2.0.2 Three-Tier Verification Parity Matrix (L1, L2 gmx_d, L3 NPT/HREX/DFT)" />
</p>

### 600 DPI `ecofig.style.v1` Publication Showcase

| Binary `PM6:Y6` vs. Ternary `PM6:Y6:L8-BO` + MLJ (`v2.0.0`) | L3 Bulk Liquids, ORCA DFT FMO & CUDA `HREX → MBAR` (`v2.0.0`) |
| :---: | :---: |
| ![DynaMol v2.0.0 Binary vs Ternary OPV Benchmark](./docs/images/v2_0_0_binary_vs_ternary_opv.png) | ![DynaMol v2.0.0 L3 Bulk Liquids, FMO & HREX-MBAR](./docs/images/v2_0_0_l3_liquids_fmo_calibration.png) |

| Full-Atom Explicit-Alkyl `PM6:Y6:CHCl₃` Kit (`v1.20`) | PME-ML/MM Guardrails, Polystate Graphs & OPV IQE (`v1.16`) |
| :---: | :---: |
| ![DynaMol v1.20 Full-Atom OPV Benchmark](./docs/images/v1_20_0_fullatom_opv_benchmark.png) | ![DynaMol v1.16 Verification](./docs/images/v1_16_0_pme_guard_polystate_opv.png) |

---

## Capability Status & CLI Quick Map

| Capability | Status | Key Flags / Modules |
| :--- | :---: | :--- |
| **Native GROMACS I/O & Utilities** | `Production` | `.gro`/`.pdb`/`.top`/`.itp` (C-preprocessor + `$GMXLIB`)/`.mdp`/`.ndx`/`.xtc`, `convert`, `make-ndx` |
| **Dual-Oracle `f64` & Triclinic Force Fields** | `Production` | LJ `plain`/`shift`/`force-switch`, `DispCorr`, 3D SPME, `CMAP`, `vsites2/3/4`, `LINCS`/`SETTLE`, `4 fs HMR` |
| **GPU-Resident CUDA Graph Engine** | `Production` | 8×8 cluster tiles, `cuFFT`, Graph burst replay, `V-rescale`/`C-rescale` (`--anisotropic-xy`), `sm_80..sm_120` |
| **2D Slab & Live Solvent Evaporation** | `Production` | Yeh–Berkowitz `3dc`, dual 9-3 Z-walls, transactional `--evap-z` removal, atomic checksummed `--resume` |
| **Enhanced Sampling & Free Energy** | `Production` | `remd` (`tremd`/`rest2`/`hrex`/`reus`), 1D/2D `WT-MetaD`, `wham`, `mbar` (`MBAR`/`BAR`/`TI`), `ReplicaExchangeWorkflow` |
| **Hybrid `PME-ML/MM` (Zero-Python ONNX)** | `Extended` | `--external-force-onnx` (`1.50×` vs SHM v3), `--mlmm-zero-subset-charges`, PyTorch/ONIOM/ASE adapters |
| **OPV Morphology & Quantum Transport** | `Extended` | `FmoSlaterKoster` (DFT scaling), Thole $P^\pm$, `MLJ` recombination, `Parry2dLut` ToF kMC (`28×`), `KPM-TLT` |
| **1D Z-Slab Domain Decomposition** | `Preview` | Single-point partitioning prototype (`dynamol-core::dd`); multi-node MPI PME not yet implemented |

> Every subcommand supports `--help` (`dynamol run --help`, `dynamol remd --help`, `dynamol analyze --help`, `dynamol transport --help`). Full 12-chapter guide: [**Interactive Manual (`manual.html`)**](https://yangdw2024.github.io/DynaMol/manual.html) · [**`docs/TUTORIAL.md`**](./docs/TUTORIAL.md).

---

## Common Errors & 10-Second Fixes

| Symptom | Cause & Fix |
| :--- | :--- |
| Double-clicking `dynamol.exe` on Windows flashes and closes | `dynamol` is a CLI engine — double-click **`DynaMol_QuickStart.bat`** or run `dynamol doctor` in PowerShell. |
| Empty folder after `pip` / `npx` install — where are input files? | Run **`dynamol demo`** (zero-file MD + CSV tour) or **`dynamol init my_md`** to generate editable starter templates. |
| Slab `Lz` collapses during barostatted annealing | Isotropic 3D barostat scales Z against vacuum — pass **`--anisotropic-xy`** or **`--semiisotropic`** to lock `Lz`. |
| `pip install dynamol` fails with PEP 668 error | Use `pipx install dynamol`, `uv tool install dynamol`, or `npx @yangdw2024/dynamol`. |
| Non-zero classical charge warning under `--external-force-pme` | Pass `--mlmm-zero-subset-charges` (or `--mlmm-strict-charges` if pre-zeroed) to prevent double-counting. |
| macOS Gatekeeper warning on `./dynamol` | Run `xattr -d com.apple.quarantine ./dynamol` once. |

---

## OPV 8-Repo Scientific Ecosystem

DynaMol is the classical/hybrid MD and multiscale transport engine inside the connected organic photovoltaics ecosystem:

- **[MolForge](https://github.com/yangdw2024/MolForge)** — AI-native 2D/3D molecular builder & multi-engine job orchestrator (`dynamol.run_bundle.v1`)
- **[CalChem](https://github.com/yangdw2024/CalChem)** — Pure-Rust + dynamic-CUDA quantum chemistry solver (`opv.qc_couplings.v1` transfer integrals)
- **[WaveCraft](https://github.com/yangdw2024/WaveCraft)** — Multiwfn wavefunction, ESP, atomic charge & RDG/IGMH publication analysis (`ecofig.style.v1`)
- **DynaMol** (this repo) — Clean-room Rust + CUDA MD, evaporation, free energy, `PME-ML/MM`, `KPM-TLT` & bipolar ToF kMC
- **[MolNova](https://github.com/yangdw2024/MolNova)** — Native `wgpu` 600 DPI 3D molecular & trajectory renderer (`molnova.scene.v1`)
- **[GROMACS-Studio](https://github.com/yangdw2024/GROMACS-Studio)** / **[GROMACS-GUI](https://github.com/yangdw2024/GROMACS-GUI)** — Desktop orchestration & live `telemetry.jsonl` / `.xvg` monitoring

---

## Governance, Clean-Room Policy & Citation

- **Clean-Room & Governance**: Zero copied/translated code from GROMACS (`LGPL-2.1`) or LAMMPS (`GPL-2.0`). Specs & audit trail: [`PHYSICS_SPEC.md`](./PHYSICS_SPEC.md) · [`ACCEPTANCE_CRITERIA.md`](./ACCEPTANCE_CRITERIA.md) · [`FAILURE_LEDGER.md`](./FAILURE_LEDGER.md) (`OPEN = 0`) · [`docs/THIRD_PARTY_ATTRIBUTION.md`](./docs/THIRD_PARTY_ATTRIBUTION.md)
- **Policies**: [MIT License](./LICENSE) · [CITATION.cff](./CITATION.cff) · [SECURITY.md](./SECURITY.md) · [CONTRIBUTING.md](./CONTRIBUTING.md) · [CODE_OF_CONDUCT.md](./CODE_OF_CONDUCT.md) · [CHANGELOG.md](./CHANGELOG.md)
- **Disambiguation**: **DynaMol (`yangdw2024/DynaMol`)**, distributed via PyPI (`dynamol`), npm (`@yangdw2024/dynamol`), and crates.io (`dynamol-cli`), is unrelated to the discontinued 2005 C++/Qt chemoinformatics toolkit or commercial trademarks of the same name.

```bibtex
@software{yang2026dynamol,
  author  = {Yang, Dewu},
  title   = {DynaMol: A Clean-Room Rust and CUDA Molecular Dynamics and OPV Charge-Transport Engine},
  version = {2.0.2},
  year    = {2027},
  url     = {https://github.com/yangdw2024/DynaMol}
}
```
