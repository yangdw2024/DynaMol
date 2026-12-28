<div align="center">

# DynaMol

**Clean-Room Rust + CUDA Classical Molecular Dynamics Engine for OPV Thin-Film Evaporation, Free Energy & Hybrid ML/MM**

[![CI](https://github.com/yangdw2024/DynaMol/actions/workflows/ci.yml/badge.svg)](https://github.com/yangdw2024/DynaMol/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yangdw2024/DynaMol/blob/main/notebooks/DynaMol_OPV_Quickstart_Colab.ipynb)
[![PyPI](https://img.shields.io/pypi/v/dynamol.svg)](https://pypi.org/project/dynamol/)
[![npm](https://img.shields.io/npm/v/@yangdw2024/dynamol.svg)](https://www.npmjs.com/package/@yangdw2024/dynamol)
[![Crates.io](https://img.shields.io/crates/v/dynamol-cli.svg)](https://crates.io/crates/dynamol-cli)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/yangdw2024/DynaMol?style=flat-square&color=2563eb&label=Release)](https://github.com/yangdw2024/DynaMol/releases)
[![Website](https://img.shields.io/badge/Website-Live_Portal-2563eb?style=flat-square&logo=githubpages&logoColor=white)](https://yangdw2024.github.io/DynaMol/)
[![Platform](https://img.shields.io/badge/platform-Windows_%7C_macOS_%7C_Linux_%7C_CUDA-475569?style=flat-square)](https://github.com/yangdw2024/DynaMol/releases)

English | [简体中文](README_ZH.md) | [Practical Tutorial (中文实战教程)](docs/TUTORIAL.md) | [Scientific Validation Report](docs/VALIDATION.md)

</div>

---

**DynaMol** is an MIT-licensed, clean-room molecular dynamics (MD) engine written from first principles in **Rust + CUDA**. Built to ingest native GROMACS topologies (`.gro` / `.top` / `.itp` / `.mdp` / `.xtc`) directly without Python glue, DynaMol pairs a strict double-precision (`f64`) dual-reference CPU core (`dynamol-cpu` + independent $O(N^2)$ `dynamol-oracle`) with a **GPU-resident CUDA Graph engine** (`dynamol-cuda`) featuring live non-equilibrium solvent evaporation, replica-exchange free energy (`T-REMD` / `REST2` / `HREX` / `REUS` → `MBAR` / `WHAM`), bidirectional PME-coupled **ML/MM**, and closed-loop **organic photovoltaic (OPV)** morphology-to-device transport (`KPM-TLT` + 3D bipolar ToF kMC).

> **Scientific Disambiguation**: **DynaMol** (`yangdw2024/DynaMol`) is a clean-room Rust + CUDA molecular dynamics and organic photovoltaic transport engine, unrelated to legacy C++ chemoinformatics descriptor libraries or music artists of the same name. See [`paper/paper.md`](paper/paper.md) for our methodological manuscript.

## Visual Showcase

| Full-Atom Explicit-Alkyl PM6:Y6:CHCl₃ OPV Benchmark (`v1.20` · 600 DPI `ecofig.style.v1`) | PME-ML/MM Guardrails, Polystate CUDA Graphs & OPV IQE (`v1.16`) |
| :---: | :---: |
| ![DynaMol v1.20 Full-Atom OPV Benchmark](docs/images/v1_20_0_fullatom_opv_benchmark.png) | ![DynaMol v1.16 Verification](docs/images/v1_16_0_pme_guard_polystate_opv.png) |

| Linear-Scaling KPM-TLT, GPU REST2/HREX & PME-ML/MM (`v1.15`) | Multi-Stream CUDA REMD/REUS, GPU Cutoff ML/MM & Peierls TLT (`v1.14`) |
| :---: | :---: |
| ![DynaMol v1.15 Benchmarks](docs/images/v1_15_0_kpmtlt_rest2_pmemlmm.png) | ![DynaMol v1.14 Benchmarks](docs/images/v1_14_0_multistream_reus_gpumlmm_tlt.png) |

---

## Architecture & Module Guide (4 Core Pillars)

### 1. Universal GROMACS Force Fields & 2D Thin-Film Physics (`dynamol-core`, `dynamol-cpu`, `dynamol-oracle`)
- **Non-bonded & Long-Range Electrostatics**: Full reduced triclinic PBC, combination rules `1/2/3`, `[ nonbond_params ]` pairwise overrides, `plain` / `shift` / `force-switch` modifiers, analytical `DispCorr = EnerPres`, 1-4 scaling (`[ pairs ]` / `[ pairtypes ]`), and 4th-order B-spline **3D SPME** (`ewald-rtol` aligned with GROMACS 2026.3).
- **Bonded, Constraints & Ensembles**: Harmonic bonds, harmonic & Urey–Bradley angles, proper / Ryckaert–Bellemans / improper / multi-term (`funct = 9`) dihedrals, **CHARMM `[ cmap ]` bicubic splines**, **`[ virtual_sites2/3/4 ]`**, **`[ position_restraints ]`**, **LINCS** + analytical **SETTLE**, **4 fs HMR**, **V-rescale** thermostat, and **C-rescale** barostats (`isotropic`, `XY semi-isotropic`, `Z-only NPzT`, and full 3×3 `anisotropic`).
- **2D Thin-Film & Live Solvent Evaporation**: **Yeh–Berkowitz `3dc`** slab dipole correction, dual **9-3 Z-walls**, and **transactional whole-molecule absorption-zone evaporation** (`--evap-z`, `--evap-template`) with multi-segment topology tracking and checksummed atomic checkpoints.

### 2. GPU-Resident CUDA Graph Engine (`dynamol-cuda`, `--features cuda`)
- **Zero-Sync Resident Loop**: 8×8 checkerboard spatial cluster tiling, **CUDA Graph burst capture/replay** (`GraphStepParams` in pinned host memory), `cuFFT` SPME, register-star + CSR-coupled GPU LINCS, GPU SETTLE, GPU V-rescale/C-rescale, and double-buffered async `.xtc` / `.dmtj` trajectory streaming.
- **Multi-Architecture Auto-Detection**: `build.rs` automatically detects local NVIDIA GPU compute capability (`sm_80` A100, `sm_86` RTX 30xx, `sm_89` RTX 40xx/L40S, `sm_90` H100, `sm_120` RTX 50xx) or honors `DYNAMOL_CUDA_ARCH`, and auto-locates MSVC `cl.exe` via `vswhere` on Windows.

### 3. Enhanced Sampling, Alchemical Free Energy & Hybrid ML/MM (`dynamol-cli`, `packaging/pypi`)
- **Replica Exchange & Free Energy**: Multi-threaded CPU and non-blocking multi-stream CUDA **`dynamol remd`** (`tremd`, `rest2`, alchemical `hrex`, umbrella `reus`) with polystate GPU CUDA Graph slots, bit-exact checkpoint resume, trajectory demuxing (`--demux-out`), **1D & 2D Well-Tempered Metadynamics** (`--metad`), **`dynamol wham`**, and **`dynamol mbar`** (`MBAR` / `BAR` / `TI` + overlap matrix $O_{ij}$).
- **Bidirectional PME-Coupled ML/MM**: Shared-memory IPC (`SHM ABI v3`) and **in-process zero-dependency ONNX Runtime C-ABI (`--external-force-onnx`)** with GPU environment cutoff gathering (`95.3%` D2H reduction), `--mlmm-zero-subset-charges` / `--mlmm-strict-charges` double-counting guards, reciprocal ML $\leftrightarrow$ MM backreaction forces & cross-virials, `TorchMLIPAdapter`, `OnnxMLIPAdapter`, `SubtractiveONIOMAdapter`, `LinkAtomScheme`, and `AseCalculatorAdapter`.

### 4. Streaming Trajectory Analytics & OPV Device Physics (`dynamol analyze`, `dynamol transport`)
- **Bounded-Memory Streaming `analyze`**: Chunked `.xtc` / `.dmtj` reader (`162.5 MiB` peak RSS on 210-frame 84k-atom trajectories) exporting Origin-ready CSVs for RDF, Z-density profiles, orientation tensors, interfacial fractions, and free-volume ratio.
- **Multiscale OPV Transport**: 3D voxel Domain Purity, D/A interface `S/V`, $\pi$-$\pi$ Z-percolation, **VOTCA-XTP Thole polarizable environment ($P^\pm$)**, **Chebyshev KPM Transient Localization Theory (`KPM-TLT`)** $\mu_{\text{TLT}}(T)$ & optical conductivity $\sigma_1(\hbar\omega)$, multi-image $2R_0$ $\kappa^2$ Förster exciton $L_D$, **3D bipolar Time-of-Flight (ToF) kMC**, **Onsager–Braun IQE**, and closed-loop `CalChem` QC transfer-integral coupling.

---

## Scientific Validation Summary

DynaMol separates **unit tests** from **three-tier deterministic scientific adjudication** (`L1` Calculus + `L2` GROMACS 2026.3 Cross-Engine + `L3` Statistical Ensembles). Full tolerances, benchmark tables, and reproduction commands are in [**`docs/VALIDATION.md`**](docs/VALIDATION.md).

| Verification Domain | Reference Ground Truth | Measured Result |
| :--- | :--- | :--- |
| Dual-backend single-point parity (`dynamol-cpu` vs $O(N^2)$ `dynamol-oracle`) | Independent 27-image brute-force `f64` oracle (`S2_TRICLINIC_256`) | Max force diff **`4.66e-15 kJ/(mol·nm)`** (`< 1e-12` gate) |
| Analytical forces & affine box-strain virials (SPME, CMAP, MetaD, ML/MM) | High-order central finite differences (`h = 1e-6..1e-5 nm`) | Relative error **`6.39e-12` – `4.29e-8`** across all terms |
| Cross-engine molecular energy, force & virial parity (1-4 Ewald, soft-core FEP) | **GROMACS 2026.3 double precision (`gmx_d`)** | `ΔE = 5.16e-10 kJ/mol` (1-4 Ewald); **`< 6.4e-7 kJ/mol`** (FEP/TI) |
| Free-energy estimators (`dynamol wham` & `dynamol mbar`) | **`gmx_d wham`** & **`gmx_d bar`** | WHAM `RMSE = 0.0054 kJ/mol`; BAR **`7.45e-7 kJ/mol`** |
| Moving-system PME-ML/MM NVE conservation & $\Delta t^2$ convergence | Symplectic 2nd-order scaling (`dt`, `dt/2`, `dt/4`) | Convergence **`5.82× / 4.51×`**; `\|ΔP\| = 4.44e-14 amu·nm/ps` (CUDA `f64`) |
| 100k LJ & 83,930-atom `PM6:NFA-A:NFA-B` OPV GPU throughput (RTX 5060 Ti) | GROMACS 2026.3 CUDA (`sm_120`) | **`241 ns/day`** (+18–21.5% on 100k LJ); **`145.70 ns/day`** (4 fs HMR OPV) |
| `v1.18.0` OPV conjugated-core slab E2E ([`verify_v1_18_opv_e2e.py`](verification/verify_v1_18_opv_e2e.py)) | RTX 5060 Ti `sm_120` (core-only, `1.0 ps` evap) | `rel_du = 2.00e-15`; `165.42 ns/day` (`77.5%` D2H skip); `max \|Δq\| = 6.66e-16 e`; `Parry2dLut` Stage 4 **`4.89 s`** (**`28×`** faster) |
| `v1.19.0` FMO-vs-DFT & L3 Bulk Liquids ([`verify_fmo_vs_dft.py`](verification/verify_fmo_vs_dft.py), [`verify_l3_bulk_liquids.py`](verification/verify_l3_bulk_liquids.py)) | **ORCA 6.1.1 B3LYP/def2-SVP** & **GROMACS 2026.3 CUDA** | Ethene/Thiophene FMO **`R = 0.9999 / 0.9977`** (exact `1.60 Å` thiophene node); TIP3P **`0.18%`** & `CHCl3` **`1.26%`** NPT density parity |
| `v1.20.0` Full-Atom Explicit-Alkyl PM6:Y6:CHCl₃ Kit ([`examples/opv_pm6_y6_fullatom/`](examples/opv_pm6_y6_fullatom/), [`run_opv_fullatom_benchmark.py`](verification/run_opv_fullatom_benchmark.py)) | RTX 5060 Ti `sm_120` (`3,512` explicit atoms, GROMACS `index.ndx`) | Evap **`176.8 ns/day`** (`80` CHCl₃ removed, `max \|Δq\| = 6.1e-16 e`); 2D anneal **`103.7 ns/day`** (`ΔLz = 0.0`); `--ndx` FMO TLT+kMC **`6.68 s`** (`μ_h/μ_e = 1.67`) |

---

## Quick Start

### Option 1: GitHub Releases Portable Bundle (No Rust / Python / Node.js Required)

Download the prebuilt archive for your OS from [GitHub Releases (Latest)](https://github.com/yangdw2024/DynaMol/releases/latest) and extract:

| Platform | Archive | Executable |
| :--- | :--- | :--- |
| **Windows (x64 · CUDA 12 GPU)** | `dynamol-windows-x86_64-cuda.zip` | `dynamol.exe --version` *(bundled `cudart`/`cufft` DLLs)* |
| **Windows (x64 · Multi-Core CPU)** | `dynamol-windows-x86_64-cpu.zip` | `dynamol.exe --version` |
| **Linux (x64 · CUDA 12 GPU)** | `dynamol-linux-x86_64-cuda.tar.gz` | `./dynamol --version` *(self-contained `$ORIGIN/lib` CUDA libs)* |
| **Linux (x64 · Multi-Core CPU)** | `dynamol-linux-x86_64-cpu.tar.gz` | `./dynamol --version` |
| **macOS (Apple Silicon)** | `dynamol-macos-arm64-cpu.tar.gz` | `./dynamol --version` |
| **macOS (Intel)** | `dynamol-macos-x86_64-cpu.tar.gz` | `./dynamol --version` |

Every release includes `SHA256SUMS.txt` and self-contained `examples/` inputs. `npx` and `pip` launchers automatically detect NVIDIA GPUs (`DYNAMOL_VARIANT=auto|cuda|cpu` or `DYNAMOL_ACCEL`) and cleanly fall back to the multi-core CPU build if host GPU drivers are absent.

### Option 2: npm / npx (Zero-Setup Auto-Verified CLI)

```bash
npx @yangdw2024/dynamol --version
npx @yangdw2024/dynamol --help
```

Automatically downloads, verifies (`SHA-256` against `SHA256SUMS.txt`), and caches the native prebuilt binary for your OS.

### Option 3: PyPI (CLI Launcher + High-Level Python OPV & ML/MM SDK)

```bash
pip install -U dynamol
dynamol --version
```

```python
from dynamol import Simulation, EvaporationProtocol, OPVTransportPipeline

sim = Simulation("examples/opv_pm6_y6_fullatom/wet_film.gro", "examples/opv_pm6_y6_fullatom/system.top", device="auto", fast=True)
stages = sim.evaporate(EvaporationProtocol(evap_z_nm=5.6, evap_template="CF", evap_steps=1500, anneal_steps=600))
report = OPVTransportPipeline(stages["evap"].top_out, ndx="examples/opv_pm6_y6_fullatom/index.ndx", donor_group="Donor", acceptor_group="Acceptor").run(stages["anneal"].traj_out)
print(report.summary())
```

Or run zero-install in your browser on a free NVIDIA T4 GPU: **[Open in Google Colab](https://colab.research.google.com/github/yangdw2024/DynaMol/blob/main/notebooks/DynaMol_OPV_Quickstart_Colab.ipynb)** (see [`docs/JOSS_CHECKLIST.md`](docs/JOSS_CHECKLIST.md) for full JOSS reproducibility readiness).

*(On PEP 668 externally-managed Python environments such as Debian 12 / Ubuntu 24.04 / Homebrew macOS, use `pipx install dynamol` or `uv tool install dynamol`.)*

### Option 4: Build from Source (Custom Architectures or Local Development)

```bash
# CPU-only release build & test
cargo test --release --workspace --exclude dynamol-cuda --locked
cargo build --release -p dynamol-cli --locked

# Full NVIDIA CUDA GPU build (auto-detects local GPU sm_* or DYNAMOL_CUDA_ARCH=sm_89)
cargo build --release -p dynamol-cli --features cuda --locked
```

---

## Runnable 60-Second Examples (Self-Contained in `examples/`)

Every command below runs out-of-the-box from a fresh clone or extracted release archive:

```bash
# 1. Single-point triclinic force-switched Lennard-Jones evaluation (energy, forces & virial)
dynamol point cpu examples/dimer.lj

# 2. Full-force-field charged molecular MD (SPME +DispCorr + V-rescale + .xtc trajectory)
dynamol run --device cpu \
  --gro examples/quickstart/frame.gro \
  --top examples/quickstart/system.top \
  --mdp examples/quickstart/md.mdp \
  --steps 50 --stride 10 \
  --traj-out .cache/tmp/quick.xtc \
  --checkpoint-out .cache/tmp/quick.cpt

# 3. Streaming trajectory analysis -> Origin/CSV tables
dynamol analyze .cache/tmp/quick.xtc \
  --top examples/quickstart/system.top \
  --z-bins 15 --rdf-rmax 1.0 --rdf-bins 40 \
  --csv-dir .cache/tmp/quick_csv

# 4. Temperature Replica Exchange (T-REMD, 3 replicas, multi-threaded)
dynamol remd --mode tremd --device cpu \
  --gro examples/quickstart/frame.gro \
  --top examples/quickstart/system.top \
  --temps 300,330,360 --steps 50 --exchange-every 10 --threads 3

# 5. Portable OPV Ecosystem Bundle Verification & Execution (MolForge / GROMACS-Studio -> DynaMol)
# dynamol inspect-bundle ./opv_bundle
# dynamol run-bundle ./opv_bundle --device cuda --fast --analyze --transport

# 5. Production GPU-resident 2D thin-film OPV evaporation template (requires --features cuda)
# dynamol run --device cuda --fast --gro film.gro --top system.top \
#   --cutoff 1.2 --lj-modifier shift --spme-grid 32,32,64 --3dc --ewald-zfac 3.0 \
#   --z-walls --lincs --hmr 3.0 --dt 0.004 --temp 300 --pressure 1.0 --semiisotropic \
#   --evap-z 4.8 --evap-template CF --steps 50000 --stride 500 --traj-out evap.xtc
```

---

## Common Errors & Troubleshooting

| Symptom | Cause & Solution |
| :--- | :--- |
| `--device cuda` reports `requires building with --features cuda` | Prebuilt GitHub Release / `pip` / `npx` binaries ship the portable `f64` CPU engine (no CUDA runtime dependency). Compile locally with `cargo build --release -p dynamol-cli --features cuda` and set `DYNAMOL_BIN` or `PATH`. |
| Building CUDA for a different GPU cluster node (e.g., A100 / H100 / RTX 4090) | Set `DYNAMOL_CUDA_ARCH=sm_80` (or comma-separated `sm_80,sm_89,sm_90`) before `cargo build --release --features cuda`. |
| `pip install dynamol` fails with `externally-managed-environment` (PEP 668) | Use `npx @yangdw2024/dynamol`, `pipx install dynamol`, or `uv tool install dynamol`. |
| `WARNING: non-zero classical charges remain inside ML subset` under `--external-force-pme` | Classical point charges inside the ML region would double-count electrostatics against PME-polarized MLIPs. Pass `--mlmm-zero-subset-charges` (or `--mlmm-strict-charges` if pre-zeroed). |
| `--3dc` or `--z-walls` rejects a tilted triclinic box | 2D slab geometry requires the $\mathbf{c}$ box vector perpendicular to XY (`cx = cy = 0`; hexagonal XY tilt `bx != 0` is supported). |
| macOS blocks `./dynamol` with Gatekeeper warning | Clear the quarantine attribute once: `xattr -d com.apple.quarantine ./dynamol`. |

---

## Ecosystem Boundaries

- **DynaMol** (this repo): Native Rust + CUDA classical MD, free-energy, hybrid ML/MM, and OPV thin-film evaporation/transport engine.
- [**GROMACS-Studio**](https://github.com/yangdw2024/GROMACS-Studio) / [**GROMACS-GUI**](https://github.com/yangdw2024/GROMACS-GUI): Desktop Tauri/PyQt5 orchestration, `dynamol.run_bundle.v1` packager, and live `dynamol.telemetry.v1` / `.xvg` workbench.
- [**CalChem**](https://github.com/yangdw2024/CalChem): Native Rust/CUDA quantum chemistry solver (connects to `DynaMolEngine.import_qc_couplings` for $V_{ij}$ transfer integrals).
- [**MolForge**](https://github.com/yangdw2024/MolForge): AI-native 2D/3D molecular preparation and workflow workbench.
- [**MolNova**](https://github.com/yangdw2024/MolNova): Native `wgpu` 3D molecular and `.gro` / `.pdb` / `.xtc` trajectory visualizer.
- [**WaveCraft**](https://github.com/yangdw2024/WaveCraft): Multiwfn 3.8 wavefunction, ESP, and weak-interaction analysis workbench.

## Module Boundaries & Known Limitations

- **Core (Primary Focus)**: Classical GROMACS-compatible force fields, 3D SPME + `3dc` + Z-walls, GPU-resident CUDA Graph integration, non-equilibrium solvent evaporation, `REMD`/`REST2`/`HREX`/`REUS` → `MBAR`/`WHAM`, 1D/2D `WT-MetaD`, and streaming `.xtc`/`.dmtj` morphology analytics.
- **Extended (Active Research Interface)**: `SHM ABI v3` / `ONNX C-ABI` hybrid ML/MM adapters and `KPM-TLT` / bipolar ToF kMC OPV device efficiency estimators.
- **Current Scope Boundaries**:
  1. **Single-GPU Resident Domain**: `dynamol-cuda` targets single-GPU resident execution (tested up to 158k atoms on 16 GB VRAM) and multi-stream replica parallelism; multi-node MPI domain decomposition is not yet implemented.
  2. **2D Slab Box Geometry**: Full 3D reduced triclinic cells (`|bx|<=0.5ax`, `|cx|<=0.5ax`, `|cy|<=0.5by`) work everywhere, whereas `--3dc` and `--z-walls` require `cx = cy = 0` and disallow `--anisotropic`.
  3. **Force-Field Coverage**: Polarizable classical Drude particles and tabulated user spline potentials are not yet implemented (sub-molecular Thole polarization is provided for post-MD energetic disorder analysis).

## Citation, Clean-Room Policy & Governance

- **Clean-Room Compliance**: DynaMol contains zero copied or translated source lines from GROMACS (`LGPL-2.1`) or LAMMPS (`GPL-2.0`); all kernels and solvers are independently derived from published literature and [`PHYSICS_SPEC.md`](PHYSICS_SPEC.md) (see [`docs/THIRD_PARTY_ATTRIBUTION.md`](docs/THIRD_PARTY_ATTRIBUTION.md)).
- **Scientific Governance**: [`PHYSICS_SPEC.md`](PHYSICS_SPEC.md) · [`ACCEPTANCE_CRITERIA.md`](ACCEPTANCE_CRITERIA.md) · [`FAILURE_LEDGER.md`](FAILURE_LEDGER.md) (`OPEN = 0`) · [`docs/VALIDATION.md`](docs/VALIDATION.md)
- **Trust & Policies**: [MIT License](LICENSE) · [Citation (`CITATION.cff`)](CITATION.cff) · [Security Policy](SECURITY.md) · [Contributing](CONTRIBUTING.md) · [Code of Conduct](CODE_OF_CONDUCT.md) · [Changelog](CHANGELOG.md)

## Name & Registry Disambiguation

**DynaMol (`yangdw2024/DynaMol`)** is an open-source Rust + CUDA molecular dynamics, polarizable ML/MM, and multiscale OPV device-physics engine distributed via PyPI (`dynamol`) and npm (`@yangdw2024/dynamol`). It is wholly independent of the discontinued 2005 C++/Qt chemoinformatics desktop toolkit of the same name and unrelated music/commercial trademarks.
