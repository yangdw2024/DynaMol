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

English | [简体中文](README_ZH.md) | [**Live OPV Sandbox & Command Builder (No Install)**](https://yangdw2024.github.io/DynaMol/demo.html) | [**User Manual (中文详细说明书)**](https://yangdw2024.github.io/DynaMol/manual.html) | [Step-by-Step Tutorial](docs/TUTORIAL.md) | [Scientific Validation](docs/VALIDATION.md)

</div>

---

**DynaMol** is an MIT-licensed, clean-room molecular dynamics (MD) engine written from first principles in **Rust + CUDA**. Built to ingest native GROMACS topologies (`.gro` / `.top` / `.itp` / `.mdp` / `.ndx` / `.xtc`) directly without `.tpr` compilation or Python glue, DynaMol pairs a strict double-precision (`f64`) dual-reference CPU core (`dynamol-cpu` + independent $O(N^2)$ `dynamol-oracle`) with a **GPU-resident CUDA Graph engine** (`dynamol-cuda`) featuring live non-equilibrium solvent evaporation (`--evap-z`), replica-exchange free energy (`T-REMD` / `REST2` / `HREX` / `REUS` → `MBAR` / `WHAM`), bidirectional PME-coupled **ML/MM**, and closed-loop **organic photovoltaic (OPV)** morphology-to-device transport (`FMO Slater–Koster` + `KPM-TLT` + 3D bipolar ToF kMC).

> **Zero-Threshold First Run (Works in Any Empty Folder)**: After installing via `pip`, `npx`, Homebrew, or extracting a Release bundle (double-click **`DynaMol_QuickStart.bat`** on Windows), run **`dynamol doctor`** (CPU/CUDA diagnostics & built-in `f64` force-field self-test) → **`dynamol demo`** (5-second zero-file MD + CSV analytics run) → **`dynamol init my_md`** (scaffolds editable `.gro` / `.top` / `.mdp` starter files). Every subcommand supports `--help` (`dynamol run --help`, `dynamol analyze --help`, `dynamol transport --help`).
>
> **Scientific Disambiguation**: **DynaMol** (`yangdw2024/DynaMol`) is a clean-room Rust + CUDA molecular dynamics and organic photovoltaic transport engine, unrelated to legacy C++ chemoinformatics descriptor libraries or music artists of the same name. See [`paper/paper.md`](paper/paper.md) for our methodological manuscript.

## Visual Showcase

| Full-Atom Binary `PM6:Y6` vs. Ternary `PM6:Y6:L8-BO` + MLJ (`v2.0.0` · 600 DPI) | L3 Bulk Liquids, ORCA DFT FMO & CUDA `HREX -> MBAR` (`v2.0.0` · 600 DPI) |
| :---: | :---: |
| ![DynaMol v2.0.0 Binary vs Ternary OPV Benchmark](docs/images/v2_0_0_binary_vs_ternary_opv.png) | ![DynaMol v2.0.0 L3 Bulk Liquids, FMO & HREX-MBAR](docs/images/v2_0_0_l3_liquids_fmo_calibration.png) |

| Full-Atom Explicit-Alkyl PM6:Y6:CHCl₃ OPV Benchmark (`v1.20` · 600 DPI `ecofig.style.v1`) | PME-ML/MM Guardrails, Polystate CUDA Graphs & OPV IQE (`v1.16`) |
| :---: | :---: |
| ![DynaMol v1.20 Full-Atom OPV Benchmark](docs/images/v1_20_0_fullatom_opv_benchmark.png) | ![DynaMol v1.16 Verification](docs/images/v1_16_0_pme_guard_polystate_opv.png) |

---

## 30-Second Quick Start

### Option 1: GitHub Releases Portable Bundle (No Rust / Python / Node.js / CUDA Toolkit Required)

Download the prebuilt archive for your OS from [GitHub Releases (Latest)](https://github.com/yangdw2024/DynaMol/releases/latest) and extract:

| Platform | Archive | Quick Launch |
| :--- | :--- | :--- |
| **Windows (x64 · CUDA 12 GPU)** | `dynamol-windows-x86_64-cuda.zip` | Double-click **`DynaMol_QuickStart.bat`** or run `.\dynamol.exe doctor` *(bundled `cudart`/`cufft` DLLs)* |
| **Windows (x64 · Multi-Core CPU)** | `dynamol-windows-x86_64-cpu.zip` | Double-click **`DynaMol_QuickStart.bat`** or run `.\dynamol.exe doctor` |
| **Linux (x64 · CUDA 12 GPU)** | `dynamol-linux-x86_64-cuda.tar.gz` | `./start_dynamol.sh` or `./dynamol doctor` *(self-contained `$ORIGIN/lib` CUDA libs)* |
| **Linux (x64 · Multi-Core CPU)** | `dynamol-linux-x86_64-cpu.tar.gz` | `./start_dynamol.sh` or `./dynamol doctor` |
| **macOS (Apple Silicon / Intel)** | `dynamol-macos-<arm64\|x86_64>-cpu.tar.gz` | `./start_dynamol.sh` or `./dynamol doctor` |

Every release includes `SHA256SUMS.txt`, offline documentation (`docs/manual.html`, `docs/TUTORIAL.md`), and self-contained `examples/`.

### Option 2: PyPI (Auto-GPU CLI Launcher + 5-Line Python OPV & ML/MM SDK)

```bash
pip install -U dynamol
# On PEP 668 externally-managed environments (Debian 12 / Ubuntu 24.04 / Homebrew macOS):
# pipx install dynamol   or   uv tool install dynamol

dynamol doctor
dynamol demo
```

```python
from dynamol import Simulation, EvaporationProtocol, OPVTransportPipeline

sim = Simulation("examples/opv_pm6_y6_fullatom/wet_film.gro", "examples/opv_pm6_y6_fullatom/system.top", device="auto", fast=True)
stages = sim.evaporate(EvaporationProtocol(evap_z_nm=5.6, evap_template="CF", evap_steps=1500, anneal_steps=600))
report = OPVTransportPipeline(stages["evap"].top_out, ndx="examples/opv_pm6_y6_fullatom/index.ndx", donor_group="Donor", acceptor_group="Acceptor").run(stages["anneal"].traj_out)
print(report.summary())
```

### Option 3: npm / `npx` (Zero-Setup Auto-GPU & SHA-256 Verified CLI)

```bash
npx @yangdw2024/dynamol doctor
npx @yangdw2024/dynamol demo
```

`npx` and `pip` launchers automatically probe for NVIDIA GPUs (`DYNAMOL_VARIANT=auto|cuda|cpu` or `DYNAMOL_ACCEL`), verify `SHA-256` against `SHA256SUMS.txt`, and fall back cleanly to the multi-core CPU binary when host GPU drivers are absent.

### Option 4: Homebrew & Zero-Install Browser Experiences

```bash
brew install --formula https://github.com/yangdw2024/DynaMol/releases/latest/download/dynamol.rb
dynamol doctor
```

Or try in your browser without installing anything:
- **[Live OPV Thin-Film Sandbox & Command Builder (`demo.html`)](https://yangdw2024.github.io/DynaMol/demo.html)**
- **[Google Colab Free NVIDIA T4 GPU Notebook](https://colab.research.google.com/github/yangdw2024/DynaMol/blob/main/notebooks/DynaMol_OPV_Quickstart_Colab.ipynb)**

### Option 5: Build from Source (Custom Cluster Architectures or Development)

```bash
# CPU-only release build & test
cargo test --release --workspace --exclude dynamol-cuda --locked
cargo build --release -p dynamol-cli --locked

# Full NVIDIA CUDA GPU build (auto-detects local GPU sm_80..sm_120 or DYNAMOL_CUDA_ARCH)
cargo build --release -p dynamol-cli --features cuda --locked
```

---

## Runnable 60-Second Walkthrough (Works from Any Empty Folder)

```bash
# 1. Diagnose CPU/CUDA runtime & run built-in f64 triclinic force-field self-test
dynamol doctor

# 2. Zero-file end-to-end MD + streaming CSV analytics demo (writes ./dynamol_demo_output/)
dynamol demo

# 3. Scaffold editable GROMACS starter files (.gro / .top / .mdp) into ./my_first_md/
dynamol init my_first_md

# 4. Run full-force-field charged molecular MD (auto-selects CUDA GPU if available, else multi-core CPU)
dynamol run --device auto \
  --gro my_first_md/frame.gro \
  --top my_first_md/system.top \
  --mdp my_first_md/md.mdp \
  --steps 100 --stride 10 \
  --traj-out my_first_md/out/quick.xtc \
  --checkpoint-out my_first_md/out/quick.cpt

# 5. Streaming trajectory analysis -> Origin/Excel CSVs + multi-frame PDB export for MolNova/VMD
dynamol analyze my_first_md/out/quick.xtc --top my_first_md/system.top --csv-dir my_first_md/out/csv
dynamol export my_first_md/out/quick.xtc --out my_first_md/out/vis --format pdb --gro my_first_md/frame.gro --top my_first_md/system.top

# 6. Multi-threaded Temperature Replica Exchange (T-REMD, 3 replicas)
dynamol remd --mode tremd --device cpu \
  --gro my_first_md/frame.gro --top my_first_md/system.top \
  --temps 300,330,360 --steps 50 --exchange-every 10 --threads 3
```

---

## Architecture & Module Guide (4 Core Pillars)

### 1. Universal GROMACS Force Fields & 2D Thin-Film Physics (`dynamol-core`, `dynamol-cpu`, `dynamol-oracle`)
- **Non-bonded & Long-Range Electrostatics**: Full reduced triclinic PBC, combination rules `1/2/3`, `[ nonbond_params ]` pairwise overrides, `plain` / `shift` / `force-switch` modifiers, analytical `DispCorr = EnerPres`, 1-4 scaling (`[ pairs ]` / `[ pairtypes ]`), and 4th-order B-spline **3D SPME** (`ewald-rtol` aligned with GROMACS 2026.3).
- **Bonded, Constraints & Ensembles**: Harmonic bonds, harmonic & Urey–Bradley angles, proper / Ryckaert–Bellemans / improper / multi-term (`funct = 9`) dihedrals, **CHARMM `[ cmap ]` bicubic splines**, **`[ virtual_sites2/3/4 ]`**, **`[ position_restraints ]`**, **LINCS** + analytical **SETTLE**, **4 fs HMR**, **V-rescale** thermostat, and **C-rescale** barostats (`isotropic`, `XY semi-isotropic`, 2D slab-safe **`--anisotropic-xy`**, `Z-only NPzT`, and full 3×3 `anisotropic`).
- **2D Thin-Film & Live Solvent Evaporation**: **Yeh–Berkowitz `3dc`** slab dipole correction, dual **9-3 Z-walls**, and **transactional whole-molecule absorption-zone evaporation** (`--evap-z`, `--evap-template`) with multi-segment topology tracking and checksummed atomic checkpoints.

### 2. GPU-Resident CUDA Graph Engine (`dynamol-cuda`, `--features cuda`)
- **Zero-Sync Resident Loop**: 8×8 checkerboard spatial cluster tiling, **CUDA Graph burst capture/replay** (`GraphStepParams` in pinned host memory), `cuFFT` SPME, register-star + CSR-coupled GPU LINCS, GPU SETTLE, GPU V-rescale/C-rescale, and double-buffered async `.xtc` / `.dmtj` trajectory streaming.
- **Multi-Architecture Auto-Detection**: `build.rs` automatically detects local NVIDIA GPU compute capability (`sm_80` A100, `sm_86` RTX 30xx, `sm_89` RTX 40xx/L40S, `sm_90` H100, `sm_120` RTX 50xx) or honors `DYNAMOL_CUDA_ARCH`, and auto-locates MSVC `cl.exe` via `vswhere` on Windows.

### 3. Enhanced Sampling, Alchemical Free Energy & Hybrid ML/MM (`dynamol-cli`, `packaging/pypi`)
- **Replica Exchange & Free Energy**: Multi-threaded CPU and non-blocking multi-stream CUDA **`dynamol remd`** (`tremd`, `rest2`, alchemical `hrex`, umbrella `reus`) with polystate GPU CUDA Graph slots, bit-exact checkpoint resume, trajectory demuxing (`--demux-out`), **1D & 2D Well-Tempered Metadynamics** (`--metad`), **`dynamol wham`**, and **`dynamol mbar`** (`MBAR` / `BAR` / `TI` + overlap matrix $O_{ij}$).
- **Bidirectional PME-Coupled ML/MM**: Shared-memory IPC (`SHM ABI v3`) and **in-process zero-dependency ONNX Runtime C-ABI (`--external-force-onnx`)** with GPU environment cutoff gathering (`95.3%` D2H reduction), `--mlmm-zero-subset-charges` / `--mlmm-strict-charges` double-counting guards, reciprocal ML $\leftrightarrow$ MM backreaction forces & cross-virials, `TorchMLIPAdapter`, `OnnxMLIPAdapter`, `SubtractiveONIOMAdapter`, `LinkAtomScheme`, and `AseCalculatorAdapter`.

### 4. Streaming Trajectory Analytics & OPV Device Physics (`dynamol analyze`, `dynamol transport`)
- **Bounded-Memory Streaming `analyze`**: Chunked `.xtc` / `.dmtj` reader (`162.5 MiB` peak RSS on 210-frame 84k-atom trajectories) exporting Origin-ready CSVs for RDF, Z-density profiles, orientation tensors, interfacial fractions, and free-volume ratio.
- **Multiscale OPV Transport**: 3D voxel Domain Purity, D/A interface `S/V`, $\pi$-$\pi$ Z-percolation, **frontier-orbital nodal-phase `FmoSlaterKoster` couplings**, **sub-molecular Thole polarizable environment ($P^\pm$)**, mode-specific quantum-classical **Chebyshev KPM Transient Localization Theory (`KPM-TLT`)** $\mu_{\text{TLT}}(T)$ & optical conductivity $\sigma_1(\hbar\omega)$, `Parry2dLut` mirror-electrode **3D bipolar Time-of-Flight (ToF) kMC**, **Onsager–Braun IQE**, and closed-loop `CalChem` QC transfer-integral coupling.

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
| `v2.0.0` Binary vs. Ternary OPV, MLJ & CUDA `HREX -> MBAR` ([`run_opv_binary_vs_ternary_benchmark.py`](verification/run_opv_binary_vs_ternary_benchmark.py), [`verify_l3_bulk_liquids.py`](verification/verify_l3_bulk_liquids.py)) | RTX 5060 Ti `sm_120` & **GROMACS 2026.3 CUDA** | TIP3P **`0.90%`** / CHCl₃ **`2.34%`** NPT parity; CUDA `HREX -> MBAR` CH₄ `ΔG_hyd =` **`+10.71 ± 0.85 kJ/mol`** (`24.98 s`, `0` overlap warnings); Bin/Ter `3,512`-at MLJ TLT+kMC **`6.75 s / 5.07 s`** (`make-ndx` `[FL-010]` fixed) |

---

## Common Errors & Troubleshooting

| Symptom | Cause & 10-Second Fix |
| :--- | :--- |
| Double-clicking `dynamol.exe` on Windows flashes and closes | `dynamol` is a CLI engine. Double-click **`DynaMol_QuickStart.bat`** in the extracted folder, or open PowerShell/Terminal and run `dynamol doctor`. |
| Running in an empty folder after `pip` / `npx` install — where are the input files? | Run **`dynamol demo`** (zero-file self-contained MD + CSV demo) or **`dynamol init my_md`** to scaffold editable `.gro` / `.top` / `.mdp` templates into your folder. |
| Unsure whether CUDA GPU acceleration is active | Official `-cuda` Release bundles and `pip` / `npx` launchers ship with CUDA 12 GPU support out of the box. Run **`dynamol doctor`** to inspect detected GPUs, or pass `--device auto`. |
| Slab headspace (`Lz`) collapses during barostatted annealing | Default 3D isotropic barostatting scales Z against zero-pressure vacuum; pass **`--anisotropic-xy`** or **`--semiisotropic`** (relaxes XY film area while locking exact `Lz`). |
| `pip install dynamol` fails with `externally-managed-environment` (PEP 668) | Use `pipx install dynamol`, `uv tool install dynamol`, or `npx @yangdw2024/dynamol`. |
| `WARNING: non-zero classical charges remain inside ML subset` under `--external-force-pme` | Classical point charges inside the ML region would double-count electrostatics against PME-polarized MLIPs. Pass `--mlmm-zero-subset-charges` (or `--mlmm-strict-charges` if pre-zeroed). |
| macOS blocks `./dynamol` with Gatekeeper warning | Clear the quarantine attribute once: `xattr -d com.apple.quarantine ./dynamol`. |

---

## Ecosystem Boundaries

- **DynaMol** (this repo): Native Rust + CUDA classical MD, free-energy, hybrid ML/MM, and OPV thin-film evaporation/transport engine.
- [**GROMACS-Studio**](https://github.com/yangdw2024/GROMACS-Studio) / [**GROMACS-GUI**](https://github.com/yangdw2024/GROMACS-GUI): Desktop Tauri/PyQt5 orchestration, `dynamol.run_bundle.v1` packager, and live `dynamol.telemetry.v1` / `.xvg` workbench.
- [**CalChem**](https://github.com/yangdw2024/CalChem): Native Rust/CUDA quantum chemistry solver (connects to `dynamol transport --qc-couplings` for first-principles $J_{ij}$ transfer integrals).
- [**MolForge**](https://github.com/yangdw2024/MolForge): AI-native 2D/3D molecular preparation and workflow workbench.
- [**MolNova**](https://github.com/yangdw2024/MolNova): Native `wgpu` 3D molecular and `.gro` / `.pdb` / `.xtc` 600 DPI trajectory visualizer.
- [**WaveCraft**](https://github.com/yangdw2024/WaveCraft): Multiwfn 3.8 / 2026.12 wavefunction, ESP, atomic charge, and weak-interaction analysis workbench.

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
