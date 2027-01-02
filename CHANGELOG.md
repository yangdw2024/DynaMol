# Changelog

All notable changes to **DynaMol** are documented in this file.

## [2.0.2] - 2027-01-02

Consolidated patch release shipping all `v2.0.1` fixes (whose GitHub Release was skipped due to a transient `macos-15-intel` DNS failure in `Set up Rust`) plus 17 follow-up reliability, CPU annealing parity, fail-closed CLI hardening, modularization, and E2E regression-testing commits.

### Added
- **Linear `--temp-end` Annealing Parity on CPU (`dynamol-cpu`, `dynamol-cli`)**: Added full linear temperature annealing support and fail-closed validation on the CPU integrator (`91c5f67`).
- **Comprehensive End-to-End CLI Regression Coverage**: Added E2E suites covering all 4 `remd` modes (`T-REMD`, `HREX`, `REST2`, `REUS -> WHAM`), `doctor`/`init`/`demo`, `analyze`/`transport`, `mbar`/`wham`, `export`, `convert`/`rerun`, `bonded-point` diagnostics, evaporation-stage chaining & partial resume, nested `#include` staging, and `load_from_checkpoint_with_options`.

### Fixed
- **`bonded-point` Urey–Bradley Panic (`crates/dynamol-cli`)**: Prevented panic on topologies containing Urey–Bradley terms (`90d0ff5`).
- **Workflow Staging, `--resume` & Export Robustness**: Reload thermo sidecars on `--resume`, recursively stage nested `#include`s and rewrite `--final-top-out` includes, support `.gro`-only metadata and reject zero stride in `export`, auto-create nested output directories in `convert`/`rerun`, and harden fail-closed parameter guards across `doctor`/`init`/`demo`/`remd`/`analyze`/`transport`/`mbar`/`wham`.

### Changed & Governance
- **Modularized `ecosystem.rs`**: Split `crates/dynamol-cli/src/ecosystem.rs` into `bundle`, `telemetry`, and `outputs` submodules (`699265a`).
- **Cross-Ecosystem Version Parity**: Enforced version parity checks across governance drift checks and unit suites (`28154be`), and resolved clippy `type_complexity` warnings (`d6ce7c1`).

## [2.0.1] - 2026-12-31 (superseded by 2.0.2; macOS runner DNS failure during release)

Patch release resolving three CLI and documentation ergonomics defects and concluding the v2.0.x self-evolving governance cycle.

### Fixed
- **Cross-directory `--top-out` `#include` resolution (`crates/dynamol-cli/src/run/cuda.rs`)**: `write_updated_top` now rewrites relative `#include "..."` directives relative to the output topology directory when the referenced `.itp` does not already exist alongside `--top-out`, preventing `dynamol inspect` file-not-found errors.
- **`dynamol resume --checkpoint-in` without `--gro` (`crates/dynamol-io/src/lib.rs`, `crates/dynamol-cli/src/run/mod.rs`)**: Added `load_from_checkpoint_with_options` so resuming from a verified checkpoint (including post-evaporation checkpoints with `surviving_mol_ids`) no longer requires passing `--gro`.
- **Narrow-viewport parameter grid wrapping (`docs/demo.html`)**: Applied `minmax(0, 1fr)` grid tracks, `min-width: 0` container guards, full-width inputs/selects, and a `@media (max-width: 640px)` single-column fallback so the right parameter column wraps cleanly.

### Governance
- Modularized `crates/dynamol-cli/src/analyze/mod.rs` (`1,092` -> `959` lines) by extracting `analyze/frame.rs`.
- Added `docs/CUDA_SPLIT_PLAN.md` (read-only interface/split blueprint), synced `FAILURE_LEDGER.md` quick index (`FL-008`-`FL-010`), and enforced index parity in `verification/check_governance_drift.py`.

## [2.0.0] - 2026-12-29

Major scientific milestone adding **Marcus–Levich–Jortner (MLJ) interfacial $\text{CT} \to \text{S}_0$ recombination**, **DFT-calibrated FMO transfer-integral scaling**, **Python `ReplicaExchangeWorkflow` & `FreeEnergyReport` SDK**, **Binary `PM6:Y6` vs. Ternary `PM6:Y6:L8-BO` full-atom OPV benchmarks**, **native CUDA `HREX -> MBAR` hydration free-energy validation**, and two critical correctness fixes discovered via real-GPU end-to-end verification (`[FL-009]` and `[FL-010]`).

### Added
- **Marcus–Levich–Jortner (MLJ) Interfacial Recombination & DFT FMO Scaling (`crates/dynamol-transport`, `crates/dynamol-cli/src/analyze.rs`)**:
  - Replaced constant interfacial recombination with energy-gap-law MLJ kinetics (`marcus_levich_jortner_recomb_s_inv`, $\hbar\omega = 0.18\text{ eV}$, $S = 1.0$) configurable via `--bipolar-rec-lambda`, `--bipolar-rec-dg`, and `--bipolar-rec-j` (retaining `--bipolar-k-rec0` as an explicit legacy override).
  - Added `--fmo-scale-hole` and `--fmo-scale-elec` calibration multipliers to align `FmoSlaterKoster` magnitudes with first-principles DFT benchmarks.
- **High-Level Python `ReplicaExchangeWorkflow` & `FreeEnergyReport` (`packaging/pypi/src/dynamol/workflows.py`, `__init__.py`)**:
  - Added declarative multi-replica enhanced sampling (`tremd`, `rest2`, `hrex`, `reus`) with automated `dynamol mbar` free-energy estimation and explicit hydration sign-convention documentation (`ΔG_hyd = -total_dg_kj_mol`).
- **600 DPI `v2.0.0` Publication Verification Suites (`verification/run_opv_binary_vs_ternary_benchmark.py`, `verify_l3_bulk_liquids.py`)**:
  - Added side-by-side full-atom Binary `PM6:Y6:CHCl3` vs. Ternary `PM6:Y6:L8-BO:CHCl3` (`3,512` atoms each) evaporation + 2D annealing + `make-ndx` + MLJ transport benchmark (`docs/images/v2_0_0_binary_vs_ternary_opv.{png,svg}`).
  - Extended Tier L3 bulk-liquid suite with `--lj-modifier shift` parity vs. GROMACS 2026.3 CUDA (`TIP3P` `0.90%`, `CHCl3` `2.34%`), TIP3P all-atom RDF, ORCA 6.1.1 DFT slip-scan summary, and native CUDA `HREX -> MBAR` CH₄ hydration (`+10.71 ± 0.85 kJ/mol`, `42.5%` acceptance, `0` overlap warnings, `24.98 s`; `docs/images/v2_0_0_l3_liquids_fmo_calibration.{png,svg}`).

### Fixed
- **`[FL-009]` CUDA `HREX` Cross-State `u_nk` Energy-Only Guard (`crates/dynamol-cuda/src/{resident_spme_alchem.cuh,resident_m3.cu}`)**:
  - Added `energy_only` mode (`do_step == 0`) to `k_res_alchemical_direct_f64` and `k_res_alchemical_pert_fast_f64` so ghost-atom overlaps during cross-state `u_nk` evaluation compute exact finite `f64` potential energies without tripping the integration force-magnitude safety guard (`kForceGuard = 1e9`), while keeping `NaN`/`Inf` checks, overlap guards, and full integration-step guards 100% active.
- **`[FL-010]` `dynamol make-ndx` Off-by-One Double Shift (`crates/dynamol-cli/src/convert.rs`)**:
  - Fixed `run_make_ndx` to pass 0-based indices (`0..n`, `idx0`) into `dynamol_io::ndx::IndexFile` (which adds `+1` on serialization), eliminating the `2..=N+1` shift bug and adding permanent unit test `make_ndx_writes_exact_1_based_indices_without_off_by_one`.

## [1.22.0] - 2026-12-28

Native `.pdb` structure I/O, standalone `dynamol convert` & `dynamol make-ndx` tools, modular `external_force` decomposition, zero-warning PEP 639 / Cargo hygiene, and JOSS + Zenodo + crates.io CI packaging fortresses.

### Added
- **Native PDB Reader/Writer & Extended XYZ Exporter (`crates/dynamol-io/src/pdb.rs`, `gro.rs`)**:
  - Added full orthorhombic and skewed triclinic `CRYST1` <-> `dynamol_core::Cell` lattice conversion, element inference, padded bounding boxes for non-periodic PDB inputs, and `dynamol_io::gro::write_gro`.
- **Standalone `dynamol convert` & `dynamol make-ndx` CLI Commands (`crates/dynamol-cli/src/convert.rs`)**:
  - `dynamol convert <in.gro|pdb> <out.gro|pdb|xyz>` converts structures directly for MolNova, VMD, Packmol, and ASE with zero external dependencies.
  - `dynamol make-ndx --gro <frame.gro|pdb> --out <index.ndx> [--group Name=RES1,RES2]` generates GROMACS `.ndx` index groups (`[ System ]`, `[ Heavy ]`, `[ Hydrogens ]`, per-residue groups, and custom combinations) without requiring external `gmx make_ndx`.
- **Python SDK Helpers (`packaging/pypi/src/dynamol/workflows.py`, `__init__.py`)**:
  - Exported `doctor()`, `convert_structure()`, and `make_ndx()` directly from `dynamol`.
- **JOSS / Zenodo & Crates.io Packaging CI Fortress (`.zenodo.json`, `.github/workflows/ci.yml`)**:
  - Added root `.zenodo.json` archival metadata (`Dewu Yang`, ORCID `0009-0006-6247-4924`), automated `paper/paper.md` ↔ `paper/paper.bib` citation & DOI validation, and `cargo package --list -p dynamol-cli` verification in CI.

### Changed & Fixed
- **Modularized `external_force` (`crates/dynamol-core/src/external_force/{mod,onnx,shm}.rs`)**: Split the 3,248-line monolith into 3 focused modules (`1,302` / `1,249` / `697` lines), keeping every production source file well below the 3,500-line engineering cap.
- **Zero-Warning Packaging Hygiene**: Removed unused `serde` dependency in `crates/dynamol-sampling/Cargo.toml`, migrated `packaging/pypi/pyproject.toml` to PEP 639 (`license = "MIT"`, `license-files = ["LICENSE"]`), synced `docs/FAILURE_LEDGER.md` (`FL-000`–`FL-008`), and embedded starter templates inside `crates/dynamol-cli/assets/onboarding/` so `cargo install dynamol-cli` compiles cleanly standalone.

## [1.21.0] - 2026-12-28

Zero-threshold onboarding, interactive WaveCraft-grade web manual/sandbox, Python SDK & Windows UTF-8 hardening, and Release-first registry gating.

### Added
- **Zero-Threshold Offline CLI Onboarding (`crates/dynamol-cli/src/onboarding.rs`, `DynaMol_QuickStart.bat`, `start_dynamol.sh`)**:
  - Added `dynamol doctor` (`--self-test`), `dynamol demo`, and `dynamol init <dir> [--kit quickstart|opv-fullatom]` with embedded topologies so new users can diagnose CPU/CUDA, run a 5-second MD + CSV demo, and scaffold editable jobs from any empty folder without external files.
  - Added double-click-safe Windows (`DynaMol_QuickStart.bat`) and Unix (`start_dynamol.sh`) release launchers.
- **Interactive Web Documentation Suite (`docs/manual.html`, `docs/demo.html`, `docs/TUTORIAL.md`, `docs/index.html`)**:
  - Added a searchable 12-chapter Chinese user manual (`docs/manual.html`, also bundled in every release archive) and a zero-install 2D OPV thin-film evaporation interactive sandbox & CLI/Python command builder (`docs/demo.html`).
- **Conda-Forge & Homebrew Packaging Recipes (`packaging/conda-forge/recipe.yaml`, `packaging/homebrew/dynamol.rb`, `scripts/sync_distro_recipes.py`)**:
  - Added CEP-13 `rattler-build` conda-forge recipe and auto-stamped Homebrew formula verified in CI.

### Fixed
- **Complete CLI Usability (`crates/dynamol-cli/src/*.rs`)**:
  - Fixed `--help` (`exit 0`) across all 23 CLI subcommands, added native `--device auto` GPU-with-CPU-fallback routing in the CLI, and auto-created missing parent directories for nested output paths.
- **High-Level Python SDK & Chinese Windows (`cp936`) Resilience (`packaging/pypi/src/dynamol/workflows.py`, `sdk.py`)**:
  - Added default `work_dir` (`./dynamol_run`), automatic relative `.itp`/`ff/` mirroring for self-contained post-evaporation topologies, `Simulation.evaporate()`, `StageResults` aliases, `TransportReport.summary()`, and explicit UTF-8 subprocess decoding (`encoding="utf-8", errors="replace"`).
- **Release Gate & CUDA `sm_120` Coverage (`.github/workflows/release.yml`, `ci.yml`)**:
  - Gated `publish-npm` and `publish-pypi` on `publish-release` (`needs: publish-release`) to prevent orphaned registry releases, pinned `macos-15-intel` for deterministic macOS universal/Intel builds, and added Blackwell `sm_120` to `DYNAMOL_CUDA_ARCH`.
- **Documentation & Author Metadata Alignment (`README*.md`, `examples/workflow_*.json`, `CITATION.cff`, `paper/paper.md`)**:
  - Replaced placeholder paths in example workflow JSONs with working bundled kits, aligned prebuilt CUDA 12 documentation across all READMEs, and unified author metadata (`Dewu Yang`, ORCID `0009-0006-6247-4924`).

## [1.20.0] - 2026-12-28

Phase 2 usability, full-atom OPV reproducibility, and JOSS submission-readiness release adding **native GROMACS `.ndx` index group support**, a **self-contained full-atom explicit-alkyl-side-chain PM6:Y6 + CHCl₃ benchmark kit (`3,512` atoms)**, a **high-level Python workflow SDK (`Simulation`, `EvaporationProtocol`, `OPVTransportPipeline`)**, an **8-repository ecosystem E2E contract gate**, and a **3-minute free-T4 Google Colab notebook**.

### Added
- **GROMACS `.ndx` Index Group Support (`crates/dynamol-io/src/ndx.rs`, `crates/dynamol-cli/src/analyze.rs`)**:
  - Added full GROMACS `[ GroupName ]` `.ndx` parser/writer with 1-based bounds validation and residue-template resolution.
  - Wired `--ndx`, `--donor-group`, `--acceptor-group`, `--include-dir` / `-I`, and `--define` into `dynamol analyze` and `dynamol transport`.
- **Full-Atom Explicit-Alkyl-Side-Chain PM6:Y6 + CHCl₃ OPV Benchmark Kit (`examples/opv_pm6_y6_fullatom/`, `verification/run_opv_fullatom_benchmark.py`)**:
  - Self-contained MIT-licensed `3,512`-atom wet slab (`24` 54-atom PM6-alkyl + `24` 59-atom Y6-alkyl with explicit-H branched `sp3` 2-ethylbutyl side chains + `160` OPLS-AA CHCl₃ + `index.ndx`), verified on RTX 5060 Ti CUDA: evaporation **`176.75 ns/day`** (`80` CHCl₃ removed across `14` topology updates, `max |Δq| = 6.11e-16 e`), 2D `--anisotropic-xy` annealing **`103.68 ns/day`** (`ΔLz = 0.000 nm`), and `--ndx` FMO `KPM-TLT` + bipolar ToF kMC **`6.68 s`** (`μ_TLT,z(h+) = 7.81e-2`, `μ_TLT,z(e-) = 4.42e-2 cm²/Vs`, `μ_h/μ_e = 1.67`), exporting a 600 DPI `ecofig.style.v1` figure (`docs/images/v1_20_0_fullatom_opv_benchmark.png` + `.svg`) and `molnova.scene.v1`.
- **High-Level Python Workflow SDK & Ecosystem E2E Verifier (`packaging/pypi/src/dynamol/workflows.py`, `verification/verify_ecosystem_e2e_contracts.py`, `.github/workflows/ci.yml`)**:
  - Added object-oriented `Simulation`, `SimulationResult`, `EvaporationProtocol`, `OPVTransportPipeline`, `TransportReport`, `read_telemetry_jsonl`, `telemetry_to_dataframe`, and lazy `to_ase_atoms()`.
  - Added CI-enforced end-to-end verification of `dynamol.run_bundle.v1`, `molforge.provenance.v1`, `dynamol.telemetry.v1`, `molnova.scene.v1`, `ecofig.style.v1`, and the high-level Python SDK.
- **Google Colab Free T4 GPU Notebook & JOSS Pre-Flight Readiness (`notebooks/DynaMol_OPV_Quickstart_Colab.ipynb`, `docs/JOSS_CHECKLIST.md`, `paper/paper.md`)**:
  - Added one-click 3-minute zero-install Google Colab notebook + `Open in Colab` badges across `README.md`, `README_ZH.md`, and `docs/index.html`, plus full JOSS submission checklist and updated `paper/paper.md`.

## [1.19.0] - 2026-12-28

Phase 1 scientific credibility and transport-performance release delivering **28–34× faster 2D Parry/Ewald conducting-electrode bipolar kMC (`Parry2dLut`)**, **ORCA 6.1.1 B3LYP/def2-SVP first-principles FMO calibration (`[FL-008]`)**, **explicit `sp3` alkyl side-chain exclusion in Hückel FMO**, and **Tier L3 bulk-liquid NPT thermodynamic parity against GROMACS 2026.3 (TIP3P water & OPLS-AA CHCl3)**.

### Added
- **3D Periodic Parry/Ewald Lookup Table & Single-Pass Bipolar kMC (`crates/dynamol-transport/src/electrostatics_2d.rs`, `bipolar_kmc.rs`, `analyze.rs`)**:
  - Added `Parry2dLut` combining a parallel `rayon`-built 3D periodic reciprocal/outer-shell LUT with exact analytical 3×3 short-range real-space evaluation (`< 1.0e-4 eV` across orthogonal, rectangular, and skewed triclinic cells) and replaced double-pass KMC rate loops with single-pass `partition_point` binary search, cutting full Stage 4 OPV transport runtime from **`136.83 s` to `4.89 s`** (`28×` CUDA / `34×` CPU; electrode-image overhead cut **`869×`** from `+121.7 s` to `+0.14 s`).
  - Exposed `--bipolar-k-rec0` in CLI and `MorphologyConfig` so interfacial recombination attempt frequencies can be calibrated externally.
- **First-Principles DFT FMO Calibration Gate (`verification/src/bin/fmo_probe.rs`, `verification/verify_fmo_vs_dft.py`, `verification/fixtures/dft_dimer_j_ref.json`, `.github/workflows/ci.yml`)**:
  - Benchmarked `FmoSlaterKoster` against real **ORCA 6.1.1 B3LYP/def2-SVP ESD** lateral slip scans (`dz = 3.50 Å`) for ethene (`R = 0.9999` HOMO, `R = 0.9420` LUMO) and thiophene (`R = 0.9977` LUMO, exact `1.60 Å` $a_2$ HOMO nodal zero) and wired `verify_fmo_vs_dft.py` permanently into GitHub Actions CI.
- **Tier L3 Bulk Liquid NPT Benchmark vs. GROMACS 2026.3 (`verification/verify_l3_bulk_liquids.py`)**:
  - Verified NPT equilibrium densities at `300 K / 1 bar` side-by-side against GROMACS 2026.3 CUDA on RTX 5060 Ti: **TIP3P water** `986.14` vs `984.40 kg/m³` (**`0.177%`**, `623.97 ns/day`) and **OPLS-AA chloroform** `1430.16` vs `1412.40 kg/m³` (**`1.257%`**, `342.25 ns/day`).

### Fixed
- **`[FL-008]` Thiophene Hückel $h_S$ Orbital Inversion & Explicit `sp3` Alkyl Side-Chain Filtering (`crates/dynamol-transport/src/fmo_coupling.rs`)**:
  - Corrected 2-$\pi$-electron donor sulfur/selenium Coulomb parameters from `h_S = 0.45 / h_Se = 0.35` to Streitwieser values `h_S = 1.15 / h_Se = 1.05`, resolving thiophene $b_1/a_2$ HOMO inversion and restoring exact DFT nodal zero placement (`1.60 Å`).
  - Added explicit bonded-hydrogen degree counting (`tot_deg >= 4`) to exclude aliphatic `sp3` side chains (`-CH2-`, `-CH3`, branched `-CH-`) from the conjugated $\pi$-backbone while preserving terminal `=CH2` `sp2` carbons and hydrogen-free fragments.
- **macOS Release Runner Reliability (`.github/workflows/release.yml`)**: Retained `macos-latest` (ARM64) across CI and release workflows after confirming `macos-14` retirement on GitHub Actions.

## [1.18.1] - 2026-12-27

CI stability, self-contained Linux CUDA runtime packaging, launcher fallback hardening, and documentation scope alignment patch release.

### Fixed
- **macOS CI Stability (`.github/workflows/ci.yml`)**: Added workflow `concurrency` cancellation, explicit `timeout-minutes: 45`, `CARGO_INCREMENTAL=0`, and non-release `cargo clippy` in the cross-OS matrix (retaining `--release` on `cargo test` and `cargo build`) to eliminate macOS runner cancellations.
- **Self-Contained Linux CUDA Prebuilt Bundle (`.github/workflows/release.yml`)**: Bundled `libcudart.so.12` and `libcufft.so.11` into `lib/` with `patchelf --set-rpath '$ORIGIN:$ORIGIN/lib'` and enforced true clean-room smoke tests with `LD_LIBRARY_PATH`, `CUDA_PATH`, and `CUDA_HOME` stripped so Linux GPU users do not need a host CUDA Toolkit installed.
- **Python & npm Launcher Fallback Hygiene (`packaging/pypi/src/dynamol/cli.py`, `npm/index.js`)**: Unified `DYNAMOL_VARIANT` and `DYNAMOL_ACCEL` environment overrides, added clear stderr fallback diagnostics, and cleaned up partial `lib/` / `*.dll` files if a CUDA runtime probe fails before falling back to the multi-core CPU binary.
- **Honest Multi-GPU DD Scope & Manifest Sync (`dd.rs`, `dd_multi_gpu.rs`, `paper/paper.md`, `README*.md`, `crates.io`)**: Explicitly scoped `dynamol-core::dd` / `dd_multi_gpu` as experimental single-point 1D Z-slab partitioning primitives (not yet integrated into the resident GPU integrator), documented prebuilt `-cuda` archives in Quick Start, anonymized remaining benchmark labels, and synced all 8 crates across `crates.io`, PyPI, npm, and GitHub Releases at `v1.18.1`.

## [1.18.0] - 2026-12-26

Major architectural, physical-credibility, and distribution hardening release closing five core engineering and theoretical gaps across **OPV Transport Physics (`dynamol-transport`)**, **GROMACS Preprocessor & Force-Field Compatibility (`dynamol-io`)**, **Multi-Core + AVX2 SIMD CPU & Prebuilt Multi-OS CUDA Distribution**, **Modular Workspace Library Decoupling & Cloud CUDA CI Gates**, and **Spatial Domain Decomposition + Methodological Publication Readiness (`paper/paper.md`)**.

### Added
- **Reviewer-Grade OPV Transport Physics (`crates/dynamol-transport`)**:
  - **Frontier-Orbital Phase-Aware Electronic Couplings (`fmo_coupling.rs`, `--coupling-model fmo`)**: Constructs heteroatom-parameterized conjugated Hückel `HOMO` (donor holes) and `LUMO` (acceptor electrons) eigenstates with local atomic $2p_z$ lobe axes to evaluate all-atom Slater–Koster $2p_\pi / 2p_\sigma$ intermolecular overlaps, capturing lateral $\pi$-slip nodal cancellation and sign inversion (`--coupling-json` DFT tables retain top override priority).
  - **2D XY-Periodic & Conducting-Electrode Image-Charge Bipolar kMC (`electrostatics_2d.rs`, `--electrode-images`, `--langevin-zeta`)**: Replaces simple real-space Coulomb truncation with 2D XY periodic Ewald-damped lattice shells + Helmholtz mirror-image series enforcing Dirichlet equipotential boundaries at $z = 0$ and $z = L_z$, adds single-carrier self-image barrier lowering, and removes the 32-pair bipolar carrier cap.
  - **Mode-Specific Quantum Polaron Renormalization in `KPM-TLT` (`kpm_tlt.rs`, `--mode-specific-tlt`)**: Partitions $J_{\text{Peierls}}(\omega)$ at $\hbar\omega_{\text{cut}} = 2 k_B T$, applying quantum Holstein–Peierls polaron band-narrowing $\exp(-g_{\text{hf}}^2)$ to high-frequency intramolecular stretches.
- **Full GROMACS `.top`/`.itp` Preprocessor & Force-Field Search (`crates/dynamol-io/src/top.rs`, `mdp.rs`)**:
  - Implemented `#define NAME [VAL]` (including parameter token expansion), `#undef`, nested `#ifdef`, `#ifndef`, `#else`, and `#endif`, wired to `.mdp` `define = -DPOSRES ...`, CLI `--define`, `--include-dir` / `-I`, and `$GMXLIB` / `$DYNAMOL_INCLUDE_PATH` standard force-field library lookup.
- **Multi-Core `rayon` + `x86_64` AVX2 SIMD CPU Kernel & Zero-Compile Prebuilt CUDA Distribution (`crates/dynamol-cpu/src/simd_lj.rs`, `.github/workflows/release.yml`, `npm/index.js`, `cli.py`)**:
  - Added IEEE-754 unfused 256-bit `f64x4` AVX2 (`__m256d`) pair evaluation and deterministic `rayon` multi-core parallelism (`--threads`) in `dynamol-cpu`, preserving `< 1e-13` `dynamol-oracle` parity.
  - Added prebuilt `dynamol-linux-x86_64-cuda.tar.gz` and `dynamol-windows-x86_64-cuda.zip` targets plus automated idempotent `publish-npm` and `publish-pypi` jobs in `release.yml`; `npx` and `pip` launchers now auto-detect NVIDIA GPUs, verify host CUDA runtime loading, and seamlessly fall back to the multi-core CPU binary.
- **Modular Library Extraction, Split CUDA Subsystems & Cloud CUDA CI Gate (`dynamol-sampling`, `dynamol-transport`, `dynamol-cuda`, `.github/workflows/ci.yml`)**:
  - Extracted `dynamol-sampling` (`wham`, `mbar`) and `dynamol-transport` out of `dynamol-cli`, split the 9,194-line `resident_m3.cu` into 5 focused `< 2,400`-line modules (`resident_cluster_nb.cuh`, `resident_spme_alchem.cuh`, `resident_bonded_constraints.cuh`, `resident_mlmm_ffi.cuh`), and added `cuda-compile-gate` (`cargo clippy` + `cargo build --features cuda` with NVCC `-Werror`) to `ci.yml`.
- **2D Slab In-Plane XY Shear (`--anisotropic-xy`), Multi-GPU Device Selection (`--gpu-id`), 1D Z-Slab Spatial Domain Decomposition (`dynamol-core::dd`) & JOSS/JCTC Method Paper (`paper/paper.md`, `paper/paper.bib`)**.

## [1.17.0] - 2026-12-26

Backward-compatible minor feature release delivering **OPV Ecosystem `dynamol.run_bundle.v1` Native Execution (`dynamol inspect-bundle` & `dynamol run-bundle`)**, **Live Streaming `dynamol.telemetry.v1` JSONL & GROMACS-Compatible `.xvg` Thermodynamic Suites (`--telemetry-jsonl`, `--xvg-out`)**, **600 DPI Journal `molnova.scene.v1` Export (`--molnova-scene`) & `ecofig.style.v1` Batch Publication Plotter (`pub_plot_style.py`)**, and **CPU `f64` Adaptive Steepest-Descent Pre-Minimization (`--minimize-steps`, `--no-barostat`)** verified end-to-end across `MolForge v0.12.0 → DynaMol v1.17.0 → GROMACS-Studio v0.4.0`.

### Added
- **`dynamol.run_bundle.v1` Native CLI & Zero-Path-Leak Security (`crates/dynamol-cli/src/ecosystem.rs`, `workflow.rs`, `main.rs`)**:
  - Added `dynamol inspect-bundle <bundle_dir>` and `dynamol run-bundle <bundle_dir> [--device cpu|cuda] [--fast] [--max-stage-steps <N>] [--stride <M>] [--analyze] [--transport]`, natively supporting both `MolForge v0.12.0` (`dynamol.workflow.v1`, `sha256_chain`, `molforge.provenance.v1`) and `GROMACS-Studio v0.4.0` bundle schemas.
  - Enforced strict relative-only bundle path & `#include "itp/..."` portability validation (rejecting Windows drive letters, UNC roots, leading `/`, and `..` parent traversal) alongside cryptographic SHA-256 chain verification of `.mdp`, `.itp`, and `provenance.json` artifacts prior to MD execution.
- **Live Streaming `dynamol.telemetry.v1`, `.xvg` Curves & `molnova.scene.v1` (`crates/dynamol-cli/src/ecosystem.rs`, `run.rs`, `workflow.rs`, `remd.rs`)**:
  - Added `--telemetry-jsonl <path>` (`--telemetry-append`, `--telemetry-stage`) across `run`, `resume`, `workflow`, `remd`, and `run-bundle`, flushing line-buffered `dynamol.telemetry.v1` records (`step`, `time_ps`, `pot_kj`, `kin_kj`, `tot_kj`, `temp_k`, `pressure_bar`, `density_kg_m3`, `box_nm`, `ns_per_day`, `vram_mib`, `evap_count`, `fmax_kj_mol_nm`, `finished`) 1:1 compatible with `GROMACS-Studio v0.4.0` live dashboard streaming.
  - Added `--xvg-out <dir>` exporting 8 standard `@TYPE xy` `.xvg` thermodynamic curves (`potential.xvg`, `kinetic.xvg`, `total_energy.xvg`, `temperature.xvg`, `pressure.xvg`, `volume.xvg`, `density.xvg`, `energy_summary.xvg`) and `--molnova-scene <out.json>` generating 600 DPI Okabe-Ito colorblind-safe `molnova.scene.v1` scenes (Donor licorice + Acceptor glossy CPK + translucent solvent + Tachyon AO lighting).
- **CPU `f64` Steepest-Descent Pre-Minimization & `ecofig.style.v1` Suite (`crates/dynamol-cli/src/run.rs`, `verification/pub_plot_style.py`)**:
  - Added constraint-aware (`LINCS` + `SETTLE` + `VSite`) adaptive `f64` steepest-descent energy minimization (`cpu_steepest_descent_minimize`) on `--device cpu --minimize-steps <N>` plus `--no-barostat` stage decoupling so multi-stage `minimize -> nvt -> npt/anneal/evaporate` bundles run identically on CPU and CUDA.
  - Upgraded `verification/pub_plot_style.py` with the `cn-thesis` preset, `export_ecofig_style_v1` / `load_ecofig_style_v1` JSON contract helpers, and a CLI batch multi-panel 600 DPI (`6.50 in` full-width PNG + vector SVG) renderer for OPV `analyze` / `transport` CSV & `.xvg` directories.

## [1.16.0] - 2026-12-25

Backward-compatible minor feature release delivering **WaveCraft-Aligned Governance & 4-OS Zero-Friction Packaging (`macos-x86_64`, SHA-256 auto-fetching `npx @yangdw2024/dynamol`, multi-arch `sm_80..sm_120` CUDA auto-detection, 3-OS CI matrix, bilingual `README_ZH.md` / `VALIDATION.md` / `TUTORIAL.md`)**, **PME-ML/MM Zero-Double-Counting Guardrails & Bidirectional Polarization (`--mlmm-zero-subset-charges`, `--mlmm-strict-charges`, CPU/CUDA SPME backreaction)**, **GPU Polystate CUDA Graph Slots (`REST2` / `HREX --fast`) & Zero-Dependency In-Process ONNX C-ABI ML/MM (`--external-force-onnx`)**, and **Closed-Loop OPV KPM-TLT Optical Conductivity $\sigma(\omega)$, $\mu_{\text{TLT}}(T)$ & Onsager–Braun Device Efficiency Prediction**.

### Added
- **P0 CI Alignment & PyPI Exports (`.github/workflows/ci.yml`, `packaging/pypi/src/dynamol/__init__.py`)**:
  - Replaced hardcoded version assertions in `.github/workflows/ci.yml` with dynamic cross-checks validating `Cargo.toml`, `packaging/pypi/pyproject.toml`, `npm/package.json`, `dynamol.__version__`, and `dynamol --version` agreement, plus import verification for `EXTERNAL_FORCE_SHM_ABI_V3`, `shm_layout_offsets_v3`, `PmeElectrostaticWrapper`, `detect_ort_capi_library`, and `resolve_onnx_mlmm_backend`.
- **PME-ML/MM Double-Counting Guardrails & Bidirectional Moving Polarization (`crates/dynamol-cpu/src/spme.rs`, `engine.rs`, `crates/dynamol-cuda/src/resident_m3.cu`, `crates/dynamol-cli/src/run.rs`)**:
  - Added `--mlmm-zero-subset-charges` and `--mlmm-strict-charges` (plus explicit `WARNING` telemetry when non-zero classical charges remain inside an ML subset under `--external-force-pme`), automatically zeroing subset classical charges during CPU/CUDA setup and recomputing `e_self`.
  - Added bidirectional ML $\leftrightarrow$ MM reciprocal backreaction (`evaluate_spme_ml_backreaction` on CPU, `dynamol_cuda_resident_apply_pme_ml_backreaction` on GPU) with exact ML $\leftrightarrow$ MM reciprocal cross-virials (`k_res_spme_kspace_ml_z` / `k_res_spme_kspace_ml_r2c`), finite-difference validated to `2.57e-9`, plus moving-system ML+MM NVE 2nd-order convergence (`5.82x` / `4.51x`) and momentum conservation (`|ΔP| CPU = 8.29e-14`, `CUDA f64 = 4.44e-14 amu·nm/ps`) under `--spme-zero-net-force`.
- **GPU Polystate CUDA Graph Slots & In-Process ONNX C-ABI (`crates/dynamol-cuda/src/resident_m3.cu`, `resident.rs`, `crates/dynamol-cli/src/remd.rs`, `crates/dynamol-core/src/external_force.rs`, `mlmm.py`)**:
  - Added pre-allocated device parameter slots (`rest2_states` / `alchemical_states`) and `active_state_id` CUDA Graph cache keying in `resident_m3.cu`, eliminating `clear_graph_cache` and H2D parameter re-uploads on high-frequency GPU REST2/HREX swaps (`10,261` vs `8,655 step/s`, `48` captures / `1,600` launches on 100 rounds at `--exchange-every 20`; HREX `935 step/s` with `18` captures / `800` launches).
  - Upgraded `DynamicLibExternalForce` to support ABI v1–v3 and added zero-hardcoding `OnnxCAbiExternalForce` (`--external-force-onnx`, dynamically resolving `OrtApi` v14 via `ORT_DYLIB_PATH` / `DYNAMOL_ONNXRUNTIME_LIB` / `PATH`, with graceful SHM v2/v3 fallback via `resolve_onnx_mlmm_backend`). Measured **`1.50x` MD throughput speedup** (`1,882.5` vs `1,258.1 step/s`) over Python SHM v3 on an 800-step 4,002-atom CUDA water box.
- **OPV KPM-TLT $\sigma(\omega)$, $\mu_{\text{TLT}}(T)$ & Onsager–Braun Device Efficiency (`crates/dynamol-cli/src/morphology.rs`, `analyze.rs`, `sdk.py`)**:
  - Added analytical Lorentzian Chebyshev moments (with Jackson damping for non-oscillating positivity) for Kubo–Greenwood optical conductivity $\sigma_1(\hbar\omega)$ (`peierls_conductivity.csv`) and multi-temperature TLT sweeps `--tlt-temps` (`tlt_temperature_dependence.csv`).
  - Integrated `domain_purity`, interface `S/V`, percolation, $\mu_h/\mu_e$, $L_D$, and `onsager_braun_dissociation` (`--ct-sep-nm`) into `opv_device_efficiency` + `opv_device_report.csv`, verified on $M_c \ge 2500$ blends (`Ordered NFA IQE = 0.7623 > Disordered BHJ IQE = 0.0000`, `docs/images/v1_16_0_pme_guard_polystate_opv.png`).

### Fixed
- **Independent Audit Closures (`external_force.rs`, `resident_m3.cu`, `resident.rs`, `engine.rs`, `alchemical.rs`, `run.rs`, `morphology.rs`, `analyze.rs`, `mlmm.py`, `ci.yml`)**:
  - Added strict `GetTensorShapeElementCount` (`OrtApi` slot `64`), non-finite guards (`Virial`, `EnvForces`, `MlCharges`), JSON escape decoding in `OnnxForceConfig`, extended element mass inference + config file merging in `run.rs`, and explicit error on SHM ABI mismatch in `resolve_onnx_mlmm_backend`.
  - Cleared CUDA Graph caches in `register_rest2_state` / `set_pair_matrix`, validated pair matrix lengths in `resident.rs`, added GPU ML $\leftrightarrow$ MM reciprocal cross-virial accumulation and step-0 unconditional backreaction virial, restricted `--spme-zero-net-force` cleanly to SPME forces (preserving walls/restraints, including CPU alchemical mode and proper vsite redistribution order), removed the silent `1e-4` floor in `onsager_braun_dissociation`, damped small-$\gamma$ KPM moments, validated CLI arguments in `analyze.rs`, and tightened the CI path regex.

## [1.15.0] - 2026-12-15

Backward-compatible minor feature release delivering **Linear-Scaling KPM-TLT Quantum Transport & `--vib-spectrum`**, **GPU-Native REST2 & HREX `--fast` CUDA Graph Acceleration**, **`--fast` ML/MM Synergy + PME-ML/MM (SHM ABI v3)**, and full closure of all v1.14.0 independent audit LOW residuals.

### Added
- **Linear-Scaling KPM-TLT & Peierls Vibrational Spectrum (`crates/dynamol-cli/src/morphology.rs`, `analyze.rs`, `main.rs`, `sdk.py`)**:
  - Replaced truncated Lanczos for connected components exceeding `--tlt-kpm-threshold` (default `1200`) with a Chebyshev Kernel Polynomial Method (`KPM` + Jackson damping kernel + Hutchinson Rademacher stochastic trace) Kubo-TLT solver ($O(N_{\text{Cheb}} \cdot |E|)$) with DOS $g(E)$ export (`--tlt-kpm-order`, `--tlt-kpm-vectors`). Verified `< 2%` relative error vs `symmetric_eigen_exact` and linear scaling up to $M_c \ge 2500$.
  - Added `--vib-spectrum` to extract the Peierls coupling spectral density $J_{\text{Peierls}}(\omega)$ (`peierls_spectrum.csv`) and unclamp physical $\tau_{\text{vib}}$ when trajectory $\Delta t < 0.05\text{ ps}$.
- **GPU-Native REST2 & HREX `--fast` CUDA Graph (`crates/dynamol-cuda/src/resident_m3.cu`, `resident.rs`, `remd.rs`, `sdk.py`)**:
  - Added `--mode rest2 --solute-group <spec> --temps t0,t1,...` (CPU & CUDA multi-stream `f64`/`--fast`) with exact REST2 Hamiltonian scaling ($\lambda_m = T_0/T_m$ for solute-solute, $\sqrt{\lambda_m}$ for solute-solvent, solvent/thermostat at $T_0$, zero velocity rescaling).
  - Enabled `--mode hrex --fast` on GPU using `f64` Beutler soft-core perturbed pairs + `8x8` FP32 unperturbed pairs + dual-grid `CUFFT_R2C/C2R` SPME (`|ΔG_fast - ΔG_f64| = 0.0257 kJ/mol` via `dynamol mbar`, **`3.00x`** speedup).
- **`--fast` ML/MM Synergy & PME-ML/MM SHM ABI v3 (`crates/dynamol-core/src/external_force.rs`, `dynamol-cpu/src/spme.rs`, `engine.rs`, `resident_m3.cu`, `resident.rs`, `run.rs`, `mlmm.py`, `sdk.py`)**:
  - Lifted the `external_forces.is_empty()` guard on `--fast` in `run.rs` (`add_subset_forces` + `integrate_f64` fast-mode support), achieving **`4.07x`** throughput speedup on a 2,187-atom ML/MM water box (`1.90s -> 0.47s` for 100 steps).
  - Upgraded SHM ABI to v3 (`--external-force-pme`, backward compatible with v1/v2) to sample long-range SPME reciprocal potential $\phi_{\text{MM}}(\mathbf{r}_i)$ and electric field $\mathbf{E}_{\text{MM}}(\mathbf{r}_i)$ at subset atoms, paired with `PmeElectrostaticWrapper` (`mlmm.py`, central FD relative error `4.286e-08`, monotonic NVE convergence).

### Fixed
- **v1.14.0 Independent Audit LOW Residuals (`resident_m3.cu`, `resident.rs`, `ensemble.rs`, `engine.rs`, `run.rs`, `mlmm.py`)**:
  - Upgraded `k_res_umbrella_impl` intra-group unwrapping to full 3D `mic_vec(cell, pos_i - pos_ref)` (`|ΔE| = 0.00e+00 kJ/mol` CPU vs CUDA on tilted triclinic boxes).
  - Added `k_res_vsite_redistribute` before `k_res_steep_step` in `dynamol_cuda_resident_minimize_step` when `n_vsites > 0`.
  - Extended `Checkpoint` to schema v2 (`topology_version`, `segment_counts`, `surviving_mol_ids`) for topology-aware `--evap-z` + `--checkpoint-in` resume, and eliminated the triple kernel launch in `gather_env_atoms` expansion (`dynamol_cuda_resident_read_gathered_env`).
  - Added opt-in `include_rf_self_energy: bool = False` Born/Onsager self-energy correction in `mlmm.py` (`err = 7.11e-15`).

## [1.14.0] - 2026-12-15

Backward-compatible minor feature release delivering **Non-Blocking Multi-Stream CUDA REMD & REUS (`dynamol wham`)**, **GPU-Native Environment Cutoff Sphere ML/MM (Zero Full-Box D2H Copy) + $C^1$-Smooth Onsager Reaction-Field**, **Peierls Off-Diagonal Dynamic Disorder & Transient Localization Theory (TLT)**, and closure of all v1.13.0 independent audit residuals.

### Added
- **Non-Blocking Multi-Stream CUDA REMD & REUS (`crates/dynamol-cuda/src/resident_m3.cu`, `resident.rs`, `remd.rs`, `wham.rs`, `sdk.py`)**:
  - Migrated all `f64` kernels, cuFFT (`h->stream_nb`), setup transfers, and memory copies onto per-engine `cudaStreamNonBlocking`, eliminating global `cudaDeviceSynchronize()` cross-stream bottlenecks. Achieved **`4.61x`** (`f64`: `201.3 -> 927.4 step/s`) and **`2.10x`** (`--fast` CUDA Graph: `4498.4 -> 9439.2 step/s`) throughput speedup on 8 replicas.
  - Added `--mode reus --umbrella-centers z0,z1,... --umbrella-k <k> [--umbrella-group <spec>] [--umbrella-ref <spec>]` plus `--fast` and `--nstcouple`, with exact Metropolis bias-center swaps and direct `pmf_win_*.csv` + `windows.json` export into `dynamol wham` (`temperature_k` auto-parsed when `--temp` is omitted). Verified exact analytical double-well PMF recovery and 6-window water-vapor slab REUS (`CPU` `3` round-trips, `CUDA f64` `3` round-trips, `CUDA --fast` `2` round-trips).
- **GPU-Native Environment Cutoff Sphere ML/MM & Onsager Reaction-Field (`resident_m3.cu`, `resident.rs`, `run.rs`, `mlmm.py`)**:
  - Added `gather_env_atoms_gpu` (`k_mark_subset_mask` + `k_gather_env_atoms` with exact 27-image triclinic MIC and strict `0 <= idx < n_atoms` device/host bounds guards), eliminating per-step full-box `get_state()` D2H transfers (`99/2104` atoms copied on a 2,104-atom water box = **`95.3%` D2H bandwidth reduction** with **`0.00e+00`** per-atom pos/charge error).
  - Upgraded `mlmm.py` with $C^1$-smooth force-shifted Onsager Reaction-Field (`coulomb_scheme="shifted_force" | "reaction_field"`, `eps_rf`), constructor parameter validation, and covalent boundary `excluded_pairs` support (`LinkAtomScheme` cut-bond auto-exclusion): verified central FD `4.26e-08`, Newton's 3rd law `5.73e-14`, `eps_rf=1` parity `2.84e-14`, and 2,104-atom CUDA NVE $\Delta t$-convergence **`2.04x`** with `|ΔP| = 1.26e-12 amu·nm/ps`.
- **Peierls Off-Diagonal Dynamic Disorder & TLT (`crates/dynamol-cli/src/morphology.rs`, `analyze.rs`, `main.rs`, `sdk.py`)**:
  - Added `--dynamic-disorder` (`DynaMolEngine.transport(..., dynamic_disorder=True)`): tracks pair transfer integrals $J_{ij}(t)$ and site energies $E_i(t)$ across consecutive MD frames, computes Bessel-corrected $\sigma_J$, $g_{\text{Peierls}}$, $\lambda_{\text{Peierls}}$, autocorrelations $C_J(\tau), C_E(\tau)$, and $\tau_{\text{vib}}$ (with `tau_vib_clamped` and `acf_dt_ps` telemetry).
  - Solves per-frame 3D $\pi$-$\pi$ tight-binding Hamiltonians via exact BFS connected-component decomposition (`comp_n <= 1200` Householder/QL eigensolve, zero rank collapse) and evaluates $L_{\text{loc}}^2$ and $\mu_{\text{TLT}}$ across `Binary` + `BT1..BT4` (`dynamic_disorder.csv`, `docs/images/v1_14_0_multistream_reus_gpumlmm_tlt.png`).

### Fixed
- **v1.13.0 Independent Audit Residuals (`run.rs`, `remd.rs`, `dynamol-io`)**:
  - Fixed `final_momentum_amu_nm_ps` in `run.rs` to compute active COM momentum using post-evaporation `dyn_state_opt.masses` (`max|ΔP| = 1.532e-03 amu·nm/ps` vs surviving `.gro` across `40/52` atoms).
  - Added `XtcWriter::open_append` and `TrajWriter::open_append` (`dynamol-io`) plus `--demux-out` resume protection in `remd.rs`: validates binary `.xtc`/`.dmtj` frame counts via `count_trajectory_frames_strided` before appending, and writes 1:1 segmented `_rXXXXXX` trajectories + `replica_index_history_r*.csv` + `demux_segments.json` on checkpoint rollbacks without silent truncation.

## [1.13.0] - 2026-12-15

Backward-compatible minor feature release delivering **Dynamic Electrostatic Embedding ML/MM (SHM ABI v2) with Subtractive ONIOM, Link-Atom & ASE Calculator bridges**, **Production REMD Engine (multi-threaded concurrency, bit-exact atomic checkpoint resume, and continuous replica/state trajectory demux)**, **VOTCA-XTP-grade Thole-damped polarizable environment ($P^\pm$) & dynamic screened Coulomb bipolar ToF kMC**, and unconstrained Leapfrog `f64` velocity precision hardening across CPU and CUDA.

### Added
- **Dynamic Electrostatic Embedding ML/MM (SHM ABI v2), Link-Atom, Subtractive ONIOM & ASE Bridge (`dynamol-core`, `dynamol-cpu`, `dynamol-cli`, `packaging/pypi`)**:
  - Upgraded shared-memory ML/MM IPC to **SHM ABI v2** (`EXTERNAL_FORCE_SHM_ABI_V2 = 2`, 100% backward compatible with ABI v1): dynamically selects MM environment atoms within `env_cutoff_nm` (`select_env_atoms` under exact triclinic MIC), passes coordinates & partial charges per step from both CPU and CUDA, and writes back MLIP reaction forces onto MM atoms.
  - Upgraded `TorchMLIPAdapter` / `OnnxMLIPAdapter` electrostatic embedding with $C^1$-smooth shifted-force Coulomb and exact Newton's 3rd law reaction forces ($\|\sum \mathbf{F}_{\text{sub}} + \sum \mathbf{F}_{\text{env}}\| = 6.28 \times 10^{-14}$), verified on a polar solute + dynamic water box on CUDA GPU: 500-step NVE $\Delta t$-convergence **`2.01x`** (`> 1.8x`) and total momentum drift **`5.47e-14 amu·nm/ps`** (`< 1e-10`).
  - Added `LinkAtomScheme` (fixed-ratio $g$ & fixed-distance $d_0$ covalent bond cleavage projection with exact chain-rule force & torque conservation `< 4e-15`), `SubtractiveONIOMAdapter` ($E_{\text{total}} = E_{\text{MM}}(\text{full}) + E_{\text{ML}}(\text{sub+LA}) - E_{\text{MM}}(\text{sub+LA})$, central FD `< 3.6e-8` across QM + MM boundary atoms), and `AseCalculatorAdapter` (universal bridge for MACE / Orb / ANI / any ASE Calculator).
- **Production REMD Engine (`crates/dynamol-cli/src/remd.rs`, `sdk.py`)**:
  - Added `--threads <N>` concurrent replica propagation (`std::thread::scope`) for CPU (`3.27x` speedup on 4 threads with bit-exact parity vs serial) and CUDA multi-engine scheduling.
  - Added `--checkpoint-out` / `--checkpoint-in` atomic FNV-1a checksummed REMD checkpoints with exact IEEE-754 `f64::to_bits()` serialization: verified 200-step continuous == 100+100 resume **bit-for-bit identical** on CPU (identical `fnv64` checksum), `max|dr| = 3.36e-13 nm` with exact states/RNG on CUDA, and immediate rejection of corrupted checksums.
  - Added `--demux-out <dir>` and `--demux-format xtc|dmtj|both` exporting replica-continuous (`replica_k.xtc`/`.dmtj`) and state-continuous (`state_k.xtc`/`.dmtj`) trajectories alongside `replica_index.csv`.
- **VOTCA-XTP Thole Polarizable Environment ($P^\pm$) & Dynamic Screened Coulomb Bipolar ToF kMC (`crates/dynamol-cli/src/morphology.rs`, `analyze.rs`, `sdk.py`)**:
  - Added `--polarizable` (`--pol-alpha-heavy`, `--thole-a`): partitions molecules into sub-molecular polarizable segments (~15 heavy atoms/segment, 100% polarizability conservation) with anisotropic tensors, solves Thole-damped mutual induction SCF ($\lambda_3, \lambda_5$), and computes bare Clausius–Mossotti $\varepsilon_{\text{loc}}$ screening + un-divided $P^+/P^-$ stabilization + outer-shell Born continuation. Verified across `Binary` + `BT1..BT4`: $\sigma_E$ drops 34%–43% (`61.6–72.6 meV` $\to$ `35.5–48.2 meV`) with $P^+ \approx -0.28\text{ eV}$ and $P^- \approx -0.41\text{ eV}$.
  - Added `--dynamic-coulomb` in 3D bipolar ToF kMC: evaluates real-time minimum-image screened Coulomb $\Delta U_{\text{Coul}}$ from all other active holes/electrons on every hop and tracks geminate vs bimolecular recombination competition. Verified Poole–Frenkel field-dependent mobility ($\gamma = +3.32 \times 10^{-4}\text{ (cm/V)}^{1/2}$) and rising collection (`10.6% -> 24.4%`) / falling bimolecular recombination (`23.6 -> 15.0`) across $E_z \in \{10^4, 5\times10^4, 10^5, 2\times10^5\}$ V/cm (`docs/images/v1_13_0_mlmm_remd_pol_tof.png`).

### Fixed
- **v1.12.0 L3 Performance Residual (`crates/dynamol-cli/src/remd.rs`)**: Cached `u_nk` raw cross-state energies `round_u_mat[s][k]` during HREX sampling and reused them in Metropolis swap evaluation, eliminating redundant `set_alchemical` and force-field evaluations on CPU and CUDA.
- **Unconstrained Leapfrog Velocity Cancellation Fix (`crates/dynamol-cpu/src/lincs.rs`, `crates/dynamol-cuda/src/resident_m3.cu`)**: Skipped redundant `(pos - old_pos) / dt` velocity reconstruction when no LINCS/SETTLE constraints are active, eliminating $O(1/\Delta t)$ catastrophic cancellation and reducing 500-step NVE momentum drift from `~2.5e-10` to **`~5.5e-14 amu·nm/ps`** (`> 4000x` precision gain).
- **v1.13.0 Independent Audit & FL-005 Remediation**: Aligned `replica_index.csv` with pre-exchange demux frames, added bounds checks on REMD checkpoint resume, fixed negative link-atom sentinel element lookup in `TopologyElementMapper` / `SubtractiveONIOMAdapter` / `AseCalculatorAdapter`, auto-propagated `env_cutoff_nm` from `MLMMForceServer` to adapters, and resolved `FL-005` via sub-molecular Thole segmentation.

## [1.12.0] - 2026-12-14

Backward-compatible minor feature release delivering the native **Replica Exchange MD engine (`dynamol remd`: T-REMD & alchemical $\lambda$-HREX $\to$ MBAR)**, **CUDA-resident 2D Well-Tempered Metadynamics**, production **PyTorch TorchScript & ONNX Runtime MLIP-MM adapters** (`TopologyElementMapper`, `TorchMLIPAdapter`, `OnnxMLIPAdapter`) with GPU pre-minimization support, and **VOTCA-XTP physical-time ToF 3D bipolar kMC + multi-image $2R_0$ Förster search + real CalChem SCF multiscale loop**, while closing all v1.11.0 and v1.12.0 independent physics audit findings.

### Added
- **Native Replica Exchange Engine (`dynamol remd`, `crates/dynamol-cli/src/remd.rs`, `sdk.py`)**:
  - Added `dynamol remd --mode tremd --temps t0,t1,...` with strict detailed-balance odd/even alternating adjacent-pair Metropolis swaps ($\Delta = (\beta_i - \beta_j)(U_j - U_i)$) and exact $\sqrt{T_{\text{new}}/T_{\text{old}}}$ velocity rescaling on CPU and CUDA.
  - Added `dynamol remd --mode hrex --lambdas l0,l1,...` for alchemical $\lambda$-HREX ($\Delta = \beta[(U_i(x_j)+U_j(x_i))-(U_i(x_i)+U_j(x_j))]$) with real-time acceptance-rate matrix, full round-trip counting (`0 -> K-1 -> 0` / `K-1 -> 0 -> K-1`), and direct `u_nk.json` / `u_nk.csv` export into `dynamol mbar` (verified within `0.024 kJ/mol` of independent FEP$\to$MBAR on polar solute in water, and `< 0.15 kJ/mol` vs exact analytic harmonic free energy).
- **CUDA-Resident 2D Well-Tempered Metadynamics (`resident_m3.cu`, `resident.rs`, `run.rs`)**:
  - Offloaded 2D WT-MetaD to GPU via `k_res_metad2d_impl`, `dynamol_cuda_resident_set_metad2d`, `set_metad2d_hills`, and `get_metad2d_cv`, lifting the CPU-only restriction on `--cv c1,c2`.
  - Verified CPU `f64` vs CUDA `f64` parity on `--cv dist,dihedral` and `--cv z,dist`: `0.000e+00` hill & FES error, `1.819e-12 kJ/mol` initial energy difference.
- **Production MLIP / NNP-MM Adapters (`packaging/pypi/src/dynamol/mlmm.py`, `__init__.py`)**:
  - Added `TopologyElementMapper` (automatic `.gro`/`.top` element, atomic number $Z$, mass, and partial charge extraction with 6/7/8-column `[ atomtypes ]` support + exact CODATA 2018 `nm`/`kJ/mol` $\leftrightarrow$ `Å`/`eV` unit conversion).
  - Added `TorchMLIPAdapter` (PyTorch `nn.Module` / TorchScript `.pt` with exact autograd forces $-\nabla_{\mathbf{r}} E$ and symmetric affine-strain virial $\frac{1}{2}\partial E/\partial\boldsymbol{\epsilon}$, supporting `mechanical` and `electrostatic` embedding with triclinic MIC and optional `subset_charges` override) and `OnnxMLIPAdapter` (`onnxruntime` `.onnx` inference).
  - Verified deterministic Radial-Basis MLP exported to `.pt` (`force FD = 4.014e-09`, `virial FD = 2.514e-10`) and real `onnxruntime` `.onnx` (`dE = 0.000e+00`, `dF = 1.819e-12`), plus 500-step GPU-Hybrid NVE $\Delta t$-convergence (`2.06x`) and 200-step 300 K NVT stability.
- **VOTCA-XTP Physical-Time ToF 3D Bipolar kMC, Multi-Image $2R_0$ & Real CalChem Multiscale Loop (`morphology.rs`, `sdk.py`)**:
  - Upgraded exciton Förster neighbor search to multi-image periodic box traversal up to $2R_0$ with half-space self-image deduplication, eliminating PBC undercounting when $2R_0 > 0.5 L_{\min}$.
  - Added explicit Gillespie physical time $t_{\text{global}}$ (ns), Ramo–Shockley Time-of-Flight (ToF) transient photocurrent $I(t)$ exported to `bipolar_tof.csv`, exact carrier fate conservation (`collected_frac + recombined_frac + trapped_unresolved_frac == 1.0`), `delta_v_disorder_mv`, and `interface_recomb_events`.
  - Extended `DynaMolEngine.import_qc_couplings(...)` to parse native `calchem run --json` orbital blocks directly, completing the real `export_kmc_pairs -> calchem run (RHF-Rust/sto-3g) -> import_qc_couplings -> bipolar kMC` multiscale loop on `BT1` (`V_ij = 0.2687 eV`) and 5-system `Binary` + `BT1..BT4` ToF comparison (`docs/images/v1_12_0_remd_mlip_opv_tof.png`).

### Fixed
- **v1.11.0 Independent Audit Residuals**:
  - Added 2D WT-MetaD triclinic affine box strain virial finite-difference regression test (`< 1e-6`) and hardened `bias_factor <= 1.0 || is_nan()` parameter validation in `crates/dynamol-cpu/src/metad.rs`.
  - Added `external_forces` evaluation & H2D injection during `minimize_steps > 0` in `run_md_cuda` (`crates/dynamol-cli/src/run.rs`, verified `evals = 11` for 5 minimize + 5 MD steps).
  - Added cross-platform atomic memory fence/exchange wrappers (`memory_fence`, `atomic_load_u32`, `atomic_store_u32` with Windows `InterlockedExchange` + portable OS-lock fence) and explicit `req_seq` (offset 20) read/echo verification in `packaging/pypi/src/dynamol/mlmm.py`.
- **v1.12.0 Independent Physics Audit Remediation**: Eliminated divergent `__syncthreads()` early return in `k_res_metad2d_impl` (C1), added triclinic MIC + `subset_charges` override in electrostatic embedding (M1), hardened biomolecular atom-name inference (`HE1`/`HG1`/`NE2`) & 8-column `[ atomtypes ]` parsing (M2), tightened `RoundTripTracker` to full round-trips (L1), guarded final ToF bin ULP boundary (L2), and added finite/`sigma > 0` checks in `ResidentGpuEngine::set_metad2d_hills` (L3).

## [1.11.0] - 2026-12-14

Backward-compatible minor feature release completing the **MBAR / BAR / TI multi-state free energy & closed-loop FEP** pipeline, **2D Well-Tempered Metadynamics**, **GPU-Hybrid ML/MM** (zero-dependency C-ABI dynamic library loader + CUDA subset bridge + Python `MLMMForceServer`), and **OPV long-range $\kappa^2$ Förster exciton + 3D bipolar kMC device proxy** + CalChem/Gaussian QC coupling bridge, while closing all v1.10.0 independent audit residuals.

### Added
- **Multi-State Free Energy Estimator (`dynamol mbar`, `crates/dynamol-cli/src/mbar.rs`) & Closed-Loop FEP (`--fep-eval-lambdas`)**:
  - Added native `dynamol mbar --method <mbar|bar|ti>` with log-space overflow-free MBAR iteration, pairwise Bennett Acceptance Ratio (BAR) with exact unequal-$N$ Fermi weighting & Bennett asymptotic variance, exact 2D $(\lambda_{\text{vdW}}, \lambda_{\text{coul}})$ path-integral TI, full Shirts & Chodera asymptotic covariance across sampled and unsampled states, Klimovich–Shirts–Mobley phase-space overlap matrix $O_{ij}$ with low-overlap diagnostics, and deterministic bootstrap uncertainties.
  - Verified against exact analytical 5-state Gaussian oscillators and WSL `GROMACS 2026.3 gmx_d bar` (`1.484185` vs `1.484184 kJ/mol`, `|diff| = 7.450e-7 kJ/mol < 1e-4`).
  - Added `--fep-eval-lambdas <l0,l1,...>` and `--fep-out <u_nk.json>` to `dynamol run`, automatically evaluating cross-state energies on sampled frames to enable a one-step `dynamol run --lambda-* --fep-eval-lambdas` $\to$ `dynamol mbar` free energy closed loop.
- **2D Well-Tempered Metadynamics (`dynamol-cpu/src/metad.rs`, `engine.rs`, `run.rs`)**:
  - Extended `--metad` to accept 2D collective variables (`--cv dist,dihedral`, `--cv z,dist`, etc.), per-axis widths (`--hill-width w1,w2`), `--cv2-atoms/--cv2-group-a/--cv2-group-b`, 2D hills CSV, and 2D FES grid reconstruction, verified by triclinic force finite differences (`< 1e-7`) and 2D double-well FES recovery.
- **GPU-Hybrid ML/MM Dynamic C-ABI Loader, CUDA Subset Bridge & Python `MLMMForceServer` (`dynamol-core`, `dynamol-cuda`, `packaging/pypi`)**:
  - Added zero-dependency OS dynamic library loader (`DynamicLibExternalForce` using Win32 `LoadLibraryW` / Unix `dlopen`) for `--external-force-lib <path.dll|.so>` with strict `dynamol_external_force_abi_version() == 1` validation, `Mutex`-synchronized FFI calls, and an in-repo compiled `cdylib` end-to-end test.
  - Added zero-copy file-backed shared-memory IPC (`ShmExternalForce` / `--external-force-shm`) and Python `MLMMForceServer` (`packaging/pypi/src/dynamol/mlmm.py`) with sequence-checked request/response handshaking for PyTorch / ONNX / MACE / ANI / custom Python potentials.
  - Added GPU-Hybrid ML/MM subset bridge in `ResidentGpuEngine` (`gather_subset_pos`, `add_subset_forces`, `integrate_f64` with atomic force/virial accumulation, bounds/force-guard checks, and virtual-site redistribution), preserving `0.0%` overhead on pure-classical CUDA Graph hot paths. Verified compiled C-ABI plugin CPU vs CUDA parity (`2.728e-12 kJ/mol`), 500-step GPU-Hybrid ML/MM NVE $\Delta t$-convergence (`1.97x` reduction), and 200-step NVT stability.
- **OPV Long-Range $\kappa^2$ Exciton Diffusion, 3D Bipolar kMC Device Proxy & CalChem/Gaussian SDK Bridge (`morphology.rs`, `sdk.py`)**:
  - Upgraded singlet exciton Förster network to long-range COM neighbor search ($r_{\text{COM}} \le 2 R_0$) with molecular long-axis transition dipole orientation factor $\kappa^2 = (\hat{\mu}_i\cdot\hat{\mu}_j - 3(\hat{\mu}_i\cdot\hat{r}_{ij})(\hat{\mu}_j\cdot\hat{r}_{ij}))^2$.
  - Added `--kmc-mode bipolar` simulating coupled exciton dissociation, 3D bipolar Pauli-exclusion hole/electron transport, and D/A interface bimolecular Coulomb-capture recombination, reporting $\text{IQE}_{\text{proxy}}$, disorder loss $\Delta V_{\text{nr}}(\sigma_E)$ (mV), $\mu_h/\mu_e$, and recombination/collection efficiency across `Binary` + `BT1..BT4` (`docs/images/v1_11_0_opv_bipolar_mbar.png`).
  - Added `DynaMolEngine.import_qc_couplings(...)` and `DynaMolEngine.mbar(...)` in `packaging/pypi/src/dynamol/sdk.py` parsing CalChem JSON and multi-step Gaussian 16 `.log` orbital eigenvalues (final SCF block) into `coupling.json`.

### Fixed
- **v1.10.0 Independent Audit Residuals**:
  - Aligned CUDA WT-MetaD hill deposition timing (`dynamol_cuda_resident_get_metad_cv` re-evaluates CV on post-integration `d_pos` with stream sync & error-flag check): CPU vs CUDA hill parity `0.000e+00` across all 4 CVs (`dist`, `z`, `angle`, `dihedral`).
  - Completed alchemical dual-state linear interpolation for `--3dc` on both CPU `f64` and CUDA (including State B net-charge neutrality check before H2D copy and `dH/dlambda_coul` contribution): CPU vs CUDA `2.869e-13 kJ/mol`, linearity `0.000e+00`.
  - Unified triclinic SPME Nyquist plane zeroing across CPU `spme.rs`, CUDA `m3_kernels.cu`, and CUDA `resident_m3.cu` (`0.000e+00 kJ/mol` CPU vs CUDA alchemical triclinic parity) and enforced `ERR_OVERLAP` on excluded pairs in `k_res_alchemical_excl14_f64`.
- **v1.11.0 Independent Audit Remediation**: Fixed BAR unequal-$N$ `ln(n1/n0)` sign, MBAR unsampled-state covariance & bootstrap zero-sample guard, exact 2D TI path integration, CUDA ML/MM virtual-site force redistribution & atomic/bounds guards, `ShmExternalForce`/`DynamicLibExternalForce` `Mutex` + `req_seq` synchronization, 3D bipolar kMC electron-hop outer `break 'e_pick`, and multi-step Gaussian log ESID block parsing.

## [1.10.0] - 2026-12-14

Backward-compatible minor feature release adding enhanced sampling & alchemical free energy (built-in **WHAM** solver with bootstrap error bars, multi-CV **Well-Tempered Metadynamics** on CPU `f64` & CUDA, and GROMACS-aligned **Beutler soft-core FEP/TI** with dual-grid SPME and exact analytical $\partial H/\partial\lambda$), OPV **local electrostatic energetic disorder** ($\sigma_E$) + **multi-carrier Pauli-exclusion kMC** + **singlet exciton Förster diffusion/CT dissociation** ($L_D, \eta_{\text{diss}}$) + CalChem/Gaussian dimer bridge (`DynaMolEngine.export_kmc_pairs`), and the **Custom External Force / ML-MM Plugin Interface** (`dynamol_core::external_force`, C-ABI callback + `Morse3BodyRefPotential` NVE validation).

### Added
- **Built-in WHAM Solver (`dynamol wham`, `crates/dynamol-cli/src/wham.rs`)**:
  - Log-space numerically stable Weighted Histogram Analysis Method supporting both periodic (`--periodic`) and non-periodic reaction coordinates, deterministic bootstrap uncertainty (`--boot`), direct ingestion of `dynamol run --pmf-out` CSV globs or `windows.json` manifests, and CSV/JSON output.
  - Verified against analytical harmonic PMF (`RMSE = 0.0412 kJ/mol`), periodic dihedral barrier recovery, closed-loop 4-window DynaMol Umbrella Sampling (`--pmf-out`), and WSL `GROMACS 2026.3 gmx_d wham` (`RMSE = 0.0054 kJ/mol`).
- **Multi-CV Well-Tempered Metadynamics (`dynamol-cpu/src/metad.rs`, `dynamol-cuda`, `dynamol-cli`)**:
  - Added `--metad --cv <dist|z|angle|dihedral> --hill-height --hill-width --biasfactor --pace` plus `--metad-hills` and `--metad-fes` export across CPU `f64` and CUDA (`k_res_metad_impl`, zero overhead when disabled).
  - Verified exact analytical forces (`< 1e-7`) and affine-strain virials (`< 1e-6`) via central finite differences in triclinic PBC, 1D double-well free energy reconstruction regression, and CPU vs CUDA parity across all 4 CVs.
- **Alchemical FEP/TI Beutler Soft-Core & Dual-Grid SPME (`dynamol-cpu/src/alchemical.rs`, `dynamol-cuda`, `dynamol-cli`)**:
  - Added `--lambda-vdw --lambda-coul --sc-alpha 0.5 --sc-power 1 --sc-sigma 0.3 --couple-moltype --dhdl-out` implementing singularity-free Beutler soft-core LJ/Coulomb, GROMACS-exact dual-grid linear SPME interpolation, `couple-intramol = no` handling, alchemical `DispCorr = EnerPres`, and exact analytical $\partial H/\partial\lambda_{\text{vdW}}$ and $\partial H/\partial\lambda_{\text{coul}}$ on both CPU `f64` and CUDA (`k_res_alchemical_direct_f64`, `k_res_alchemical_excl14_f64`, `k_res_spme_kspace_z_weighted`).
  - Verified across a 9-state polar solute hydration $\lambda$-curve against WSL `GROMACS 2026.3 gmx_d`: `max|dU| = 6.38e-7 kJ/mol`, `max|d(dH/dlambda_coul)| = 2.30e-9 kJ/mol`, `max|d(dH/dlambda_vdw)| = 4.34e-9 kJ/mol`, and CPU `f64` vs CUDA parity `<= 3.64e-12 kJ/mol`.
- **OPV Energetic Disorder ($\sigma_E$), Multi-Carrier Pauli kMC, Exciton Dynamics ($L_D, \eta_{\text{diss}}$) & QC Bridge (`morphology.rs`, `packaging/pypi/src/dynamol/sdk.py`)**:
  - Added triclinic-safe 3D cell-list local electrostatic site-energy calculation (`--eps-r`, `--elec-cutoff`, `--no-disorder`) computing $\sigma_{E,D}, \sigma_{E,A}$ (eV) and substituting $\Delta G_{ij} = \Delta E_j - \Delta E_i - q\mathbf{E}\cdot\mathbf{d}_{ij}$ into Marcus hopping rates.
  - Added `--kmc-mode <single|multi|exciton|all>` supporting synchronous multi-carrier Pauli-exclusion BKL kMC and singlet exciton Förster diffusion + D/A interface CT dissociation vs geminate recombination (`diffusion_length_nm`, `quenching_eff`, `ct_dissociation_eff`, `mean_lifetime_ps`).
  - Extended `--coupling-json` (`site_energies_ev`, `lambda_hole_ev`, `lambda_elec_ev`) and added `DynaMolEngine.export_kmc_pairs(...)` to export MIC-unwrapped D-A / A-A / D-D dimer `.xyz` files and `coupling_template.json` for CalChem / Gaussian.
  - Verified across `Binary` + `BT1..BT4` with 300-DPI 4-panel chart (`docs/images/v1_10_0_opv_disorder_exciton.png`).
- **Custom External Force / ML-MM Plugin Interface (`dynamol-core/src/external_force.rs`, `dynamol-cpu`, `packaging/pypi`)**:
  - Added versioned `ExternalForceCallback` C-ABI contract (`EXTERNAL_FORCE_ABI_VERSION = 1`), `ExternalForceProvider` trait, `CAbiExternalForce`, `Morse3BodyRefPotential` (smooth Behler–Parrinello cutoff Morse + 3-body angular reference potential), `--external-force morse3body --external-force-atoms`, and Python SDK `ExternalForceSpec`.
  - Verified analytical force finite differences (`< 1e-7`), C-ABI round-trip, and 0.2 ps NVE symplectic $\Delta t$-convergence (`span(0.5 fs) = 2.161e-3 -> span(0.25 fs) = 1.083e-3 kJ/mol`, `2.00x` ratio) with zero impact on pure-classical CUDA Graph hot paths.
- **Independent Audit & Verification (`verification/verify_v1_10_0_features.py`, `docs/V1_10_0_RELEASE_REPORT.md`)**:
  - Completed independent read-only physics & code audit resolving CUDA `set_umbrella` pointer-cleanup isolation, triclinic cell-list deduplication in `compute_electrostatic_site_energies`, soft-core zero-distance & `kForceGuard` checks, FFI input validation, off-diagonal virial symmetry, and explicit CUDA guard for CPU-only external force hooks.

## [1.9.0] - 2026-12-14

Backward-compatible minor feature, GPU-scheduling, OPV mesoscale transport, enhanced sampling, and force-field compatibility release introducing CUDA Graph burst capture/replay, bounded-memory streaming `dynamol analyze`, 3D voxel domain purity / $\pi$-$\pi$ 3D Z-percolation / Marcus kMC carrier mobility (`dynamol transport` & `analyze --morphology-adv --transport`), CHARMM `[ cmaptypes ]` / `[ cmap ]` bicubic splines, Z-COM Umbrella Sampling (`--pull-z` / `--pmf-out`), and the Python SDK (`DynaMolEngine`).

### Added
- **CUDA Graph Resident Burst Capture & Replay (`dynamol-cuda`)**: Added CUDA Graph capture/replay (`cudaStreamBeginCapture` / `cudaGraphInstantiate` / `cudaGraphLaunch`) in `resident_m3.cu` for non-rebuild, non-output burst intervals under `--fast` + 4 fs HMR + SPME + async `.xtc` streaming, with pinned-host staged `GraphStepParams` updates (`vel_scale`, `inv_box_scales`, `dt`, `temp_k`), `dt` graph-key differentiation, `clear_graph_cache` lifecycle guards, and `DYNAMOL_CUDA_GRAPH=0` runtime opt-out. Achieved `134.75 ns/day` (`2.565 ms/step`, wall `13.20 s`, `1,387.6 MiB` VRAM, `0` rebuilds) vs `125.41 ns/day` (`2.756 ms/step`, wall `14.15 s`) non-Graph on `83,930`-atom `PM6:HDO:BT1` (`20`-step `rel_dU = 7.590e-8`).
- **Bounded-Memory Streaming Trajectory Reader (`dynamol-io`, `dynamol-cli`)**: Added `count_xtc_frames_strided`, `for_each_xtc_chunk`, `count_trajectory_frames_strided`, and `for_each_trajectory_chunk` (with EOF file-length truncation guards) and refactored `dynamol analyze` to process frames in 16-frame chunks (`DYNAMOL_ANALYZE_STREAM=0` fallback), reducing peak RSS on a 210-frame (`168` production frames) 84k `.xtc` from `545.8 MiB` to `162.5 MiB` while maintaining `< 1e-12` numerical parity.
- **OPV Mesoscale Morphology & Marcus kMC Charge Transport (`dynamol-cli/src/morphology.rs`)**:
  - `analyze --morphology-adv` computes 3D voxel Domain Purity (`donor_rich_purity`, `acceptor_rich_purity`, `mean_domain_purity`), periodic D/A interface area and `S:V` ratio (`domain_purity.csv`), and bounding-sphere + minimum heavy-atom distance $\pi$-$\pi$ 3D Z-percolation (`z_percolating`, `largest_cluster_frac`, `spanning_mol_frac`, `eff_coord_num` in `percolation_clusters.csv`), handling both bulk PBC wrap and thin-film vacuum spanning plus full triclinic cell-list vectors.
  - `analyze --transport` and `dynamol transport` evaluate Marcus hopping rates ($V_{ij} = V_0 \exp(-\beta d_{ij}) |\hat{n}_i \cdot \hat{n}_j|$ or external `--coupling-json` dimer couplings) and run BKL kinetic Monte Carlo (kMC) to extract steady-state $\mu_h, \mu_e$ ($\text{cm}^2\text{V}^{-1}\text{s}^{-1}$, `marcus_kmc_transport.csv`). Verified across `Binary` + `BT1..BT4` with 300-DPI comparative summary output.
- **CHARMM `[ cmaptypes ]` / `[ cmap ]` Bicubic Splines (`dynamol-core`, `dynamol-io`, `dynamol-cpu`, `dynamol-cuda`)**: Implemented GROMACS-aligned periodic C2 cubic spline derivatives and `bcucof` bicubic interpolation (`CmapGrid`), `\` topology line continuations, `[ cmaptypes ]`/`[ cmap ]` parsing with `bond_type` fallback, analytical forces & triclinic virial (`evaluate_cmap` + `k_res_cmap_impl`), matching WSL `gmx_d` (`U = -1.322770 kJ/mol`) within `8.285e-7 kJ/mol` (`cpu_f64`/`cuda_f64`) and `1.042e-6 kJ/mol` (`cuda_fast`).
- **Umbrella Sampling & Python SDK (`dynamol-cpu`, `dynamol-cuda`, `dynamol-cli`, `packaging/pypi`)**: Added 1-group & 2-group PBC-unwrapped COM-Z harmonic umbrella restraints (`--pull-z`, `--pull-k`, `--pull-group`, `--pull-ref`, `--umbrella`, `--pmf-out` with streaming `_v*.xtc` support, plus `"umbrella"` energy in `rerun`), verified by finite-difference force/virial checks and multi-window NVT pulls; added `DynaMolEngine` in `packaging/pypi/src/dynamol/sdk.py`.
- **Verification & Un-contended Baseline**: Added `verification/verify_v1_9_0_features.py`, unit tests in `engine.rs` & `morphology.rs`, updated `.github/workflows/ci.yml`, and recorded the un-contended RTX 5060 Ti `v1.8.0` 84k 4 fs HMR baseline (`145.70 ns/day`).

## [1.8.0] - 2026-12-08

Backward-compatible minor feature & performance release adding universal GROMACS force-field type-table lookup (`[ nonbond_params ]`, `[ pairtypes ]`, `[ bondtypes ]`, `[ angletypes ]`, `[ dihedraltypes ]` with wildcard `X` and multi-term `funct = 9`, plus `comb-rule = 1` `C6`/`C12` conversion), `dynamol rerun` trajectory energy/force/virial re-evaluation, 4 fs Hydrogen Mass Repartitioning (`--hmr`) & `--constraints all-bonds` with adaptive GPU CSR LINCS convergence guards, 15.8× parallel Cell-list acceleration in `dynamol analyze` (`< 20 s` on 84k OPV), and native `.mdp` import (`--mdp`) with multi-component co-solvent evaporation.

### Added
- **Universal GROMACS Force-Field Tables & `comb-rule = 1` (`dynamol-io`, `dynamol-cpu`, `dynamol-cuda`, `dynamol-cli`)**:
  - Implemented `[ nonbond_params ]` pairwise LJ overrides (propagated into CPU `f64` and CUDA `f64`/`--fast` pairwise LJ lookup tables), `comb-rule = 1` (`C6/C12` $\leftrightarrow$ $\sigma/\varepsilon$) conversion, and omitted-parameter automatic lookup in `[ pairtypes ]`, `[ bondtypes ]`, `[ angletypes ]`, and `[ dihedraltypes ]` (including wildcard `X`, bidirectional `[a, b, c, d]` / `[d, c, b, a]` matching, and multi-term `funct = 9` dihedrals) in `top.rs` and `normalize.rs`.
  - Verified against WSL `GROMACS 2026.3 double`: `comb-rule = 1` (`gmx_d U = 1277.554594 kJ/mol`: `cpu |dU| = 3.004e-7`, `cuda_f64 |dU| = 3.014e-7`, `cuda_fast |dU| = 8.051e-5 kJ/mol`) and `comb-rule = 2` (`gmx_d U = 1377.857226 kJ/mol`: `cpu |dU| = 1.799e-7`, `cuda_f64 |dU| = 1.788e-7`, `cuda_fast |dU| = 6.700e-5 kJ/mol`).
- **Trajectory Re-Evaluation (`dynamol rerun`)** (`dynamol-cli`, `dynamol-io`):
  - Added `dynamol rerun <traj.xtc|dmtj> --gro <ref.gro> --top <new.top>` supporting `--thermo`, `--print-forces`, `--csv-dir`, GROMACS-aligned single-precision XTC inverse-precision decoding (`xtc.rs`), automatic triclinic lattice reduction, and automatic GPU engine rebuild when box scale drifts beyond grid capacity.
  - Verified 7 triclinic frames with swapped `.top` parameters against `gmx_d mdrun -rerun`: `cpu_f64 max|dU| = 4.942e-7 kJ/mol`, `cuda_f64 max|dU| = 4.947e-7 kJ/mol` (`last|dVir| = 1.586e-3 kJ/mol`), `cuda_fast max|dU| = 1.484e-4 kJ/mol`.
- **4 fs Hydrogen Mass Repartitioning (`--hmr`) & `--constraints all-bonds`** (`dynamol-cli`, `dynamol-cuda`):
  - Added `--constraints all-bonds` (`lincs_order = 6`, `lincs_iter = 2`) and `--hmr [factor]` (default `3.0`), redistributing heavy-atom mass to bonded hydrogens along `[ bonds ]`/`[ constraints ]` while preserving total molecule mass, COM/DOF, massless virtual sites, and equal-H `SETTLE` triangles.
  - Upgraded GPU LINCS (`resident_m3.cu`, `resident.rs`) with `LincsCsrGpu` sparse Neumann/rotational projection, adaptive `+8` iteration convergence matching CPU `LincsSystem`, `ERR_LINCS_CONVERGENCE(32)` `1e-3` residual guard, and pre-scaled `d_lj_table` in `--fast` mode.
  - Verified on mixed bicyclic + `VSOL` + `SETTLE` `all-bonds + --hmr 3.0 --dt 0.004` (`eff_dof = 50.0`, NVE drifts: `cpu_f64 = 0.0015`, `cuda_f64 = 0.0006`, `cuda_fast = 0.0022 kJ/mol`) and on 83,930-atom `PM6:HDO:BT1` (`r_cut = 1.2 nm`, `64³` SPME, `DispCorr = EnerPres`, streaming `.xtc`): peak VRAM `1,387.6 MiB` (`< 1,536 MiB`), `gpu_nb_disp_rebuilds = 0`, `21/21` frames passed `gmx_d check`, NVE `dE/KE = 0.0046`, kernel profile `sum_nb_stream = 2.842 ms/step` (`121.6 ns/day` un-contended kernel bound; measured wall-clock `94.66 ns/day` while sharing GPU 0 with an active external `gmx` job and `106.92 ns/day` under lighter load).
- **`dynamol analyze` Parallel Cell-List Engine (`rayon`), `--mdp` Adapter & Co-Solvent Evaporation** (`dynamol-cli`, `dynamol-io`, `verification/`):
  - Refactored `crates/dynamol-cli/src/analyze.rs` with dense template/atom-type integer indexing, packed Cell-list spatial neighbor search, and `rayon` frame parallelism (`< 1e-12` naive reference regression test), cutting 83,930-atom 21-frame 9-CSV analysis from `171.32 s` to `10.873 s` (`~15.8×` speedup, `max_rel = 1.759e-11`) and `10.857 s` (`rho_4fs = 1.1077` vs `rho_2fs = 1.1049 g/cm³`, `rel = 0.2558%`) in full verification.
  - Added `--mdp <file.mdp>` CLI/workflow support (including `fourier-nx/ny/nz = 0` auto-grid handling and `MDP parity |dU| = 0.00e+00`) plus multi-component co-solvent (`CF,DIO`) evaporation (`6` molecules removed, split `_v0.xtc`/`_v1.xtc` + `.topo.json` verified) and isolated 5-system OPV 4 fs HMR screening (`Binary` + `BT1..BT4`, `analyze_sec = 5.563–8.298 s`, `34/34` read-only sources SHA-256 unchanged).
- **CI Hardening (`ci.yml`) & `verification/verify_v1_8_0_features.py`**:
  - Added CPU-only test/clippy CI workflow with Python syntax checks (`py_compile`) and zero-hardcoding path checks across `crates/`, `.github/`, and `verification/`.

## [1.7.0] - 2026-12-08

Backward-compatible minor feature & performance release adding 2-body and 4-body virtual sites (`[ virtual_sites2 ] funct = 1, 2` for halogen $\sigma$-holes and `[ virtual_sites4 ] funct = 2` `4fdn` alongside full 5-site TIP5P water), triclinic `[ position_restraints ] funct = 1` (`--ref-gro` / workflow `ref_gro`), double-buffered CUDA pinned host memory & background `.xtc`/`.dmtj` streaming I/O, and L3 Flyvbjerg–Petersen block-averaging statistics with multi-system batch OPV screening (`Binary` + `BT1..BT4`).

### Added
- **2-Body & 4-Body Virtual Sites (`[ virtual_sites2 ]`, `[ virtual_sites4 ]`) & 5-Site TIP5P Validation** (`dynamol-io`, `dynamol-cpu`, `dynamol-cuda`, `dynamol-cli`):
  - Parsed `[ virtual_sites2 ]` (`funct = 1` linear interpolation, `funct = 2` fixed-distance extension supporting negative `d` for $\sigma$-hole modeling) and `[ virtual_sites4 ]` (`funct = 2` `4fdn` normal vector construction) in `top.rs`, unified under `VSiteKind` / `VirtualSite` in `vsite.rs` and `VSiteGpu` in `resident.rs` / `resident_m3.cu` (`f64` and `--fast` kernels) with triclinic MIC wrapping, analytical chain-rule force redistribution, exact symmetric virial transfer, massless `3 * massive_atoms` DOF accounting, and `kForceGuard` overflow checks.
  - Verified against WSL `GROMACS 2026.3 double` on a skewed triclinic $\sigma$-hole + `vsite4` dimer (`|dU_cpu| = |dU_cuda_f64| = 1.224e-7 kJ/mol`, `F_rel = 2.696e-6`, `max|dVir| = 1.721e-6 kJ/mol`, residual vsite force `0.0`, 400-step NVE `dE_tot = +0.6109 kJ/mol`, `d(C2-SH) = 0.2151 nm`, collinearity `cos = 0.999998`) and on 216-water TIP5P (`1,080` sites, `|dU| = 4.791e-6 kJ/mol`, `rel_U = 1.18e-9`, `F_rel = 1.089e-6`, `max|F_cuda_f64 - F_cpu_f64| = 2.84e-12`, NVE `dE = -0.899 kJ/mol`, 298 K NPzT density `1.0214 g/cm³`).
- **Position Restraints (`[ position_restraints ] funct = 1`, `--ref-gro`, Workflow `ref_gro`)** (`dynamol-io`, `dynamol-cpu`, `dynamol-cuda`, `dynamol-cli`):
  - Added anisotropic `[ position_restraints ]` parsing (`fcx, fcy, fcz`), CLI `--ref-gro` reference loading, CPU/CUDA (`f64` & `--fast`) triclinic MIC displacement/energy/force/symmetric affine-strain virial evaluation (`k_res_posres_{f64,f32}`), automatic COM removal disablement (`com_mode = 0`), M4 evaporation atom-index remapping (`rebuild_from_kept_indices`), and post-evaporation stale `plan.ref_gro` invalidation in `workflow.rs`.
  - Verified against `gmx_d -r ref.gro` on a periodically wrapped skewed triclinic cell (`|dU_cpu| = 1.682e-8 kJ/mol`, `|dU_cuda_f64| = 1.678e-8 kJ/mol`, `F_rel = 8.288e-7`, `dVir_diag = 7.251e-7 kJ/mol`) and on a substrate-anchored thin film under `--semiisotropic-z` NPzT thermal annealing (`XY = 2.4000 nm` fixed, `sub_rms = 0.0458 nm` vs `mob_rms = 0.5885 nm`).
- **CUDA Double-Buffered Async Trajectory Streaming (`AsyncTrajWriter`)** (`dynamol-cuda`, `dynamol-io`, `dynamol-cli`):
  - Implemented dual device staging (`d_pos_stage[2]`), pinned host buffers (`h_pinned_pos[2]`), dedicated non-blocking `stream_io` / `ev_io_done[2]` synchronization, reusable `XtcWriter` / `TrajWriter` scratch frame buffers, whole-frame serialization, and graceful `Drop` flush across normal completion and hardware safety-guard abort.
  - Verified on 83,930-atom `PM6:HDO:BT1` (`r_cut = 1.2 nm`, `64³` SPME, `LINCS`, `DispCorr = EnerPres`) with **active `.xtc` streaming (`stride = 500`, 21 frames)**: **`64.17 ns/day`** (`2.693 ms/step`), `1,385.6 MiB` VRAM (`< 1,536 MiB`), `gpu_nb_disp_rebuilds = 0`, all 21 frames passed `gmx_d check`; mid-run `ERR_FORCE_OVERFLOW` (`flags=4`) abort test flushed `16` complete pre-abort frames with `0` truncated frames.
- **L3 Flyvbjerg–Petersen Block Averaging & Multi-Isomer Batch Screening** (`dynamol-cli`, `verification/`):
  - Added `--thermo`, `--blocks`, `--eq-skip`, and `--n-interfaces` to `dynamol analyze` (`BlockStats` with `mean`, `std`, `sem`, `fp_max_sem`), writing `block_statistics.csv`, SEM columns in `rho_z.csv` / `interaction_energy.csv` / `orientation_p2.csv`, planar Kirkwood–Buff interfacial tension $\gamma$, and segment-aligned `.thermo.json` sidecars in `workflow.rs`.
  - Extended `verification/run_ply_opv_pipeline.py` with zero-hardcoding `--system LABEL=DIR|GRO|TOP` / `--systems-json` batch screening (`Binary` + `BT1..BT4`), read-only SHA-256 verification, `origin_chapter4_summary.csv`, and 300-DPI 6-panel comparison figure with `±SEM` error bars; verified 20 ps SPC/E water slab L3 convergence against `gmx_d` (`T = 301.27 ± 1.35 K` vs `300.47 K`, core $\rho = 1009.6$ vs `1007.8 kg/m³`, $\gamma = 45.18 ± 8.57$ vs `55.18 mN/m`).

### Fixed
- **Equilibration Window, Thermo Sidecar & Async I/O Hardening (`analyze.rs`, `workflow.rs`, `run.rs`, `traj.rs`, `resident_m3.cu`)**:
  - Unified `--eq-skip` frame slicing across all `analyze` outputs (`rho_z`, `interaction_energy`, `fvr`, `orientation_p2`, and `block_statistics`), matched `.thermo.json` records by `(step, time_ps)`, recorded only last-segment `.thermo.json` and post-evaporation `_v*.xtc` paths in `workflow.rs`, freed partial CUDA I/O allocations on `prepare_io` error, checked `NaN`/infinity in `FORMAT_V2_QUANT16`, and moved GPU `step` telemetry after `CRescale` box updates.

## [1.6.0] - 2026-12-08

Backward-compatible minor feature release completing exact `DispCorr = EnerPres` exclusion-pair accounting for `nrexcl < 3` and virtual-site topologies, adding Z-only semi-isotropic **NPzT** barostatting (`--semiisotropic-z` / `"semiisotropic_z": true`), adding `[ virtual_sites3 ]` (`funct = 1, 2, 4`) across CPU and CUDA (`f64` + `--fast`), preserving 9-component triclinic boxes in `--gro-out`, and introducing a zero-hardcoding one-click PLY Binary/Ternary OPV workflow and Chapter 4 auto-plotting pipeline (`verification/run_ply_opv_pipeline.py`).

### Added
- **NPzT Z-Only Semi-Isotropic Barostat (`--semiisotropic-z`)** (`dynamol-cpu`, `dynamol-cuda`, `dynamol-cli`):
  - Added `BarostatMode::SemiIsotropicZOnly` (`ensemble.rs`) implementing 1D Bernetti–Bussi C-rescale along `z` (`[1.0, 1.0, s, 0.0, 0.0, 0.0]`) with fixed XY cross-sectional area (`d_xy = 0.0`), exposed via CLI `--semiisotropic-z` (`run.rs`) and `dynamol workflow` `"semiisotropic_z": true` (`workflow.rs`).
  - Verified on both orthogonal and skewed triclinic two-phase slabs across CPU `f64`, CUDA `f64`, CUDA `--fast`, and `dynamol workflow`: exact `dXY = 0.00e+00 nm` invariance with `P_zz` relaxation (`cz: 3.60000 -> 4.29221 nm` ortho, `4.28771 nm` triclinic), matching WSL `GROMACS 2026.3 double` `semiisotropic` (`compressibility = 0.0 5e-4`).
- **3-Body Virtual Sites (`[ virtual_sites3 ] funct = 1, 2, 4`) & TIP4P Support** (`dynamol-io`, `dynamol-cpu`, `dynamol-cuda`, `dynamol-cli`):
  - Parsed `"D" | "V"` dummy atom types and `[ virtual_sites3 ]` (`funct = 1` linear / TIP4P, `funct = 2` fixed-distance, `funct = 4` out-of-plane) in `top.rs`, enforcing zero mass on virtual-site targets and positive mass on physical/constructing atoms.
  - Added `VSiteSystem` (`vsite.rs`) with triclinic MIC reconstruction, chain-rule force redistribution, and exact symmetrized virial transfer (`-0.5 * (-dv (x) Fv + rij (x) dfj + rik (x) dfk)`), plus `VSite3Gpu`, `k_res_construct_vsites3`, `k_res_vsite_redistribute_f64`, and `k_res_vsite_redistribute_f32` (`resident.rs`, `resident_m3.cu`) with zero-mass guards in leapfrog/steep/velocity/COM/evaporation kernels and `3 * massive_atoms` DOF accounting.
  - Verified against WSL `gmx_d`: skewed triclinic `funct = 2, 4` dimer (`|dU_cpu| = 2.81e-8`, `|dU_cuda_f64| = 2.78e-8 kJ/mol`, `max|dVir| = 1.07e-5 kJ/mol`, residual force on virtual sites `0.0`); 216-water TIP4P/2005 (`funct = 1`) single-point (`|dU(cuda_f64 vs gmx_d)| = 7.94e-6 kJ/mol`, `rel = 2.99e-9`, `|dU(cuda_f64 vs cpu_f64)| = 4.37e-11`, `0.0` dummy force), equilibrated 500-step NVE (`dE_tot = +1.447 kJ/mol`), and 298 K NPzT liquid density (`1.0180 g/cm³`).
- **One-Click PLY Binary/Ternary OPV Workflow & Chapter 4 Auto-Plotting (`verification/run_ply_opv_pipeline.py`) & v1.6.0 Verification (`verification/verify_v1_6_0_features.py`)**:
  - Added isolated, read-only source SHA-256 verified pipeline executing `dynamol workflow` (native `.xtc`), `gmx_d check` validation, `dynamol analyze --csv-dir`, `plot_opv_morphology.py` (300-DPI 2x2), extended 300-DPI 6-panel Chapter 4 comparison, and Origin summary CSVs; verified on `p4PM6:NFA-A` (`69,110` atoms, `71.46 ns/day`) and `PM6:HDO:BT1` (`83,930` atoms, `6` XTC frames each passed `gmx_d check`).
  - Confirmed zero throughput regression on 83,930-atom `PM6:HDO:BT1` (`r_cut = 1.2 nm`, `64^3` SPME, `LINCS`, `DispCorr = EnerPres`, 10k steps): **`62.90 ns/day`** (`2.747 ms/step`), `1,385.6 MiB` VRAM, `0` displacement rebuilds, `rel_U = 1.81e-7`.

### Fixed
- **`DispCorr = EnerPres` `nrexcl < 3` Exclusion & 1-4 Decoupling** (`run.rs`, `spme.rs`):
  - Stopped inserting `[ pairs ]` into `excl_set`/`exclusions` in `build_full_topology`, decoupled `scaled_14` from `is_excl` in `evaluate_spme`, accumulated repeated `[ pairs ]` `fudge_qq` consistently on CPU and GPU, and verified `DispCorr` and total energy alignment on small dense boxes (`N < 300`, including `nrexcl = 2` + `[ pairs ]`, `Force-switch`, and TIP4P `MW` in `[ exclusions ]`) to `dDC = 4.51e-13 – 1.53e-10 kJ/mol` and `dU = 7.11e-9 – 1.47e-8 kJ/mol`.
- **Triclinic `--gro-out` Box Serialization & Audit Hardening** (`run.rs`, `analyze.rs`, `top.rs`, `vsite.rs`, `engine.rs`, `resident.rs`, `resident_m3.cu`):
  - Fixed `write_final_gro` to preserve 9-component triclinic box vectors on `--gro-out`; returned `0.0` Bondi radius for massless zero-sigma virtual sites in FVR analysis; restored Urey–Bradley `r13 = 0` check; skipped zero-mass virtual sites in CPU COM velocity subtraction; moved exclusion filtering before overlap checks in `k_nonbonded_sr_f64`; and surfaced device errors synchronously after virtual-site reconstruction.

## [1.5.0] - 2026-12-07

Backward-compatible minor feature & performance release adding CHARMM Urey–Bradley angles (`[ angles ] funct = 5`), general bond-length constraints (`[ constraints ] funct = 1`) with automatic LINCS activation and exclusion generation, GPU nonbonded/neighbor-list/LINCS kernel acceleration pushing 83,930-atom dense dry-bulk throughput to **60.8–63.0 ns/day**, and an organic/TIP3P water planar bilayer interfacial tension & density-profile benchmark against WSL `GROMACS 2026.3 double`.

### Added
- **CHARMM Urey–Bradley Angles (`[ angles ] funct = 5`)** (`dynamol-io`, `dynamol-cpu`, `dynamol-cuda`, `dynamol-cli`):
  - Added 4-parameter Urey–Bradley parsing (`theta0_deg, k_theta, r13_nm, k_ub`), analytical CPU `f64` potential/gradient/virial (`Potential::UreyBradley`) verified against coordinate finite differences and affine box strain, `UbAngleGpu` + CUDA `f64`/`--fast` kernels (`k_res_ub_angles` & `k_res_ub_angles_f32`), and `dynamol bonded-point` diagnostic support.
- **General Bond-Length Constraints (`[ constraints ] funct = 1`)** (`dynamol-io`, `dynamol-cpu`, `dynamol-cuda`, `dynamol-cli`):
  - Added `[ constraints ]` parsing (`funct = 1`), `nrexcl` exclusion graph integration (`normalize.rs`), automatic exclusion of overlapping harmonic `[ bonds ]` entries, fail-closed checks for duplicates and `[ constraints ]`–`[ settles ]` overlap, automatic LINCS activation & DOF accounting even without `--lincs`, M4 evaporation remapping (`FullTopology::rebuild_from_kept_indices`), and `32`-iteration CUDA LINCS projection for coupled constraints.
  - Verified on a 24-molecule skewed triclinic propane fixture (Urey–Bradley + `[ constraints ] funct = 1`) against WSL `GROMACS 2026.3 double`: single-point `|dU_cpu| = |dU_gpu64| = 1.70e-7 kJ/mol`, `max|dF_gpu64_vs_cpu| = 3.20e-12`, `rel_U_fast = 2.29e-9`, conservative UB virial `max|dVir| = 2.99e-5` vs `gmx_d`, exact overlapping-bond exclusion (`0.00e+00 kJ/mol`), and auto-LINCS NVE geometry residual `3.46e-7 nm` (CPU) / `6.64e-13 nm` (GPU `f64`) / `2.53e-15 nm` (GPU `--fast`).
- **Organic / TIP3P Water Bilayer Interface Telemetry & Verification** (`dynamol-cpu`, `dynamol-cli`, `verification/verify_v1_5_0_features.py`):
  - Exposed diagonal pressure tensor `pressure_diag_bar: [P_xx, P_yy, P_zz]` in `StepRecord` and `dynamol run` trajectory JSON output for planar interfacial tension calculation $\gamma = 0.05 \langle L_z (P_{zz} - \frac{1}{2}(P_{xx}+P_{yy}))\rangle$.
  - Verified on a 3,474-atom pentane (UB + `[ constraints ] funct = 1`) / TIP3P water (SETTLE) two-phase planar bilayer (`10 ps` NPT equilibration + `40 ps` NVT @ `300 K`): `dynamol analyze rho_z.csv` yields liquid peak densities `max_PENT = 0.595 g/cm³` & `max_TIP3P = 1.020 g/cm³` (`13` pure organic bins, `15` pure water bins), and interfacial tension `47.53 mN/m` (`T = 300.3 K`) vs WSL `gmx_d` `#Surf*SurfTen` `45.91 mN/m` (`T = 299.8 K`).

### Changed
- **GPU 8×8 Nonbonded, Neighbor-List & LINCS Kernel Throughput Optimization** (`dynamol-cuda`):
  - Upgraded `k_build_cluster_nblist` to warp-per-cluster shared AABB / warp-ballot compaction, added isotropic `0.35 * rlist` Z-column clustering (`choose_axis`), converted `d_ewald_tab` to single 128-bit `float4` loads, unrolled `k_res_lincs_star` (`m < 4`) to eliminate its `384`-byte local stack frame, and added `fast_star_only_vel` (`k_res_lincs_star<false, true>`) skipping redundant intermediate `k_res_finalize_vel_ke_t<false>` passes.
  - Raised 83,930-atom dense `PM6:HDO:BT1` (`r_cut = 1.2 nm`, `64³` SPME, `LINCS`, `DispCorr = EnerPres`) steady-state throughput from `52.42–57.34 ns/day` to **`61.97–62.26 ns/day @ 2 fs`** (`rel_U = 1.79e-7`, peak VRAM `1,385.6 MiB < 1.5 GiB`, zero missed pairs).
- **Windows CUDA Build Compatibility** (`crates/dynamol-cuda/build.rs`):
  - Added `-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH` on Windows to support newer MSVC toolchains (14.52+) under CUDA 13.3 `nvcc`.

## [1.4.0] - 2026-12-07

Backward-compatible minor feature release adding a GPU displacement-triggered Verlet neighbor-list safety guard, GPU-native M4 solvent evaporation absorption-zone probing, and analytical 3-body rigid water constraints (`[ settles ]` / SETTLE) with exact constraint virial across CPU `f64` and CUDA `f64`/`--fast`.

### Added
- **GPU Displacement-Triggered Adaptive Neighbor-List Guard** (`dynamol-cuda`, `dynamol-cli`):
  - Added lightweight warp-ballot displacement monitor (`k_check_disp_f32`) comparing unwrapped `d_pos` against affinely barostat-tracked reference positions (`d_nblist_ref_pos`, `k_res_apply_baro_ref_f32`) with cumulative box-contraction skin accounting (`nb_build_rlist`, `nb_min_scale`, exact `0.5 * eff_skin` Verlet criterion at burst boundaries) and atomic flag signaling (`atomicExch`), allowing safe `nstlist = 20..40` and high-temperature annealing (400–600 K) with zero missed pairs.
  - Exposed `gpu_nb_rebuilds` and `gpu_nb_disp_rebuilds` telemetry in `dynamol run` JSON output.
- **GPU-Native M4 Solvent Evaporation Probe** (`dynamol-cuda`, `dynamol-cli`):
  - Offloaded absorption-zone COM crossing detection to a lightweight GPU kernel (`k_probe_evap_z` with `1e-12 nm` boundary guard and host-validated molecule ranges), skipping full D2H coordinate/velocity readbacks on quiet intervals while preserving exact CPU `f64` transaction parity (`10/12` D2H readbacks eliminated on staggered evaporation test, exact event parity across CPU `f64`, GPU `f64`, and GPU `--fast`).
  - Exposed `gpu_evap_probes` and `gpu_evap_d2h_skipped` telemetry in `dynamol run` JSON output.
- **Analytical SETTLE Rigid 3-Body Constraints (`[ settles ]`)** (`dynamol-io`, `dynamol-cpu`, `dynamol-cuda`, `dynamol-cli`):
  - Added `[ settles ]` topology parsing (`funct = 1`, triangle-inequality validation `0 < dHH < 2*dOH`) and automatic 3-pair intra-water exclusion graph construction (`ow–hw1`, `ow–hw2`, `hw1–hw2`) even when `nrexcl < 2` or `[ exclusions ]` is omitted.
  - Implemented clean-room Miyamoto–Kollman (1992) analytical `f64` SETTLE in both CPU (`dynamol-cpu::settle::SettleSystem`) and CUDA (`k_res_settle<CalcVir>` in `f64` & `--fast`) with exact symmetric constraint virial, exact 3×3 SPD RATTLE velocity projection, fail-closed `NaN`/degeneracy/disjointness guards, automatic LINCS exclusion on SETTLE atoms, and M4 evaporation hot-rebuild / DOF accounting.
  - Verified on a 216-water TIP3P periodic box and a mixed organic (LINCS) + TIP3P water (SETTLE) interface against WSL `GROMACS 2026.3 double`: single-point `|dU| = 1.31e-5 kJ/mol` (TIP3P) / `2.02e-7 kJ/mol` (interface), `cpu_vs_gpu64` force diff `1.55e-11`, NVE geometry residual `1.94e-16–4.02e-16 nm` (`< 1e-6 nm`) across CPU `f64` / GPU `f64` / GPU `--fast`, and NPT 300 K / 1 bar TIP3P equilibrium density (8–20 ps) `0.9861 g/cm³` vs WSL `gmx_d` `0.9768 g/cm³` (`|Δρ| = 0.0093 g/cm³`).

## [1.3.0] - 2026-12-07

Backward-compatible minor feature & performance release adding Ryckaert–Bellemans (`dihedrals/3`) and harmonic improper (`dihedrals/2`) force-field terms, symplectic Bernetti–Bussi $\mathbf{M}^{-T}$ barostat velocity rescaling, and a checkerboard Newton's-3rd-law half-list 8×8 warp-shuffle GPU nonbonded kernel pushing 84k dense `r_cut = 1.2 nm` throughput past `56+ ns/day`.

### Added
- **Ryckaert–Bellemans (`dihedrals/3`) & Harmonic Improper (`dihedrals/2`) Dihedrals** (`dynamol-io`, `dynamol-cpu`, `dynamol-cuda`, `dynamol-cli`):
  - Added full parsing (`funct = 2` 2-param, `funct = 3` 6-param), CPU `f64` evaluation with branchless `O(1)` angle wrapping and finite-difference/virial unit tests, and dedicated GPU `f64` / `--fast` kernels (`RbDihedralGpu`, `HarmonicImproperGpu`) with zero overhead for periodic-only topologies.
  - Verified on OPLS-AA `comb-rule = 3` `PM6:HDO:BT1` (1,287 atoms) against WSL `GROMACS 2026.3 double`: `|dU| = 6.54e-7 kJ/mol`, per-atom binary TRR force RMSD `2.26e-5 kJ/(mol·nm)`, max virial diff `1.69e-4 kJ/mol`, GPU `--fast` relative PE `8.70e-8`.
- **Symplectic Bernetti–Bussi $\mathbf{M}^{-T}$ Barostat Velocity Rescaling** (`dynamol-cpu`, `dynamol-cuda`, `dynamol-cli`):
  - Added `CRescale::invert_upper_triangular`, `CRescale::apply_with_velocities`, CLI flags `--barostat-scale-vel` (default on) / `--no-barostat-scale-vel`, NPH zero-noise mode (`temp_ref_k = 0.0` when `--temp` omitted), exact symplectic $\mathbf{v}' = \mathbf{M}^{-T}\mathbf{v}$ map ($\mathbf{r}'\cdot\mathbf{v}' = \mathbf{r}\cdot\mathbf{v}$ and $\det(\mathbf{M})\det(\mathbf{M}^{-T}) = 1$), and O(1) post-barostat host KE tensor update on GPU.
- **Checkerboard Half-List 8×8 Warp-Shuffle GPU Nonbonded Engine** (`dynamol-cuda`):
  - Upgraded `k_build_cluster_nblist` and `k_nb_cluster_8x8_f32` to a load-balanced checkerboard half-list (`(ci + cj) & 1`), precomputed compact AABB `(cx, cy, cz, hz)` / `(hx, hy)`, 256-thread parallel `k_prefix_cols_to_clusters`, zero-shared-memory `__shfl_sync` `j`-atom broadcast with warp-reduced `fj` `atomicAdd`, `HasForceSwitch` template specialization, and `nstlist`-scaled adaptive Verlet skin.
  - Accelerated 83,930-atom `PM6:HDO:BT1` (`r_cut = 1.2 nm`, `dt = 2 fs`, `DispCorr = EnerPres`, `SPME 64³`, `LINCS`) from `40.01 ns/day` (`v1.2.0`) to **`50.30 ns/day`** (`nstlist = 10`) and **`56.36–57.34 ns/day`** (`nstlist = 20`, **+40.9–43.3%**), keeping `rel_pe_diff = 1.84e-7` and peak VRAM `1,381.6 MiB` (`1.35 GiB`).

## [1.2.0] - 2026-12-07

Backward-compatible minor feature release adding full 3×3 anisotropic triclinic C-rescale barostat, OPLS-AA geometric LJ combination rule (`comb-rule = 3`), GPU LJ `ForceSwitch` with exact analytical `DispCorr = EnerPres`, direct native `.xtc` trajectory streaming in `run`/`workflow`, cross-version M4 evaporation MSD tracking, and a 1.0 ns 83,930-atom dense dry-film annealing benchmark.

### Added
- **Full 3×3 Anisotropic Triclinic C-Rescale Barostat** (`dynamol-cpu`, `dynamol-cuda`, `dynamol-cli`):
  - Added `BarostatMode::Anisotropic` (`--anisotropic` in `dynamol run`, `"anisotropic": true` in `dynamol workflow`) coupling all 6 independent components of the symmetric 3×3 pressure tensor (full 6-component kinetic energy tensor `[ke_xx, ke_yy, ke_zz, ke_xy, ke_xz, ke_yz]` on GPU + 6-component virial tensor) via upper-triangular cell transformation $\mathbf{H}' = \mathbf{M}\mathbf{H}$ with synchronized host/GPU triclinic box reduction and fail-closed rejection when combined with `--3dc` or `--z-walls`.
- **OPLS-AA Geometric LJ Combination Rule (`comb-rule = 3`)** (`dynamol-io`, `dynamol-cpu`, `dynamol-cuda`, `dynamol-cli`):
  - Added `[ defaults ]` `comb-rule = 3` ($\sigma_{ij} = \sqrt{\sigma_i \sigma_j}$) across topology parsing, generated 1-4 pairs, `VerletList::new_with_comb_rule`, CPU `f64` evaluation, `dynamol analyze` Interaction Energy, and both GPU `f64` and `--fast` kernels (verified to `1.82e-12 kJ/mol` GPU `f64` vs CPU, `9.81e-7 kJ/mol` vs WSL `gmx_d`, and `8.19e-7` fast relative PE).
- **GPU LJ `ForceSwitch` + Exact Analytical `DispCorr = EnerPres`** (`dynamol-cpu`, `dynamol-cuda`, `dynamol-cli`):
  - Implemented `Modifier::ForceSwitch { start }` in both GPU `f64` (`k_nonbonded_sr_f64`) and GPU `--fast` 8×8 cluster kernels (`d_lj_fsw_table`), plus exact analytical `ForceSwitch` dispersion energy and virial tail integrals in `engine.rs` (verified to `8.19e-12 kJ/mol` GPU `f64` vs CPU, `8.58e-7 kJ/mol` vs WSL `gmx_d`, and `9.30e-7` fast relative PE).
- **Direct Native `.xtc` Streaming & Cross-Version M4 Evaporation MSD** (`dynamol-cli`):
  - `dynamol run --traj-out <path.xtc>` and `dynamol workflow` (`"traj_format": "xtc"`) now stream native GROMACS `.xtc` trajectories directly without post-conversion (validated by WSL `gmx_d check`).
  - Extended `<traj>.topo.json` sidecar with 1-based `surviving_mol_ids` per `topology_version` so `dynamol analyze` tracks continuous unwrapped COM MSD across M4 solvent evaporation events for all surviving molecules.
- **Dense 83,930-Atom 1.0 ns GPU Annealing Benchmark & Neighbor-List Hardening** (`dynamol-cuda`, `verification/verify_v1_2_0_84k_1ns.py`):
  - Expanded GPU 8×8 cluster neighbor-list capacity `kMaxCjPerCluster` from `640` to `1280` after dense cooling tripped `ERR_NBLIST_OVERFLOW` at `r_cut = 1.2 nm` (~80 MiB VRAM overhead, zero throughput penalty).
  - Verified continuous 1.0 ns (`500,000` steps @ `dt = 2 fs`, `300 K → 380 K → 300 K`, 1 bar NPT, `DispCorr = EnerPres`) on 83,930-atom `PM6:HDO:BT1` (`29.37–40.01 ns/day`, `1,303.6–1,381.6 MiB` VRAM, both `.xtc` stages verified by WSL `gmx_d check`, full Chapter 4 CSVs + 300-DPI summary figure).

## [1.1.0] - 2026-12-07

Backward-compatible minor feature release adding full triclinic GPU/analysis PBC, pure-Rust `.xtc` native writing, M4 multi-version evaporation analysis, and 5 ns production validation.

### Added
- **Full Triclinic PBC in CUDA & `dynamol analyze`** (`dynamol-cuda`, `dynamol-cli`):
  - Upgraded `ResidentGpuEngine` (`--deterministic` `f64` and `--fast` 8×8 spatial cluster tiling + `CUFFT_R2C/C2R` SPME + bonded/excl/1-4/LINCS/C-rescale) to support arbitrary reduced triclinic cells (`|bx| <= 0.5*ax`, `|cx| <= 0.5*ax`, `|cy| <= 0.5*by`) with exact $H^{-1}$/$H^{-T}$ reciprocal vectors, triclinic Nyquist Hermitian symmetry protection, dynamic perpendicular-height cell stencils, and zero overhead on orthogonal boxes (verified to `6.37e-12 kJ/mol` GPU `f64` vs CPU, `2.09e-6 kJ/mol` vs WSL `gmx_d`, `6.41e-7` fast relative PE, and `2.41e-11` `f64` virial diff on 30%/20%/25% sheared triclinic `PM6:HDO:BT1`).
  - Removed orthogonal fail-closed restriction in `dynamol analyze` by upgrading pair cell lists, Bondi FVR equal-volume fractional voxels, molecular plane normals, and COM MSD unwrapping to exact triclinic MIC.
- **Pure-Rust GROMACS `.xtc` Native Writer** (`dynamol-io::xtc::XtcWriter`, `dynamol export --format xtc`):
  - Clean-room XDR + 1995 compressed 3DFCOORD encoder supporting orthogonal & triclinic boxes, `natoms <= 9`, `large_box`, adaptive `MAGICINTS` step compression, and 4-byte XDR padding — verified error-free by WSL `gmx_d check`.
- **M4 Multi-Version Evaporation Analysis Closure** (`dynamol-cli::run`, `dynamol-cli::analyze`):
  - `dynamol run` automatically emits `<traj>.topo.json` per-`topology_version` molecule-block manifests on evaporation trajectories; `dynamol analyze` dynamically resolves per-version `FrameTopology` (plus legacy single-solvent fallback), per-frame variable-$N$ RDF/IE normalizations, and per-frame `molecule_counts_by_template` time series.
- **>= 5 ns Real PLY Production Stress Test** (`verification/verify_v1_1_0_5ns_ply.py`):
  - Continuous 5.0 ns (`2,500,000` steps @ `dt = 2 fs`) GPU `--fast` NPT benchmark on `PM6:HDO:BT1` with compressed `.dmtj`, native `.xtc` export + `gmx_d check`, and WSL `GROMACS 2026.3 double` comparison.

## [1.0.0] - 2026-12-07

First clean-room scientific release milestone (`v1.0.0`, completing internal `v1.0`–`v1.6` development phases).

### Added
- **Pure-Rust GROMACS `.xtc` Native Trajectory Reader** (`dynamol-io::xtc`): Clean-room XDR + XTC `1995`/`2023` compressed and uncompressed decoding, fast frame-seek striding (`--frame-stride`, `--max-frames`), validated to `0.0 nm` coordinate/box error against `gmx_d trjconv` and tested on real 69,110-atom OPV trajectories.
- **CPU `f64` Golden Reference & Oracle** (`dynamol-cpu`, `dynamol-oracle`): Triclinic PBC, Lorentz–Berthelot LJ (`plain`, `shift`, `force-switch`), GROMACS-aligned analytical `DispCorr=EnerPres`, bonded interactions (`bonds/1`, `angles/1`, `dihedrals/1,4,9`), `nrexcl` + 1-4 exclusions, 3D B-spline SPME, Yeh–Berkowitz `3dc` slab correction, dual 9-3 Z-walls, LINCS, V-rescale, and isotropic/semi-isotropic C-rescale.
- **CUDA Resident GPU Engine** (`dynamol-cuda`, `--features cuda`):
  - `--device cuda --fast`: zero-atomic 8×8 spatial cluster nonbonded kernel + L1-cached 2048-pt Ewald table, modulo-free `CUFFT_R2C`/`C2R` SPME pipelined over dual CUDA streams, heavy-atom star GPU LINCS with exact constraint virial and symplectic `b_old` projection, `comm-mode` COM drift subtraction, V-rescale/C-rescale instantaneous full-virial coupling, and `DispCorr=EnerPres` (`52.42 ns/day @ 2 fs` on 83,930-atom OPV dry bulk, `< 1.31 GiB` VRAM; `350+ ns/day` on 2,606-atom ternary OPV).
  - `--device cuda --deterministic`: pure `f64` GPU validation path matching `gmx_d` within `1.03e-6 kJ/mol`.
- **M4 Dynamic Solvent Evaporation & Declarative Workflows** (`dynamol-core`, `dynamol-cli`): Transactional whole-molecule evaporation with live GPU topology hot-rebuild, atomic checksummed checkpoints, and declarative `dynamol workflow <plan.json> [--resume]` orchestration (`minimize -> NVT -> NPT -> evap -> annealing`).
- **OPV Morphology & Screening Suite** (`dynamol analyze`, `dynamol export`): Native `.dmtj` v1/v2 compressed trajectories, `.gro`/`.pdb` export, per-template $\rho_i(z)$, inter-template Interaction Energy (`E_LJ`/`E_Coul`/`E_total`), 3D Bondi Free Volume Fraction (`FVR`), selective aromatic/residue $\pi$-$\pi$ RDF, unwrapped COM MSD/$D$, Herman's $P_2$ orientation, interface/bulk evolution, CSV exports (`--csv-dir`), and automated plotting scripts.

### Known Scope & Limitations (Planned for v2.0)
- GPU resident engine (`ResidentGpuEngine`) and `dynamol analyze` currently fail closed on non-orthogonal triclinic boxes (`cell.tilt != 0`); full triclinic GPU tiling and triclinic `analyze` MIC are targeted for `v2.0`.
- GPU `ForceSwitch` LJ modifier is fail-closed on CUDA (supported on CPU `f64`).
- Multi-version post-evaporation topology re-mapping in `dynamol analyze` and M4 GPU-native host-free evaporation are planned for `v2.0`.
