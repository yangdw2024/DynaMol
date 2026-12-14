# DynaMol v1.10.0 Release & Verification Report

Date: 2026-12-14  
Version: `1.10.0` (SemVer minor feature release, backward-compatible with `v1.9.0`)

## 1. Executive Summary

DynaMol `v1.10.0` completes the enhanced sampling, alchemical free energy, OPV energetic disorder & exciton transport closed-loop, and extensible ML/MM external-force plugin milestones while preserving zero overhead on pure-classical CUDA Graph hot paths:

| Pillar | Capability | Verification Benchmark | Result |
| :--- | :--- | :--- | :--- |
| **1. WHAM Solver** | `dynamol wham` (log-space, periodic/non-periodic, bootstrap) | Closed-loop 4-window Umbrella `--pmf-out` + 9-window harmonic vs exact & WSL `gmx_d wham` | Exact `RMSE = 0.0412 kJ/mol`; vs `gmx_d wham` `RMSE = 0.0054 kJ/mol` |
| **2. WT-MetaD** | `--metad --cv <dist\|z\|angle\|dihedral>` (CPU `f64` & CUDA) | Triclinic FD force (`< 1e-7`) & virial (`< 1e-6`), double-well FES regression, CPU vs CUDA parity | All 4 CVs PASS (`dist`, `z`, `angle`, `dihedral`) |
| **3. Alchemical FEP/TI** | `--lambda-vdw --lambda-coul --sc-alpha 0.5 --sc-power 1 --dhdl-out` | 9-state polar solute hydration $\lambda$-curve vs WSL `GROMACS 2026.3 gmx_d` | `max\|dU\| = 6.38e-7 kJ/mol`, `max\|ddH/dlc\| = 2.30e-9`, `max\|ddH/dlv\| = 4.34e-9`, CPU-GPU `<= 3.64e-12 kJ/mol` |
| **4. OPV Disorder & Exciton kMC** | $\sigma_E$, `--kmc-mode <single\|multi\|exciton\|all>`, `export_kmc_pairs` | 5-system `Binary` + `BT1..BT4` trajectories + 12-dimer `.xyz` / `--coupling-json` round-trip | All 5 systems & 300-DPI 4-panel chart generated |
| **5. External Force / ML-MM** | `ExternalForceCallback` C-ABI, `Morse3BodyRefPotential`, `ExternalForceSpec` | Force FD (`< 1e-7`), C-ABI round-trip, 0.2 ps NVE $\Delta t$-convergence | `span(0.5 fs) = 2.161e-3 -> span(0.25 fs) = 1.083e-3 kJ/mol` (`2.00x`) |

## 2. OPV Energetic Disorder, Multi-Carrier Pauli kMC & Exciton Comparison (`Binary` + `BT1..BT4`)

Evaluated via `dynamol transport --kmc-mode all --eps-r 3.0` on isolated `stage_01_npt_production.xtc` trajectories:

| System | $\sigma_{E,D}$ (meV) | $\sigma_{E,A}$ (meV) | $\mu_h$ (multi + $\sigma_E$, $\text{cm}^2/\text{V}\cdot\text{s}$) | $\mu_h$ (no-disorder) | $\mu_e$ (multi + $\sigma_E$, $\text{cm}^2/\text{V}\cdot\text{s}$) | $L_D$ (nm) | $\eta_{\text{diss}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Binary** | 15.3 | 28.2 | `1.91e-1` | `4.99e-1` | `2.45e-2` | 0.74 | 0.958 |
| **BT1** | 18.1 | 26.3 | `2.60e-1` | `7.97e-1` | `1.70e-4` | 0.49 | 0.942 |
| **BT2** | 18.5 | 28.7 | `3.11e-1` | `8.37e-1` | `4.51e-4` | 0.45 | 0.931 |
| **BT3** | 13.4 | 27.7 | `3.83e-1` | `8.68e-1` | `3.57e-4` | 0.51 | 0.933 |
| **BT4** | 18.1 | 30.2 | `4.02e-1` | `9.62e-1` | `3.27e-4` | 0.58 | 0.938 |

![DynaMol v1.10.0 OPV Disorder, Exciton & Alchemical FEP/TI Verification](images/v1_10_0_opv_disorder_exciton.png)

## 3. Independent Physics & Code Audit Remediation

An independent read-only physics and code audit was executed across `wham.rs`, `metad.rs`, `alchemical.rs`, `morphology.rs`, `external_force.rs`, `resident.rs`, and `resident_m3.cu`. All CRITICAL and key MEDIUM findings were resolved prior to release:
- **CUDA lifecycle isolation (`resident_m3.cu`)**: Removed stray `d_metad_*` / `d_alc_*` `cudaFree` calls from `dynamol_cuda_resident_set_umbrella` (preventing use-after-free / double-free when combined with MetaD or Alchemical runs).
- **Triclinic cell-list deduplication (`morphology.rs`)**: Replaced fixed `-1..=1` modulo stencils with perpendicular-height cell counts and deduplicated full-axis bounds when `2*r + 1 >= n`, eliminating self-image charge overcounting on small boxes.
- **Alchemical safety & virial symmetry (`alchemical.rs`, `resident_m3.cu`)**: Added `ra6 <= 1e-36` overlap guards, `kForceGuard` checks, independent Coulomb 1-4 iteration (`nrexcl < 3`), explicit `ForceSwitch` rejection, and fixed off-diagonal virial symmetry (`d[a] * (fr * d[b])`).
- **FFI & ML-MM hardening (`resident.rs`, `metad.rs`, `external_force.rs`, `run.rs`)**: Validated `cv_kind`, group bounds, COM weight sums, hill positivity, and alchemical parameter ranges; added exact triclinic `{-1,0,1}^3` MIC in `Morse3BodyRefPotential` and explicit error on CUDA `--external-force` until GPU callback support is added.

## 4. Engineering Gates

- `cargo test --release --workspace --exclude dynamol-cuda --locked --offline`: PASS
- `cargo test --release --workspace --all-features --locked --offline`: PASS
- `cargo clippy --workspace --all-targets --all-features --locked --offline -- -D warnings`: PASS (0 warnings)
- `python verification/verify_v1_10_0_features.py`: PASS (all 5 checks)
- `repo_redlines_audit.py .`: 0 Error, 0 Warn
