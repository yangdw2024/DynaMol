# DynaMol v1.11.0 Release & Verification Report

Date: 2026-12-14  
Version: `1.11.0` (SemVer minor feature release, backward-compatible with `v1.10.0`)

## 1. Executive Summary

DynaMol `v1.11.0` closes all residual items from the `v1.10.0` independent audit and delivers three major scientific and systems capabilities with zero performance regression on pure-classical CUDA Graph hot paths:

| Pillar | Capability | Verification Benchmark | Result |
| :--- | :--- | :--- | :--- |
| **0. Audit Residuals** | WT-MetaD post-integration timing, alchemical `--3dc`, triclinic SPME Nyquist + `ERR_OVERLAP` | CPU `f64` vs CUDA `f64` parity across all 4 CVs, `--3dc` $\lambda$-sweep, and triclinic alchemical SPME | WT-MetaD `0.000e+00`; `--3dc` `2.87e-13 kJ/mol`; triclinic SPME `0.000e+00 kJ/mol` |
| **1. MBAR / BAR / TI & 2D WT-MetaD** | `dynamol mbar`, `--fep-eval-lambdas`, `--cv c1,c2` | 5-state Gaussian vs exact & WSL `GROMACS 2026.3 gmx_d bar`; 5-window closed-loop FEP; 2D double-well FES | vs `gmx_d bar` `\|diff\| = 7.45e-7 kJ/mol` (`< 1e-4`); 5-window MBAR/BAR/TI & 2D FES PASS |
| **2. GPU-Hybrid ML/MM** | Zero-dep C-ABI `LoadLibraryW`/`dlopen`, CUDA subset bridge, Python `MLMMForceServer` | Compiled `cdylib` CPU vs CUDA parity; CUDA water + Python MLIP solute 500-step NVE & 200-step NVT | `cdylib` `\|dU\| = 2.73e-12 kJ/mol`; 500-step NVE `1.97x` $\Delta t$-convergence; NVT stable |
| **3. OPV $\kappa^2$ Exciton & 3D Bipolar kMC** | Long-range $2R_0$ + $\kappa^2$ Förster, `--kmc-mode bipolar`, `import_qc_couplings` | 5-system `Binary` + `BT1..BT4` trajectories + CalChem JSON / Gaussian `.log` SDK round-trip | All 5 systems benchmarked & 300-DPI 4-panel figure generated |

## 2. OPV Long-Range $\kappa^2$ Exciton & 3D Bipolar kMC Comparison (`Binary` + `BT1..BT4`)

Evaluated via `dynamol transport --kmc-mode bipolar --eps-r 3.0` on isolated `stage_01_npt_production.xtc` trajectories (post-audit single-event BKL bipolar kMC):

| System | $L_D$ ($2R_0, \kappa^2$, nm) | $\langle\kappa^2\rangle$ | $N_{\text{FRET}}$ | $\text{IQE}_{\text{proxy}}$ (%) | $\Delta V_{\text{nr}}(\sigma_E)$ (mV) | $\mu_h / \mu_e$ | Recomb. (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Binary** | 0.92 | 0.673 | 93.0 | 88.9 | 20.0 | 7.8 | 6.9 |
| **BT1** | 0.53 | 0.629 | 27.2 | 89.9 | 19.8 | 1616.9 | 2.4 |
| **BT2** | 0.45 | 0.627 | 27.5 | 85.4 | 22.6 | 785.8 | 8.2 |
| **BT3** | 0.58 | 0.610 | 28.1 | 89.0 | 18.3 | 1104.5 | 4.8 |
| **BT4** | 0.59 | 0.627 | 27.8 | 91.3 | 24.1 | 1335.8 | 3.3 |

![DynaMol v1.11.0 OPV Long-Range Exciton, 3D Bipolar kMC & MBAR Verification](images/v1_11_0_opv_bipolar_mbar.png)

## 3. Independent Read-Only Physics & Code Audit Remediation

An independent read-only physics and code audit was conducted across `mbar.rs`, `metad.rs`, `film.rs`, `spme.rs`, `alchemical.rs`, `external_force.rs`, `resident_m3.cu`, `resident.rs`, `morphology.rs`, `mlmm.py`, and `sdk.py`. All 6 CRITICAL and key MEDIUM findings were resolved and regression-tested before release:
- **BAR unequal-$N$ Fermi sign & MBAR unsampled-state covariance (`mbar.rs`)**: Fixed the `ln(n1/n0)` sign in `solve_bar_pair` (verified with an unequal-$N$ regression test), upgraded MBAR covariance to full Shirts & Chodera Eq. (8) across all $K$ states, guarded zero-sample bootstrap states, and replaced 1D TI collapse with the exact 2D $(\lambda_{\text{vdW}}, \lambda_{\text{coul}})$ path line integral.
- **CUDA ML/MM virtual sites, atomics & stream/error hardening (`resident_m3.cu`)**: Added `k_res_vsite_redistribute_f64` at the start of `integrate_f64`, atomic force/virial accumulation + bounds/force-guard validation in `k_res_add_subset_forces_f64`, stream-consistent `d_err` checking in `get_metad_cv`, and pre-H2D State B neutrality validation in `set_alchemical`.
- **FFI & SHM concurrency safety (`external_force.rs`)**: Added `Mutex<()>` serialization to `DynamicLibExternalForce` and `ShmExternalForce`, strict NUL-byte rejection on `config_utf8`, and a `req_seq` sequence guard against stale timeout responses.
- **3D Bipolar kMC single-event selection & Gaussian log ESID parsing (`morphology.rs`, `sdk.py`)**: Added outer `'e_pick` break to the electron BKL hop loop and updated `import_qc_couplings` to parse only the final SCF population block with fixed-width numeric tokenization.

## 4. Engineering Gates

- `cargo test --release --workspace --exclude dynamol-cuda --locked --offline`: PASS
- `cargo test --release --workspace --all-features --locked --offline`: PASS (72 tests)
- `cargo clippy --workspace --all-targets --all-features --locked --offline -- -D warnings`: PASS (0 warnings)
- `python verification/verify_v1_11_0_features.py`: PASS (all 4 pillars)
- `repo_redlines_audit.py .`: 0 Error, 0 Warn
