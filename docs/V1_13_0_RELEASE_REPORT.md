# DynaMol v1.13.0 Release & Verification Report

**Release Date**: 2026-12-15  
**Scope**: Dynamic Electrostatic Embedding ML/MM (SHM ABI v2) & Subtractive ONIOM / Link-Atom / ASE Bridge · Production REMD (Concurrency + Bit-Exact Checkpoint Resume + Continuous Trajectory Demux) · VOTCA-XTP Thole Polarizable Environment ($P^\pm$) & Dynamic Screened Coulomb Bipolar ToF kMC · v1.12.0 L3 HREX Optimization & Unconstrained Leapfrog Precision Hardening

---

## 1. Executive Summary

DynaMol v1.13.0 upgrades three core computational engines to full production scientific capability while passing an independent read-only physics & code audit (0 CRITICAL findings; all MEDIUM findings fixed and verified) and resolving `FL-005` in [`docs/FAILURE_LEDGER.md`](FAILURE_LEDGER.md) (`OPEN = 0`):

1. **v1.12.0 L3 Performance Closure (`crates/dynamol-cli/src/remd.rs`)**: Cached `u_nk` raw cross-state potentials `round_u_mat[s][k]` during HREX sampling and reused them directly in Metropolis swap evaluation, eliminating redundant `set_alchemical` and force-field calls on both CPU and CUDA (`CPU dG = 0.1138 kJ/mol`, `CUDA dG = 0.1136 kJ/mol`).
2. **Dynamic Electrostatic Embedding ML/MM (SHM ABI v2), Link-Atom, Subtractive ONIOM & ASE Bridge**:
   - Upgraded zero-copy shared-memory IPC to `EXTERNAL_FORCE_SHM_ABI_V2 = 2` (100% backward compatible with ABI v1), dynamically gathering non-subset MM environment atoms within `env_cutoff_nm` per step on CPU and CUDA, computing $C^1$-smooth shifted-force Coulomb embedding with exact Newton's 3rd law reaction forces (`|sum F| = 6.28e-14`), and writing reaction forces back to GPU/CPU MM atoms.
   - Added `LinkAtomScheme` (fixed-ratio $g$ & fixed-distance $d_0$), `SubtractiveONIOMAdapter`, and `AseCalculatorAdapter` in `packaging/pypi/src/dynamol/mlmm.py`.
   - Fixed $O(1/\Delta t)$ unconstrained Leapfrog velocity cancellation in `dynamol-cpu/src/lincs.rs` and `dynamol-cuda/src/resident_m3.cu`, reducing 500-step CUDA NVE momentum drift by >4000× to **`5.47e-14 amu·nm/ps`** (`< 1e-10`) with **`2.01x`** symplectic $\Delta t$-convergence (`> 1.8x`).
3. **Production REMD Engine (`dynamol remd`)**:
   - Added `--threads <N>` concurrent replica propagation (`3.27x` CPU 4-thread speedup with bit-exact parity vs serial; CUDA multi-engine scheduling).
   - Added `--checkpoint-out` / `--checkpoint-in` atomic FNV-1a checksummed bit-exact checkpoints (`200-step continuous == 100+100 resume` bit-for-bit identical on CPU; `max|dr| = 3.36e-13 nm` with exact states/RNG on CUDA; corrupted checksums rejected).
   - Added `--demux-out <dir>` exporting replica-continuous (`replica_k.xtc`/`.dmtj`) and state-continuous (`state_k.xtc`/`.dmtj`) trajectories plus `replica_index.csv`.
4. **VOTCA-XTP Thole Polarizable Environment ($P^\pm$) & Dynamic Screened Coulomb Bipolar ToF kMC**:
   - Implemented sub-molecular polarizable segmentation (~15 heavy atoms/segment, 100% polarizability conservation) + Thole-damped mutual induction SCF + bare Clausius–Mossotti $\varepsilon_{\text{loc}}$ screening + outer-shell Born continuation (`--polarizable`).
   - Added real-time minimum-image screened Coulomb $\Delta U_{\text{Coul}}$ on every bipolar ToF kMC hop (`--dynamic-coulomb`) with geminate vs bimolecular recombination tracking and Poole–Frenkel field-sweep verification.

---

## 2. Quantitative Verification Results (`verification/verify_v1_13_0_features.py`)

### 2.1 Dynamic Electrostatic ML/MM (SHM v2), Link-Atom & Subtractive ONIOM
| Check | Metric | Measured Result | Acceptance Gate | Status |
| :--- | :--- | :--- | :--- | :--- |
| `LinkAtomScheme` (fixed-ratio $g = 0.723$) | Force / Torque conservation | `8.88e-16` / `3.97e-15` | `< 1e-12` | PASS |
| `LinkAtomScheme` (fixed-distance $d_0 = 0.109$ nm) | Force / Torque conservation | `0.00e+00` / `3.55e-15` | `< 1e-12` | PASS |
| `SubtractiveONIOMAdapter` (QM + MM boundary) | Central finite-diff max error | `3.54e-08` / `3.30e-08` | `< 1e-6` | PASS |
| Dynamic Electrostatic Callback (SHM v2) | Newton's 3rd law residual $\|\sum \mathbf{F}\|$ | `6.28e-14 kJ/(mol·nm)` | `< 1e-10` | PASS |
| CUDA GPU 500-step NVE ($\Delta t = 0.50 \to 0.25$ fs) | Energy $\sigma_E(\Delta t)/\sigma_E(\Delta t/2)$ | `2.01x` (`1.633` vs `0.811 kJ/mol`) | `> 1.8x` | PASS |
| CUDA GPU 500-step NVE (with reaction writeback) | Total momentum drift $\|\Delta \mathbf{P}\|$ | `5.47e-14 amu·nm/ps` | `< 1e-10` | PASS |

### 2.2 Production REMD Concurrency, Bit-Exact Checkpoint & Demux
| Check | Metric | Measured Result | Status |
| :--- | :--- | :--- | :--- |
| CPU 4-Replica T-REMD Concurrency | Serial vs 4-thread speedup | `0.109s -> 0.033s` (**`3.27x`**), bit-exact energies | PASS |
| CPU Checkpoint Resume | Continuous 200 vs 100+100 | **Bit-for-bit identical** (`fnv64 = 12389957995146829920`) | PASS |
| CUDA Checkpoint Resume | Continuous 200 vs 100+100 | Exact states/RNG, `max\|dr\| = 3.36e-13 nm` (`< 1e-11`) | PASS |
| Checkpoint Integrity Guard | 1-bit corrupted checksum | Rejected with explicit `Err` | PASS |
| Continuous Trajectory Demux | `replica_*` + `state_*` (`.xtc`/`.dmtj`) + `replica_index.csv` | 4×2×2 trajectory files + bijection verified | PASS |

### 2.3 5-System OPV Benchmark (`Binary` + `BT1..BT4`): Static vs Thole Polarizable + Dynamic Coulomb ToF
| System | Static $\sigma_E$ (meV) | Thole Pol. $\sigma_E$ (meV) | Reduction | $P^+$ (eV) | $P^-$ (eV) | Collection (%) | Recomb. (%) | Gem. / Bimol. Events |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Binary** | 65.4 | **40.4** | -38.2% | -0.274 | -0.399 | 3.1% | 96.9% | 1.6 / 29.4 |
| **BT1** | 66.7 | **42.8** | -35.8% | -0.283 | -0.417 | 14.7% | 70.6% | 1.8 / 20.8 |
| **BT2** | 70.9 | **40.4** | -43.0% | -0.283 | -0.403 | 15.3% | 69.4% | 1.6 / 20.6 |
| **BT3** | 61.6 | **35.5** | -42.4% | -0.285 | -0.415 | **17.5%** | **64.9%** | **1.4 / 18.2** |
| **BT4** | 72.6 | **48.2** | -33.6% | -0.285 | -0.411 | 15.5% | 77.6% | 2.0 / 21.2 |

**Poole–Frenkel Field Sweep (`BT1`, `--polarizable --dynamic-coulomb`)**:
- $E_z = 10^4 \to 5\times10^4 \to 10^5 \to 2\times10^5\text{ V/cm}$: collection increases monotonically **`10.6% -> 11.6% -> 14.7% -> 24.4%`**, bimolecular recombination drops monotonically **`23.6 -> 23.2 -> 20.8 -> 15.0`**, and Poole–Frenkel fit yields positive slope $\gamma = \mathrm{d}(\ln\mu)/\mathrm{d}\sqrt{E} = +3.32 \times 10^{-4}\text{ (cm/V)}^{1/2}$.

![DynaMol v1.13.0 Verification Summary](images/v1_13_0_mlmm_remd_pol_tof.png)

---

## 3. Independent Audit & Engineering Gates

- **Independent Read-Only Physics & Code Audit**: 0 CRITICAL findings; 2 MEDIUM findings (`replica_index.csv` pre-exchange frame alignment; negative link-atom sentinel element lookup in `TopologyElementMapper` / `SubtractiveONIOMAdapter`) and LOW hardening items resolved before release.
- **Stop-the-Line Governance**: `FL-005` logged in [`docs/FAILURE_LEDGER.md`](FAILURE_LEDGER.md), audited by an independent read-only physics auditor, resolved via sub-molecular Thole segmentation, and locked into `verification/verify_v1_13_0_features.py` (`OPEN = 0`).
- **Build & Hygiene Gates**: CPU-only & CUDA `--locked --offline` `cargo test --release` + `cargo clippy --all-targets -- -D warnings` 100% green; `repo_redlines_audit.py .` `0 Error, 0 Warn`.
