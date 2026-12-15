# DynaMol v1.12.0 Release & Scientific Verification Report

**Release Date**: 2026-12-14
**Version**: `1.12.0`
**Hardware**: NVIDIA GeForce RTX 5060 Ti (8 GiB, `sm_120`), AMD Ryzen 7 9700X, Windows 11 + Rust + CUDA + PyTorch + ONNX Runtime + CalChem `0.2.0`

---

## 1. Executive Summary

DynaMol `v1.12.0` delivers four major scientific and engineering milestones while closing all `v1.11.0` and `v1.12.0` independent physics audit findings (`OPEN = 0` in `docs/FAILURE_LEDGER.md`):

1. **v1.11.0 Audit Residual Closure**:
   - Added triclinic 2D WT-MetaD affine box strain virial finite-difference test (`< 1e-6`) and `bias_factor <= 1.0 || is_nan()` guard in `crates/dynamol-cpu/src/metad.rs`.
   - Added `external_forces` evaluation and H2D injection during `minimize_steps > 0` in `run_md_cuda` (`crates/dynamol-cli/src/run.rs`).
   - Added cross-platform atomic memory fence/exchange wrappers and explicit `req_seq` (offset 20) handshaking in `packaging/pypi/src/dynamol/mlmm.py`.
2. **Native Replica Exchange Engine (`dynamol remd`) & CUDA 2D WT-MetaD**:
   - Native T-REMD (`--mode tremd --temps`) with exact $\sqrt{T_{\text{new}}/T_{\text{old}}}$ velocity scaling and alchemical $\lambda$-HREX (`--mode hrex --lambdas`) with direct `u_nk.json`/`u_nk.csv` $\to$ `dynamol mbar` closed loop on both CPU and CUDA.
   - Offloaded 2D WT-MetaD (`k_res_metad2d_impl`) to CUDA with `0.000e+00` CPU `f64` vs CUDA `f64` hill/FES parity on both `dist,dihedral` and `z,dist`.
3. **Production MLIP / NNP-MM Adapters (`TopologyElementMapper`, `TorchMLIPAdapter`, `OnnxMLIPAdapter`)**:
   - Automatic `.gro`/`.top` element/charge mapping, exact CODATA 2018 unit conversion (`nm`/`kJ/mol` $\leftrightarrow$ `Å`/`eV`), PyTorch/TorchScript autograd forces & symmetric affine-strain virials, `onnxruntime` inference, and mechanical/electrostatic embedding.
4. **VOTCA-XTP Physical-Time ToF 3D Bipolar kMC, Multi-Image $2R_0$ & Real CalChem Multiscale Loop**:
   - Multi-image periodic $2R_0$ Förster neighbor search, explicit Gillespie physical time $t_{\text{global}}$ (ns), Ramo–Shockley Time-of-Flight (ToF) transient photocurrent $I(t)$ (`bipolar_tof.csv`), exact carrier fate conservation (`collected + recombined + trapped == 1.0`), and a real `export_kmc_pairs -> calchem run (RHF-Rust/sto-3g) -> import_qc_couplings -> bipolar kMC` multiscale loop on `BT1`.

---

## 2. Quantitative Verification Results (`verification/verify_v1_12_0_features.py`)

| Check | Test Item | Quantitative Result | Threshold / Status |
| :--- | :--- | :--- | :--- |
| **0a** | 2D WT-MetaD triclinic affine virial FD + `bias_factor <= 1.0` guard | Unit test `metad_2d_matches_force_and_virial_finite_differences_and_reconstructs_2d_fes` | `< 1e-6` — **PASS** |
| **0b/0c** | GPU pre-minimization (`5 min + 5 MD`) + `req_seq` atomic sync | `evals = 11`, `req_seq = 11` (5 min + 1 init + 5 MD) | `>= 11` & exact sync — **PASS** |
| **1a** | Analytic T-REMD Boltzmann & HREX$\to$MBAR unit tests | `<U>_i` within `< 8%` exact $0.5 k_B T_i$; HREX$\to$MBAR `< 0.15 kJ/mol` exact | **PASS** |
| **1a** | Polar solute-water T-REMD (`280,320,370,430 K`, CPU & CUDA) | CPU `adj_acc = [0.6, 0.6, 0.8]`; CUDA `[0.6, 0.8, 0.6]` | Healthy swap rates — **PASS** |
| **1b** | CUDA $\lambda$-HREX (`0..1`) $\to$ `u_nk.json` $\to$ `dynamol mbar` | `dG = 0.178 ± 0.001` vs indep FEP `0.153 ± 0.067 kJ/mol` (`|diff| = 0.024`), `7` round-trips | Converged & aligned — **PASS** |
| **1c** | CUDA 2D WT-MetaD (`dist,dihedral` & `z,dist`, CPU vs CUDA `f64`) | `max_hill_diff = 0.000e+00`, `max_fes_diff = 0.000e+00`, `e0_diff = 1.819e-12 kJ/mol` | `< 1e-10` — **PASS** |
| **2a–2b** | `TopologyElementMapper` + `TorchMLIPAdapter` (TorchScript `.pt`) | `Z = [6, 8, 6, 8]`; `force FD = 4.014e-09`, `virial FD = 2.514e-10` | `< 1e-6` — **PASS** |
| **2c** | `OnnxMLIPAdapter` (real `onnxruntime`) | `dE = 0.000e+00`, `dF = 1.819e-12` | `< 1e-6` — **PASS** |
| **2d** | TorchScript MLIP-MM GPU-Hybrid 500-step NVE & 200-step 300 K NVT | NVE span `1.0147 -> 0.4916 kJ/mol` (`2.06x`, `501` evals); NVT `T_final = 249.0 K` | `> 1.8x` & stable — **PASS** |
| **3a–3b** | 5-System OPV (`Binary` + `BT1..BT4`) Multi-Image $2R_0$ + ToF Bipolar kMC | Exact `coll + rec + trap = 1.000000`, `t_global_ns > 0`, `bipolar_tof.csv` exported | **PASS** |
| **3c** | Real CalChem multiscale loop on `BT1` | `calchem run -b native -M rhf -B sto-3g --json` $\to$ `V_ij = 0.2687 eV` $\to$ bipolar kMC | `real = True` — **PASS** |

### 5-System OPV Upgraded Physical-Time ToF Bipolar kMC Summary

| System | $\langle N_{\text{FRET}} \rangle$ (Multi-Image $2R_0$) | $L_D$ (nm) | Collected (%) | Recombined (%) | Trapped (%) | $t_{\text{global}}$ (ns) | $\Delta V_{\text{disorder}}$ (mV) | $\text{IQE}_{\text{proxy}}$ (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Binary** | 93.5 | 0.92 | 91.9 | 8.1 | 0.0 | 0.571 | 20.0 | 87.7 |
| **BT1** | 27.2 | 0.53 | 48.4 | 3.1 | 48.4 | 60.52 | 19.8 | 44.6 |
| **BT2** | 27.5 | 0.45 | 49.4 | 1.2 | 49.4 | 75.97 | 22.6 | 45.9 |
| **BT3** | 28.1 | 0.58 | 47.5 | 5.0 | 47.5 | 42.78 | 18.3 | 44.4 |
| **BT4** | 27.8 | 0.59 | 73.5 | 1.9 | 24.7 | 52.82 | 24.1 | 69.4 |

![DynaMol v1.12.0 Summary](images/v1_12_0_remd_mlip_opv_tof.png)

---

## 3. Independent Physics & Code Audit Closure

An independent read-only physics audit reviewed all `v1.12.0` changes and identified 1 CRITICAL, 2 MEDIUM, and 3 LOW items, **all resolved and re-verified prior to release**:
- **C1 (Fixed)**: Eliminated divergent `__syncthreads()` early `return` on `tid == 0` in `k_res_metad2d_impl` (`crates/dynamol-cuda/src/resident_m3.cu`).
- **M1 (Fixed)**: Added full upper-triangular triclinic MIC and optional `subset_charges` override to `_electrostatic_embedding_correction` / `TorchMLIPAdapter` / `OnnxMLIPAdapter` (`packaging/pypi/src/dynamol/mlmm.py`).
- **M2 (Fixed)**: Hardened `_infer_atomic_number` against biomolecular false positives (`HE1`, `HG1`, `NE2`) and added 8-column OPLS/AMBER `[ atomtypes ]` parsing.
- **L1–L3 (Fixed)**: Tightened `RoundTripTracker` to count only complete round-trips, guarded the final ToF bin ULP boundary, and added finite/`sigma > 0` validation to `ResidentGpuEngine::set_metad2d_hills`.
