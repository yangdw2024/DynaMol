# DynaMol v1.15.0 Release Report

**Release Date**: 2026-12-15
**SemVer**: `1.15.0` (backward-compatible minor feature release)

## 1. Summary of Deliverables

1. **v1.14.0 Audit LOW Residuals Closure (Part 0)**:
   - `crates/dynamol-cuda/src/resident_m3.cu`: `k_res_umbrella_impl` upgraded to full 3D `mic_vec(cell, pos_i - pos_ref)` (`CPU=351.056250`, `CUDA=351.056250`, `|diff| = 0.00e+00 kJ/mol` on tilted triclinic box); `dynamol_cuda_resident_minimize_step` redistributes virtual-site forces before `k_res_steep_step` when `n_vsites > 0`; `gather_env_atoms` first expansion avoids triple kernel launch via `dynamol_cuda_resident_read_gathered_env`.
   - `crates/dynamol-cpu/src/ensemble.rs`, `engine.rs`, `crates/dynamol-cli/src/run.rs`: `Checkpoint` schema v2 persists `topology_version`, `segment_counts`, and `surviving_mol_ids` for clean `--evap-z` + `--checkpoint-in` resume (`topo_ver=1`, `atoms_final=1`).
   - `packaging/pypi/src/dynamol/mlmm.py`: Added opt-in `include_rf_self_energy: bool = False` Born/Onsager self-energy correction (`-36.956574 kJ/mol`, analytical error `7.11e-15`).

2. **Linear-Scaling KPM-TLT & `--vib-spectrum` (Part 1)**:
   - `crates/dynamol-cli/src/morphology.rs`: Implemented Chebyshev KPM + Jackson damping kernel + Hutchinson Rademacher Kubo-TLT solver ($O(N_{\text{Cheb}} \cdot |E|)$) for connected components $M_c > 1200$ (`--tlt-kpm-threshold`, `--tlt-kpm-order`, `--tlt-kpm-vectors`), plus DOS $g(E)$ export.
   - Verified `< 2%` relative error vs `symmetric_eigen_exact` and linear scaling up to $M_c \ge 2500$ (`cargo test --release -p dynamol-cli --bin dynamol kpm_tlt` passed).
   - Added `--vib-spectrum` exporting `peierls_spectrum.csv` (128 frequency bins verified) and unclamping physical $\tau_{\text{vib}}$ when $\Delta t < 0.05\text{ ps}$.

3. **GPU-Native REST2 & HREX `--fast` CUDA Graph (Part 2)**:
   - `crates/dynamol-cli/src/remd.rs`, `crates/dynamol-cuda/src/resident_m3.cu`, `resident.rs`: Added `--mode rest2 --solute-group <spec> --temps t0,t1,...` on CPU & CUDA (`f64` / `--fast`). On a solvated bistable solute, REST2 achieved `0.512` (CPU) and `0.702` (CUDA `--fast`) mean swap acceptance vs `0.607` for T-REMD.
   - Enabled `--mode hrex --fast` on GPU (`f64` Beutler soft-core perturbed pairs + `8x8` FP32 unperturbed pairs + dual-grid `CUFFT_R2C/C2R` SPME): `dynamol mbar` agreed within `|ΔG_fast - ΔG_f64| = 0.0257 kJ/mol` (`3.6179` vs `3.5922 kJ/mol`) with **`3.00x`** wall-clock speedup.

4. **`--fast` ML/MM Synergy & PME-ML/MM SHM ABI v3 (Part 3)**:
   - `crates/dynamol-cuda/src/resident_m3.cu`, `crates/dynamol-cli/src/run.rs`: Lifted `external_forces.is_empty()` guard on `--fast`, achieving **`4.07x`** throughput speedup on a 2,187-atom ML/MM water box (`1.90s -> 0.47s` for 100 steps).
   - `crates/dynamol-core/src/external_force.rs`, `crates/dynamol-cpu/src/spme.rs`, `engine.rs`, `resident_m3.cu`, `resident.rs`, `mlmm.py`, `sdk.py`: Added SHM ABI v3 (`--external-force-pme`, backward compatible with v1/v2) and `PmeElectrostaticWrapper`, achieving central finite-difference parity `|F_analyt - F_FD|_max = 1.957e-06` (`rel = 4.286e-08`) and monotonic NVE energy convergence (`69.69 -> 34.87 -> 20.33 kJ/mol` across `dt = 0.002, 0.001, 0.0005 ps`).

## 2. Independent Physical Audit & Verification Gates

- **Independent Read-Only Audit (`research` subagent)**: 0 CRITICAL, 1 MEDIUM (`run.rs` `burst_stride` clamped to `1` when `!active_topo.external_forces.is_empty()` — fixed), 2 LOW notes (`remd.rs` `last_cuda_state` sync — fixed; `mlmm.py` subset zero-charge note).
- **4-Panel Publication Figure**: `docs/images/v1_15_0_kpmtlt_rest2_pmemlmm.png` (300 DPI).
- **Gates**:
  - `python verification/verify_v1_15_0_features.py` -> PASS
  - `cargo clippy --workspace --all-targets --features cuda --locked --offline -- -D warnings` -> 0 warnings
  - `cargo test --workspace --locked --offline` -> PASS
  - `cargo test --workspace --features cuda --locked --offline` -> PASS
  - `python verification/verify_l1.py` & `python verification/check_lj_reference.py` -> PASS
  - `npm pkg fix && npm pack --dry-run` (`npm/`) -> `@yangdw2024/dynamol@1.15.0` (6 files)
  - `python repo_redlines_audit.py .` -> `ERRORS=0 | WARNS=0`
