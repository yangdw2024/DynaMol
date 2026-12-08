# DynaMol v1.7.0 Release & Scientific Verification Report

**Date**: 2026-12-08  
**Version**: `1.7.0`  
**Scope**: `[ virtual_sites2 ]` ($\sigma$-hole) & `[ virtual_sites4 ]` (`4fdn`) + 5-Site TIP5P, Triclinic `[ position_restraints ]` (`--ref-gro`), Double-Buffered CUDA Pinned-Host Async `.xtc`/`.dmtj` Streaming, L3 Flyvbjerg–Petersen Block Averaging & Multi-Isomer PLY Batch Screening, and Independent Physics Audit Remediation.

---

## 1. Summary of v1.7.0 Capabilities

1. **Force-Field & Virtual-Site Extensions (`dynamol-io`, `dynamol-cpu`, `dynamol-cuda`, `dynamol-cli`)**
   - **`[ virtual_sites2 ]` (`funct = 1, 2`) & `[ virtual_sites4 ]` (`funct = 2` `4fdn`)**: Unified `VSiteKind` / `VirtualSite` (`vsite.rs`) and `VSiteGpu` (`resident.rs`, `resident_m3.cu` `f64` & `--fast` kernels) supporting linear interpolation (`2`), negative/positive fixed-distance extension (`2fd`, e.g. halogen $\sigma$-hole positive sites on `C–Cl`/`C–Br`/`C–I`), and 4-body normal construction (`4fdn`), alongside full 5-site TIP5P (`OW, HW1, HW2, LP1, LP2`) verification. Enforces `3 * massive_atoms` DOF accounting, duplicate/zero-mass guards, analytical chain-rule force redistribution, exact symmetric virial transfer, and `kForceGuard` overflow checks.
   - **`[ position_restraints ]` (`funct = 1`) & `--ref-gro` / Workflow `ref_gro`**: Anisotropic (`fcx, fcy, fcz`) harmonic restraints using triclinic MIC displacement (`engine.rs`, `k_res_posres_{f64,f32}` in `resident_m3.cu`), affine-strain finite-difference self-consistent virials matching GROMACS `Vir-XX, Vir-YY, Vir-ZZ` (`refcoord-scaling=no`), automatic COM removal disablement (`com_mode = 0`), M4 evaporation atom-index remapping (`rebuild_from_kept_indices`), and post-evaporation stale `plan.ref_gro` invalidation (`workflow.rs`).

2. **Double-Buffered CUDA Async Trajectory I/O (`AsyncTrajWriter`)**
   - Added dual device staging buffers (`d_pos_stage[2]`), pinned host buffers (`h_pinned_pos[2]`), non-blocking `stream_io` and `ev_io_done[2]` synchronization (`resident.rs`, `resident_m3.cu`), reusable scratch buffers in `XtcWriter` / `TrajWriter` (`xtc.rs`, `traj.rs`), and a dedicated background encoder thread (`run.rs`) with whole-frame `write_all` serialization, `NaN`/infinity validation, and `Drop` flush safety on hardware-guard aborts.

3. **L3 Statistical Convergence & Zero-Hardcoding Multi-Isomer Screening (`analyze.rs`, `run_ply_opv_pipeline.py`)**
   - Added `--thermo`, `--blocks`, `--eq-skip`, and `--n-interfaces` to `dynamol analyze`, computing `mean`, `std`, block-averaged `sem`, and Flyvbjerg–Petersen `fp_max_sem` (`block_statistics.csv`), SEM columns in `rho_z.csv` / `interaction_energy.csv` / `orientation_p2.csv`, planar Kirkwood–Buff interfacial tension $\gamma$, and segment-aligned `.thermo.json` sidecars in `workflow.rs`.
   - Upgraded `verification/run_ply_opv_pipeline.py` with repeatable `--system LABEL=DIR|GRO|TOP` / `--systems-json` batch screening, SHA-256 read-only source verification, Origin summary table (`origin_chapter4_summary.csv`), and 300-DPI 6-panel comparison figure with `±SEM` error bars.

---

## 2. Independent Physics & Engineering Audit Remediation

An independent read-only audit (`AGENTS.md` Role 2) inspected all v1.7.0 Rust, CUDA, and Python changes (`0 CRITICAL`, `3 HIGH`, `3 MEDIUM`, `6 LOW` findings). All findings were resolved prior to release:
- **[H1]** Added `--print-forces` to all `cpu_f64` checks, explicit `cuda_fast` force/virial assertions, and a multi-frame colliding-dimer `ERR_FORCE_OVERFLOW` (`flags=4`) async-XTC abort test in `verification/verify_v1_7_0_features.py`.
- **[H2]** Applied `--eq-skip` frame slicing (`frames = &all_frames[prod_start..]`) uniformly across `analyze.rs` so `rho_z`, `interaction_energy`, `fvr`, `orientation_p2`, and `block_statistics` reflect the exact same post-equilibration window without double-skipping.
- **[H3]** Emitted segment-scoped `.thermo.json` sidecars in `workflow.rs` and matched `.thermo.json` records by `(step, time_ps)` in `analyze.rs`.
- **[M1–M3]** Freed partial CUDA I/O allocations on `prepare_io` failure and moved to dual `d_pos_stage[2]` + slot state tracking (`resident.rs`, `resident_m3.cu`); invalidated pre-evaporation `plan.ref_gro` and recorded split `_v*.xtc` paths in `workflow.rs`; and added `isfinite` + `kForceGuard` sentinel checks to `k_res_vsite_redistribute_*` and `k_res_posres_*`.
- **[L1–L5]** Moved GPU `push_record` after `CRescale`, flushed final CUDA frames when `stride == 0`, generalized `[ virtual_sites* ]` constraint errors, rejected `d == 0.0` in `virtual_sites2/2`, and rejected non-finite coordinates/cells in `FORMAT_V2_QUANT16` (`traj.rs`).

---

## 3. Quantitative Verification Results (`v1.7.0`)

All automated checks below were executed on the release `v1.7.0` workspace build (`verification/verify_v1_7_0_features.py` against WSL `GROMACS 2026.3 double` and `--locked --offline` test suites):

### 3.1 Build & Unit/Integration Test Gates
- `cargo clippy --workspace --all-targets --all-features --locked --offline -- -D warnings`: **PASS** (`0` warnings)
- `cargo test --release --workspace --exclude dynamol-cuda --locked --offline`: **PASS** (`dynamol-cli` 1+3+4, `dynamol-core` 2, `dynamol-cpu` 20, `dynamol-io` 20, `dynamol-oracle` 11)
- `cargo test --release --workspace --all-features --locked --offline`: **PASS**
- `repo_redlines_audit.py .`: **PASS** (`TrackedFiles=482 | ERRORS=0 | WARNS=0`)

### 3.2 `verification/verify_v1_7_0_features.py` (All 4 Checks Passed)
- **Check 1 (`[ virtual_sites2 ]` $\sigma$-hole, `[ virtual_sites4 ]`, TIP5P)**:
  - Skewed triclinic $\sigma$-hole + `vsite4` dimer vs `gmx_d`: `|dU_cpu| = |dU_cuda_f64| = 1.224e-7 kJ/mol`, `F_rel = 2.696e-6`, `max|dVir| = 1.721e-6 kJ/mol`, `cuda_fast |dU| = 7.142e-6 kJ/mol`; 400-step NVE `dE_tot = +0.6109 kJ/mol`, `d(C2-SH) = 0.2151 nm`, collinearity `cos = 0.999998`.
  - 216-water TIP5P (`1,080` sites) vs `gmx_d`: `|dU_cpu| = |dU_cuda_f64| = 4.791e-6 kJ/mol` (`rel_U = 1.18e-9`), `F_rel = 1.089e-6`, `cuda_fast rel_U = 6.16e-7`; checkpoint-resumed NVE `dE = -0.899 kJ/mol`; 298 K NPzT liquid density `1.0214 g/cm³`.
- **Check 2 (`[ position_restraints ]` & NPzT Substrate Annealing)**:
  - Periodically wrapped skewed triclinic box vs `gmx_d -r ref.gro`: `|dU_cpu| = 1.682e-8 kJ/mol`, `|dU_cuda_f64| = 1.678e-8 kJ/mol`, `F_rel = 8.288e-7`, `dVir_diag = 7.251e-7 kJ/mol`, `cuda_fast |dU| = 8.871e-6 kJ/mol`.
  - Substrate-anchored NPzT annealing workflow: fixed `XY = 2.4000 nm`, `Z = 3.5959 nm`, `sub_rms = 0.0458 nm` (`max = 0.1044 nm`) vs `mob_rms = 0.5885 nm`, `5` XTC frames passed `gmx_d check`.
- **Check 3 (Async Double-Buffered XTC on 83,930-Atom OPV + Abort Flush)**:
  - `PM6:HDO:BT1` (`r_cut = 1.2 nm`, `64³` SPME, `LINCS`, `DispCorr = EnerPres`, streaming `.xtc` every `500` steps, `21` frames): **`64.17 ns/day`** (`2.693 ms/step`), peak VRAM `1,385.6 MiB` (`< 1,536 MiB`), `gpu_nb_disp_rebuilds = 0`, $\rho = 1.1044 \pm 0.0007\ \text{g/cm}^3$, `21/21` frames passed `gmx_d check`.
  - Mid-run abort (`ERR_FORCE_OVERFLOW`, `flags=4`): **`16`** intact frames flushed cleanly with `0` truncated frames.
- **Check 4 (20 ps L3 Convergence & SPC/E Water Slab Interface vs `gmx_d`)**:
  - `T = 301.27 ± 1.35 K` (`gmx_d = 300.47 K`), slab core $\rho = 1009.6\ \text{kg/m}^3$ (`gmx_d = 1007.8 kg/m³`), planar Kirkwood–Buff $\gamma = 45.18 ± 8.57\ \text{mN/m}$ (`gmx_d = 55.18 mN/m`), post-bootstrap slab NVE `dE = -0.176 kJ/mol`.

### 3.3 Isolated Multi-System PLY OPV Screening (`Binary` + `BT1..BT4`, 5 Blocks, `--eq-skip 0.2`)
All `34` read-only source files verified bit-for-bit unchanged via SHA-256; all `.xtc` trajectories (`21/21` frames each) passed `gmx_d check`:

| System | Atoms | ns/day | Peak VRAM (MiB) | Density ± SEM (g/cm³) | FVR ± SEM (%) | Cross $E_{\mathrm{int}}$ ± SEM (kJ/mol) |
|---|---:|---:|---:|---:|---:|---:|
| Binary (`p4PM6:ClFFCl`) | 69,110 | 74.62 | 1349.6 | 0.9905 ± 0.0004 | 46.754 ± 0.025 | -56,318.04 ± 21.35 |
| BT1 (`PM6:HDO:BT1`) | 83,930 | 71.12 | 1385.6 | 1.1035 ± 0.0003 | 39.764 ± 0.019 | -81,801.53 ± 48.60 |
| BT2 (`PM6:HDO:BT2`) | 83,930 | 71.97 | 1385.6 | 1.1040 ± 0.0004 | 39.737 ± 0.029 | -82,078.39 ± 48.96 |
| BT3 (`PM6:HDO:BT3`) | 83,930 | 69.75 | 1385.6 | 1.1051 ± 0.0003 | 39.694 ± 0.021 | -80,287.09 ± 54.68 |
| BT4 (`PM6:HDO:BT4`) | 83,930 | 44.22* | 1385.6 | 1.1045 ± 0.0004 | 39.707 ± 0.020 | -79,037.22 ± 65.86 |

\* *Note: BT4 measured `71.50 ns/day` on an earlier un-contended run during the same session; the `44.22 ns/day` figure in this batch pass occurred during transient GPU sharing with another local process.*
