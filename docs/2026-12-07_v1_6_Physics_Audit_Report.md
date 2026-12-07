# DynaMol v1.6 Physics, CUDA Concurrency & Numerical Audit Report

- **Date**: 2026-12-07
- **Scope**: `crates/dynamol-cuda/src/resident_m3.cu`, `crates/dynamol-cuda/src/resident.rs`, `crates/dynamol-cpu/src/engine.rs`, `crates/dynamol-io/src/xtc.rs`, `crates/dynamol-io/src/traj.rs`, `crates/dynamol-cli/src/run.rs`, `crates/dynamol-cli/src/analyze.rs`
- **Baselines**: `PHYSICS_SPEC.md`, `ACCEPTANCE_CRITERIA.md`, WSL `GROMACS 2026.3 double` (`gmx_d`)

---

## 1. Execution Method & Honest Cross-Vendor Disclosure

1. **Automated Numerical Adjudicator (`verify_v1_6_xtc_and_stability.py`)**: Tested against WSL `gmx_d trjconv`/`gmx_d rdf` and continuous 100,000-step (`200 ps`, `dt = 2 fs`) GPU NPT on `PM6:HDO:BT1` (`2,606` atoms).
2. **External OpenAI Codex CLI Check (`ydw-codex` / `codex exec`)**: Blocked by ChatGPT Plus account quota limit (`"You've hit your usage limit... try again at Jan 1st, 2027 6:44 AM"`); local `dsh` sidecar was also inactive (`enabledForConversation: false`). Therefore **external cross-vendor OpenAI review could not run in this session** and is explicitly recorded as **DEFERRED (Quota Blocked)** with exact reproducible commands in Section 5.
3. **Independent Isolated Static Auditors**: Two isolated read-only research subagents (with no write access) independently audited CUDA/FFI and CPU/IO/CLI code against `PHYSICS_SPEC.md` and `ACCEPTANCE_CRITERIA.md`.

---

## 2. Numerical Adjudicator Bugs Discovered & Closed During 200 ps NPT

| # | Bug | Root Cause | Fix & Verification | Status |
| :--- | :--- | :--- | :--- | :--- |
| N1 | Missing GPU LINCS constraint virial | `k_res_lincs_star` and `k_res_lincs_project` projected positions without accumulating $\mathbf{r}_{ij}\otimes\mathbf{f}^{\text{constr}}_{ij}$ | Added `<bool CalcVir>` constraint virial tensor reduction in both kernels; verified step-5 GPU pressure aligned from `+29.67 bar` to `-2.55 bar` vs CPU `-2.45 bar` | **FIXED & VERIFIED** |
| N2 | "Flying Ice Cube" COM drift in NPT | GPU resident loop lacked periodic linear COM velocity subtraction & `-com_dof` accounting | Added `k_res_com_accum` + `k_res_com_sub_ke`, host COM DOF subtraction, and `comm-mode` (`Linear` / `LinearXY`); verified 200 ps `end.cpt` mass-weighted COM `|v| = 3.01e-17 nm/ps` | **FIXED & VERIFIED** |
| N3 | GPU LINCS rotational energy bleed | Projection along $b_{\text{new}}$ rather than symplectic $b_{\text{old}} = \text{unit}(\mathbf{x}_{\text{old}} - \mathbf{x}'_{\text{old}})$ bled rotational KE | Updated `k_res_lincs_star` & `k_res_lincs_project` to project along $b_{\text{old}}$; verified 1,000-step NVE drift dropped from `-2,157 kJ/mol` to `0.037%` (`16,866.6 -> 16,860.3 kJ/mol`) | **FIXED & VERIFIED** |

---

## 3. Isolated Static Audit Findings & Dispositions

### A. CUDA Engine (`resident_m3.cu` & `resident.rs`)

| Severity | Finding | Disposition | Status |
| :--- | :--- | :--- | :--- |
| **CRITICAL** | Shared-memory WAR race in `k_nb_cluster_8x8_f32` (`s_pj`, `s_tj` overwritten across loop backedge without `__syncwarp()`) | Added `__syncwarp()` after tile register loads before continuing next tile iteration | **FIXED & VERIFIED** |
| **CRITICAL** | Non-orthogonal triclinic cells (`bx, cx, cy != 0`) unsupported in 8×8 tiling, SPME grid, and `k_res_scale_box` | Enforced fail-closed validation in `dynamol_cuda_resident_create` & `ResidentGpuEngine::new` (`cell.tilt != 0` returns explicit `Err`), plus host `cell.tilt` scaling alignment; full triclinic CUDA support scoped for `v2.0` | **FAIL-CLOSED + SCOPE TRACKED** |
| **HIGH** | `k_res_lincs_project` under-relaxation (`0.5 * 8 iters`) & heavy-atom star/remainder conflict coupling | Increased `k_res_lincs_project` to 16 full-step iterations (`< 3.21e-5 nm` residual at 200 ps) and separated heavy-atom star atoms from `k_res_lincs_project` | **FIXED & VERIFIED** |
| **HIGH** | `k_nonbonded_sr_f64` fixed `[-1, 1]` cell stencil misses pairs if NPT box shrinks | Computed dynamic per-axis stencil radii `(rx, ry, rz)` from `rcut` and cell extents | **FIXED & VERIFIED** |
| **MEDIUM** | Incomplete `NaN` / `ERR_FORCE_OVERFLOW` checks (missing `isfinite`, skipped force-write guard) | Added full `isfinite` coordinate/force guards and atomic abort flags without clamping | **FIXED & VERIFIED** |
| **MEDIUM** | Unchecked CUDA/cuFFT status codes & missing FFI slice-length/positivity validation | Added explicit length/positivity checks in `ResidentGpuEngine::new` and CUDA allocation error checks | **FIXED & VERIFIED** |
| **MEDIUM** | `fast_mode` Coulomb skip when `beta == 0`, and `get_forces()` missing SPME on `do_step = 1` | Set `has_ewald = 1` consistently in `enqueue_fast_step`; documented `get_forces` readout contract | **FIXED & VERIFIED** |
| **LOW** | Stale neighbor list after `minimize_step`; `run_burst(0, ...)` ran 1 step | Added `nblist_dirty` flag on `minimize_step` and early return for `n_steps <= 0` in `run_burst` | **FIXED & VERIFIED** |

### B. CPU, IO & CLI (`xtc.rs`, `traj.rs`, `run.rs`, `engine.rs`, `analyze.rs`)

| Severity | Finding | Disposition | Status |
| :--- | :--- | :--- | :--- |
| **CRITICAL** | `MAGICINTS[57]` was `524288` instead of XDR/XTC spec `524287` ($2^{19}-1$) | Corrected `MAGICINTS[57] = 524287` (`0.0 nm` max coordinate diff vs `gmx_d trjconv`) | **FIXED & VERIFIED** |
| **CRITICAL** | `smallnum` / `smaller` state drift when `idx` clamps at `FIRSTIDX` or `72` | Guarded state transitions with `if next_idx != idx` | **FIXED & VERIFIED** |
| **CRITICAL** | Triclinic `cell.tilt[2]` (`cy`) scaled by `mu_z` instead of `mu_xy` in `run.rs` | Fixed `cell.tilt[2] *= mu_xy;` | **FIXED & VERIFIED** |
| **HIGH** | Lagged V-rescale / C-rescale coupling and stale `bath_energy_kj` under GPU burst mode (`nstcouple > 1`) | Refactored `run_md_cuda` to integrate `(1.0, 1.0, 1.0)` first, compute instantaneous `v_scale` and `(mu_xy, mu_z)` from end-of-step `(es.kinetic_kj, es.ke_diag, es.virial)` at `vol_prev`, apply `eng.apply_thermo_baro(v_scale, mu_xy, mu_z)`, and log `StepRecord` before scaling `cell` | **FIXED & VERIFIED** |
| **HIGH** | `engine.rs` `StepRecord.kinetic_kj` mixed pre-thermostat and post-thermostat KE | Updated `e_kin = ke_of(...)` unconditionally immediately after `vr.apply(...)` | **FIXED & VERIFIED** |
| **HIGH** | `--lj-modifier plain` & `--no-coul-shift` silently ignored on GPU (`ForceSwitch` silently fell back) | Plumbed `lj_shift` & `coul_shift` into `ResidentGpuEngine::new` & CUDA constants; fail closed on `Modifier::ForceSwitch` on GPU | **FIXED & VERIFIED** |
| **MEDIUM** | Corrupt XTC `nbytes` could overflow or trigger OOM | Checked `nbytes.checked_add(pad)` and bounded allocation against compressed stream frame limits | **FIXED & VERIFIED** |
| **MEDIUM** | CPU/GPU resume atom-count validation & initial LINCS velocity projection parity | Added checkpoint atom-count check and initial `lincs.constrain_velocities` before `remove_com` in `engine.rs` | **FIXED & VERIFIED** |
| **MEDIUM** | `analyze.rs` drops template metrics after M4 evaporation changes atom count | Scoped as known limitation in v1.0.0 (`analyze.rs` preserves segment behavior; dynamic per-version template rebuild planned in `v2.0`) | **DOCUMENTED (`v2.0`)** |
| **MEDIUM** | `analyze.rs` orthogonal minimum-image assumption on triclinic `cell.tilt` | Enforced fail-closed check in `analyze.rs` when `cell.tilt` exceeds `1e-6 nm` | **FAIL-CLOSED (`v2.0` triclinic MIC)** |
| **LOW** | `erfc_approx` precision in `analyze.rs` IE calculation | Replaced polynomial approximation with exact `dynamol_cpu::spme::erfc_f64` | **FIXED & VERIFIED** |

---

## 4. Post-Audit Verification Summary

- **XTC Exactness vs WSL `gmx_d`**: `5/5` frames decoded (`strided_frames = 2`), `max_coord_diff_nm = 0.0`, `max_box_diff_nm = 0.0`, `ClFFCl_md02.xtc` (`69,110` atoms) analyzed cleanly (`FVR = 0.4663`, `ACC--ACC` peak at `0.45 nm`).
- **200 ps (`100,000` steps @ 2 fs) GPU `--fast` NPT Stability (`PM6:HDO:BT1`, `2,606` atoms, `50k + 50k` resume)**:
  - `temp_mean_k = 300.105 K`, `temp_std_k = 5.478 K`, `temp_var_ratio = 1.090`
  - `pressure_mean_bar = -2.470 ± 4.182 bar`
  - `density_mean_g_cm3 = 0.10224 ± 0.00095 g/cm³` (`density_drift_pct = +1.198%`)
  - `potential_drift_pct = -0.781%`
  - `end_com_mean_v_mag_nm_ps = 3.010e-17 nm/ps`
  - `mid_cpt_lincs_max_nm = 1.657e-5 nm`, `end_cpt_lincs_max_nm = 3.207e-5 nm` (threshold `< 1e-4 nm`)

---

## 5. Deferred Cross-Vendor External Codex Audit Command (Run After Quota Reset)

```powershell
codex exec --sandbox read-only "Audit crates/dynamol-cuda/src/resident_m3.cu and crates/dynamol-cuda/src/resident.rs against PHYSICS_SPEC.md for warp races, LINCS virial conservation, Ewald shift correctness, and C-rescale coupling."
codex exec --sandbox read-only "Audit crates/dynamol-io/src/xtc.rs, crates/dynamol-cli/src/run.rs, crates/dynamol-cli/src/analyze.rs, and crates/dynamol-cpu/src/engine.rs against PHYSICS_SPEC.md and GROMACS 2026.3 conventions."
```
