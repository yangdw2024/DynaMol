# DynaMol v1.6.0 Release & Verification Report

**Date**: 2026-12-08  
**Branch**: `main`  
**Audit Status**: Independent read-only first-principles audit completed via `research` subagent (`a8a4a414`, `Model: pro`); OpenAI Codex CLI (`codex exec`, `gpt-5.6-terra`) verified installed (`0.148.0`) and quota-blocked (`limit reset Jan 1st, 2027`). All 6 findings from the read-only audit were fixed and re-verified on the final `1.6.0` codebase before tagging/committing.

---

## 1. Physics & Force-Field Deliverables

### 1.1 `DispCorr = EnerPres` Exclusion-Pair & `nrexcl < 3` Alignment
- **Root Cause Fixed**: `build_full_topology` (`crates/dynamol-cli/src/run.rs`) previously added `[ pairs ]` (`1-4`) entries into `excl_set` and `exclusions`, and `evaluate_spme` (`crates/dynamol-cpu/src/spme.rs`) evaluated `scaled_14` only inside `if is_excl`. For `nrexcl < 3` topologies with `[ pairs ]`, this over-subtracted exclusion pairs in `<C6>` and double-counted Ewald exclusions.
- **Resolution**: Kept `exclusions` strictly sourced from `norm.exclusions`, decoupled `1-4` scaling from `is_excl` in `evaluate_spme`, and aligned duplicate `[ pairs ]` `fudgeQQ` accumulation identically between CPU `f64` and GPU `Pair14Gpu`.
- **Verification vs. WSL `GROMACS 2026.3 double` (`verify_v1_6_0_features.py`, Check 1)**:
  - `but88_nr2_shift` (`N = 88`, `nrexcl = 2` + `[ pairs ]`): `dDC = 4.51e-13 kJ/mol`, `dU(cpu) = 7.11e-9 kJ/mol`, `dU(cuda_f64) = 7.11e-9 kJ/mol`, `rel_U(cuda_fast) = 3.16e-7`.
  - `but88_nr3_plain` (`N = 88`, `nrexcl = 3` + `[ pairs ]`): `dDC = 1.03e-13 kJ/mol`, `dU(cpu) = 1.47e-8 kJ/mol`, `dU(cuda_f64) = 1.47e-8 kJ/mol`, `rel_U(cuda_fast) = 6.25e-7`.
  - `but24_fsw` (`N = 24`, `Force-switch` `0.60/0.80 nm`): `dDC = 1.53e-10 kJ/mol`, `dU(cpu) = 9.53e-9 kJ/mol`, `dU(cuda_f64) = 9.53e-9 kJ/mol`, `rel_U(cuda_fast) = 2.30e-8`.
  - `tip4p64_vsite_dc` (`N = 256` including massless `MW` in `[ exclusions ]`): `dDC = 4.83e-13 kJ/mol`.

### 1.2 NPzT Z-Only Semi-Isotropic Barostat (`--semiisotropic-z`)
- **Implementation**: Added `BarostatMode::SemiIsotropicZOnly` (`crates/dynamol-cpu/src/ensemble.rs`) implementing 1D C-rescale on `P_zz` (`[1.0, 1.0, s, 0.0, 0.0, 0.0]` with `sqrt(2 kBT chi dt / (V tau_p))` noise), wired to CLI `--semiisotropic-z` (`run.rs`) and `dynamol workflow` `"semiisotropic_z": true` (`workflow.rs`). Fixed `write_final_gro` (`run.rs`) to preserve 9-component triclinic box matrices on `--gro-out`.
- **Verification (`verify_v1_6_0_features.py`, Check 2)**:
  - Orthogonal slab (`cpu_f64`, `cuda_f64`, `cuda_fast`): `dXY = 0.00e+00 nm`, `cz: 3.60000 -> 4.29221 nm`.
  - Skewed triclinic slab (`cpu_f64`, `cuda_f64`, `cuda_fast`) + `workflow` `"semiisotropic_z": true`: `dXY = 0.00e+00 nm`, `cz: 3.60000 -> 4.28771 nm`.
  - WSL `gmx_d` reference (`semiisotropic`, `compressibility = 0.0 5e-4`): `Box-X = 2.000000 nm`, `Box-Z = 4.288588 nm`.

### 1.3 `[ virtual_sites3 ]` (`funct = 1, 2, 4`) & TIP4P/2005
- **Implementation**: Added `"D" | "V"` dummy atom types and `[ virtual_sites3 ]` (`funct = 1, 2, 4`) in `dynamol-io/src/top.rs`, `VSiteSystem` in `dynamol-cpu/src/vsite.rs`, GPU reconstruction and `f64`/`f32` force/virial redistribution in `dynamol-cuda/src/{resident.rs,resident_m3.cu}`, `3 * massive_atoms` DOF accounting, SETTLE/LINCS overlap rejection, and `0.0` Bondi radius for massless zero-sigma sites in `analyze.rs`.
- **Verification (`verify_v1_6_0_features.py`, Check 3)**:
  - `v24` skewed triclinic dimer (`funct = 2` + `funct = 4`): `dU(cpu) = 2.81e-8`, `dU(cuda_f64) = 2.78e-8 kJ/mol`, `max|dVir|(cuda_f64) = 1.07e-5 kJ/mol`, virtual-site residual force `0.0`.
  - `tip4p_216` (216 TIP4P/2005 waters, `N = 864`, `funct = 1`): `dU(cuda_f64 vs gmx_d QSTab) = 7.94e-6 kJ/mol` (`rel = 2.99e-9`), `dU(cuda_f64 vs cpu_f64) = 4.37e-11 kJ/mol`, `max|F_MW| = 0.0`; post-equilibration 500-step NVE drift `+1.447 kJ/mol`, `max_MW_geom_err(.gro) = 1.22e-3 nm`; 298 K NPzT liquid density `1.0180 g/cm³`.

---

## 2. PLY Binary/Ternary OPV Pipeline & 84k Throughput Non-Regression

- **One-Click OPV Pipeline (`verification/run_ply_opv_pipeline.py`)**: Tested in `.cache/runs/ply-opv-pipeline` with 13 read-only source files SHA-256 verified unchanged before/after:
  - Binary (`p4PM6:ClFFCl`, `69,110` atoms): `71.46 ns/day`, `1,349.6 MiB` VRAM, `.xtc` (`6` frames) passed `gmx_d check`, FVR `45.38%`, `ACC--DON` `E_total = -58,328.20 kJ/mol` (`98,231.0` contacts).
  - Ternary (`PM6:HDO:BT1`, `83,930` atoms): `58.47 ns/day` (short 500-step XTC-strided stage), `1,385.6 MiB` VRAM, `.xtc` (`6` frames) passed `gmx_d check`, FVR `39.88%`, cross-component `HDO--PM6 = -56,402.48 kJ/mol`, `BT1--HDO = -14,999.55 kJ/mol`, `BT1--PM6 = -10,044.02 kJ/mol`.
  - Outputs: all 8 Chapter 4 CSVs per system, `ply_binary_vs_ternary_300dpi.png`, `ply_chapter4_6panel_300dpi.png`, and `origin_chapter4_summary.csv`.
- **84k Steady-State Throughput Non-Regression (`verify_v1_6_0_features.py`, Check 4 — 10,000 steps, `r_cut = 1.2 nm`, `64^3` SPME, LINCS, `DispCorr = EnerPres`)**:
  - **`62.90 ns/day @ 2 fs`** (`2.747 ms/step`), peak VRAM **`1,385.6 MiB`** (`< 1,536 MiB`), `gpu_nb_disp_rebuilds = 0`, `rel_U(fast vs f64) = 1.81e-7`.

---

## 3. Release Gate Checklist

- `cargo test --release --workspace --exclude dynamol-cuda --locked --offline`: **PASS (0 failed)**
- `cargo test --release --workspace --all-features --locked --offline`: **PASS (0 failed)**
- `cargo clippy --workspace --all-targets --all-features --locked --offline -- -D warnings`: **PASS (0 warnings)**
- `python verification/verify_v1_6_0_features.py`: **PASS (`ALL v1.6.0 CHECKS PASSED`)**
- `repo_redlines_audit.py .`: **PASS (`ERRORS=0 | WARNS=0`)**
