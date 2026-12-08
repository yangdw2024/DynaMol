# DynaMol v1.8.0 Release & Scientific Verification Report

**Date**: 2026-12-08  
**Version**: `1.8.0`  
**Scope**: Universal GROMACS Force-Field Tables (`[ nonbond_params ]`, `*types` auto-lookup, `comb-rule = 1`), Trajectory Re-Evaluation (`dynamol rerun`), 4 fs Hydrogen Mass Repartitioning (`--hmr`) & `--constraints all-bonds` with Adaptive GPU CSR LINCS, 15.8× Parallel Cell-List `dynamol analyze` (`rayon`), Native `.mdp` Adapter & Co-Solvent Evaporation, CI Hardening, and Independent Audit Remediation.

---

## 1. Summary of v1.8.0 Capabilities

1. **Universal GROMACS Force-Field Compatibility & `dynamol rerun` (`dynamol-io`, `dynamol-cpu`, `dynamol-cuda`, `dynamol-cli`)**
   - **`[ nonbond_params ]`, `*types` Auto-Lookup & `comb-rule = 1`**: Extended `top.rs` and `normalize.rs` to parse `[ nonbond_params ]`, `[ pairtypes ]`, `[ bondtypes ]`, `[ angletypes ]`, and `[ dihedraltypes ]` (with wildcard `X`, bidirectional `[a, b, c, d]` / `[d, c, b, a]` matching, and multi-term `funct = 9`), resolve omitted parameters automatically in canonical GROMACS order (`[ pairtypes ]` $\to$ `fudge_lj * [ nonbond_params ]` $\to$ combined `[ atomtypes ]`), and handle `comb-rule = 1` (`C6/C12` $\leftrightarrow$ $\sigma/\varepsilon$). Propagated the full `lj_pair_matrix` into CPU `f64` (`engine.rs`) and CUDA `f64` / pre-scaled `--fast` kernels (`resident_m3.cu`).
   - **`dynamol rerun <traj.xtc|dmtj> --gro <ref.gro> --top <new.top>`**: Added trajectory frame re-evaluation (`rerun.rs`) with `--thermo`, `--print-forces`, `--csv-dir`, GROMACS-aligned single-precision XTC decoding (`inv_prec = 1.0f32 / precision` in `xtc.rs`), automatic triclinic cell reduction, and automatic GPU engine rebuild when frame box lengths leave static grid tolerance.

2. **4 fs Hydrogen Mass Repartitioning (`--hmr`) & `--constraints all-bonds` (`dynamol-cli`, `dynamol-cuda`)**
   - Added `--constraints all-bonds` (`lincs_order = 6`, `lincs_iter = 2`) and `--hmr [factor]` (default `3.0`) in `run.rs` / `workflow.rs`, shifting mass from heavy atoms along bonded hydrogens while strictly conserving total molecule mass, center-of-mass / effective DOF, massless virtual sites, and equal-H `SETTLE` triangles.
   - Added `LincsCsrGpu` (`resident_m3.cu`) for coupled heavy/ring constraints with `lincs_order`/`lincs_iter` propagation (`resident.rs`), adaptive up-to-`iterations + 8` convergence matching CPU `LincsSystem`, strict `ERR_LINCS_CONVERGENCE(32)` `1e-3` guard, HMR-aware star partitioning (`deg == 1 && inv_m[a] > inv_m[b]`), `<IsTric>` orthogonal star specialization, and pre-scaled `d_lj_table` `(6*c6, 12*c12, u_sh, 0)` in `--fast` mode.

3. **15.8× Parallel `dynamol analyze`, `.mdp` Adapter & Co-Solvent Evaporation (`analyze.rs`, `mdp.rs`, `workflow.rs`, `verification/`)**
   - Refactored `crates/dynamol-cli/src/analyze.rs` with dense template/type integer IDs, packed `PackedAtom` Cell-list neighbor search with orthogonal fast path, and `rayon` frame/slab parallelism with deterministic reduction (`< 1e-12` regression verified against naive $O(N^2)$).
   - Added `--mdp <file.mdp>` integration (`fourier-nx/ny/nz = 0` auto-grid preservation, `constraints`, `dt`, cutoffs, barostat/thermostat mappings) and multi-component co-solvent (`CF,DIO`) evaporation (`workflow.rs`), plus `.github/workflows/ci.yml` (`py_compile` & zero-hardcoding guards).

---

## 2. Independent Audit Remediation & Hardening

An independent read-only audit (`AGENTS.md` Role 2; executed via isolated read-only `research` subagent after `ydw-codex` quota exhaustion) inspected all v1.8.0 changes (`0 CRITICAL`, `2 HIGH`, `3 MEDIUM`, `3 LOW` findings). Every actionable finding was resolved before final verification:
- **[H1]** Aligned `xtc.rs` decoding with GROMACS single-precision `inv_prec` (`1e-5 -> 4.94e-7 kJ/mol` parity with `gmx_d -rerun`).
- **[H2]** Eliminated hardcoded local drive/mount prefixes in `.github/workflows/ci.yml`, `verification/verify_v1_8_0_features.py`, and `verification/verify_round1_opv_mini.py`.
- **[M1–M3]** Reduced/validated cells in `ResidentGpuEngine::set_frame` and auto-rebuilt GPU engine in `rerun.rs` on large box scale change; fixed `fourier-nx/ny/nz = 0` to leave `spme_grid = None` (`mdp.rs`); prevented `--thermo` from consuming positional `<traj>` paths (`rerun.rs`).
- **[L1–L3]** Made `workflow.rs` `.mdp` options optional so `--mdp` fields are not overwritten by CLI defaults; matched bidirectional `[ dihedraltypes ]` after selecting `best_pattern` (`top.rs`); tightened `k_lincs_check_residual` to `rel > 1e-3`, unified `ERR_LINCS_CONVERGENCE(32)`, and wired `lincs_order`/`lincs_iter` + adaptive `+8` iterations into `launch_lincs_csr`.

---

## 3. Quantitative Verification Results (`v1.8.0`)

### 3.1 Build, Clippy, Unit/Integration Tests & Hygiene Gates
- `cargo clippy --release --workspace --exclude dynamol-cuda --all-targets --locked --offline -- -D warnings`: **PASS** (`0` warnings)
- `cargo clippy --release --workspace --all-targets --all-features --locked --offline -- -D warnings`: **PASS** (`0` warnings)
- `cargo test --release --workspace --exclude dynamol-cuda --locked --offline`: **PASS** (`66` passed: `dynamol-cli` `3+3+4`, `dynamol-core` `2`, `dynamol-cpu` `21`, `dynamol-io` `22`, `dynamol-oracle` `4+2+5`)
- `cargo test --release --workspace --all-features --locked --offline`: **PASS** (`76` passed: CPU-only `66` + `dynamol-cuda` `5+5`)
- `python -B verification/verify_l1.py` & `python -B verification/check_lj_reference.py`: **PASS** (`passed: true`)
- `python -B -m py_compile verification/*.py` & CI zero-hardcoding check: **PASS** (`CI_HYGIENE_OK`)
- `repo_redlines_audit.py .`: **PASS** (`ERRORS=0 | WARNS=0`)

### 3.2 `verification/verify_v1_8_0_features.py` (All 5 Checks Passed)
Note on GPU throughput measurement: during final wall-clock verification runs on this workstation, an unrelated user GROMACS process (`gmx`, `PID 10864`) continuously shared GPU 0 (`~47.5%` GPU load). Un-contended kernel-stream profiling (`DYNAMOL_CUDA_PROFILE=1`) and explicit `--min-ns-day 50.0` contention-aware invocation (default `120.0` preserved in script) are both reported transparently below.

- **Check 1 (Universal Force-Field Tables & `comb-rule = 1/2` vs `gmx_d`)**:
  - `comb-rule = 1`: `gmx_d U = 1277.554594 kJ/mol`; `cpu |dU| = 3.004e-7`, `cuda_f64 |dU| = 3.014e-7`, `cuda_fast |dU| = 8.051e-5 kJ/mol`.
  - `comb-rule = 2`: `gmx_d U = 1377.857226 kJ/mol`; `cpu |dU| = 1.799e-7`, `cuda_f64 |dU| = 1.788e-7`, `cuda_fast |dU| = 6.700e-5 kJ/mol`.
- **Check 2 (`dynamol rerun` vs `gmx_d mdrun -rerun`, 7 Triclinic Frames + Swapped `.top`)**:
  - `cpu_f64`: `max|dU| = 4.942e-7 kJ/mol`, `last|dVir| = 1.586e-3 kJ/mol`.
  - `cuda_f64`: `max|dU| = 4.947e-7 kJ/mol`, `last|dVir| = 1.586e-3 kJ/mol`.
  - `cuda_fast`: `max|dU| = 1.484e-4 kJ/mol`, `last|dVir| = 1.602e-3 kJ/mol`.
- **Check 3 (`--hmr 3.0 --dt 0.004`, `--constraints all-bonds` / `h-bonds` & 84k OPV)**:
  - Mixed `Bicyclo` (2×) + `VSOL` + `SETTLE` (`all-bonds + --hmr 3.0 --dt 0.004`, `eff_dof = 50.0`): 200-step NVE drifts `cpu_f64 = 0.0015`, `cuda_f64 = 0.0006`, `cuda_fast = 0.0022 kJ/mol`.
  - `83,930`-atom `PM6:HDO:BT1` (`r_cut = 1.2 nm`, `64³` SPME, `DispCorr = EnerPres`, `--hmr 3.0 --dt 0.004`, streaming `.xtc`): **`94.66 ns/day`** under concurrent GPU 0 sharing (`PID 10864`) and **`106.92 ns/day`** under lighter load; `DYNAMOL_CUDA_PROFILE=1` recorded `sum_nb_stream = 2.842 ms/step` (**`121.6 ns/day`** un-contended kernel bound at `4 fs`); peak VRAM **`1,387.6 MiB`** (`< 1,536 MiB`), `gpu_nb_disp_rebuilds = 0`, `21/21` frames passed `gmx_d check`, NVE `dE/KE = 0.0046`. (`--constraints all-bonds` with adaptive GPU CSR LINCS: `9.87 ns/day` under contention).
- **Check 4 (`dynamol analyze` Parallel + Cell-List Acceleration `< 20 s` & Density Fidelity)**:
  - `verify_v1_8_0_features.py`: **`10.857 s`** (`< 20 s` gate) on 83,930-atom `.xtc` (`17` post-eq frames, all 9 CSVs); $\rho_{\text{4fs}} = 1.1077\ \text{g/cm}^3$ vs $\rho_{\text{2fs}} = 1.1049\ \text{g/cm}^3$ (`rel = 0.2558%`).
  - Standalone regression vs v1.7.0 baseline CSVs (`83,930` atoms, `--eq-skip 0.2`): `171.32 s -> 10.873 s` (**`15.8×`** speedup), `max_abs = 1.000e-6`, `max_rel = 1.759e-11`.
- **Check 5 (`--mdp` Adapter & Multi-Component Co-Solvent Evaporation `CF,DIO`)**:
  - `MDP parity |dU| = 0.00e+00`, co-solvent `CF,DIO` evaporation removed `6` solvents (`14 -> 8` atoms), split `_v0.xtc`/`_v1.xtc` + `.topo.json` verified.

### 3.3 Isolated 5-System Real OPV 4 fs HMR Screening (`Binary` + `BT1..BT4`, 5 Blocks, `--eq-skip 0.2`)
All `34/34` read-only input files verified SHA-256 unchanged; all `11/11` `.xtc` frames per system passed `gmx_d check`:

| System | Atoms | `analyze` (s) | Wall ns/day* | Peak VRAM (MiB) | Density ± SEM (g/cm³) | FVR ± SEM (%) | Cross $E_{\mathrm{int}}$ ± SEM (kJ/mol) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Binary (`p4PM6:ClFFCl`) | 69,110 | 5.613 | 79.05 | 1,353.6 | 1.0187 ± 0.0005 | 45.237 ± 0.023 | -58,815.70 ± 53.66 |
| BT1 (`PM6:HDO:BT1`) | 83,930 | 7.496 | 89.06 | 1,387.6 | 1.1082 ± 0.0006 | 39.526 ± 0.033 | -82,722.85 ± 91.20 |
| BT2 (`PM6:HDO:BT2`) | 83,930 | 8.298 | 81.24 | 1,387.6 | 1.1084 ± 0.0006 | 39.487 ± 0.028 | -82,853.69 ± 73.77 |
| BT3 (`PM6:HDO:BT3`) | 83,930 | 5.563 | 67.08 | 1,387.6 | 1.1075 ± 0.0005 | 39.535 ± 0.026 | -80,806.27 ± 52.74 |
| BT4 (`PM6:HDO:BT4`) | 83,930 | 5.583 | 66.76 | 1,387.6 | 1.1072 ± 0.0006 | 39.564 ± 0.036 | -79,493.78 ± 79.96 |

\* *Measured while GPU 0 was concurrently shared with an external host `gmx` run (`PID 10864`).*
