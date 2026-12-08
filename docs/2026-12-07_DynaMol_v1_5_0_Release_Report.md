# DynaMol v1.5.0 Release Report

**Date**: 2026-12-07  
**Version**: `1.5.0` (strict SemVer minor upgrade over `v1.4.0`)  
**Scope**: CHARMM Urey–Bradley angles (`[ angles ] funct = 5`), general bond-length constraints (`[ constraints ] funct = 1`) across CPU `f64` and CUDA `f64`/`--fast`, 84k dense-film GPU throughput acceleration past `60+ ns/day`, and organic/TIP3P water planar bilayer interfacial tension & density-profile validation against WSL `GROMACS 2026.3 double`.

---

## 1. Key Engineering Deliverables

1. **CHARMM Urey–Bradley Angles (`[ angles ] funct = 5`) (`dynamol-io`, `dynamol-cpu`, `dynamol-cuda`, `dynamol-cli`)**
   - Added 4-parameter Urey–Bradley topology parsing and validation (`theta0_deg, k_theta, r13_nm, k_ub`, rejecting `r13 == 0.0 && k_ub != 0.0`), analytical CPU `f64` potential/gradient/virial (`Potential::UreyBradley`) verified by finite-difference and affine-strain unit tests, `UbAngleGpu` + CUDA `k_res_ub_angles` (`f64`) / `k_res_ub_angles_f32` (`--fast`), and `dynamol bonded-point` diagnostic support.

2. **General Bond-Length Constraints (`[ constraints ] funct = 1`) (`dynamol-io`, `dynamol-cpu`, `dynamol-cuda`, `dynamol-cli`)**
   - Integrated `[ constraints ] funct = 1` into `normalize.rs` `nrexcl` exclusion-graph resolution identically to `[ bonds ]`, automatically excluded overlapping harmonic `[ bonds ]` entries, rejected duplicate constraints and `[ constraints ]`–`[ settles ]` overlaps (in both `run.rs` and `ResidentGpuEngine::new`), enforced automatic LINCS activation and DOF subtraction even without `--lincs`, preserved explicit constraints across M4 evaporation hot-rebuilds, and increased `k_res_lincs_project` to 32 iterations on GPU for coupled constraint convergence.

3. **GPU 84k Steady-State Throughput Optimization (`dynamol-cuda`)**
   - Replaced the single-thread-per-cluster neighbor-list builder with warp-per-cluster shared AABB / warp-ballot compaction (`k_build_cluster_nblist`), added isotropic `0.35 * rlist` Z-column sizing (`choose_axis`), packed `d_ewald_tab` into single 128-bit `float4` loads, unrolled `k_res_lincs_star` (`m < 4`) to eliminate its `384`-byte local stack frame, and added `fast_star_only_vel` (`k_res_lincs_star<false, true>`) skipping intermediate `k_res_finalize_vel_ke_t<false>` kernel launches inside bursts.
   - Accelerated the 83,930-atom `PM6:HDO:BT1` dense dry-bulk production benchmark (`r_cut = 1.2 nm`, `64³` SPME, `LINCS`, `DispCorr = EnerPres`) from `52.42–57.34 ns/day` to **`61.97–62.26 ns/day @ 2 fs`** within **`1,385.6 MiB`** peak VRAM (`rel_U = 1.79e-7`).

4. **Organic / TIP3P Interface Verification & Pressure Tensor Telemetry (`dynamol-cpu`, `dynamol-cli`, `verification/verify_v1_5_0_features.py`)**
   - Exposed `pressure_diag_bar: [P_xx, P_yy, P_zz]` in `StepRecord` and `dynamol run` trajectory JSON output for planar interfacial tension evaluation $\gamma = 0.05 \langle L_z (P_{zz} - \frac{1}{2}(P_{xx}+P_{yy}))\rangle$.

---

## 2. Verification Summary (`verification/verify_v1_5_0_features.py`)

| Check | System & Setup | Result |
| :--- | :--- | :--- |
| **Urey–Bradley + `[ constraints ]` Single Point** | 24 CHARMM propane molecules (`264` atoms), skewed triclinic box, `25³` SPME, `rc = 0.95 nm`, `DispCorr = EnerPres` | `\|dU_cpu\| = \|dU_gpu64\| = 1.70e-7 kJ/mol` vs `gmx_d`; `max\|dF_gpu64_cpu\| = 3.20e-12`; `rel_U_fast = 2.33e-9`; overlap exclusion `0.00e+00`; UB virial `max\|dVir\| = 2.99e-5` vs `gmx_d` |
| **Auto-LINCS NVE + Constraint Residual** | 200 steps @ `1 fs` from 300 K equilibrated triclinic fixture **without** `--lincs` | `max\|db_CH\| = 1.99e-7 nm` (CPU `f64`), `5.31e-13 nm` (GPU `f64`), `6.09e-15 nm` (GPU `--fast`); `rel_dE = 3.28e-3..4.71e-3` |
| **Dense 84k Dry-Bulk Throughput** | 83,930-atom `PM6:HDO:BT1`, `r_cut = 1.2 nm`, `dt = 2 fs`, `64³` SPME, `LINCS`, `DispCorr = EnerPres`, `nstlist = 20` | **`61.97–62.26 ns/day`** (`2.78–2.79 ms/step`), `1,385.6 MiB` VRAM (`< 1.5 GiB`), `rel_U = 1.79e-7`, `250` periodic rebuilds, `0` displacement rebuilds |
| **Organic / TIP3P Planar Bilayer Interface** | 90 pentanes (UB + `[ constraints ]`) + 648 SETTLE TIP3P (`3,474` atoms), `10 ps` NPT → `40 ps` NVT @ `300 K` | Bulk peaks `max_PENT = 0.595 g/cm³`, `max_TIP3P = 1.020 g/cm³` (`13`/`15` pure bins); interfacial tension `47.53 mN/m` (`T = 300.3 K`) vs WSL `gmx_d` `45.91 mN/m` (`T = 299.8 K`) |

---

## 3. Independent Audit & Governance Disclosure

- **Independent Read-Only Audit (`v1.5.0 Physics Auditor`)**: Returned **PASS** with **0 Critical, 0 High, 0 Medium**, and 3 Low findings (legacy `dynamol bonded-point` omitting `angles/5`, unused `CellMatF` parameter on `k_res_ub_angles_f32` / missing `ResidentGpuEngine::new` LINCS-vs-SETTLE check, and parse-time vs instantiate-time duplicate `[ constraints ]` nuance). Both actionable Low items (`bonded.rs` `angles/5` support and `ResidentGpuEngine::new` LINCS-vs-SETTLE validation + removing the unused CUDA kernel parameter) were fixed prior to final gate execution.
- **External Codex CLI Disclosure**: Local OpenAI Codex CLI remains quota-exhausted until `2027-01-01`; independent review was conducted via an isolated read-only `research` subagent.
- **Failure Ledger**: `docs/FAILURE_LEDGER.md` has `OPEN = 0`.
