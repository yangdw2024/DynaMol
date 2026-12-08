# DynaMol v1.4.0 Release Report

**Date**: 2026-12-07  
**Version**: `1.4.0` (strict SemVer minor upgrade over `v1.3.0`)  
**Scope**: GPU displacement-triggered adaptive neighbor-list safety guard, GPU-native M4 solvent evaporation absorption-zone probing, and analytical 3-body rigid water constraints (`[ settles ]` / SETTLE) across CPU `f64` and CUDA `f64`/`--fast`.

---

## 1. Key Engineering Deliverables

1. **GPU Displacement-Triggered Verlet Neighbor-List Guard (`dynamol-cuda`, `dynamol-cli`)**
   - Added warp-ballot displacement monitoring (`k_check_disp_f32`) comparing unwrapped `d_pos` against affinely barostat-scaled reference coordinates (`d_nblist_ref_pos`, `k_res_apply_baro_ref_f32`), tracking cumulative minimum box contraction (`nb_min_scale`, `nb_build_rlist`) and checking the exact `0.5 * eff_skin` Verlet criterion at burst boundaries so high-temperature annealing (`400–600 K`) and large `nstlist = 20..40` stay guarded with zero mid-burst sync overhead.
   - Added `gpu_nb_rebuilds` and `gpu_nb_disp_rebuilds` telemetry to `dynamol run` JSON output.

2. **GPU-Native M4 Solvent Evaporation Probe (`dynamol-cuda`, `dynamol-cli`)**
   - Added `k_probe_evap_z`, `set_evap_watch`, and `probe_evap` to detect absorption-zone COM crossings (`z_com >= z_absorb - 1e-12`) directly on GPU before invoking full D2H coordinate/velocity readbacks and topology hot-rebuild.
   - Added `gpu_evap_probes` and `gpu_evap_d2h_skipped` telemetry to `dynamol run` JSON output.

3. **Analytical SETTLE Rigid 3-Body Constraints (`dynamol-io`, `dynamol-cpu`, `dynamol-cuda`, `dynamol-cli`)**
   - Added `[ settles ]` parsing (`funct = 1`, `0 < dHH < 2*dOH` validation) and full 3-pair intra-water exclusion graph construction (`ow–hw1`, `ow–hw2`, `hw1–hw2`).
   - Implemented clean-room Miyamoto–Kollman (1992) analytical `f64` SETTLE in `dynamol-cpu::settle::SettleSystem` and `k_res_settle<CalcVir>` (`dynamol-cuda`) with exact symmetric constraint virial, exact 3×3 SPD RATTLE velocity projection, fail-closed `NaN`/degeneracy/disjointness guards, automatic LINCS exclusion for SETTLE atoms, and M4 evaporation hot-rebuild + DOF accounting.

---

## 2. Verification Summary (`verification/verify_v1_4_0_features.py`)

| Check | System & Setup | Result |
| :--- | :--- | :--- |
| **GPU Displacement NB Guard** | 216-water TIP3P @ `550 K`, `nstlist = 40`, `nstcouple = 10` | `disp_triggered > 0`, stable temperature & PE vs `nstlist = 1` (zero missed pairs) |
| **GPU-Native M4 Evap Probe** | 24-water 2D slab (`3dc` + dual 9-3 walls, `z_absorb = 3.2 nm`, `--evap-every 5`) | Exact 2-event parity across CPU `f64`, GPU `f64`, GPU `--fast`; `10/12` full D2H readbacks skipped |
| **TIP3P Single-Point vs `gmx_d`** | 216-water TIP3P (648 atoms), `rc = 0.85 nm`, `SPME 24³`, `DispCorr = EnerPres` | `\|dU_cpu\| = \|dU_gpu64\| = 1.31e-5 kJ/mol`, `rel_fast = 2.30e-6`, `cpu_vs_gpu64 F = 1.55e-11` |
| **TIP3P NVE + Geometry Residual** | 200 steps @ `1 fs` from 300 K liquid checkpoint (CPU `f64`, GPU `f64`, GPU `--fast`) | `max\|dOH\| <= 4.02e-16 nm`, `max\|dHH\| <= 3.05e-16 nm` (`< 1e-6 nm`), `rel_dE = 3.99e-4..9.63e-4` |
| **TIP3P NPT Equilibrium Density** | 300 K / 1 bar, 20 ps (`dt = 2 fs`, `DispCorr = EnerPres`, avg 8–20 ps) vs WSL `gmx_d` | DynaMol GPU `--fast` `0.9861 g/cm³` (`T = 302.4 K`) vs WSL `gmx_d` `0.9768 g/cm³` (`\|Δρ\| = 0.0093 g/cm³`) |
| **Organic (LINCS) + Water (SETTLE)** | Mixed ethane (LINCS) + 36 TIP3P (SETTLE) interface | SP `\|dU\| = 2.02e-7 kJ/mol` vs `gmx_d`; 200-step GPU `--fast --lincs`: `max\|dOH\| = 2.36e-16 nm` |

---

## 3. Independent Audit & Governance Disclosure

- **Independent Read-Only Audit (`v1.4.0 Physics Auditor`)**: Identified 0 Critical, 2 High (cumulative barostat box-contraction skin erosion `nb_min_scale`; burst flag check latency headroom & `nb_disp_rebuilds` periodic-boundary overcount), 4 Medium (`hw1–hw2` exclusion when `nrexcl < 2`; SETTLE–SETTLE/SETTLE–LINCS atom disjointness; `NaN`-safe negated range guards; dynamic `gmx_d` path resolution), and 4 Low findings. All 10 findings were resolved and re-verified prior to release.
- **External Codex CLI Disclosure**: Local OpenAI Codex CLI remains quota-exhausted until `2027-01-01`; independent review was conducted via an isolated read-only `research` subagent.
- **Failure Ledger**: `docs/FAILURE_LEDGER.md` has `OPEN = 0`.
