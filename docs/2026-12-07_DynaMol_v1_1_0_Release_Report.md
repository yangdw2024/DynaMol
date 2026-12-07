# DynaMol v1.1.0 Release & Verification Report

- **Date**: 2026-12-07
- **Workspace Version**: `1.1.0` (Branch: `main`, SemVer minor release over `v1.0.0`)
- **Governance Baseline**: `AGENTS.md`, `PHYSICS_SPEC.md`, `ACCEPTANCE_CRITERIA.md`, `docs/FAILURE_LEDGER.md` (`OPEN = 0`)

---

## 1. Key Capabilities Added in `v1.1.0`

1. **Full Triclinic PBC in CUDA (`ResidentGpuEngine`) & `dynamol analyze`**:
   - Upgraded `ResidentGpuEngine` (`--deterministic` `f64` and `--fast` 8×8 spatial cluster tiling + `CUFFT_R2C/C2R` SPME + bonded/excl/1-4/LINCS/C-rescale) to support arbitrary reduced triclinic cells (`|bx| <= 0.5*ax`, `|cx| <= 0.5*ax`, `|cy| <= 0.5*by`) with exact $H^{-1}$ / $H^{-T}$ reciprocal vectors, triclinic Nyquist Hermitian symmetry protection for `CUFFT_C2R`, dynamic perpendicular-height cell stencils, and zero overhead on orthogonal cells.
   - Upgraded `dynamol analyze` (`for_each_pair_within`, equal-volume fractional Bondi FVR, molecular plane normals, COM MSD unwrapping) to exact triclinic MIC, removing the orthogonal fail-closed restriction.
2. **Pure-Rust GROMACS `.xtc` Native Writer (`dynamol-io::xtc::XtcWriter` & `dynamol export --format xtc`)**:
   - Clean-room XDR + 1995 compressed 3DFCOORD encoder supporting orthogonal and triclinic boxes, `natoms <= 9`, `large_box`, adaptive `MAGICINTS` step compression, and 4-byte XDR padding.
3. **M4 Multi-Version Evaporation Analysis Closure**:
   - `dynamol run` writes `<traj>.topo.json` per-`topology_version` molecule-block manifests on evaporation runs; `dynamol analyze` dynamically resolves per-version `FrameTopology` (plus legacy single-solvent fallback), per-frame variable-$N$ RDF/IE normalizations, and per-frame `molecule_counts_by_template` time series.

---

## 2. Quantitative Verification Results

| Verification Suite | Test System & Protocol | Observed Result | Status |
| :--- | :--- | :--- | :--- |
| **Triclinic Single-Point & NPT (`verify_v1_1_0_triclinic.py`)** | 1,287-atom `PM6:HDO:BT1`, skewed triclinic `[5.777, 5.537, 4.826]` with tilt `[1.7331, 1.1554, 1.38425]` (`30%/20%/25%` shear), `48^3` SPME, `DispCorr=EnerPres` | GPU `f64` vs CPU: `6.37e-12 kJ/mol`; GPU `f64` vs WSL `gmx_d`: `2.09e-6 kJ/mol`; GPU `--fast` rel PE: `6.41e-7`; 3×3 Virial max diff: `2.41e-11` (`f64`) / `2.85e-3` (`--fast`); 2,000-step triclinic NPT: `290.9 ns/day`, `T = 304.6 K`; triclinic `analyze` (`11` frames, `FVR = 0.9421`) | **PASS** |
| **Pure-Rust `.xtc` Writer Interop** | Exported 11-frame triclinic `.xtc` & 251-frame 5.0 ns `.xtc` checked via WSL `gmx_d check` | `gmx_d check`: `1,287` atoms, `0.001 nm` precision, `11/11` & `251/251` frames verified with zero errors; 5 ns `.xtc` = `1.26 MiB` (33% smaller than `.dmtj` v2 `1.87 MiB`) | **PASS** |
| **M4 Multi-Version Evaporation Analysis** | 1,287 -> 1,056 atoms (`HDO` evaporation, `v0 -> v1`), `.dmtj` + `.topo.json` & legacy fallback + multi-version `.xtc` export | Continuous FVR (`0.9427 -> 0.9523`), per-frame `molecule_counts_by_template`, sidecar vs fallback diff `< 1e-12`, 2 per-version `.xtc` files exported | **PASS** |
| **5.0 ns Continuous Real PLY Production (`verify_v1_1_0_5ns_ply.py`)** | 1,287-atom `PM6:HDO:BT1`, `2,500,000` steps @ `dt = 2 fs` (`5.0 ns`), GPU `--fast`, `DispCorr=EnerPres`, GPU LINCS, 300 K V-rescale, 1 bar isotropic C-rescale vs WSL `gmx_d` | Completed `2,500,000` steps (`5,000.0 ps`) cleanly with zero NaN/overflow; box condensed smoothly from `154.4 nm³` to `24.68 nm³` (`[3.135, 3.005, 2.619] nm`), matching GROMACS interaction hierarchy (`HDO--PM6 > BT1--PM6 > BT1--HDO > HDO--HDO`) | **PASS** |

---

## 3. Independent Audit & Honest Cross-Vendor Disclosure

1. **OpenAI Codex CLI Quota Status**: Probed `codex exec --sandbox read-only` (`v0.148.0`); account quota remains blocked until `Jan 1st, 2027 6:44 AM`. External cross-vendor OpenAI review remains transparently deferred.
2. **Isolated Read-Only `v1.1.0 Physics Auditor` Subagent**: Audited all new triclinic CUDA/SPME kernels, `XtcWriter`, and multi-version `analyze.rs` / `run.rs` code. Result: **0 CRITICAL, 0 HIGH, 3 MEDIUM, 3 LOW**.
   - Closed all actionable findings prior to release:
     - **M1**: Zeroed triclinic Nyquist modes in `k_res_spme_kspace_z` and `k_res_spme_kspace_r2c` to preserve strict `CUFFT_C2R` Hermitian symmetry.
     - **M2**: Upgraded all-atom `rdf` normalization (JSON + `rdf.csv`) to exact per-frame `sum(N_f^2 / V_f)` for variable-$N$ evaporation trajectories.
     - **M3**: Fixed `e_per_minority_mol_kj_mol` to divide directly by `min_mol_sum` without clamping mean count to `>= 1.0`.
     - **L1**: Added reduced triclinic skew-bound and `2*rc < min(hx, hy, hz)` validation in `ResidentGpuEngine::new`, plus `nblist_dirty` trigger in `dynamol_cuda_resident_apply_thermo_baro` for large barostat steps (`|mu - 1| > 1e-3`).
     - **L2**: Replaced hardcoded `"0"` initial version key in `.topo.json` with dynamic starting `topology_version`.

---

## 4. Final Engineering Gates (`v1.1.0`)

- CPU-only `--workspace --exclude dynamol-cuda --locked --offline` tests + `clippy --all-targets -- -D warnings`: **PASS**
- Full CUDA `--workspace --all-features --locked --offline` tests + `clippy --all-targets -- -D warnings`: **PASS**
- `verify_l1.py`, `check_lj_reference.py`, `verify_v1_1_0_triclinic.py` (post-M1–L2 fixes): **PASS**
- `dynamol.exe --version`: `dynamol 1.1.0`
- `repo_redlines_audit.py .`: `ERRORS=0 | WARNS=0`
- `docs/FAILURE_LEDGER.md`: `OPEN = 0`
