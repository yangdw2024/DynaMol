# DynaMol v1.9.0 Release & Scientific Verification Report

**Date**: 2026-12-14  
**Version**: `1.9.0`  
**Scope**: Un-contended v1.8.0 Baseline Closure (`145.70 ns/day`), CUDA Graph Resident Burst Capture & Replay (`resident_m3.cu`), Bounded-Memory Streaming `dynamol analyze` (`dynamol-io` + `analyze.rs`), OPV 3D Voxel Domain Purity / 3D $\pi$-$\pi$ Percolation / Marcus kMC Transport (`morphology.rs`, `dynamol transport`), CHARMM `[ cmaptypes ]` / `[ cmap ]` Bicubic Splines, Z-COM Umbrella Sampling (`--pull-z` / `--pmf-out`), Python SDK (`DynaMolEngine`), and Independent Audit Remediation.

---

## 1. Step 0: Un-contended v1.8.0 Baseline Closure

With GPU 0 (`NVIDIA GeForce RTX 5060 Ti`, `8,151 MiB`) confirmed idle (`0 %` utilization), `verification/verify_v1_8_0_features.py` ran cleanly under default `--min-ns-day 120.0` with zero contention:
- **Check 1 (Force-field tables `comb-rule = 1/2` vs `gmx_d`)**:
  - `comb-rule = 1`: `gmx_d U = 1277.554594 kJ/mol`; `cpu |dU| = 3.004e-7`, `cuda_f64 |dU| = 3.014e-7`, `cuda_fast |dU| = 8.051e-5 kJ/mol`.
  - `comb-rule = 2`: `gmx_d U = 1377.857226 kJ/mol`; `cpu |dU| = 1.799e-7`, `cuda_f64 |dU| = 1.788e-7`, `cuda_fast |dU| = 6.700e-5 kJ/mol`.
- **Check 2 (`dynamol rerun` vs `gmx_d -rerun`, 7 Triclinic Frames)**: `cpu_f64 max|dU| = 4.942e-7`, `cuda_f64 max|dU| = 4.947e-7`, `cuda_fast max|dU| = 1.484e-4 kJ/mol`.
- **Check 3 (`83,930`-atom `PM6:HDO:BT1`, `4 fs` `--hmr 3.0`, `64³` SPME, `r_cut = 1.2 nm`)**: **`145.70 ns/day`** un-contended wall throughput (`1,387.6 MiB` VRAM, `0` rebuilds, `21` frames passed `gmx_d check`, NVE `dE/KE = 0.0062`; `all-bonds` GPU CSR LINCS: `17.57 ns/day`; `2 fs` baseline: `64.11 ns/day`).
- **Check 4 (`dynamol analyze`, `17` eq-post frames, 9 CSVs)**: **`10.736 s`** (`< 20 s` gate), `rho_4fs = 1.1073` vs `rho_2fs = 1.1046 g/cm^3` (`rel = 0.2383%`).
- **Check 5 (`--mdp` & Co-solvent `CF,DIO` evaporation)**: `MDP parity |dU| = 0.00e+00`, `6` solvent molecules removed (`14 -> 8` atoms).

---

## 2. Summary of v1.9.0 Capabilities & Audit Fixes

1. **CUDA Graph Resident Burst Capture & Replay (`crates/dynamol-cuda/src/resident_m3.cu`)**:
   - Captures fixed-topology, non-rebuild `dynamol_cuda_resident_run_burst` segments via `cudaStreamBeginCapture` / `cudaGraphInstantiate` / `cudaGraphLaunch` when Graph execution is enabled (`DYNAMOL_CUDA_GRAPH=0` to disable).
   - Routes time step, bath scaling, and box scaling factors through pinned-host staged `GraphStepParams` updates (`h_pinned_gp` -> `d_graph_params`), hashes `dt` in graph cache keys, and invalidates cached graphs cleanly via `clear_graph_cache` across `set_frame`, `set_posres`, `set_walls`, `set_cmaps`, `set_umbrella`, and `resize_cell`.
2. **Bounded-Memory Streaming Trajectory Reader (`crates/dynamol-io/src/{xtc.rs,traj.rs}`, `crates/dynamol-cli/src/analyze.rs`)**:
   - Added `count_xtc_frames_strided`, `for_each_xtc_chunk`, `count_trajectory_frames_strided`, and `for_each_trajectory_chunk` with EOF file-length truncation guards.
   - `dynamol analyze` streams large `.xtc` and `.dmtj` trajectories in bounded `16`-frame chunks (`DYNAMOL_ANALYZE_STREAM=0` opt-out) before emitting identical statistics, order parameters, radial profiles, and Block/SEM CSVs.
3. **OPV Mesoscale Morphology & Marcus kMC Charge Transport (`crates/dynamol-cli/src/morphology.rs`, `main.rs`, `analyze.rs`)**:
   - Added `dynamol analyze --morphology-adv [--transport]` and standalone `dynamol transport` subcommand.
   - Evaluates 3D voxel Domain Purity (`donor_rich_purity`, `acceptor_rich_purity`, `mean_domain_purity`), periodic D/A interface surface area & `S/V` (`domain_purity.csv`), triclinic $\pi$-$\pi$ conjugated-core network & 3D Z-spanning percolation (both bulk PBC wrap and thin-film `>= 0.75 * film_z_span` in `percolation_clusters.csv`), and BKL kinetic Monte Carlo Marcus mobility (`mu_h`, `mu_e` in `marcus_kmc_transport.csv`) with symmetric geometric-mean `template_v0_ev` fallback and `--coupling-json` dimer coupling input.
4. **CHARMM `[ cmaptypes ]` / `[ cmap ]` Bicubic Splines (`crates/dynamol-core/src/cmap.rs`, `dynamol-io/src/top.rs`, `dynamol-cpu/src/bonded.rs`, `dynamol-cuda/src/resident_m3.cu`)**:
   - Supports `\` line continuations and multi-line grids in `[ cmaptypes ]`, `bond_type`-based CMAP resolution, periodic C2 cubic spline precomputation (`bcucof` 16-coefficient patches), triclinic MIC links, analytical forces & virial, and `NaN`/overflow error flags on GPU.
5. **Z-COM Umbrella Sampling & Python SDK (`crates/dynamol-cpu/src/engine.rs`, `crates/dynamol-cuda/src/resident_m3.cu`, `crates/dynamol-cli/src/{run.rs,rerun.rs}`, `packaging/pypi/src/dynamol/sdk.py`)**:
   - Added `--pull-z`, `--pull-k`, `--pull-group`, `--pull-ref`, `--umbrella`, and `--pmf-out` (including streaming multi-segment `_v*.xtc` evaporation trajectories and `rerun` `"umbrella"` energy reporting), with PBC COM unwrapping and `z0` branch-cut wrapping.
   - Added `DynaMolEngine` in `packaging/pypi/src/dynamol/sdk.py` exposing `.run()`, `.analyze()`, `.transport()`, `.rerun()`, and `.inspect()`.
6. **Independent Audit Remediation (`13` fixes verified end-to-end)**:
   - Switched GPU `k_res_umbrella_impl` COM & force reductions to `atomicAdd`, aligned PBC COM unwrapping + `(z_a - z_b - z0)` wrapping across CPU/GPU, added `NaN`/`ERR_FORCE_OVERFLOW` checks in GPU CMAP kernels, moved burst scalar updates through pinned host memory, unconditionally cleared CUDA graphs in `set_posres`, guarded XTC EOF truncation seeks, removed duplicate `frame_meta.push` in `analyze.rs`, added thin-film percolation and full triclinic `cell.fractional`/`mic_cell` + Jacobi eigenvector support in `morphology.rs`, supported hyphenated group names in `run.rs`, exposed `"umbrella"` in `rerun.rs`, and enforced Rust + Python bounds validation across FFI/CLI entry points.

---

## 3. Quantitative Verification Results (`v1.9.0`)

### 3.1 Build, Clippy, Unit/Integration Tests & Hygiene Gates
- `cargo test --release --workspace --exclude dynamol-cuda --locked --offline`: **PASS** (`68` passed: `dynamol-cli` `4+3+4`, `dynamol-core` `2`, `dynamol-cpu` `22`, `dynamol-io` `22`, `dynamol-oracle` `4+2+5`, including `cmap_and_umbrella_fd_force_and_virial` and `z_percolation_handles_periodic_chain_and_thin_film_and_marcus_rate`)
- `cargo test --release --workspace --all-features --locked --offline`: **PASS** (`78` passed: CPU-only `68` + `dynamol-cuda` `5+5`)
- `cargo clippy --release --workspace --all-features --all-targets --locked --offline -- -D warnings`: **PASS** (`0` warnings)
- `python -B verification/verify_l1.py` & `python -B verification/check_lj_reference.py`: **PASS** (`passed: true`)
- `python -B verification/verify_v1_8_0_features.py`: **PASS** (`84k 4fs HMR: 145.70 ns/day`)
- `repo_redlines_audit.py .`: **PASS** (`ERRORS=0 | WARNS=0`)

### 3.2 `verification/verify_v1_9_0_features.py` (All 5 Checks Passed)
- **Check 1 (CUDA Graph Capture/Replay on 83,930-atom `PM6:HDO:BT1`, `--fast --hmr 3.0 --dt 0.004`, `64³` SPME, Async `.xtc`)**:
  - `20`-step accuracy check: `rel_dU = 7.590e-8`.
  - Non-Graph (`DYNAMOL_CUDA_GRAPH=0`): `125.41 ns/day` (`2.756 ms/step`, wall `14.15 s`, `1,387.6 MiB` VRAM, `0` rebuilds).
  - CUDA Graph: **`134.75 ns/day`** (`2.565 ms/step`, wall `13.20 s`, `1,387.6 MiB` VRAM, `0` rebuilds).
- **Check 2 (Streaming Chunked `dynamol analyze` on 210-frame / 168-prod-frame 84k `.xtc`)**:
  - Full-load mode (`DYNAMOL_ANALYZE_STREAM=0`): peak RSS **`545.8 MiB`** (`65.15 s`).
  - Streaming mode (`16`-frame chunks): peak RSS **`162.5 MiB`** (**`70.2%` RSS reduction**, `72.58 s`), `max|d_obs| < 1e-12` across all observables and CSV columns.
- **Check 3 (OPV Morphology & Marcus kMC Transport on Isolated `Binary` + `BT1..BT4`)**:

| System | Mean Purity | D/A Interface $S/V$ ($\text{nm}^{-1}$) | $P_{\text{perc}}$ (D / A) | Coord (D / A) | $\mu_h$ ($\text{cm}^2\text{V}^{-1}\text{s}^{-1}$) | $\mu_e$ ($\text{cm}^2\text{V}^{-1}\text{s}^{-1}$) |
|---|---:|---:|---|---:|---:|---:|
| Binary (`p4PM6:ClFFCl`) | 0.925 | 1.466 | 1.00 / 1.00 | 10.92 / 11.56 | $5.086 \times 10^{-1}$ | $7.875 \times 10^{-2}$ |
| BT1 (`PM6:HDO:BT1`) | 0.981 | 0.371 | 1.00 / 0.00 | 15.18 / 2.37 | $8.079 \times 10^{-1}$ | $1.824 \times 10^{-4}$ |
| BT2 (`PM6:HDO:BT2`) | 0.983 | 0.363 | 1.00 / 0.00 | 14.68 / 2.55 | $8.185 \times 10^{-1}$ | $1.826 \times 10^{-3}$ |
| BT3 (`PM6:HDO:BT3`) | 0.981 | 0.381 | 1.00 / 0.00 | 15.38 / 2.79 | $8.721 \times 10^{-1}$ | $4.229 \times 10^{-4}$ |
| BT4 (`PM6:HDO:BT4`) | 0.983 | 0.358 | 1.00 / 1.00 | 14.75 / 2.47 | $9.630 \times 10^{-1}$ | $1.142 \times 10^{-4}$ |

- **Check 4 (CHARMM `[ cmaptypes ]` / `[ cmap ]` vs WSL `gmx_d`)**:
  - Reference `gmx_d`: `U = -1.322770 kJ/mol`.
  - `cpu_f64`: `|dU| = 8.285e-7 kJ/mol`, `f_rel = 8.684e-7`.
  - `cuda_f64`: `|dU| = 8.285e-7 kJ/mol`, `f_rel = 8.684e-7`.
  - `cuda_fast`: `|dU| = 1.042e-6 kJ/mol`, `f_rel = 8.717e-7`.
- **Check 5 (Umbrella Sampling `--pull-z` / `--pull-k` / `--umbrella` / `--pmf-out`)**:
  - Analytical check across `cpu_f64`, `cuda_f64`, `cuda_fast`: `|dU| = 1.243e-14`, `|dF| <= 8.527e-14`.
  - 3-window NVT harmonic pull (`z0 -> <z>`): `(0.45, 0.4881)`, `(0.65, 0.6500)`, `(0.85, 0.8119)` matching expected spring restoration + `--pmf-out` CSV generation.
