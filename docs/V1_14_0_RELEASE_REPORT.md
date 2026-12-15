# DynaMol v1.14.0 Release & Verification Report

**Release Date**: 2026-12-15  
**Scope**: True Non-Blocking Multi-Stream CUDA REMD & REUS (`dynamol wham`), GPU-Native Env Cutoff Sphere ML/MM (Zero Full-Box D2H Copy) + Onsager Reaction-Field, and Peierls Off-Diagonal Dynamic Disorder + Transient Localization Theory (TLT) Transport Engine.

---

## 1. Summary of Engineering & Scientific Upgrades

1. **v1.13.0 Independent Audit Residual Closure**:
   - **M4 Active-Mass Evaporation Momentum (`crates/dynamol-cli/src/run.rs`)**: `final_momentum_amu_nm_ps` now sums over `dyn_state_opt.masses` after molecule deletion, eliminating length/mass mismatch after solvent evaporation. Cross-checked against `.gro` surviving velocities (`40/52` surviving atoms after 4 evaporated waters): `max|ΔP| = 1.532e-03 amu·nm/ps`.
   - **`--demux-out` Resume Protection (`crates/dynamol-cli/src/remd.rs`, `dynamol-io/src/{xtc,traj}.rs`)**: Added `XtcWriter::open_append` and `TrajWriter::open_append`, validating header magic and binary frame counts (`count_trajectory_frames_strided`) before permitting seamless append (`4/4` decoded XTC/DMTJ frames). On checkpoint rollback where `last_round > r0`, existing files are never truncated; writes segmented `_rXXXXXX` binary tracks (`2` new frames matched 1:1 by `replica_index_r000002.csv`) alongside `replica_index_history_r000002.csv` and `demux_segments.json`.

2. **Non-Blocking Multi-Stream CUDA REMD & REUS -> WHAM (`resident_m3.cu`, `resident.rs`, `remd.rs`, `wham.rs`, `sdk.py`)**:
   - Migrated all `f64` compute kernels, `cufftSetStream(h->fft_plan_z, h->stream_nb)`, setup/update copies, virtual-site checks, and memory transfers onto per-instance `cudaStreamNonBlocking` (`h->stream_nb`), eliminating implicit stream-0 serialization and global `cudaDeviceSynchronize()`.
   - Measured on an 8-replica (`T = 300..370 K`) 484-atom polar solute + TIP3P water benchmark:
     - **CUDA `f64`**: `201.3 step/s` (1 stream) $\to$ **`927.4 step/s`** (8 streams) = **`4.61x` speedup**.
     - **CUDA `--fast` (CUDA Graph)**: `4498.4 step/s` (1 stream) $\to$ **`9439.2 step/s`** (8 streams) = **`2.10x` speedup**.
   - Added `--mode reus --umbrella-centers z0,z1,... --umbrella-k <k>` (and `--fast`, `--nstcouple`) with exact Metropolis bias swap $\Delta = \beta [(U_{\text{umb},i}(x_j) + U_{\text{umb},j}(x_i)) - (U_{\text{umb},i}(x_i) + U_{\text{umb},j}(x_j))]$, exporting `pmf_win_*.csv` & `windows.json` (with `temperature_k` auto-read by `dynamol wham`). Verified analytical double-well PMF recovery in Rust tests plus 6-window water-vapor slab REUS (`CPU` `3` round-trips, `CUDA f64` `3` round-trips, `CUDA --fast` `2` round-trips; WHAM $\Delta F \approx 12.5\text{–}16.1\text{ kJ/mol}$).

3. **GPU-Native Environment Cutoff Sphere ML/MM & Onsager Reaction-Field (`resident_m3.cu`, `resident.rs`, `run.rs`, `mlmm.py`)**:
   - Implemented device kernels `k_mark_subset_mask` and `k_gather_env_atoms` (exact 27-image triclinic MIC) with out-of-range subset bounds guards, transferring only compact `(indices, positions, charges)` arrays instead of copying all full-box coordinates/velocities D2H per step.
   - Added $C^1$-continuous force-shifted Onsager Reaction-Field (`coulomb_scheme="reaction_field"`, `eps_rf`) plus constructor parameter validation and covalent cut `excluded_pairs` across ML/MM adapters (`mlmm.py`):
     - Central finite-difference error (orthogonal + skewed triclinic): **`4.26e-08`** (`< 1e-6`).
     - Newton's 3rd law residual ($\|\sum \mathbf{F}\|$): **`5.73e-14`** (`< 1e-10`).
     - `eps_rf = 1.0` vs `shifted_force` parity: **`2.84e-14`**.
   - Verified on a **2,104-atom** water box (`700` waters + solute) on CUDA GPU (`env_cutoff_nm = 0.65 nm`):
     - Compact env selection: **`99 / 2104` atoms** (**`95.3%` D2H bandwidth reduction**), exact `0` missing/extra atoms vs full-box scan, **`0.00e+00`** per-atom pos/charge error, active SPME + `--minimize-steps` smoke clean.
     - 500-step vs 1000-step CUDA NVE ($\Delta t = 0.50\text{ fs}$ vs $0.25\text{ fs}$): $\Delta t$-convergence ratio **`2.04x`** (`> 1.8x`) and total momentum drift **`1.26e-12 amu·nm/ps`** (`< 1e-10`).

4. **Peierls Off-Diagonal Dynamic Disorder & Transient Localization Theory (TLT) (`morphology.rs`, `analyze.rs`, `main.rs`, `sdk.py`)**:
   - Added `--dynamic-disorder` (`DynaMolEngine.transport(..., dynamic_disorder=True)`) tracking pair transfer integrals $J_{ij}(t)$ and site energies $E_i(t)$ across consecutive MD frames: computes Bessel-corrected Peierls fluctuations $\sigma_J$, relative coupling $g_{\text{Peierls}} = \sigma_J / \langle |J| \rangle$, $\lambda_{\text{Peierls}}$, normalized autocorrelations $C_J(\tau), C_E(\tau)$, intermolecular relaxation time $\tau_{\text{vib}}$ (with explicit `tau_vib_clamped` and `acf_dt_ps` metadata), and exports `dynamic_disorder.csv` + `dynamic_disorder_tlt` JSON.
   - Solves per-frame 3D $\pi$-$\pi$ tight-binding Hamiltonians ($H_{ii} = E_i, H_{ij} = -J_{ij}$) via exact connected-component decomposition (`symmetric_eigen_exact` up to $M_c \le 1200$ per cluster; zero rank/cluster collapse), thermally weighted Kubo velocity-operator response $L_{\text{loc}}^2$, and $\mu_{\text{TLT}} = \frac{e}{k_B T} \frac{L_{\text{loc}}^2}{2\tau_{\text{vib}}}$.
   - Benchmarked all 5 real OPV blend trajectories (`Binary`, `BT1..BT4`, 21 production frames each): captured polymer hole delocalization ($L_{\text{loc},h} = 2.81\text{–}4.81\text{ nm}$, peaking in `BT3` with $\mu_{\text{TLT},h} = 11.4\text{ cm}^2/\text{V}\cdot\text{s}$) vs localized NFA electron transport ($L_{\text{loc},e} = 0.14\text{–}0.71\text{ nm}$, $\mu_{\text{TLT},e} = 0.013\text{–}0.290\text{ cm}^2/\text{V}\cdot\text{s}$).

---

## 2. Benchmark Summary & Summary Figure

![DynaMol v1.14.0 Verification Summary](images/v1_14_0_multistream_reus_gpumlmm_tlt.png)

| System | Hole $\sigma_J$ (meV) | Elec $\sigma_J$ (meV) | $g_{\text{Peierls}}$ (h/e) | $L_{\text{loc}}$ (h/e, nm) | $\mu_{\text{Marcus,stat}}$ (h, $\text{cm}^2/\text{Vs}$) | $\mu_{\text{Marcus,pol}}$ (h, $\text{cm}^2/\text{Vs}$) | $\mu_{\text{TLT}}$ (h/e, $\text{cm}^2/\text{Vs}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Binary** | 0.64 | 0.62 | 0.16 / 0.16 | 2.808 / 0.710 | $4.68\times 10^{-1}$ | $3.07\times 10^{-1}$ | `4.53e+00` / `2.90e-01` |
| **BT1** | 0.59 | 0.63 | 0.16 / 0.15 | 3.851 / 0.293 | $6.59\times 10^{-1}$ | $4.38\times 10^{-1}$ | `8.12e+00` / `5.26e-02` |
| **BT2** | 0.70 | 0.72 | 0.18 / 0.21 | 3.802 / 0.340 | $6.53\times 10^{-1}$ | $5.05\times 10^{-1}$ | `8.16e+00` / `6.69e-02` |
| **BT3** | 0.62 | 0.76 | 0.17 / 0.18 | 4.805 / 0.321 | $7.82\times 10^{-1}$ | $6.45\times 10^{-1}$ | `1.14e+01` / `5.11e-02` |
| **BT4** | 0.55 | 0.65 | 0.14 / 0.18 | 3.595 / 0.143 | $8.17\times 10^{-1}$ | $6.05\times 10^{-1}$ | `8.23e+00` / `1.32e-02` |
