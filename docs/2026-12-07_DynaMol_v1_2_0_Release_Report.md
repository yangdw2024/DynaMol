# DynaMol v1.2.0 Release Report

- **Version**: `1.2.0` (SemVer minor release over `1.1.0`)
- **Date**: 2026-12-07
- **Branch**: `main`

---

## 1. Summary of v1.2.0 Deliverables

1. **Full 3×3 Anisotropic Triclinic C-Rescale Barostat (`--anisotropic`)**:
   - Implemented `BarostatMode::Anisotropic` in `dynamol-cpu::ensemble` (`CRescale::compute_matrix`, `CRescale::apply_matrix_to_cell`) and `dynamol-cuda::resident` (`k_res_apply_thermo_baro_aniso`, full 6-component kinetic energy tensor `[ke_xx, ke_yy, ke_zz, ke_xy, ke_xz, ke_yz]` across `k_res_finalize_vel_ke*` and `k_res_com_sub_ke`).
   - Synchronized host/GPU triclinic box reduction (`bx -> cy -> cx` with strict `|tilt| > 0.5 * diag` guard and `nblist_dirty` invalidation) and added fail-closed CLI rejection when `--anisotropic` is combined with `--3dc` or `--z-walls`.
2. **OPLS-AA Geometric LJ Combination Rule (`comb-rule = 3`)**:
   - Enabled `[ defaults ]` `comb-rule = 3` ($\sigma_{ij} = \sqrt{\sigma_i \sigma_j}$) end-to-end in `dynamol-io` (topology parsing & generated 1-4 pairs), `dynamol-cpu` (`evaluate_with_comb_rule`, `VerletList::new_with_comb_rule`, `avg_c6`), `dynamol-cuda` (`f64` & `--fast` kernels), and `dynamol analyze` Interaction Energy.
3. **GPU LJ `ForceSwitch` + Exact Analytical `DispCorr = EnerPres`**:
   - Implemented `Modifier::ForceSwitch { start }` in both GPU `f64` (`k_nonbonded_sr_f64`) and GPU `--fast` 8×8 spatial cluster tiling (`d_lj_fsw_table`).
   - Upgraded `dynamol-cpu::engine::dispersion_correction` with exact analytical energy and virial integrals for `ForceSwitch` matching WSL `GROMACS 2026.3 double` to sub-micro-kJ/mol precision.
4. **Direct Native `.xtc` Streaming & Cross-Version M4 Evaporation MSD**:
   - `dynamol run --traj-out <path.xtc>` and `dynamol workflow` (`"traj_format": "xtc"`) write native GROMACS `.xtc` trajectories directly without secondary conversion.
   - Extended `<traj>.topo.json` sidecar with 1-based `surviving_mol_ids` per `topology_version` so `dynamol analyze` maintains continuous unwrapped COM MSD tracks for all non-evaporated molecules across M4 evaporation events.
5. **1.0 ns Dense 83,930-Atom `PM6:HDO:BT1` GPU `--fast` Annealing Validation & Hardware Guard Hardening**:
   - During dense cooling (`380 K -> 300 K`) at `r_cut = 1.2 nm`, the hardware safety guard `ERR_NBLIST_OVERFLOW (flags=64)` cleanly caught a cluster exceeding `kMaxCjPerCluster = 640`; expanded `kMaxCjPerCluster` to `1280` (+~80 MiB VRAM, zero throughput loss) and resumed Stage 1 idempotently from checkpoint to complete the full 1.0 ns (`500,000` steps @ `dt = 2 fs`) run.

---

## 2. Quantitative Verification Results

### 2.1 Feature Verification (`verification/verify_v1_2_0_features.py`)

| Verification Case | CPU `f64` (kJ/mol) | GPU `f64` vs CPU | GPU `f64` vs WSL `gmx_d` | GPU `--fast` rel PE | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| OPLS-AA `comb-rule = 3` (`PM6:HDO:BT1`, 1,287 atoms) | `5458.198478` | `1.82e-12` | `9.81e-7` | `8.19e-7` | PASS |
| GPU `ForceSwitch` (`rswitch=1.0, rc=1.2`) + `DispCorr=EnerPres` | `5621.660532` | `8.19e-12` | `8.58e-7` | `9.30e-7` | PASS |
| Anisotropic Triclinic NPT + Direct `.xtc` | — | — | `gmx_d check` PASS (`58,444 B`) | `279.54 ns/day` | PASS |
| M4 Cross-Version Evaporation MSD (1 evap, 11 frames) | — | — | Tracks `PM6(1)`, `BT1(1)`, surviving `HDO(1)` | Continuous 11-frame MSD | PASS |

### 2.2 Dense 83,930-Atom `PM6:HDO:BT1` 1.0 ns GPU Annealing (`verification/verify_v1_2_0_84k_1ns.py`)

- **Protocol**: 2-stage `dynamol workflow` (`dt = 2 fs`, `r_cut = 1.2 nm`, `DispCorr = EnerPres`, `SPME 64^3`, GPU LINCS, 3D isotropic C-rescale 1.0 bar, direct native `.xtc` streaming, `stride = 5000` -> 51 frames/stage).
- **Stage 0 (`anneal_heat_300_to_380K`, 250,000 steps = 0.5 ns)**:
  - Throughput: `29.37 ns/day` (`5.88 ms/step`), Peak VRAM: `1,303.6 MiB`, Final $T$: `380.42 K`, Native `.xtc`: `18.42 MB` (**WSL `gmx_d check` PASS**).
- **Stage 1 (`anneal_cool_380_to_300K`, 250,000 steps = 0.5 ns, resumed from `.cpt`)**:
  - Throughput: **`40.01 ns/day`** (`4.32 ms/step`), Peak VRAM: **`1,381.6 MiB`** (`1.35 GiB`), Final $T$: `299.86 K`, Native `.xtc`: `18.42 MB` (**WSL `gmx_d check` PASS**).
- **Morphology Relaxation (`500 -> 1000 ps`, Cooling Stage)**:
  - Box volume contracted smoothly from `976.05 nm^3` to `956.34 nm^3`; 3D Bondi FVR relaxed from `40.11%` to `38.96%`.
  - Inter-template Interaction Energy (`r_cut = 1.0 nm`): `HDO--PM6 = -57,145.1 kJ/mol`, `HDO--HDO = -32,285.5 kJ/mol`, `PM6--PM6 = -26,906.2 kJ/mol`, `BT1--HDO = -14,783.1 kJ/mol`, `BT1--PM6 = -10,140.4 kJ/mol`, `BT1--BT1 = -1,275.9 kJ/mol`.
  - Unwrapped COM diffusion ($D$, 500 ps multi-origin): `PM6 = 3.36e-8 cm^2/s`, `HDO = 2.37e-8 cm^2/s`, `BT1 = 2.34e-8 cm^2/s`.
  - 300-DPI 2×2 summary figure rendered to `.cache/runs/v1_2_0-84k-1ns/fig_v1_2_0_84k_1ns.png`.

---

## 3. Independent Audit & Remediation

An independent read-only audit (`v1.2.0 Physics Auditor`) inspected the full `v1.2.0` diff (note: local OpenAI Codex CLI remains quota-exhausted until `Jan 1st, 2027 6:44 AM`, so an isolated read-only research subagent performed the audit). All 7 findings were resolved before release:
1. **[High]** `resident_m3.cu` `eval_and_step` (`fast_mode`) copied 3 instead of 6 KE tensor slots -> fixed to `k < 6`.
2. **[Medium]** `workflow.rs` non-final annealing segments hardcoded `.dmtj` -> fixed to `.{traj_ext}`.
3. **[Medium]** `run.rs` `.topo.json` `init_ver` could mis-key if evaporation preceded frame 0 -> anchored to `evaporation_events.first().from_version`.
4. **[Medium]** `resident_m3.cu` triclinic reduction tie-break & `nblist_dirty` on tilt shift + `--anisotropic` vs `--3dc`/`--z-walls` guard -> mirrored `Cell::reduced()` exactly and added CLI fail-closed guard.
5. **[Low]** `--lj-modifier force-switch` vs `--cutoff` CLI order dependency -> deferred resolution until after argument parsing.
6. **[Low]** `CRescale::compute_matrix` non-finite/non-positive parameter guard -> added safe identity fallback.
7. **[Low]** `VerletList::new` hardcoded `comb_rule = 2` -> added `VerletList::new_with_comb_rule`.

---

## 4. Known Scope & Limitations

- Anisotropic C-rescale currently rescales positions and cell vectors (matching the existing isotropic C-rescale convention and relying on V-rescale thermostatting for NPT); velocity $\mathbf{M}^{-1}$ rescaling for unthermostatted NPH is deferred.
- Multi-version `.xtc` evaporation splits trajectories into `<stem>_v{ver}.xtc` per topology version because GROMACS `.xtc` format requires constant `natoms` per file (use `.dmtj` for single-file variable-$N$ evaporation trajectories).
- Force-field coverage does not yet include Ryckaert–Bellemans (`dihedrals/3`) or CHARMM CMAP (`cmap`) torsions.
