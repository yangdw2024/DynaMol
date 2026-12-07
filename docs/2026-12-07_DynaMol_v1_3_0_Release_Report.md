# DynaMol v1.3.0 Release Report

- **Version**: `1.3.0` (SemVer minor release over `1.2.0`)
- **Date**: 2026-12-07
- **Branch**: `main`

---

## 1. Summary of v1.3.0 Deliverables

1. **Ryckaert–Bellemans (`dihedrals/3`) & Harmonic Improper (`dihedrals/2`) Force-Field Expansion**:
   - Added full topology parsing in `dynamol-io::top` (`funct = 2` 2-param, `funct = 3` 6-param), clean-room CPU `f64` evaluation with branchless `O(1)` angle wrapping in `dynamol-cpu::bonded` (verified by coordinate finite-difference and affine-virial unit tests), and dedicated GPU `f64` / `--fast` kernels (`RbDihedralGpu`, `HarmonicImproperGpu`) in `dynamol-cuda` with zero overhead on periodic-only topologies.
2. **Symplectic Bernetti–Bussi $\mathbf{M}^{-T}$ Barostat Velocity Rescaling**:
   - Added `CRescale::invert_upper_triangular` and `CRescale::apply_with_velocities` in `dynamol-cpu::ensemble`, CLI controls `--barostat-scale-vel` (default on) / `--no-barostat-scale-vel`, NPH zero-noise mode (`temp_ref_k = 0.0` when `--temp` is omitted), and GPU `M^-T` lower-triangular velocity scaling in `k_res_apply_thermo_baro_aniso` + exact O(1) host kinetic energy tensor update $\mathbf{K}' = \mathbf{W}\mathbf{K}\mathbf{W}^T$.
   - Preserves both Liouville phase-space volume ($\det(\mathbf{M})\det(\mathbf{M}^{-T}) = 1$) and the canonical 2-form ($\mathbf{r}'\cdot\mathbf{v}' = \mathbf{r}\cdot\mathbf{v}$) in both NPT and unthermostatted NPH ensembles.
3. **GPU 8×8 Checkerboard Half-List & Warp-Shuffle Acceleration (`40.01 -> 56.36+ ns/day`)**:
   - Upgraded `k_build_cluster_nblist` and `k_nb_cluster_8x8_f32` to a load-balanced checkerboard Newton's-3rd-law half-list (`(ci + cj) & 1`), precomputed compact AABB `(cx, cy, cz, hz)` / `(hx, hy)` layout, 256-thread parallel `k_prefix_cols_to_clusters`, zero-shared-memory `__shfl_sync` `j`-atom broadcast with warp-reduced `fj` `atomicAdd`, `HasForceSwitch` template specialization, and `nstlist`-scaled adaptive Verlet skin.

---

## 2. Quantitative Verification Results (`verification/verify_v1_3_0_features.py`)

### 2.1 OPLS-AA `comb-rule = 3` + Ryckaert–Bellemans (`funct = 3`) + Harmonic Improper (`funct = 2`)

| Metric (1,287-atom `PM6:HDO:BT1` OPLS-AA/RB/Imp) | Value | Target | Status |
| :--- | :---: | :---: | :---: |
| CPU `f64` Potential Energy | `13657.979001 kJ/mol` | — | — |
| GPU `f64` vs CPU `f64` `|dU|` | `1.82e-12 kJ/mol` | `< 1e-8` | PASS |
| GPU `f64` vs WSL `gmx_d` `|dU|` | `6.54e-7 kJ/mol` | `< 1e-5` | PASS |
| GPU `f64` vs WSL `gmx_d` Force RMSD (binary `f64` TRR) | `2.26e-5 kJ/(mol·nm)` (max `2.35e-4`) | `< 1e-4` | PASS |
| GPU `f64` vs WSL `gmx_d` Max Virial Diff | `1.69e-4 kJ/mol` | `< 1e-3` | PASS |
| GPU `--fast` Relative Potential Error | `8.70e-8` | `< 1e-5` | PASS |

### 2.2 Anisotropic Triclinic NPH with Symplectic $\mathbf{M}^{-T}$ Velocity Rescaling (100 Steps, No Thermostat)

| Observable (CPU `f64` vs GPU `f64`, `nstcouple = 1`) | Value | Status |
| :--- | :---: | :---: |
| Max Final Box Diagonal Diff | `3.78e-6 nm` | PASS |
| Final Temperature Diff | `1.51e-4 K` | PASS |
| Final Kinetic Energy Diff | `2.42e-3 kJ/mol` | PASS |

### 2.3 Dense 83,930-Atom `PM6:HDO:BT1` (`r_cut = 1.2 nm`, `dt = 2 fs`, `DispCorr = EnerPres`, `SPME 64³`, `LINCS`)

| Configuration | `ms/step` | Throughput (`ns/day`) | Peak VRAM | Fast vs `f64` Rel PE |
| :--- | :---: | :---: | :---: | :---: |
| `v1.2.0` Full-List (`nstlist = 10`) | `4.32` | `40.01` | `1,381.6 MiB` | `~1.8e-7` |
| `v1.3.0` Checkerboard Half-List (`nstlist = 10`) | `3.44` | `50.30` (+25.7%) | `1,381.6 MiB` | `1.84e-7` |
| `v1.3.0` Checkerboard Half-List (`nstlist = 20`) | `3.01–3.07` | **`56.36–57.34`** (+40.9–43.3%) | **`1,381.6 MiB`** | **`1.84e-7`** |

---

## 3. Independent Audit & Remediation

An independent read-only audit (`v1.3.0 Physics Auditor`) inspected the complete `v1.3.0` diff (note: local OpenAI Codex CLI remains quota-exhausted until `Jan 1st, 2027 6:44 AM`, so an isolated read-only research subagent performed the audit). All 5 findings were resolved before release:
1. **[High]** GPU `run_md_cuda` logged pre-barostat KE when `barostat_scale_vel` was active -> added exact O(1) host tensor update $\mathbf{K}' = \mathbf{W}\mathbf{K}\mathbf{W}^T$.
2. **[Medium]** Anisotropic velocity rescaling applied upper-triangular $\mathbf{M}^{-1}$ instead of canonical symplectic lower-triangular $\mathbf{M}^{-T}$ -> updated both CPU (`ensemble.rs`) and GPU (`resident_m3.cu`) to $\mathbf{v}' = \mathbf{M}^{-T}\mathbf{v}$ and added $\mathbf{r}'\cdot\mathbf{v}' = \mathbf{r}\cdot\mathbf{v}$ unit test assertion.
3. **[Low]** Adaptive Verlet skin capped at `0.15 nm` for all `nstlist > 10` -> scaled continuously `min(0.24, 0.12 + 0.003 * max(0, nstlist - 10))`.
4. **[Low]** `while`-loop angle wrapping in harmonic impropers -> replaced with branchless O(1) `round`/`rint`/`rintf` wrapping on CPU and GPU.
5. **[Low]** Removed unused `aabb_periodic_dist_1d` helper and updated stale full-list comments in `resident_m3.cu`.

---

## 4. Known Scope & Limitations

- Adaptive Verlet skin scales with `nstlist` up to `0.24 nm`, but does not yet include an automatic device-side `max_disp` early-rebuild trigger for extreme temperatures (`> 600 K`) at very large `nstlist` (`> 40`).
- Force-field coverage does not yet include CHARMM `CMAP` (`cmap`) or rigid 3-site water `SETTLE` constraints.
