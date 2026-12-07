# DynaMol v1.5 High-Density Bulk GPU Acceleration, `DispCorr=EnerPres` & PLY 5-Isomer Screening Report

- **Date**: 2026-12-06
- **Scope**: GROMACS-aligned analytical long-range dispersion correction (`--dispcorr enerpres`), Blackwell CUDA optimization for high-density (~88 atoms/nm³) ~84k-atom dry OPV blends, PLY Chapter-4 scientific analysis modules (Interaction Energy, Bondi FVR, residue-selective $\pi$-$\pi$ RDF), and 5-isomer (`md0..md4`: `eC9 / BT1 / BT2 / BT3 / BT4`) batch screening.
- **Hardware**: Windows 11, AMD Ryzen 7 9700X, NVIDIA GeForce RTX 5060 Ti (8,151 MiB VRAM, CUDA 12.8).
- **Reference Engine**: WSL GROMACS 2026.3 double precision (`gmx_d`), `pbc = xyz`, `SPME 32×32×32`, `ewald-rtol = 1e-5`, `Potential-shift-Verlet`, `DispCorr = EnerPres`.

## 1. Exact `DispCorr = EnerPres` Verification vs. WSL `gmx_d`

Implemented exact Lorentz–Berthelot unexcluded-pair $\langle C_6 \rangle$ analytical tail energy, `Potential-shift` inside-$r_c$ non-self shift undo, and isotropic diagonal virial correction (`ΔΞ_xx = ΔΞ_yy = ΔΞ_zz = -U_tail`) across CPU `f64`, GPU `--deterministic f64`, and GPU `--fast` (automatically refreshed on live M4 evaporation):

Verified on 1,287-atom real `PM6:HDO:BT1` (`1:2:1`, `rc = 1.0 nm`, `gmx_d U = 5578.06429654 kJ/mol`, `Disper. corr. = -46.73928197 kJ/mol`):

| Backend | `U_total` (kJ/mol) | `|dU|` (kJ/mol) | `|dDC|` (kJ/mol) | Force RMSD (kJ/(mol·nm)) | `max|dVir|` (kJ/mol) |
|---|---:|---:|---:|---:|---:|
| CPU `f64` | `5578.06429757` | **`1.034e-6`** | **`5.819e-12`** | **`2.988e-5`** | `8.246e-3` |
| GPU `--deterministic f64` | `5578.06429757` | **`1.034e-6`** | **`5.805e-12`** | **`2.988e-5`** | `8.246e-3` |
| GPU `--fast` (v1.5) | `5578.06728868` | `2.991e-3` (`rel 5.36e-7`) | **`5.805e-12`** | **`8.981e-4`** | `1.723e-2` |

### 3D Isotropic NPT Equilibrium Density Check (1,000 steps, 300 K / 1 bar, `DispCorr = EnerPres`)
- Binary `p4PM6:ClFFCl` (69,110 atoms): box length `9.64637 nm -> 9.64485 nm` (`-0.016%`, eliminating the ~+1.3% volume swelling observed without `DispCorr`).
- Ternary `PM6:HDO:BT1` (83,930 atoms): box length `9.82940 nm -> 9.84135 nm` (`+0.12%`).

## 2. CUDA Hotspot Profiling & High-Density 83,930-Atom Bulk Acceleration

Kernel-level CUDA event profiling (`DYNAMOL_CUDA_PROFILE=1`) on the dense 83,930-atom `PM6:HDO:BT1` dry bulk (~88 atoms/nm³, 274,808 dihedrals, 88,536 bonds, 164,470 angles, 223,908 1-4 pairs, SPME `80×80×80`, LINCS, `nstlist = 20`, `nstcouple = 10`) guided five targeted optimizations:

1. **Zero-Atomic Full-List 8×8 Cluster NB Kernel + L1-Cached 2048-pt Ewald Lookup Table**: Eliminates ~28M global `atomicAdd` calls/step and `expf`/`fdividef` per pair; writes coalesced forces directly into `forces_f32` (removing `d_cl_forces` memset + unpack pass).
2. **2D XY-Column Z-Slice Contiguous 8-Atom Clusters + O(1) Exclusion Range Bypass**: Cuts empty tail clusters from ~30% to ~1.2% and bypasses 64-pair exclusion loops whenever atom-ID ranges are disjoint.
3. **Register-Only Heavy-Atom Star GPU LINCS (`k_res_lincs_star`)**: Solves all terminal C–H / N–H / O–H stars in registers in 1 launch (0 double-precision atomics).
4. **Split & Templated `<bool CalcEnerVir>` Exclusions/1-4/Bonded/KE Kernels**: Pre-filtered upper-triangular charged CSR exclusions (`7.15×` faster) and zero energy/virial/KE block reductions on non-coupling steps.
5. **High-Priority Modulo-Free Unrolled R2C/C2R SPME**: Precomputed branchless `gx/gy/gz[4]` indices (`4.7×` faster overlap).

| Kernel Phase (83,930 atoms, uncontended RTX 5060 Ti) | v1.4 Baseline | v1.5 Optimized | Speedup |
|---|---:|---:|---:|
| `nblist` (amortized `nstlist=20`) | `0.688 ms` | **`0.434 ms`** | `1.59×` |
| `nb8x8` (8×8 cluster NB) | `2.333 ms` | **`1.821 ms`** | `1.28×` |
| `unpack` | `0.065 ms` | **`0.002 ms`** | `32.5×` |
| `excl14` | `0.708 ms` | **`0.099 ms`** | `7.15×` |
| `bonds + angles + dihs` (f64 pos diffs) | `0.247 ms` | **`0.220 ms`** | `1.12×` |
| `integ` (star-LINCS + Leap-frog + KE) | `0.768 ms` | **`0.221 ms`** | `3.48×` |
| `spme_own` (overlapped on high-prio stream) | `3.235 ms` | **`0.689 ms`** | `4.70×` |
| **Pure GPU kernel step** | `4.809 ms` (`35.9 ns/day`) | **`2.81 ms`** (**`61.5 ns/day`**) | **`1.71×`** |
| **End-to-end 1,000-step CLI (incl. init)** | `6.26 ms` (`27.62 ns/day`) | **`3.30 ms`** (**`52.42 ns/day`**) | **`1.90×`** |
| **Peak VRAM** | `1,317.6 MiB` | **`1,307.6 MiB`** | Within 8 GiB budget |

> Note: During the 5-isomer batch screening run below, an external GPU process occupied ~5.2 GiB VRAM / 100% GPU utilization concurrently, causing WDDM shared-VRAM paging (~20–21 ns/day under heavy external load, still completing all 5 ~84k systems cleanly without errors).

## 3. PLY 5-Isomer Halogen-Substitution Batch Screening (`md0..md4`)

Executed `verification/verify_v1_5_opv_screening.py` (200 steps 3D isotropic NPT with `DispCorr = EnerPres` + full `dynamol analyze` IE / Bondi FVR / selective aromatic $\pi$-$\pi$ RDF / interface enrichment) across all 5 isolated real ~84k-atom ternary systems:

| System (A2) | Atoms | Density (g/cm³) | FVR (%) | `IE(PM6--HDO)` (kJ/mol) | `IE(HDO--A2)` / mol (kJ/mol) | `IE(PM6--A2)` / mol (kJ/mol) | `g_peak(A1--A2)` | A2 Iface (%) | A2 Share w/ HDO (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `eC9` (`md0`) | 83,731 | `1.1206` | `38.79 ± 0.11` | `-56,011` | `-384.8` | `-288.1` | `0.4793` | `63.74` | `54.72` |
| `BT1` (`md1`) | 83,930 | `1.1218` | `38.68 ± 0.13` | **`-59,201`** | `-404.4` | `-275.9` | `0.5785` | `65.47` | `58.09` |
| `BT2` (`md2`) | 83,930 | `1.1222` | `38.66 ± 0.11` | `-58,260` | **`-419.1`** | `-266.0` | **`0.6008`** | **`65.51`** | **`59.55`** |
| `BT3` (`md3`) | 83,930 | `1.1209` | `38.70 ± 0.14` | `-57,935` | `-363.6` | **`-290.0`** | `0.5389` | `63.40` | `54.45` |
| `BT4` (`md4`) | 83,930 | **`1.1224`** | **`38.62 ± 0.14`** | `-57,757` | `-388.3` | `-256.3` | `0.4706` | `62.45` | `58.28` |

### Key Scientific Insights Across the 5 Halogen Isomers
- **Exact Density–FVR Anti-Correlation**: Equilibrium bulk density (`1.1206 -> 1.1224 g/cm³`) and Bondi Free Volume Fraction (`38.79% -> 38.62%`) correlate monotonically across all 5 systems.
- **Halogen-Isomer Selective Compatibility**: `BT2` (`BTP-ClFFCl`) maximizes A1–A2 (`HDO--BT2`) alloy cohesion (`-419.1 kJ/mol`, `g_peak = 0.6008`, `59.55%` HDO share); `BT1` (`BTP-FClClF`) achieves the strongest host `PM6--HDO` cohesion (`-59,201 kJ/mol`) with balanced high A1–A2 stacking (`0.5785`) and interface enrichment (`65.47%`); `BT3` (`BTP-FClFCl`) preferentially favors donor `PM6` (`-290.0 kJ/mol`, `45.55%` PM6 share); `BT4` (`BTP-FFClCl`) packs tightest (`FVR = 38.62%`) with slightly higher self-aggregation (`62.45%` interface fraction).
