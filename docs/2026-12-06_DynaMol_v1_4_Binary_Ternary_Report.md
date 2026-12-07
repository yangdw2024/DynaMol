# DynaMol v1.4 Binary vs. Ternary OPV Verification & Production Report

- **Date**: 2026-12-06
- **Scope**: Real-world Binary (`p4PM6:ClFFCl`, GAFF2/Sobtop) vs. Ternary (`PM6:HDO:BT1`, GAFF/acpype) OPV workflow validation, 3D isotropic GPU C-rescale NPT, selective intermolecular aromatic $\pi$-$\pi$ RDF, unwrapped COM MSD/$D$, interface/bulk evolution, and automated publication-grade plotting.
- **Hardware**: Windows 11, AMD Ryzen 7 9700X, NVIDIA GeForce RTX 5060 Ti (8,151 MiB VRAM, CUDA 12.8).
- **Reference Engine**: WSL GROMACS 2026.3 double precision (`gmx_d`), `pbc = xyz`, `SPME 32×32×32`, `ewald-rtol = 1e-5`, `Potential-shift-Verlet`.

## 1. Engine & Topology Compatibility Enhancements (v1.4)

1. **Non-UTF-8 Topology Comment Resilience (`dynamol-io`)**: `.top` / `.itp` / `.gro` readers now hash raw file bytes for SHA-256 provenance while decoding comments lossily, preventing parse errors on Windows GBK/GB18030 `;` comments in user topologies.
2. **Periodic Proper Dihedral Function 1 (`dihedrals/1`)**: Added full CPU/CUDA support for single-term periodic proper dihedrals (`dihedrals/1`) alongside multi-term `dihedrals/9` and improper `dihedrals/4`, enabling direct ingestion of Sobtop/GAFF2 and acpype/GAFF OPV topologies without preprocessing.
3. **3D Isotropic GPU C-Rescale Barostat (`dynamol-cuda` + `dynamol-cli`)**: Upgraded `k_res_scale_xy` to `k_res_scale_box(mu_xy, mu_z)` with dynamic neighbor-list stencil radius recalculation (`rx_cur/ry_cur/rz_cur`) on Verlet rebuilds, supporting both 3D isotropic bulk NPT (`pbc = xyz`, `mu_z = mu_xy`) and 2D semi-isotropic thin-film NPT (`mu_z = 1.0`).
4. **Advanced OPV Morphology Analyzer (`dynamol analyze`)**:
   - O(N) spatial cell-list pair search for fast analysis up to ~100k-atom trajectories.
   - Intermolecular atom-type selective $\pi$-$\pi$ stacking RDF (`--rdf-atom-types ca,cc,cd`), decomposed by all template pairs (`rdf_selective.csv`).
   - Per-component unwrapped molecular COM Mean Square Displacement `MSD(dt)` and Einstein self-diffusion coefficient $D$ (`msd.csv`).
   - Per-frame heavy-atom & molecular interface vs. bulk/core fraction and ternary partner share evolution (`time_series.csv`).
5. **Automated Multi-Panel Plotting & Origin/DoubaoPlot Bridge**: `verification/plot_opv_morphology.py` generates 300-DPI 2×2 publication figures plus Origin/DoubaoPlot-ready summary CSVs directly from `dynamol analyze --csv-dir`.

## 2. Part A — Exact Single-Point Parity vs. WSL GROMACS 2026.3 Double (`gmx_d`)

Real intact molecular sub-cells extracted from annealed Binary (`p4PM6:ClFFCl`, `DON:1, ACC:2`) and Ternary (`PM6:HDO:BT1`, `PM6:1, HDO:2, BT1:1`) configurations in 3D `pbc = xyz` (`rc = 1.0 nm`, `SPME 32×32×32`):

| System | Atoms | Mode vs. `gmx_d` | `U_gmx` (kJ/mol) | `|dU|` (kJ/mol) | `rel_U` | Force RMSD (kJ/(mol·nm)) | `max|dVir|` (kJ/mol) |
|---|---:|---|---:|---:|---:|---:|---:|
| Binary (`p4PM6:ClFFCl`) | 1,024 | GPU `--deterministic f64` | `8968.319287` | `1.279e-6` | `1.426e-10` | `4.854e-5` | `1.382e-2` |
| Binary (`p4PM6:ClFFCl`) | 1,024 | GPU `--fast` mixed | `8968.319287` | `3.410e-3` | `3.802e-7` | `1.418e-3` | `2.566e-2` |
| Ternary (`PM6:HDO:BT1`) | 1,287 | GPU `--deterministic f64` | `5624.803579` | `1.034e-6` | `1.838e-10` | `2.988e-5` | `8.246e-3` |
| Ternary (`PM6:HDO:BT1`) | 1,287 | GPU `--fast` mixed | `5624.803579` | `3.346e-3` | `5.949e-7` | `9.189e-4` | `1.724e-2` |

## 3. Part B — 4-Stage Multi-Segment Thermal Annealing Workflow (`dynamol workflow`)

Executed `EM (60 steps) -> NVT heat (150->300 K, 1,000 steps) -> 3D isotropic NPT (300 K, 1 bar, 2,000 steps) -> 4-segment Thermal Annealing (300->373->373->300->300 K, 6,000 steps)` (`dt = 2 fs`, `LINCS`, DMTJ v2 compressed trajectory, PDB export for MolNova/VMD):

| System | Sub-cell Composition | Atoms | Annealing Speed (`ns/day`) | Peak VRAM (MiB) | Exported Deliverables |
|---|---|---:|---:|---:|---|
| Binary (`p4PM6:ClFFCl`) | `2 DON + 6 ACC` | 2,446 | `174.7` | `1,177.6` | `.dmtj`, `.cpt`, `.pdb`, 6 CSVs |
| Ternary (`PM6:HDO:BT1`) | `2 PM6 + 5 HDO + 1 BT1` | 2,606 | `195.5` | `1,177.6` | `.dmtj`, `.cpt`, `.pdb`, 6 CSVs |

## 4. Part C — Full-Scale Production GPU Benchmark & Macro-Scale Morphology

Executed 200 continuous 3D isotropic NPT production steps (`300 K`, `1.0 bar`, `dt = 2 fs`, `rc = 1.0 nm`, `SPME 80×80×80`, `LINCS`, `nstlist = 20`, `nstcouple = 10`) on the full-size dense annealed blends (~88 atoms/nm³):

| System | Composition | Atoms | Box (nm) | `ms/step` | `ns/day @ 2 fs` | Peak VRAM (MiB) |
|---|---|---:|---|---:|---:|---:|
| Binary (`p4PM6:ClFFCl`) | `50 DON + 190 ACC` | 69,110 | `9.65 × 9.65 × 9.65` | `5.59` | `30.88` | `1,295.6` |
| Ternary (`PM6:HDO:BT1`) | `60 PM6 + 168 HDO + 38 BT1` | 83,930 | `9.83 × 9.83 × 9.83` | `6.26` | `27.62` | `1,317.6` |

### Key Macro-Scale OPV Morphology Findings (Full 69k Binary vs. 84k Ternary)

- **Selective Intermolecular Aromatic (`ca,cc,cd`) $\pi$-$\pi$ RDF**: In the 83,930-atom ternary blend, `BT1--HDO` exhibits the strongest intermolecular aromatic stacking peak in the `[0.30, 0.45] nm` window (`r = 0.43 nm`, `g = 0.576`), exceeding `HDO--PM6` (`0.434`) and `BT1--PM6` (`0.375`), consistent with A1/A2 alloy-like co-packing.
- **Ternary Third-Component Interface Enrichment**: `BT1` maintains **`~64.5%`** heavy-atom hetero-interface fraction (`58.1%` partner share with `HDO`, `41.9%` with `PM6`), while `PM6` and `HDO` each preserve **`~40.5%` interface / `~59.5%` bulk** (vs. `~33%` interface / `~67%` bulk for Binary `ACC`).
- **3D Bulk Orientation Consistency**: Full-scale 3D bulk Herman's $P_2$ values lie tightly near zero (`Binary: ACC +0.014, DON -0.009`; `Ternary: HDO +0.048, BT1 -0.071, PM6 -0.074`), matching the analytical 3D isotropic distribution (`13.4% face-on / 36.6% tilted / 50.0% edge-on`).

## 5. Reproduction Command

```bash
python -B verification/verify_v1_4_ply_binary_ternary.py \
  --dynamol <path-to-cuda-dynamol> \
  --binary-gro <binary.gro> --binary-top <binary.top> \
  --ternary-gro <ternary.gro> --ternary-top <ternary.top> \
  --work-dir .cache/runs/v1_4-binary-ternary --full-scale-steps 200 --anneal-scale 3

python -B verification/plot_opv_morphology.py \
  --binary-csv .cache/runs/v1_4-binary-ternary/part_c_binary_full/analysis_csv \
  --ternary-csv .cache/runs/v1_4-binary-ternary/part_c_ternary_full/analysis_csv \
  --out .cache/runs/v1_4-binary-ternary/fig_fullscale_binary_vs_ternary.png
```
