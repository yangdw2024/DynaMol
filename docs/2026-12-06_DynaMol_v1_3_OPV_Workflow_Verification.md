# DynaMol v1.3 Scientific Performance & Multi-Stage OPV Workflow Verification Report

## 1. Authoritative OPV Molecular Dynamics Protocol Anchors

DynaMol v1.3's declarative multi-stage workflow (`dynamol workflow`) and morphology analyzer (`dynamol analyze --top --csv-dir`) are modeled directly on the canonical atomistic OPV MD protocols established in high-impact literature:

1. **Ye et al., *Nature Communications* 2020** (`DOI: 10.1038/s41467-020-19853-z`, 179 citations) — *"Unraveling the influence of non-fullerene acceptor molecular packing on photovoltaic performance of organic solar cells"*: Energy minimization → NVT/NPT equilibration → thermal annealing → production MD, quantifying $\pi$-$\pi$ stacking RDF (`~0.35–0.38 nm`), conjugated-plane orientation ($P_2$ / face-on vs. edge-on), and D/A interfacial contacts.
2. **Han, Yi & Shuai, *Advanced Energy Materials* 2018** (`DOI: 10.1002/aenm.201702743`, 121 citations) — *"From Molecular Packing Structures to Electronic Processes: Theoretical Simulations for Organic Solar Cells"*: Standard atomistic GAFF/RESP + SPME + LINCS + V-rescale/barostat simulation pipeline for organic photovoltaic blends.
3. **Yu et al., *Joule* 2024** (`DOI: 10.1016/j.joule.2024.06.010`, 70 citations) — *"A polymer acceptor with double-decker configuration enhances molecular packing for high-performance all-polymer solar cells"*: Polymer/multi-component OPV packing, vertical phase distribution, and face-on orientation analysis.

> **System-Agnostic Guarantee**: DynaMol has zero hardcoded molecule or force-field names. Any binary or ternary OPV `.gro` / `.top` / `.itp` (including polymer donors/acceptors, small-molecule NFAs, third-component guests, and volatile solvents/additives) runs directly through `dynamol workflow`, `dynamol export`, and `dynamol analyze`.

---

## 2. Large-Scale GPU Throughput Progression (158,023-Atom Charged OPV Film, RTX 5060 Ti `sm_120`)

| Version | Key GPU Architecture Upgrade | ms/step | Throughput (@ 2 fs) | Speedup vs GPU `f64` | Peak Board VRAM |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **v1.0 / v1.1** | Per-atom Verlet list + `CUFFT_C2C` + FP64 bonded | 12.27 ms | 14.08 ns/day | 51.9× | 1,865.6 MiB |
| **v1.2** | Half-list 8×8 cluster tiling + 64-bit excl mask + coalesced FP32 forces | 4.78 ms | 36.16 ns/day | 133.3× | 1,463.6 MiB |
| **v1.3 (synced)** | Real-to-Complex `CUFFT_R2C/C2R` + Dual CUDA Streams (`stream_nb` ∥ `stream_spme`) | 4.21 ms | 41.04 ns/day | 151.4× | 1,473.6 MiB |
| **v1.3 (burst)** | Dual-stream `CUFFT_R2C/C2R` + `nstcouple=10` pipelined burst + force-only steps | **3.25 ms** | **53.09 ns/day** | **195.8×** | **1,473.6 MiB** |

- **239-atom accuracy gate (`resident-gpu-bench`)**: `GPU f64` vs `gmx_d` `|ΔU| = 2.565e-7 kJ/mol`; `GPU Mixed Fast` vs `GPU f64` `rel_U = 7.377e-7` (`< 1e-5`), `Force RMSD = 9.940e-4 kJ/(mol·nm)` (`< 1e-3`); 0.05 nm Z-wall safety abort verified.

---

## 3. End-to-End 5-Stage Workflow & Post-Anneal `gmx_d` Verification (`verify_v1_3_paper_workflow.py`)

Executed on a 1,025-atom multi-component charged 2D OPV slab (`SPME + 3dc + dual 9-3 Z-walls + LINCS + V-rescale + exact GPU virial semi-isotropic C-rescale`):

| Stage | Kind | Atoms | Steps | Final $U_{\text{pot}}$ (kJ/mol) | Throughput | Notes |
|---:|---|---|---:|---:|---:|---|
| 0 | `minimize` | 1025 → 1025 | 20 | 1,082.0 | — | Steric relaxation from 4,156.9 kJ/mol |
| 1 | `nvt_heat` | 1025 → 1025 | 100 | 2,222.0 | 130.0 ns/day | Linear heating ramp 150 K → 300 K |
| 2 | `npt_equil` | 1025 → 1025 | 100 | 2,417.5 | 126.9 ns/day | Semi-isotropic XY C-rescale (1 bar) |
| 3 | `evaporation` | 1025 → 1015 | 100 | 2,494.1 | 125.3 ns/day | Live GPU M4 CF removal + GRO/TOP handoff |
| 4 | `thermal_anneal` | 1015 → 1015 | 300 | 2,934.5 | 129.3 ns/day | 3-segment 300 → 420 → 420 → 300 K |

- **Idempotent Crash Recovery (`--resume`)**: Dropping Stage 4's completion marker and re-running `dynamol workflow plan.json --resume` yielded `skipped_resumed = [True, True, True, True, False]`.
- **Post-Anneal Dual-Engine Invariance vs WSL GROMACS 2026.3 Double (`gmx_d`)** (1,015 surviving atoms):
  - Total Potential Energy difference: **`|ΔU| = 6.226e-7 kJ/mol`**
  - 3,045 Force components RMSD: **`1.483e-5 kJ/(mol·nm)`**
  - All 6 symmetric Virial Tensor components max error: **`4.077e-3 kJ/mol`**
- **Scientific Data Deliverables**:
  - **DMTJ v2** quantized trajectory (`u16` per-frame bounding-box encoding, `~0.0002 nm` resolution): **`30,958 B` vs `61,288 B` v1 (`49.5%` size reduction)**.
  - **Origin / DoubaoPlot CSV Tables (`--csv-dir`)**: `rho_z.csv`, `rdf.csv`, `orientation_p2.csv`, and `time_series.csv` verified alongside multi-frame `.pdb` visualization export.
