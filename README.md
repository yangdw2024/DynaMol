# DynaMol

**DynaMol** is a clean-room classical molecular dynamics (MD) engine written in Rust + CUDA, designed for organic photovoltaic (OPV) thin-film equilibration, solvent evaporation, and high-precision scientific verification against GROMACS 2026.3.

## Core Capabilities (v1.7.0 — $\sigma$-Hole / TIP5P Virtual Sites, Position Restraints, Async XTC & L3 Batch Screening)

- **CPU `f64` Golden Reference (`dynamol-cpu` & `dynamol-oracle`)**:
  - Triclinic PBC, multi-type LJ (Lorentz–Berthelot `comb-rule = 2` & OPLS-AA geometric `comb-rule = 3`; `plain`, `shift`, `force-switch`), analytical long-range dispersion correction (`--dispcorr enerpres`, GROMACS-aligned `nrexcl` exclusion-pair `<C6>` energy & virial for `plain`/`shift`/`force-switch`, verified to `1e-10`–`1e-13 kJ/mol` on `N < 300` boxes), molecular exclusions (`nrexcl` + explicit), and 1-4 scaling decoupled from exclusions (`LJ-14` & `Coulomb-14` for `nrexcl < 3`).
  - Bonded force field & virtual sites: harmonic bonds (`bonds/1`), harmonic angles (`angles/1`), **CHARMM Urey–Bradley angles (`angles/5`)**, periodic proper (`dihedrals/1`, `dihedrals/9`), **Ryckaert–Bellemans (`dihedrals/3`)**, harmonic/periodic impropers (`dihedrals/2`, `dihedrals/4`), **`[ virtual_sites2 ]` (`funct = 1, 2`)**, **`[ virtual_sites3 ]` (`funct = 1, 2, 4`)**, and **`[ virtual_sites4 ]` (`funct = 2` `4fdn`)** (covering halogen $\sigma$-holes, TIP4P/2005, and 5-site TIP5P with exact chain-rule force redistribution & symmetrized virial transfer), plus anisotropic **`[ position_restraints ]` (`funct = 1`, `--ref-gro`)**; resilient against non-UTF-8 comments in `.top`/`.itp` files.
  - Long-range electrostatics: 3D Smooth Particle Mesh Ewald (**SPME**, 4th-order B-spline, `ewald-rtol` aligned with GROMACS 2026.3).
  - Constraints & Ensembles: **LINCS** (`[ constraints ] funct = 1` + H-bonds), analytical **SETTLE**, **Leap-frog**, **V-rescale** thermostat, **C-rescale** barostat (3D isotropic, 2D semi-isotropic XY-only `--semiisotropic`, **1D Z-only NPzT `--semiisotropic-z`** with fixed XY area for planar bilayers/membranes, and full 3×3 **anisotropic** triclinic tensor coupling with symplectic $\mathbf{M}^{-T}$ velocity rescaling + `pressure_diag_bar`), and checksummed atomic checkpoints.
  - 2D Thin-Film Physics: **Yeh–Berkowitz `3dc`** dipole correction (`ewald-zfac`) and dual **9-3 Z-walls** (`wall-r-linpot`, 0.05 nm hard safety guard).
  - **M4 Solvent Evaporation**: transactional whole-molecule absorption-zone removal with stable atom/molecule IDs, multi-segment solvent tracking, thermodynamic accounting, and atomic rollback.
- **CUDA GPU Backend (`dynamol-cuda`, optional `--features cuda`)**:
  - M1 8×8 spatial-tiled LJ engine (241 ns/day on RTX 5060 Ti, +18–21.5% over GROMACS 2026.3 CUDA on 100k LJ, 191.87 MiB dynamic VRAM, 1M-step NVE + RDF verified).
  - M2/M3A/M3B GPU-resident full-force-field engine (`--device cuda --fast` checkerboard half-list warp-per-cluster neighbor list & 8×8 2D-column Z-sorted spatial cluster tiling with `__shfl_sync` broadcast, `float4` Ewald table loads, GPU displacement Verlet guard, register-only star + 32-iter coupled GPU LINCS, analytical **GPU SETTLE**, **`[ virtual_sites2/3/4 ]`**, **`[ position_restraints ]`**, **double-buffered pinned-host async `.xtc`/`.dmtj` streaming**, `DispCorr = EnerPres`, `3dc`, dual 9-3 Z-walls, GPU V-rescale & isotropic / XY-semi-isotropic / **Z-only NPzT (`--semiisotropic-z`)** / anisotropic C-rescale, and GPU M4 evaporation probe) achieving **`64.17 ns/day @ 2 fs, r_cut = 1.2 nm`** on 83,930-atom dense dry bulk with live `.xtc` streaming (`stride = 500`) within **`1.35 GiB`** VRAM (`1.18e-9` rel. error on 216-water TIP5P and `1.68e-8 kJ/mol` on triclinic `posres` vs. `gmx_d`).
- **Workflow Orchestrator, Compressed Trajectories & Scientific Export (`dynamol-io`, `dynamol-cli`)**:
  - `dynamol workflow <plan.json> [--resume]`: declarative multi-stage MD pipelines (`minimize → NVT → isotropic/semi-isotropic/NPzT/anisotropic NPT → M4 evaporation → multi-segment thermal annealing`) with per-stage checkpoints, crash resume, direct `.xtc` or `.dmtj` streaming (`"traj_format": "xtc"`), runnable templates in `examples/`, and JSON/Markdown reports.
  - Native `.dmtj` v1/v2 & pure-Rust GROMACS `.xtc` reader/writer (`XtcWriter` verified error-free by `gmx_d check`), `dynamol export`, `dynamol analyze --top ... --thermo ... --blocks 5 --eq-skip 0.2 --csv-dir` (generating all 9 Chapter 4 CSVs including $\rho_i(z)$, selective $\pi$-$\pi$ RDF, D:A Interaction Energy breakdown, Bondi `FVR`, MSD/$D$, Herman's $P_2$, `block_statistics.csv` with Flyvbjerg–Petersen SEM & interfacial tension $\gamma$, and interface/bulk time series), plus one-click multi-system PLY batch pipeline (`Binary` + `BT1..BT4`) & 300-DPI figure scripts (`verification/run_ply_opv_pipeline.py`, `verification/plot_opv_morphology.py`, `verification/plot_opv_screening.py`).

## Quickstart

### Build (CPU-only or with CUDA)

```bash
# CPU-only build & test
cargo test --release --workspace --exclude dynamol-cuda --locked

# Full CUDA build & test (requires NVIDIA CUDA Toolkit with cuFFT)
cargo test --release --workspace --all-features --locked
```

### Run Full-Force-Field MD, Resume, and Analyze

```bash
# Single-point LJ
cargo run --release -p dynamol-cli -- point cpu examples/dimer.lj

# Full-force-field charged 2D film MD on GPU (--fast mixed or --deterministic f64) with SPME, 3dc, Z-walls, LINCS, V-rescale, semi-isotropic C-rescale, live evaporation & binary trajectory
cargo run --release -p dynamol-cli --features cuda -- run \
  --device cuda --fast \
  --gro frame.gro --top system.top \
  --cutoff 1.2 --lj-modifier shift \
  --spme-grid 32,32,64 --ewald-rtol 1e-5 --ewald-zfac 3.0 \
  --3dc --z-walls --wall-density 10.0 --wall-r-linpot 0.2 --wall-type c3 \
  --lincs --temp 300 --pressure 1.0 --semiisotropic --steps 100 --stride 10 \
  --evap-z 4.8 --evap-template CF \
  --traj-out evap.dmtj --checkpoint-out state.cpt

# Run a declarative multi-stage OPV workflow (see examples/workflow_binary_opv.json & examples/workflow_ternary_opv.json)
cargo run --release -p dynamol-cli --features cuda -- workflow examples/workflow_binary_opv.json --resume

# Export multi-version binary trajectory (.dmtj or .xtc) to .gro / .pdb / .xtc for GROMACS, MolNova or VMD
cargo run --release -p dynamol-cli -- export evap.dmtj --out vis_film --format pdb --gro frame.gro --top system.top
cargo run --release -p dynamol-cli -- export evap.dmtj --out film_out --format xtc
cargo run --release -p dynamol-cli -- export trajectory.xtc --out vis_xtc --format gro --gro frame.gro --top system.top --frame-stride 10 --max-frames 50

# Analyze binary trajectory (.dmtj or native GROMACS .xtc) & export Origin / DoubaoPlot CSV tables
cargo run --release -p dynamol-cli -- analyze evap.dmtj --top system.top --rdf-atom-types ca,cc,cd --z-bins 20 --rdf-rmax 1.2 --rdf-bins 60 --csv-dir origin_csv
cargo run --release -p dynamol-cli -- analyze trajectory.xtc --top system.top --frame-stride 10 --ie-cutoff 1.0 --fvr-spacing 0.10 --csv-dir origin_csv

# Render 300-DPI 2x2 publication comparison figure (Binary vs. Ternary)
python -B verification/plot_opv_morphology.py --binary-csv bin_csv --ternary-csv ter_csv --out opv_comparison.png
```

## Scientific Governance & Verification

- Changelog: [CHANGELOG.md](CHANGELOG.md)
- Physics specification: [PHYSICS_SPEC.md](PHYSICS_SPEC.md)
- Acceptance criteria: [ACCEPTANCE_CRITERIA.md](ACCEPTANCE_CRITERIA.md)
- Failure ledger (`OPEN = 0`): [docs/FAILURE_LEDGER.md](docs/FAILURE_LEDGER.md)
- v1.7.0 Release & Verification Report: [docs/2026-12-08_DynaMol_v1_7_0_Release_Report.md](docs/2026-12-08_DynaMol_v1_7_0_Release_Report.md)
- v1.1.0 Release & Verification Report: [docs/2026-12-07_DynaMol_v1_1_0_Release_Report.md](docs/2026-12-07_DynaMol_v1_1_0_Release_Report.md)
- v1.6 Physics Audit Report: [docs/2026-12-07_v1_6_Physics_Audit_Report.md](docs/2026-12-07_v1_6_Physics_Audit_Report.md)
- v1.6 / v1.0.0 Release Readiness Report: [docs/2026-12-07_DynaMol_v1_6_Release_Readiness_Report.md](docs/2026-12-07_DynaMol_v1_6_Release_Readiness_Report.md)
- v1.0 Release Report: [docs/2026-12-06_DynaMol_v1_Release_Report.md](docs/2026-12-06_DynaMol_v1_Release_Report.md)
- v1.4 Binary vs. Ternary OPV Report: [docs/2026-12-06_DynaMol_v1_4_Binary_Ternary_Report.md](docs/2026-12-06_DynaMol_v1_4_Binary_Ternary_Report.md)
- v1.5 Dense-Bulk Acceleration, `DispCorr` & 5-Isomer Screening Report: [docs/2026-12-06_DynaMol_v1_5_PLY_Screening_Report.md](docs/2026-12-06_DynaMol_v1_5_PLY_Screening_Report.md)

## Known Scope (v1.7.0)

- **Triclinic 2D Slab Constraint**: Full 3D reduced triclinic cells (`|bx|<=0.5ax`, `|cx|<=0.5ax`, `|cy|<=0.5by`) are supported on both CPU and CUDA; 2D slab `3dc` and Z-walls additionally require `c` perpendicular to the XY plane (`cx = cy = 0`, hexagonal `bx != 0` allowed).
- **Barostat Scope**: 3D isotropic, 2D semi-isotropic XY-only (`--semiisotropic`), and full 3×3 anisotropic triclinic (`--anisotropic`) C-rescale barostats are supported across CPU and CUDA (`--3dc` and `--z-walls` disallow `--anisotropic`).

## License

MIT License — see [LICENSE](LICENSE).
