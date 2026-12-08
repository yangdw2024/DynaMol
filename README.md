# DynaMol

**DynaMol** is a clean-room classical molecular dynamics (MD) engine written in Rust + CUDA, designed for organic photovoltaic (OPV) thin-film equilibration, solvent evaporation, and high-precision scientific verification against GROMACS 2026.3.

## Core Capabilities (v1.5.0 — CHARMM Urey-Bradley & General Constraints, 60+ ns/day 84k Dry Bulk & Organic/Water Interface)

- **CPU `f64` Golden Reference (`dynamol-cpu` & `dynamol-oracle`)**:
  - Triclinic PBC, multi-type LJ (Lorentz–Berthelot `comb-rule = 2` & OPLS-AA geometric `comb-rule = 3`; `plain`, `shift`, `force-switch`), analytical long-range dispersion correction (`--dispcorr enerpres`, GROMACS-aligned energy & virial for both `plain`/`shift` and `force-switch`), molecular exclusions (`nrexcl` + explicit), and 1-4 scaling (`LJ-14` & `Coulomb-14`).
  - Bonded force field: harmonic bonds (`bonds/1`), harmonic angles (`angles/1`), **CHARMM Urey–Bradley angles (`angles/5`)**, periodic proper (`dihedrals/1`, `dihedrals/9`), **Ryckaert–Bellemans (`dihedrals/3`)**, harmonic improper (`dihedrals/2`) & periodic improper (`dihedrals/4`) torsions; resilient against non-UTF-8 comments in `.top`/`.itp` files.
  - Long-range electrostatics: 3D Smooth Particle Mesh Ewald (**SPME**, 4th-order B-spline, `ewald-rtol` aligned with GROMACS 2026.3).
  - Constraints & Ensembles: **LINCS** (including **general `[ constraints ] funct = 1`** with `nrexcl` exclusions, overlapping harmonic bond deduplication, and automatic enforcement without `--lincs`), analytical **SETTLE** (`[ settles ]` 3-body rigid water/solvent constraints with exact constraint virial & 3×3 RATTLE velocity projection), **Leap-frog**, **V-rescale** thermostat, **C-rescale** barostat (3D isotropic, 2D semi-isotropic XY-only, and full 3×3 **anisotropic** triclinic tensor coupling with symplectic Bernetti–Bussi $\mathbf{M}^{-T}$ velocity rescaling for both NPT and unthermostatted NPH, plus diagonal pressure tensor `pressure_diag_bar` telemetry), and bit-exact checksummed atomic checkpoints.
  - 2D Thin-Film Physics: **Yeh–Berkowitz `3dc`** dipole correction (`ewald-zfac`) and dual **9-3 Z-walls** (`wall-r-linpot`, 0.05 nm hard safety guard).
  - **M4 Solvent Evaporation**: transactional whole-molecule absorption-zone removal with stable atom/molecule IDs, multi-segment solvent tracking, thermodynamic accounting, and atomic rollback.
- **CUDA GPU Backend (`dynamol-cuda`, optional `--features cuda`)**:
  - M1 8×8 spatial-tiled LJ engine (241 ns/day on RTX 5060 Ti, +18–21.5% over GROMACS 2026.3 CUDA on 100k LJ, 191.87 MiB dynamic VRAM, 1M-step NVE + RDF verified).
  - M2/M3A/M3B GPU-resident full-force-field engine (`--device cuda --fast` checkerboard Newton's-3rd-law half-list warp-per-cluster neighbor-list builder & 8×8 2D-column Z-sorted spatial cluster tiling with zero-shared-memory `__shfl_sync` broadcast, `float4` Ewald table loads, compact AABBs & **GPU displacement-triggered Verlet NB safety guard** + register-only heavy-atom star GPU LINCS + 32-iter coupled LINCS + analytical **GPU SETTLE** with exact constraint virial + linear COM drift removal + high-priority modulo-free `CUFFT_R2C/C2R` SPME + `nstcouple` pipelined bursts, or `--deterministic` pure `f64`) supporting **arbitrary reduced triclinic PBC** (`|bx|<=0.5ax`, `|cx|<=0.5ax`, `|cy|<=0.5by`), **OPLS-AA `comb-rule = 3`**, **Urey–Bradley (`angles/5`)**, **general `[ constraints ] funct = 1`**, **Ryckaert–Bellemans (`dihedrals/3`)** & **harmonic impropers (`dihedrals/2`)**, **GPU LJ `ForceSwitch`**, `DispCorr = EnerPres`, `3dc`, dual 9-3 Z-walls, GPU steepest-descent minimization, instantaneous full-virial GPU V-rescale & 3D isotropic / 2D semi-isotropic / full 3×3 **anisotropic** C-rescale with symplectic $\mathbf{M}^{-T}$ velocity rescaling, linear temperature annealing, and **GPU-native M4 evaporation probe** + hot-rebuild (verified against `gmx_d` across Lorentz–Berthelot, OPLS-AA + RB/impropers, `ForceSwitch`, TIP3P/organic-water SETTLE, Urey–Bradley + `[ constraints ]`, and a 3,474-atom pentane/TIP3P planar bilayer interface to `1.70e-7 kJ/mol` f64, `~3.5e-7 nm`–`2.5e-15 nm` constraint residual, `0.611`/`0.998 g/cm³` phase bulk densities, and `53.55` vs `42.25 mN/m` interfacial tension; **`60.8–63.0 ns/day @ r_cut = 1.2 nm`** on 83,930-atom dense dry bulk within **`1.35 GiB`** VRAM).
- **Workflow Orchestrator, Compressed Trajectories & Scientific Export (`dynamol-io`, `dynamol-cli`)**:
  - `dynamol workflow <plan.json> [--resume]`: declarative multi-stage MD pipelines (`minimize → NVT → isotropic/semi-isotropic/anisotropic NPT → M4 evaporation → multi-segment thermal annealing`) with per-stage atomic checkpoints, crash resume, direct `.xtc` or `.dmtj` streaming (`"traj_format": "xtc"`), runnable JSON templates in `examples/`, and JSON/Markdown reports.
  - Topology-versioned `.dmtj` v1 & quantized v2 compressed trajectories (`--traj-compressed`, 50% smaller, 4× finer than XTC), **pure-Rust GROMACS `.xtc` native reader & writer** (`dynamol-io::xtc`, direct streaming via `--traj-out <path.xtc>`, XDR + 1995/2023 compressed & seek-strided decoding verified to `0.0 nm` diff vs `gmx_d`; `XtcWriter` verified error-free by `gmx_d check`), `dynamol export` (multi-version `.gro` / `.pdb` / `.xtc` for GROMACS / MolNova / VMD), `dynamol analyze --top --rdf-atom-types ca,cc,cd [--rdf-residues ...] --ie-cutoff 1.0 --fvr-spacing 0.10 --frame-stride 10 --csv-dir` (full triclinic PBC + M4 multi-version evaporation topology & continuous cross-version MSD tracking via `.topo.json` `surviving_mol_ids`: per-template $\rho_i(z)$, selective intermolecular aromatic/residue $\pi$-$\pi$ RDF, inter-template nonbonded Interaction Energy `E_LJ/E_Coul/E_total`, 3D Bondi Free Volume Fraction `FVR`, unwrapped COM MSD/$D$, Herman's $P_2$, and interface vs. bulk time series), plus automated 300-DPI multi-panel & multi-isomer screening plotters (`verification/plot_opv_morphology.py`, `verification/plot_opv_screening.py`).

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
- v1.1.0 Release & Verification Report: [docs/2026-12-07_DynaMol_v1_1_0_Release_Report.md](docs/2026-12-07_DynaMol_v1_1_0_Release_Report.md)
- v1.6 Physics Audit Report: [docs/2026-12-07_v1_6_Physics_Audit_Report.md](docs/2026-12-07_v1_6_Physics_Audit_Report.md)
- v1.6 / v1.0.0 Release Readiness Report: [docs/2026-12-07_DynaMol_v1_6_Release_Readiness_Report.md](docs/2026-12-07_DynaMol_v1_6_Release_Readiness_Report.md)
- v1.0 Release Report: [docs/2026-12-06_DynaMol_v1_Release_Report.md](docs/2026-12-06_DynaMol_v1_Release_Report.md)
- v1.4 Binary vs. Ternary OPV Report: [docs/2026-12-06_DynaMol_v1_4_Binary_Ternary_Report.md](docs/2026-12-06_DynaMol_v1_4_Binary_Ternary_Report.md)
- v1.5 Dense-Bulk Acceleration, `DispCorr` & 5-Isomer Screening Report: [docs/2026-12-06_DynaMol_v1_5_PLY_Screening_Report.md](docs/2026-12-06_DynaMol_v1_5_PLY_Screening_Report.md)

## Known Scope (v1.5.0)

- **Triclinic 2D Slab Constraint**: Full 3D reduced triclinic cells (`|bx|<=0.5ax`, `|cx|<=0.5ax`, `|cy|<=0.5by`) are supported on both CPU and CUDA; 2D slab `3dc` and Z-walls additionally require `c` perpendicular to the XY plane (`cx = cy = 0`, hexagonal `bx != 0` allowed).
- **Barostat Scope**: 3D isotropic, 2D semi-isotropic XY-only (`--semiisotropic`), and full 3×3 anisotropic triclinic (`--anisotropic`) C-rescale barostats are supported across CPU and CUDA (`--3dc` and `--z-walls` disallow `--anisotropic`).

## License

MIT License — see [LICENSE](LICENSE).
