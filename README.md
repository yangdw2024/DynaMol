# DynaMol

[![Release](https://img.shields.io/github/v/release/yangdw2024/DynaMol?style=flat-square&color=2563eb&label=Release)](https://github.com/yangdw2024/DynaMol/releases) [![CI](https://img.shields.io/github/actions/workflow/status/yangdw2024/DynaMol/ci.yml?branch=main&style=flat-square&logo=githubactions&logoColor=white&label=CI)](https://github.com/yangdw2024/DynaMol/actions/workflows/ci.yml) [![Website](https://img.shields.io/badge/Website-Live_Portal-2563eb?style=flat-square&logo=githubpages&logoColor=white)](https://yangdw2024.github.io/DynaMol/) [![License](https://img.shields.io/github/license/yangdw2024/DynaMol?style=flat-square)](LICENSE) [![Platform](https://img.shields.io/badge/platform-Windows_%7C_macOS_%7C_Linux-475569?style=flat-square)](https://yangdw2024.github.io/DynaMol/)

**DynaMol** is a clean-room classical molecular dynamics (MD) engine written in Rust + CUDA, designed for organic photovoltaic (OPV) thin-film equilibration, solvent evaporation, and high-precision scientific verification against GROMACS 2026.3.

## Core Capabilities (v1.16.0 — PME-ML/MM Guardrails, GPU Polystate CUDA Graphs & ONNX C-ABI, OPV $\sigma(\omega)$ & Onsager–Braun Closed Loop)

- **CPU `f64` Golden Reference (`dynamol-cpu` & `dynamol-oracle`)**:
  - Triclinic PBC, multi-type LJ (combination rules `1` `C6/C12`, `2` Lorentz–Berthelot, and `3` geometric; **`[ nonbond_params ]` pairwise overrides**; `plain`, `shift`, `force-switch`), analytical long-range dispersion correction (`--dispcorr enerpres`, GROMACS-aligned `nrexcl` exclusion-pair `<C6>` energy & virial), molecular exclusions (`nrexcl` + explicit), and 1-4 scaling (`[ pairtypes ]` & `[ nonbond_params ]` fallback for omitted parameters).
  - Bonded force field & virtual sites: `[ bondtypes ]`, `[ angletypes ]`, `[ dihedraltypes ]` (wildcard `X`, bidirectional matching, multi-term `funct = 9`) auto-lookup alongside harmonic bonds (`bonds/1`), harmonic/Urey–Bradley angles (`angles/1, 5`), proper/RB/improper dihedrals (`dihedrals/1, 2, 3, 4, 9`), **CHARMM `[ cmaptypes ]` / `[ cmap ]` bicubic splines**, **`[ virtual_sites2/3/4 ]`**, and **`[ position_restraints ]` (`funct = 1`, `--ref-gro`)** + **Z-COM Umbrella Sampling (`--pull-z`, `--pull-k`, `--umbrella`, `--pmf-out`)**.
  - Long-range electrostatics: 3D Smooth Particle Mesh Ewald (**SPME**, 4th-order B-spline, `ewald-rtol` aligned with GROMACS 2026.3).
  - Constraints & Ensembles: **LINCS** (`[ constraints ] funct = 1` + H-bonds), analytical **SETTLE**, **Leap-frog**, **V-rescale** thermostat, **C-rescale** barostat (3D isotropic, 2D semi-isotropic XY-only `--semiisotropic`, **1D Z-only NPzT `--semiisotropic-z`** with fixed XY area for planar bilayers/membranes, and full 3×3 **anisotropic** triclinic tensor coupling with symplectic $\mathbf{M}^{-T}$ velocity rescaling + `pressure_diag_bar`), and checksummed atomic checkpoints.
  - 2D Thin-Film Physics: **Yeh–Berkowitz `3dc`** dipole correction (`ewald-zfac`) and dual **9-3 Z-walls** (`wall-r-linpot`, 0.05 nm hard safety guard).
  - **M4 Solvent Evaporation**: transactional whole-molecule absorption-zone removal with stable atom/molecule IDs, multi-segment solvent tracking, thermodynamic accounting, and atomic rollback.
- **CUDA GPU Backend (`dynamol-cuda`, optional `--features cuda`)**:
  - M1 8×8 spatial-tiled LJ engine (241 ns/day on RTX 5060 Ti, +18–21.5% over GROMACS 2026.3 CUDA on 100k LJ, 191.87 MiB dynamic VRAM, 1M-step NVE + RDF verified).
  - M2/M3A/M3B GPU-resident full-force-field engine (`--device cuda --fast` checkerboard 8×8 cluster tiling, **CUDA Graph burst capture/replay** with pinned-host staged `GraphStepParams`, pre-scaled `float4` pairwise LJ/[`nonbond_params`] tables, `float4` Ewald table loads, GPU displacement Verlet guard, register-only star + adaptive CSR coupled GPU LINCS, GPU SETTLE, `[ cmap ]`, Umbrella Sampling, `[ virtual_sites2/3/4 ]`, `[ position_restraints ]`, double-buffered pinned-host async `.xtc`/`.dmtj` streaming, `DispCorr = EnerPres`, `3dc`, dual 9-3 Z-walls, GPU V-rescale & isotropic / XY-semi-isotropic / Z-only NPzT / anisotropic C-rescale, and co-solvent M4 evaporation) achieving **`145.70 ns/day`** un-contended (`--hmr 3.0 --dt 0.004`, `1,387.6 MiB` VRAM, `0` rebuilds) and **`134.75 ns/day` vs `125.41 ns/day` non-Graph** (`2.565 vs 2.756 ms/step`) on 83,930-atom `PM6:HDO:BT1`.
- **Workflow Orchestrator, Enhanced Sampling, Alchemical Free Energy, OPV Disorder/Exciton kMC & ML-MM SDK (`dynamol-io`, `dynamol-cli`, `dynamol-core`, `packaging/pypi`)**:
  - `dynamol run --hmr 3.0 --constraints <h-bonds|all-bonds> --mdp <file.mdp>`, **WHAM** (`dynamol wham --inputs pmf_*.csv --temp 300 --bins 60 --boot 50`, `RMSE = 0.0054 kJ/mol` vs `gmx_d wham`), **MBAR / BAR / TI** (`dynamol mbar --method <mbar|bar|ti>`, `7.45e-7 kJ/mol` vs WSL `gmx_d bar`, overlap matrix $O_{ij}$, `--fep-eval-lambdas` one-step closed loop), **Production Replica Exchange (`dynamol remd`)** (`--mode tremd --temps` & `--mode hrex --lambdas` $\to$ `u_nk.json`/`u_nk.csv` $\to$ `dynamol mbar` with `--threads` concurrency, `--checkpoint-out`/`--checkpoint-in` bit-exact resume, and `--demux-out` replica/state `.xtc`/`.dmtj` + `replica_index.csv`), **1D & 2D Well-Tempered Metadynamics** (`--metad --cv <dist|z|angle|dihedral|c1,c2>` on CPU `f64` & CUDA, `0.000e+00` CPU-CUDA hill & FES parity), **Alchemical Soft-Core FEP/TI + `--3dc`** (`< 6.4e-7 kJ/mol` vs WSL `gmx_d`), and **Production Dynamic Electrostatic ML/MM (SHM ABI v2)** (`--external-force-lib <plugin.dll|.so>`, `--external-force-shm` + Python `MLMMForceServer` + `TopologyElementMapper` + `TorchMLIPAdapter` / `OnnxMLIPAdapter` / `LinkAtomScheme` / `SubtractiveONIOMAdapter` / `AseCalculatorAdapter` with reaction-force writeback, `2.01x` CUDA NVE $\Delta t$-convergence & `5.5e-14` momentum drift).
  - Bounded-memory **streaming chunked `dynamol analyze`** (210-frame 84k `.xtc` RSS reduced from **`545.8 MiB` to `162.5 MiB`** with `< 1e-12` parity) generating all 9 Chapter 4 CSVs, plus **`analyze --morphology-adv --transport` / `dynamol transport --kmc-mode <single|multi|exciton|bipolar|all> --polarizable --dynamic-coulomb`** for 3D voxel Domain Purity, D/A interface `S/V`, $\pi$-$\pi$ 3D Z-percolation, **VOTCA-XTP Thole-damped polarizable environment ($P^+/P^-$ & screened $\sigma_E$)**, multi-carrier Pauli-exclusion Marcus kMC mobility ($\mu_h, \mu_e$), multi-image $2R_0$ $\kappa^2$ singlet exciton Förster diffusion ($L_D$), **dynamic screened Coulomb bipolar ToF kMC** (`bipolar_tof.csv`, Poole–Frenkel field sweep, geminate/bimolecular recombination), and closed-loop `DynaMolEngine.export_kmc_pairs(...)` $\to$ `calchem run --json` $\to$ `import_qc_couplings(...)` bridge.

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

# High-throughput 4 fs HMR MD using a GROMACS .mdp file
cargo run --release -p dynamol-cli --features cuda -- run \
  --device cuda --fast \
  --gro frame.gro --top system.top --mdp md.mdp \
  --hmr 3.0 --dt 0.004 --constraints h-bonds \
  --steps 10000 --stride 500 --traj-out prod_4fs.xtc

# Trajectory energy / force / virial re-evaluation against a new topology
cargo run --release -p dynamol-cli --features cuda -- rerun \
  prod_4fs.xtc --gro frame.gro --top new_params.top --device cuda --csv-dir rerun_csv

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
- v1.16.0 Release & Verification Report: [docs/V1_16_0_RELEASE_REPORT.md](docs/V1_16_0_RELEASE_REPORT.md)
- v1.13.0 Release & Verification Report: [docs/V1_13_0_RELEASE_REPORT.md](docs/V1_13_0_RELEASE_REPORT.md)
- v1.12.0 Release & Verification Report: [docs/V1_12_0_RELEASE_REPORT.md](docs/V1_12_0_RELEASE_REPORT.md)
- v1.11.0 Release & Verification Report: [docs/V1_11_0_RELEASE_REPORT.md](docs/V1_11_0_RELEASE_REPORT.md)
- v1.10.0 Release & Verification Report: [docs/V1_10_0_RELEASE_REPORT.md](docs/V1_10_0_RELEASE_REPORT.md)
- v1.9.0 Release & Verification Report: [docs/2026-12-14_DynaMol_v1_9_0_Release_Report.md](docs/2026-12-14_DynaMol_v1_9_0_Release_Report.md)
- v1.8.0 Release & Verification Report: [docs/2026-12-08_DynaMol_v1_8_0_Release_Report.md](docs/2026-12-08_DynaMol_v1_8_0_Release_Report.md)
- v1.7.0 Release & Verification Report: [docs/2026-12-08_DynaMol_v1_7_0_Release_Report.md](docs/2026-12-08_DynaMol_v1_7_0_Release_Report.md)
- v1.1.0 Release & Verification Report: [docs/2026-12-07_DynaMol_v1_1_0_Release_Report.md](docs/2026-12-07_DynaMol_v1_1_0_Release_Report.md)
- v1.6 Physics Audit Report: [docs/2026-12-07_v1_6_Physics_Audit_Report.md](docs/2026-12-07_v1_6_Physics_Audit_Report.md)
- v1.6 / v1.0.0 Release Readiness Report: [docs/2026-12-07_DynaMol_v1_6_Release_Readiness_Report.md](docs/2026-12-07_DynaMol_v1_6_Release_Readiness_Report.md)
- v1.0 Release Report: [docs/2026-12-06_DynaMol_v1_Release_Report.md](docs/2026-12-06_DynaMol_v1_Release_Report.md)
- v1.4 Binary vs. Ternary OPV Report: [docs/2026-12-06_DynaMol_v1_4_Binary_Ternary_Report.md](docs/2026-12-06_DynaMol_v1_4_Binary_Ternary_Report.md)
- v1.5 Dense-Bulk Acceleration, `DispCorr` & 5-Isomer Screening Report: [docs/2026-12-06_DynaMol_v1_5_PLY_Screening_Report.md](docs/2026-12-06_DynaMol_v1_5_PLY_Screening_Report.md)

## Known Scope (v1.16.0)

- **Triclinic 2D Slab Constraint**: Full 3D reduced triclinic cells (`|bx|<=0.5ax`, `|cx|<=0.5ax`, `|cy|<=0.5by`) are supported on both CPU and CUDA; 2D slab `3dc` and Z-walls additionally require `c` perpendicular to the XY plane (`cx = cy = 0`, hexagonal `bx != 0` allowed).
- **Barostat Scope**: 3D isotropic, 2D semi-isotropic XY-only (`--semiisotropic`), and full 3×3 anisotropic triclinic (`--anisotropic`) C-rescale barostats are supported across CPU and CUDA (`--3dc` and `--z-walls` disallow `--anisotropic`).

## License

MIT License — see [LICENSE](LICENSE).

---

## Governance & Resources

- **Interactive Website**: [https://yangdw2024.github.io/DynaMol/](https://yangdw2024.github.io/DynaMol/)
- **Trust & Policies**: [Security Policy](SECURITY.md) · [Contributing](CONTRIBUTING.md) · [Code of Conduct](CODE_OF_CONDUCT.md) · [Changelog](CHANGELOG.md)
