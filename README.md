# DynaMol

**DynaMol** is a clean-room classical molecular dynamics (MD) engine written in Rust + CUDA, designed for organic photovoltaic (OPV) thin-film equilibration, solvent evaporation, and high-precision scientific verification against GROMACS 2026.3.

## Core Capabilities (v1.0 Scientific Baseline)

- **CPU `f64` Golden Reference (`dynamol-cpu` & `dynamol-oracle`)**:
  - Triclinic PBC, multi-type LJ (Lorentz–Berthelot; `plain`, `shift`, `force-switch`), molecular exclusions (`nrexcl` + explicit), and 1-4 scaling (`LJ-14` & `Coulomb-14`).
  - Bonded force field: harmonic bonds (`bonds/1`), harmonic angles (`angles/1`), periodic proper (`dihedrals/9`) & improper (`dihedrals/4`) torsions.
  - Long-range electrostatics: 3D Smooth Particle Mesh Ewald (**SPME**, 4th-order B-spline, `ewald-rtol` aligned with GROMACS 2026.3).
  - Constraints & Ensembles: **LINCS**, **Leap-frog**, **V-rescale** thermostat, **C-rescale** barostat (isotropic & semi-isotropic XY-only), and bit-exact checksummed atomic checkpoints.
  - 2D Thin-Film Physics: **Yeh–Berkowitz `3dc`** dipole correction (`ewald-zfac`) and dual **9-3 Z-walls** (`wall-r-linpot`, 0.05 nm hard safety guard).
  - **M4 Solvent Evaporation**: transactional whole-molecule absorption-zone removal with stable atom/molecule IDs, multi-segment solvent tracking, thermodynamic accounting, and atomic rollback.
- **CUDA GPU Backend (`dynamol-cuda`, optional `--features cuda`)**:
  - M1 8×8 spatial-tiled LJ engine (241 ns/day on RTX 5060 Ti, +18–21.5% over GROMACS 2026.3 CUDA on 100k LJ, 191.87 MiB dynamic VRAM, 1M-step NVE + RDF verified).
  - M2/M3A/M3B GPU-resident full-force-field engine with device-side cell list, multi-type LJ + real-space Ewald + CSR exclusions + 1-4, persistent `cuFFT` SPME, `3dc`, and dual 9-3 Z-walls (verified on 158,023-atom OPV film within 1.25 GiB board VRAM).
- **Binary Trajectory & Built-in Analysis (`dynamol-io`, `dynamol-cli`)**:
  - Topology-versioned `.dmtj` binary trajectories and `dynamol analyze` (Z-axis density profile $\rho(z)$, RDF $g(r)$, close-contact statistics).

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

# Full-force-field charged 2D film MD with SPME, 3dc, Z-walls, LINCS, V-rescale, evaporation & binary trajectory
cargo run --release -p dynamol-cli -- run \
  --gro frame.gro --top system.top \
  --cutoff 1.2 --lj-modifier shift \
  --spme-grid 32,32,64 --ewald-rtol 1e-5 --ewald-zfac 3.0 \
  --3dc --z-walls --wall-density 10.0 --wall-r-linpot 0.2 --wall-type WALL \
  --lincs --temp 300 --steps 100 --stride 10 \
  --evap-z 4.8 --evap-template CF \
  --traj-out evap.dmtj --checkpoint-out state.cpt

# Bit-exact checkpoint resume
cargo run --release -p dynamol-cli -- resume \
  --gro frame.gro --top system.top --checkpoint-in state.cpt \
  --cutoff 1.2 --lj-modifier shift --spme-grid 32,32,64 --ewald-rtol 1e-5 \
  --ewald-zfac 3.0 --3dc --z-walls --wall-density 10.0 --wall-r-linpot 0.2 --wall-type WALL \
  --lincs --temp 300 --steps 100 --stride 10

# Analyze binary trajectory (Z-density profile, RDF, close contacts)
cargo run --release -p dynamol-cli -- analyze evap.dmtj --z-bins 20 --rdf-rmax 1.2 --rdf-bins 60
```

## Scientific Governance & Verification

- Physics specification: [PHYSICS_SPEC.md](PHYSICS_SPEC.md)
- Acceptance criteria: [ACCEPTANCE_CRITERIA.md](ACCEPTANCE_CRITERIA.md)
- Failure ledger (`OPEN = 0`): [FAILURE_LEDGER.md](FAILURE_LEDGER.md)
- v1.0 Release Report: [docs/2026-12-06_DynaMol_v1_Release_Report.md](docs/2026-12-06_DynaMol_v1_Release_Report.md)

## License

MIT License — see [LICENSE](LICENSE).
