# DynaMol

**DynaMol** is a clean-room classical molecular dynamics (MD) engine written in Rust + CUDA, designed for organic photovoltaic (OPV) thin-film equilibration, solvent evaporation, and high-precision scientific verification against GROMACS 2026.3.

## Core Capabilities (v1.2 8×8 Cluster GPU & Binary/Ternary OPV Morphology)

- **CPU `f64` Golden Reference (`dynamol-cpu` & `dynamol-oracle`)**:
  - Triclinic PBC, multi-type LJ (Lorentz–Berthelot; `plain`, `shift`, `force-switch`), molecular exclusions (`nrexcl` + explicit), and 1-4 scaling (`LJ-14` & `Coulomb-14`).
  - Bonded force field: harmonic bonds (`bonds/1`), harmonic angles (`angles/1`), periodic proper (`dihedrals/9`) & improper (`dihedrals/4`) torsions.
  - Long-range electrostatics: 3D Smooth Particle Mesh Ewald (**SPME**, 4th-order B-spline, `ewald-rtol` aligned with GROMACS 2026.3).
  - Constraints & Ensembles: **LINCS**, **Leap-frog**, **V-rescale** thermostat, **C-rescale** barostat (isotropic & semi-isotropic XY-only), and bit-exact checksummed atomic checkpoints.
  - 2D Thin-Film Physics: **Yeh–Berkowitz `3dc`** dipole correction (`ewald-zfac`) and dual **9-3 Z-walls** (`wall-r-linpot`, 0.05 nm hard safety guard).
  - **M4 Solvent Evaporation**: transactional whole-molecule absorption-zone removal with stable atom/molecule IDs, multi-segment solvent tracking, thermodynamic accounting, and atomic rollback.
- **CUDA GPU Backend (`dynamol-cuda`, optional `--features cuda`)**:
  - M1 8×8 spatial-tiled LJ engine (241 ns/day on RTX 5060 Ti, +18–21.5% over GROMACS 2026.3 CUDA on 100k LJ, 191.87 MiB dynamic VRAM, 1M-step NVE + RDF verified).
  - M2/M3A/M3B GPU-resident full-force-field engine (`--device cuda --fast` half-list 8×8 spatial cluster tiling + 64-bit exclusion bitmask + precomputed LJ table + coalesced cluster forces, or `--deterministic` pure `f64`) with persistent `cuFFT` SPME, `3dc`, dual 9-3 Z-walls, GPU LINCS, exact full-virial GPU V-rescale/C-rescale, and live mid-loop M4 evaporation + hot-rebuild (verified on 1,025-atom charged OPV film against `gmx_d` to `7.24e-7 kJ/mol` energy / `1.23e-11 kJ/mol` GPU-CPU virial, and 158,023-atom OPV film at **`36.16 ns/day @ 2 fs`** within **`1.46 GiB`** board VRAM).
- **Binary Trajectory, Visualization Export & Binary/Ternary OPV Analysis (`dynamol-io`, `dynamol-cli`)**:
  - Topology-versioned `.dmtj` binary trajectories, `dynamol export` (multi-version `.gro` / `.pdb` frames for MolNova / VMD), and `dynamol analyze --top` (per-template vertical density $\rho_i(z)$, inter-template interface contacts & ternary partner enrichment, $\pi$-$\pi$ stacking RDF peak, conjugated-plane `face-on`/`edge-on` & Herman's $P_2$ orientation, and multi-frame time series).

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

# Export multi-version binary trajectory to .gro / .pdb for MolNova or VMD
cargo run --release -p dynamol-cli -- export evap.dmtj --out vis_film --format pdb --gro frame.gro --top system.top

# Analyze binary trajectory (per-template Z-density profile, D-A contacts, RDF & pi-pi peak)
cargo run --release -p dynamol-cli -- analyze evap.dmtj --top system.top --z-bins 20 --rdf-rmax 1.2 --rdf-bins 60
```

## Scientific Governance & Verification

- Physics specification: [PHYSICS_SPEC.md](PHYSICS_SPEC.md)
- Acceptance criteria: [ACCEPTANCE_CRITERIA.md](ACCEPTANCE_CRITERIA.md)
- Failure ledger (`OPEN = 0`): [FAILURE_LEDGER.md](FAILURE_LEDGER.md)
- v1.0 Release Report: [docs/2026-12-06_DynaMol_v1_Release_Report.md](docs/2026-12-06_DynaMol_v1_Release_Report.md)

## License

MIT License — see [LICENSE](LICENSE).
