# DynaMol

**DynaMol** is a clean-room classical molecular dynamics (MD) engine written in Rust + CUDA, designed for organic photovoltaic (OPV) thin-film equilibration, solvent evaporation, and high-precision scientific verification against GROMACS 2026.3.

## Core Capabilities (v1.3 Workflow Automation, 53+ ns/day Dual-Stream R2C GPU & Origin CSV)

- **CPU `f64` Golden Reference (`dynamol-cpu` & `dynamol-oracle`)**:
  - Triclinic PBC, multi-type LJ (Lorentz–Berthelot; `plain`, `shift`, `force-switch`), molecular exclusions (`nrexcl` + explicit), and 1-4 scaling (`LJ-14` & `Coulomb-14`).
  - Bonded force field: harmonic bonds (`bonds/1`), harmonic angles (`angles/1`), periodic proper (`dihedrals/9`) & improper (`dihedrals/4`) torsions.
  - Long-range electrostatics: 3D Smooth Particle Mesh Ewald (**SPME**, 4th-order B-spline, `ewald-rtol` aligned with GROMACS 2026.3).
  - Constraints & Ensembles: **LINCS**, **Leap-frog**, **V-rescale** thermostat, **C-rescale** barostat (isotropic & semi-isotropic XY-only), and bit-exact checksummed atomic checkpoints.
  - 2D Thin-Film Physics: **Yeh–Berkowitz `3dc`** dipole correction (`ewald-zfac`) and dual **9-3 Z-walls** (`wall-r-linpot`, 0.05 nm hard safety guard).
  - **M4 Solvent Evaporation**: transactional whole-molecule absorption-zone removal with stable atom/molecule IDs, multi-segment solvent tracking, thermodynamic accounting, and atomic rollback.
- **CUDA GPU Backend (`dynamol-cuda`, optional `--features cuda`)**:
  - M1 8×8 spatial-tiled LJ engine (241 ns/day on RTX 5060 Ti, +18–21.5% over GROMACS 2026.3 CUDA on 100k LJ, 191.87 MiB dynamic VRAM, 1M-step NVE + RDF verified).
  - M2/M3A/M3B GPU-resident full-force-field engine (`--device cuda --fast` half-list 8×8 spatial cluster tiling + 64-bit exclusion bitmask + precomputed LJ table + Real-to-Complex `CUFFT_R2C/C2R` SPME overlapped on dual CUDA streams + `nstcouple` pipelined bursts, or `--deterministic` pure `f64`) with `3dc`, dual 9-3 Z-walls, GPU LINCS, GPU steepest-descent minimization, exact full-virial GPU V-rescale/C-rescale, linear temperature annealing, and live mid-loop M4 evaporation + hot-rebuild (verified on 1,015–1,025-atom post-anneal OPV film against `gmx_d` to `6.23e-7 kJ/mol` energy / `4.08e-3 kJ/mol` virial, and 158,023-atom OPV film at **`53.09 ns/day @ 2 fs`** within **`1.47 GiB`** board VRAM).
- **Workflow Orchestrator, Compressed Trajectories & Scientific Export (`dynamol-io`, `dynamol-cli`)**:
  - `dynamol workflow <plan.json> [--resume]`: declarative multi-stage MD pipelines (`minimize → NVT → NPT → M4 evaporation → multi-segment thermal annealing`) with per-stage atomic checkpoints, crash resume, and JSON/Markdown reports.
  - Topology-versioned `.dmtj` v1 & quantized v2 compressed trajectories (`--traj-compressed`, 50% smaller, 4× finer than XTC), `dynamol export` (multi-version `.gro` / `.pdb` for MolNova / VMD), and `dynamol analyze --top --csv-dir` (per-template $\rho_i(z)$, inter-template contacts & ternary partner enrichment, $\pi$-$\pi$ RDF peak, conjugated-plane `face-on`/`edge-on` & Herman's $P_2$, plus Origin/DoubaoPlot CSV tables).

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

# Run a declarative multi-stage OPV workflow (minimize -> NVT -> NPT -> evaporation -> annealing) with crash resume
cargo run --release -p dynamol-cli --features cuda -- workflow plan.json --resume

# Export multi-version binary trajectory to .gro / .pdb for MolNova or VMD
cargo run --release -p dynamol-cli -- export evap.dmtj --out vis_film --format pdb --gro frame.gro --top system.top

# Analyze binary trajectory & export Origin / DoubaoPlot CSV tables
cargo run --release -p dynamol-cli -- analyze evap.dmtj --top system.top --z-bins 20 --rdf-rmax 1.2 --rdf-bins 60 --csv-dir origin_csv
```

## Scientific Governance & Verification

- Physics specification: [PHYSICS_SPEC.md](PHYSICS_SPEC.md)
- Acceptance criteria: [ACCEPTANCE_CRITERIA.md](ACCEPTANCE_CRITERIA.md)
- Failure ledger (`OPEN = 0`): [FAILURE_LEDGER.md](FAILURE_LEDGER.md)
- v1.0 Release Report: [docs/2026-12-06_DynaMol_v1_Release_Report.md](docs/2026-12-06_DynaMol_v1_Release_Report.md)

## License

MIT License — see [LICENSE](LICENSE).
