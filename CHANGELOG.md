# Changelog

All notable changes to **DynaMol** are documented in this file.

## [1.0.0] - 2026-12-07

First clean-room scientific release milestone (`v1.0.0`, completing internal `v1.0`–`v1.6` development phases).

### Added
- **Pure-Rust GROMACS `.xtc` Native Trajectory Reader** (`dynamol-io::xtc`): Clean-room XDR + XTC `1995`/`2023` compressed and uncompressed decoding, fast frame-seek striding (`--frame-stride`, `--max-frames`), validated to `0.0 nm` coordinate/box error against `gmx_d trjconv` and tested on real 69,110-atom OPV trajectories.
- **CPU `f64` Golden Reference & Oracle** (`dynamol-cpu`, `dynamol-oracle`): Triclinic PBC, Lorentz–Berthelot LJ (`plain`, `shift`, `force-switch`), GROMACS-aligned analytical `DispCorr=EnerPres`, bonded interactions (`bonds/1`, `angles/1`, `dihedrals/1,4,9`), `nrexcl` + 1-4 exclusions, 3D B-spline SPME, Yeh–Berkowitz `3dc` slab correction, dual 9-3 Z-walls, LINCS, V-rescale, and isotropic/semi-isotropic C-rescale.
- **CUDA Resident GPU Engine** (`dynamol-cuda`, `--features cuda`):
  - `--device cuda --fast`: zero-atomic 8×8 spatial cluster nonbonded kernel + L1-cached 2048-pt Ewald table, modulo-free `CUFFT_R2C`/`C2R` SPME pipelined over dual CUDA streams, heavy-atom star GPU LINCS with exact constraint virial and symplectic `b_old` projection, `comm-mode` COM drift subtraction, V-rescale/C-rescale instantaneous full-virial coupling, and `DispCorr=EnerPres` (`52.42 ns/day @ 2 fs` on 83,930-atom OPV dry bulk, `< 1.31 GiB` VRAM; `350+ ns/day` on 2,606-atom ternary OPV).
  - `--device cuda --deterministic`: pure `f64` GPU validation path matching `gmx_d` within `1.03e-6 kJ/mol`.
- **M4 Dynamic Solvent Evaporation & Declarative Workflows** (`dynamol-core`, `dynamol-cli`): Transactional whole-molecule evaporation with live GPU topology hot-rebuild, atomic checksummed checkpoints, and declarative `dynamol workflow <plan.json> [--resume]` orchestration (`minimize -> NVT -> NPT -> evap -> annealing`).
- **OPV Morphology & Screening Suite** (`dynamol analyze`, `dynamol export`): Native `.dmtj` v1/v2 compressed trajectories, `.gro`/`.pdb` export, per-template $\rho_i(z)$, inter-template Interaction Energy (`E_LJ`/`E_Coul`/`E_total`), 3D Bondi Free Volume Fraction (`FVR`), selective aromatic/residue $\pi$-$\pi$ RDF, unwrapped COM MSD/$D$, Herman's $P_2$ orientation, interface/bulk evolution, CSV exports (`--csv-dir`), and automated plotting scripts.

### Known Scope & Limitations (Planned for v2.0)
- GPU resident engine (`ResidentGpuEngine`) and `dynamol analyze` currently fail closed on non-orthogonal triclinic boxes (`cell.tilt != 0`); full triclinic GPU tiling and triclinic `analyze` MIC are targeted for `v2.0`.
- GPU `ForceSwitch` LJ modifier is fail-closed on CUDA (supported on CPU `f64`).
- Multi-version post-evaporation topology re-mapping in `dynamol analyze` and M4 GPU-native host-free evaporation are planned for `v2.0`.
