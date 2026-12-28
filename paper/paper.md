---
title: 'DynaMol: A Clean-Room Rust and CUDA Multiscale Molecular Dynamics, Polarizable PME-ML/MM, and Quantum Charge-Transport Engine for Organic Photovoltaics'
tags:
  - Rust
  - CUDA
  - molecular dynamics
  - organic photovoltaics
  - machine-learning potentials
  - transient localization theory
authors:
  - name: Dewei Yang
    affiliation: 1
affiliations:
  - name: Independent Researcher
    index: 1
date: 26 December 2026
bibliography: paper.bib
---

# Summary

**DynaMol** (`yangdw2024/DynaMol`, distinct from legacy C++ chemoinformatics descriptor libraries) is an MIT-licensed, clean-room **Rust + CUDA** classical and hybrid machine-learning/molecular-mechanics (`PME-ML/MM`) simulation engine purpose-built for **organic photovoltaic (OPV)** and organic semiconductor thin-film processing, enhanced sampling, and multiscale exciton/charge-transport prediction. Reading standard GROMACS inputs (`.gro`, `.top`/`.itp` with full C-preprocessor `#define`/`#ifdef` macro expansion and `$GMXLIB` force-field resolution, `.mdp`, `.xtc`) directly without external format converters, DynaMol couples a dual-reference `f64` verification core (`dynamol-cpu` multi-core Rayon + `x86_64` AVX2 SIMD and `dynamol-oracle` independent 27-image $O(N^2)$ brute-force reference) with a GPU-resident CUDA Graph engine (`dynamol-cuda`), standalone free-energy estimators (`dynamol-sampling`: `WHAM`, `MBAR`, `BAR`, `TI`), and a zero-glue mesoscale transport library (`dynamol-transport`).

# Statement of Need

Predicting the power conversion efficiency of solution-processed OPV blends from molecular structure requires bridging four coupled physical regimes: (1) non-equilibrium solvent evaporation and morphological phase separation on 10–100 nm scales, (2) polarizable electrostatic site-energy disorder ($\sigma_E$), (3) frontier-orbital nodal phase interference in intermolecular electronic couplings ($J_{ij}$), and (4) the crossover between localized Marcus polaron hopping [@Marcus1993] in amorphous domains and wavepacket delocalization governed by **Transient Localization Theory (TLT)** [@Fratini2016; @Giannini2022] in paracrystalline non-fullerene acceptors (NFAs).

Existing open-source ecosystems remain fragmented across disconnected tools. Production GPU MD engines such as **GROMACS** [@Abraham2015], **OpenMM** [@Eastman2023], **LAMMPS** [@Thompson2022], and **Molly.jl** [@Greener2024] excel at general biomolecular or materials dynamics, yet require external PLUMED patches or Python frameworks for multi-state `REST2`/`HREX` + `MBAR` workflows [@Shirts2008], hit 7–12 ms/step LibTorch dispatch overheads or default to mechanical embedding on small ML regions, and lack built-in OPV device transport solvers. Conversely, specialized organic electronic suites such as **VOTCA-XTP** [@Wehner2018] and **MorphCT** [@Jones2017] rely on brittle multi-file XML/HDF5/Python glue pipelines and omit linear-scaling TLT solvers, while **PlanckTon** was archived in 2024. DynaMol closes this gap in a single portable architecture.

# Key Algorithmic & Architectural Innovations

1. **Three-Tier Dual-Oracle Numerical Governance**: Every force-field term—including skewed triclinic LJ (`Plain`, `Potential-shift`, `Force-switch`), 4th-order B-spline 3D Smooth Particle-Mesh Ewald (`SPME`) [@Essmann1995], Yeh–Berkowitz `3dc` 2D slab dipole correction [@Yeh1999] with monoclinic in-plane XY shear (`--anisotropic-xy`), CHARMM bicubic `CMAP`, virtual sites (`2/3/4`), `LINCS`/`SETTLE`, Bussi `V-rescale`/`C-rescale` ensembles [@Bussi2007; @Bernetti2020], and experimental single-point 1D Z-slab partitioning primitives (`dynamol-core::dd`)—is continuously validated against central finite differences (`< 4.3e-8`), `dynamol-oracle` (`4.66e-15 kJ/(mol·nm)`), and double-precision **GROMACS 2026.3 (`gmx_d`)** (`1-4` Ewald `|ΔE| = 5.16e-10 kJ/mol`; Beutler soft-core FEP [@Beutler1994] `< 6.4e-7 kJ/mol`).
2. **GPU-Resident Polystate CUDA Graphs & Bidirectional `PME-ML/MM`**: `dynamol-cuda` combines 8×8 checkerboard cluster-tiled neighbor lists, non-blocking multi-stream replica exchange (`T-REMD`, `REST2`, `HREX`, `REUS`) with device-side polystate Graph slots (zero graph recapture on replica swaps), transactional whole-molecule dynamic solvent evaporation (`--evap-z`), GPU cutoff-sphere environment gathering (`95.3%` D2H bandwidth reduction), bidirectional SPME reciprocal ML $\leftrightarrow$ MM polarization with cross-virials, and an in-process zero-Python `OrtApi` v14 C-ABI ONNX runtime loader (`1.50x` faster than IPC).
3. **Reviewer-Grade Multiscale OPV Transport (`dynamol-transport`)**:
   - **Frontier-Orbital Phase-Aware Couplings**: Constructs heteroatom-parameterized conjugated Hückel `HOMO` (donor) and `LUMO` (acceptor) eigenstates with local atomic $2p_z$ normals to evaluate all-atom Slater–Koster $2p_\pi / 2p_\sigma$ dimer overlaps (capturing lateral $\pi$-slip nodal cancellation and sign inversion), seamlessly overridden by first-principles `CalChem` (`opv.qc_couplings.v1`) DFT dimer tables.
   - **2D Periodic & Conducting-Electrode Image-Charge Bipolar kMC**: Enforces Dirichlet equipotential boundary conditions at collecting anode/cathode planes ($z = 0, L_z$) via Helmholtz mirror-image series + 2D XY periodic Ewald-damped lattice shells, paired with sub-molecular Thole polarizable site energies and Onsager–Braun CT dissociation [@Braun1984].
   - **Mode-Specific Quantum-Classical `KPM-TLT`**: Solves giant connected $\pi$-networks ($M_c \ge 2,662$) in $O(N_{\text{Cheb}} \cdot |E|)$ via Jackson-damped Chebyshev moments (`< 2%` vs exact diagonalization) while partitioning $J_{\text{Peierls}}(\omega)$ at $\hbar\omega_{\text{cut}} = 2 k_B T$ to apply quantum Holstein–Peierls polaron band-narrowing $\exp(-g_{\text{hf}}^2)$ to high-frequency intramolecular stretches [@Giannini2022].

# End-to-End Slab Verification & Method Ablation (v1.18.0)

To verify end-to-end coupling across preprocessing, CUDA execution, dynamic topology updates, and quantum transport, `verification/verify_v1_18_opv_e2e.py` executes a 1,296-atom wet conjugated-core slab (`36` 12-atom `PM6` donor cores, `36` 14-atom `BTP` acceptor cores, and `72` chloroform molecules in an `8.40 × 3.60 × 9.20 nm` box). On an NVIDIA GeForce RTX 5060 Ti (`sm_120`), CPU `f64` and CUDA `--deterministic` single-point evaluations agree to `rel_du = 2.00 × 10^-15` (`max |ΔF| = 3.12 × 10^-10 kJ/(mol·nm)`). During accelerated in-situ evaporation (`--evap-z 4.85`, `330 K`, `1,000` steps, `dt = 0.001 ps`), DynaMol sustains `165.42 ns/day` (`316.52 ns/day` streaming peak), skips `77.5%` (`31/40`) of device-to-host probe transfers, removes `48` solvent molecules across `9` topology updates with `max |Δq| = 6.66 × 10^-16 e`, and preserves exact `Lz = 9.2000 nm` under `--anisotropic-xy --3dc --z-walls` annealing (`350 → 300 K`, `156.18 ns/day`). On the identical trajectory, a controlled A/B ablation confirms that enabling `v1.18.0` phase-aware FMO coupling, conducting-electrode mirror images, and mode-specific quantum TLT shifts the `300 K` mobility balance ratio (`μ_h / μ_e`) from `0.0278` (legacy empirical baseline, which exhibits a `0.1265 cm²/Vs` AC artifact at `0.04 eV`) to `0.1523`, lowers electron `μ_iso` from `6.730 × 10^-2` to `2.137 × 10^-2 cm²/Vs`, and extends bipolar ToF transit time from `3.84` to `19.80 ns`. In `v1.19.0`, introducing a 3D periodic Parry/Ewald lookup table (`Parry2dLut`, `< 1.0 × 10^-4 eV` vs exact series) plus single-pass binary-search kMC reduces full Stage 4 transport runtime from `136.83` to `4.89 s` (`28×` speedup), first-principles ORCA 6.1.1 B3LYP/def2-SVP dimer slip scans validate `FmoSlaterKoster` (`R = 0.9999` ethene HOMO, `R = 0.9977` thiophene LUMO, exact `1.60 Å` thiophene $a_2$ HOMO nodal zero after fixing Streitwieser $h_S = 1.15$), and Tier L3 NPT bulk-liquid benchmarks match GROMACS 2026.3 to `0.18%` on TIP3P water (`986.14` vs `984.40 kg/m³`, `624 ns/day`) and `1.26%` on OPLS-AA chloroform (`1430.16` vs `1412.40 kg/m³`, `342 ns/day`). Because the OPV slab benchmark uses side-chain-free planar core fragments and an accelerated `1.0 ps` evaporation protocol, it provides numerical verification and method-sensitivity evidence rather than experimental device-mobility calibration.

# Acknowledgements

We acknowledge open-source cross-validation baselines provided by the GROMACS and VOTCA developer communities.

# References
