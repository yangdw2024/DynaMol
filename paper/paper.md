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
  - name: Department of Chemistry, Yanbian University, Yanji, China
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

1. **Three-Tier Dual-Oracle Numerical Governance**: Every force-field term—including skewed triclinic LJ (`Plain`, `Potential-shift`, `Force-switch`), 4th-order B-spline 3D Smooth Particle-Mesh Ewald (`SPME`) [@Essmann1995], Yeh–Berkowitz `3dc` 2D slab dipole correction [@Yeh1999] with monoclinic in-plane XY shear (`--anisotropic-xy`), CHARMM bicubic `CMAP`, virtual sites (`2/3/4`), `LINCS`/`SETTLE`, Bussi `V-rescale`/`C-rescale` ensembles [@Bussi2007; @Bernetti2020], and 1D Z-slab spatial domain decomposition (`dynamol-core::dd`)—is continuously validated against central finite differences (`< 4.3e-8`), `dynamol-oracle` (`4.66e-15 kJ/(mol·nm)`), and double-precision **GROMACS 2026.3 (`gmx_d`)** (`1-4` Ewald `|ΔE| = 5.16e-10 kJ/mol`; Beutler soft-core FEP [@Beutler1994] `< 6.4e-7 kJ/mol`).
2. **GPU-Resident Polystate CUDA Graphs & Bidirectional `PME-ML/MM`**: `dynamol-cuda` combines 8×8 checkerboard cluster-tiled neighbor lists, non-blocking multi-stream replica exchange (`T-REMD`, `REST2`, `HREX`, `REUS`) with device-side polystate Graph slots (zero graph recapture on replica swaps), transactional whole-molecule dynamic solvent evaporation (`--evap-z`), GPU cutoff-sphere environment gathering (`95.3%` D2H bandwidth reduction), bidirectional SPME reciprocal ML $\leftrightarrow$ MM polarization with cross-virials, and an in-process zero-Python `OrtApi` v14 C-ABI ONNX runtime loader (`1.50x` faster than IPC).
3. **Reviewer-Grade Multiscale OPV Transport (`dynamol-transport`)**:
   - **Frontier-Orbital Phase-Aware Couplings**: Constructs heteroatom-parameterized conjugated Hückel `HOMO` (donor) and `LUMO` (acceptor) eigenstates with local atomic $2p_z$ normals to evaluate all-atom Slater–Koster $2p_\pi / 2p_\sigma$ dimer overlaps (capturing lateral $\pi$-slip nodal cancellation and sign inversion), seamlessly overridden by first-principles `CalChem` (`opv.qc_couplings.v1`) DFT dimer tables.
   - **2D Periodic & Conducting-Electrode Image-Charge Bipolar kMC**: Enforces Dirichlet equipotential boundary conditions at collecting anode/cathode planes ($z = 0, L_z$) via Helmholtz mirror-image series + 2D XY periodic Ewald-damped lattice shells, paired with sub-molecular Thole polarizable site energies and Onsager–Braun CT dissociation [@Braun1984].
   - **Mode-Specific Quantum-Classical `KPM-TLT`**: Solves giant connected $\pi$-networks ($M_c \ge 2,662$) in $O(N_{\text{Cheb}} \cdot |E|)$ via Jackson-damped Chebyshev moments (`< 2%` vs exact diagonalization) while partitioning $J_{\text{Peierls}}(\omega)$ at $\hbar\omega_{\text{cut}} = 2 k_B T$ to apply quantum Holstein–Peierls polaron band-narrowing $\exp(-g_{\text{hf}}^2)$ to high-frequency intramolecular stretches [@Giannini2022].

# Acknowledgements

We acknowledge open-source cross-validation baselines provided by the GROMACS and VOTCA developer communities.

# References
