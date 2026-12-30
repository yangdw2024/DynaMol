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
  - name: Dewu Yang
    orcid: 0009-0006-6247-4924
    affiliation: 1
affiliations:
  - name: Independent Researcher
    index: 1
date: 30 December 2026
bibliography: paper.bib
---

# Summary

**DynaMol** (`yangdw2024/DynaMol`, distinct from legacy C++ chemoinformatics descriptor libraries) is an MIT-licensed, clean-room **Rust + CUDA** classical and hybrid machine-learning/molecular-mechanics (`PME-ML/MM`) simulation engine built for **organic photovoltaic (OPV)** thin-film processing, enhanced sampling, and multiscale charge-transport prototyping. It reads standard GROMACS inputs (`.gro`, `.top`/`.itp` with `#define`/`#ifdef` preprocessing and `$GMXLIB` resolution, `.mdp`, `.ndx`, `.xtc`, `.pdb`) directly without external format converters, coupling a dual-reference `f64` verification core (`dynamol-cpu` and `dynamol-oracle`) with a single-GPU CUDA Graph engine (`dynamol-cuda`), free-energy estimators (`dynamol-sampling`), a mesoscale transport library (`dynamol-transport`), and a Python workflow SDK (`Simulation`, `EvaporationProtocol`, `OPVTransportPipeline`).

# Statement of Need

Predicting charge transport in solution-processed OPV blends requires connecting solvent evaporation and phase separation, polarizable electrostatic site-energy disorder ($\sigma_E$), frontier-orbital nodal phase interference in electronic couplings ($J_{ij}$), and the crossover from localized Marcus polaron hopping [@Marcus1993] to wavepacket delocalization described by **Transient Localization Theory (TLT)** [@Fratini2016; @Giannini2022]. Researchers currently assemble these stages across disconnected codebases with fragile intermediate file conversions. DynaMol integrates native GROMACS-format ingestion, in-situ solvent evaporation, enhanced sampling, and TLT/kMC transport into a single portable binary and Python SDK suited for rapid method prototyping and reproducible single-GPU workflows.

# State of the field

General-purpose molecular dynamics engines—including **GROMACS** [@Abraham2015], **OpenMM** [@Eastman2023], **LAMMPS** [@Thompson2022], and **Molly.jl** [@Greener2024]—set the gold standard for multi-node scalability, force-field breadth, and biomolecular or materials production runs. However, none ship built-in OPV evaporation-to-device transport pipelines; multi-state free-energy workflows (`REST2`/`HREX` + `MBAR` [@Shirts2008]) typically rely on external patches or Python orchestration, and coupling small ML regions over Python IPC incurs dispatch overhead. Conversely, specialized organic electronic suites such as **VOTCA-XTP** [@Wehner2018] and **MorphCT** [@Jones2017] excel at electronic-structure and hopping analysis but require external MD engines, multi-file XML/HDF5 glue pipelines, and omit built-in GPU solvent evaporation. **PlanckTon** (`cmelab/planckton`) was archived in 2024. DynaMol does not seek to replace GROMACS for multi-GPU production dynamics or VOTCA-XTP for *ab initio* `GW-BSE` calculations; instead, it fills the niche for a self-contained, single-GPU, zero-glue prototype spanning classical evaporation through linear-scaling `KPM-TLT` and bipolar kMC.

# Software design

DynaMol is organized as a modular Rust Cargo workspace separating physics kernels, numerical verification, I/O, sampling, transport, and CLI orchestration:

- **Core & Dual-Oracle Verification (`dynamol-core`, `dynamol-cpu`, `dynamol-oracle`)**: Shared topology/Hamiltonian structures and an independent 27-image $O(N^2)$ brute-force `f64` oracle verify Rayon/AVX2 kernels, skewed triclinic Lennard-Jones (`plain`, `potential-shift`, `force-switch`), 4th-order B-spline 3D `SPME` [@Essmann1995], Yeh–Berkowitz `3dc` slab dipole corrections [@Yeh1999] with in-plane XY shear (`--anisotropic-xy`), `LINCS`/`SETTLE`, Beutler soft-core FEP [@Beutler1994], and Bussi `V-rescale`/`C-rescale` ensembles [@Bussi2007; @Bernetti2020]. Single-point 1D Z-slab partitioning (`dynamol-core::dd`) remains experimental; multi-node MPI domain decomposition is not implemented.
- **Single-GPU CUDA Engine (`dynamol-cuda`)**: Implements 8×8 cluster-tiled neighbor lists, non-blocking multi-stream replica exchange (`T-REMD`, `REST2`, `HREX`, `REUS`) with device-side polystate CUDA Graph slots, transactional whole-molecule evaporation (`--evap-z`), GPU cutoff-sphere environment gathering, bidirectional `PME-ML/MM` reciprocal polarization, and an in-process C-ABI ONNX runtime loader (`OrtApi` v14). Release builds bundle unmodified NVIDIA `cudart`/`cufft` runtime libraries under the NVIDIA CUDA Toolkit EULA (`THIRD_PARTY_LICENSES/NVIDIA_CUDA.txt`).
- **Sampling & Transport (`dynamol-sampling`, `dynamol-transport`)**: Provides standalone `WHAM`/`MBAR`/`BAR`/`TI` estimators, heteroatom-parameterized conjugated Hückel `FmoSlaterKoster` couplings (overridable by external DFT dimer tables), sub-molecular Thole polarizable site energies, Onsager–Braun CT dissociation [@Braun1984], 2D Parry/Ewald electrode image-charge bipolar kMC with Marcus–Levich–Jortner recombination, and Jackson-damped Chebyshev `KPM-TLT`.
- **Verification Scope**: Every force-field term is checked against central finite differences (`< 4.3e-8`), `dynamol-oracle` (`4.66e-15 kJ/(mol·nm)`), and double-precision **GROMACS 2026.3 (`gmx_d`)** (`1-4` Ewald `|ΔE| = 5.16e-10 kJ/mol`; soft-core FEP `< 6.4e-7 kJ/mol`). On an RTX 5060 Ti (`sm_120`), Tier L3 bulk-liquid NPT densities under `--lj-modifier shift` match GROMACS 2026.3 CUDA to `0.90%` (TIP3P water) and `2.34%` (OPLS-AA `CHCl3`), and 6-state CUDA `HREX -> MBAR` methane hydration converges to `+10.71 ± 0.85 kJ/mol` (`0` overlap warnings; experimental reference `+8.4 kJ/mol`). Bundled binary/ternary OPV scripts (`examples/opv_pm6_y6_fullatom/` and `verification/run_opv_binary_vs_ternary_benchmark.py`, `3,512` explicit atoms each) use **simplified 54-atom PM6 and 59-atom Y6 fragments**—and a 4-atom charge-perturbed (`±0.02 e`) `L8B` proxy rather than real 187-atom Y6 or 2-butyloctyl L8-BO—under an accelerated `1.5 ps` protocol designed solely for fast regression and workflow demonstration.

# Research impact statement

DynaMol is an early-stage research software project maintained by a single developer (`v2.0.x`), providing an open-source, reproducible testbed for coupling solvent evaporation protocols, enhanced free-energy sampling, and mesoscale organic charge-transport algorithms without external format-conversion glue. Its primary immediate value lies in rapid prototyping, educational single-GPU demonstrations (including a zero-install Colab notebook), and cross-engine numerical verification against `gmx_d`. Broad external adoption, multi-nanosecond equilibrium benchmarks on full chemical structures (such as 187-atom Y6 blends), and independent reproduction by external research groups remain ongoing goals rather than completed milestones; no external peer-reviewed publications citing DynaMol are claimed here.

# AI usage disclosure

Generative AI coding assistants were used during development for software engineering tasks including code scaffolding, module refactoring, CLI/SDK boilerplate, documentation editing, verification script drafting, and structuring parts of this manuscript. All scientific equations, force-field conventions, numerical tolerances, citations, and benchmark figures reported in the repository were reviewed by the author and verified against deterministic tests, `dynamol-oracle`, and unmodified external GROMACS 2026.3 / ORCA 6.1.1 reference outputs where stated. Where public CI lacks GPU hardware or where benchmarks use simplified `1.5 ps` fragments, those limitations are explicitly disclosed.

# Acknowledgements

We acknowledge open-source cross-validation baselines provided by the GROMACS and VOTCA developer communities.

# References
