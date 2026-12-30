# Third-Party Attribution & Clean-Room Statement

DynaMol is an MIT-licensed molecular dynamics and multiscale OPV simulation engine written from scratch in native **Rust** and **CUDA C++**.

## Clean-Room License Compliance

- **Zero Copied GPL / LGPL Code**: GROMACS is licensed under `LGPL-2.1` and LAMMPS is licensed under `GPL-2.0`. **No source code, headers, lookup tables, or line-by-line translations from GROMACS, LAMMPS, PLUMED, or VOTCA-XTP are included in DynaMol.**
- Every data structure, force-field term, constraint solver, PME grid kernel, free-energy estimator, and kMC solver in `crates/` and `packaging/pypi/` was independently derived from peer-reviewed scientific publications and [`../PHYSICS_SPEC.md`](../PHYSICS_SPEC.md).

## Foundational Algorithmic Literature

DynaMol acknowledges the authors of the following published physical algorithms and open file-format specifications:

1. **Smooth Particle Mesh Ewald (SPME) & 2D Slab Correction (`3dc`)**:
   - U. Essmann, L. Perera, M. L. Berkowitz, T. Darden, H. Lee, L. G. Pedersen, *J. Chem. Phys.* **1995**, *103*, 8577–8593.
   - I.-C. Yeh, M. L. Berkowitz, *J. Chem. Phys.* **1999**, *111*, 3155–3162.
2. **Parallel Bond Constraints (LINCS & Analytical SETTLE)**:
   - B. Hess, H. Bekker, H. J. C. Berendsen, J. G. E. M. Fraaije, *J. Comput. Chem.* **1997**, *18*, 1463–1472; B. Hess, *J. Chem. Theory Comput.* **2008**, *4*, 116–122.
   - S. Miyamoto, P. A. Kollman, *J. Comput. Chem.* **1992**, *13*, 952–962.
3. **Stochastic Canonical & Isothermal–Isobaric Ensembles (V-rescale & C-rescale)**:
   - G. Bussi, D. Donadio, M. Parrinello, *J. Chem. Phys.* **2007**, *126*, 014101.
   - M. Bernetti, G. Bussi, *J. Chem. Phys.* **2020**, *153*, 114107.
4. **Alchemical Soft-Core Potentials, WHAM, MBAR, REST2 & Well-Tempered Metadynamics**:
   - T. C. Beutler, A. E. Mark, R. C. van Schaik, P. R. Gerber, W. F. van Gunsteren, *Chem. Phys. Lett.* **1994**, *222*, 529–539.
   - S. Kumar, J. M. Rosenberg, D. Bouzida, R. H. Swendsen, P. A. Kollman, *J. Comput. Chem.* **1992**, *13*, 1011–1021.
   - M. R. Shirts, J. D. Chodera, *J. Chem. Phys.* **2008**, *129*, 124105.
   - L. Wang, R. A. Friesner, B. J. Berne, *J. Phys. Chem. B* **2011**, *115*, 9431–9438.
   - A. Barducci, G. Bussi, M. Parrinello, *Phys. Rev. Lett.* **2008**, *100*, 020603.
5. **Organic Semiconductor Thole Polarization, Transient Localization Theory (KPM-TLT) & Onsager–Braun Dissociation**:
   - B. T. Thole, *Chem. Phys.* **1981**, *59*, 341–350; C. Poelking, D. Andrienko, *J. Chem. Theory Comput.* **2016**, *12*, 4516–4523.
   - S. Fratini, D. Mayou, S. Ciuchi, *Adv. Funct. Mater.* **2016**, *26*, 2292–2315; A. Weiße, G. Wellein, A. Alvermann, H. Fehske, *Rev. Mod. Phys.* **2006**, *78*, 275–306.
   - C. L. Braun, *J. Chem. Phys.* **1984**, *80*, 4157–4161.
6. **External Reference Benchmark Engine**:
   - Cross-engine L2/L3 numerical verification benchmarks in [`VALIDATION.md`](VALIDATION.md) were measured against an unmodified external installation of **GROMACS 2026.3** (M. J. Abraham *et al.*, *SoftwareX* **2015**, *1–2*, 19–25).

## Bundled Third-Party Runtime Libraries (CUDA Release Archives)

- **NVIDIA CUDA Runtime & cuFFT (`cudart` / `cufft`)**: Pre-compiled `-cuda` release archives redistribute unmodified NVIDIA CUDA runtime shared libraries (`cudart64_*.dll` / `cufft64_*.dll` on Windows; `libcudart.so.12` / `libcufft.so.11` on Linux). These binaries are **not** covered by DynaMol's MIT License; they remain proprietary software of NVIDIA Corporation redistributed under the NVIDIA CUDA Toolkit EULA. See [`../THIRD_PARTY_LICENSES/NVIDIA_CUDA.txt`](../THIRD_PARTY_LICENSES/NVIDIA_CUDA.txt) for details.

