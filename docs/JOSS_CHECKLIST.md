# JOSS Submission Pre-Flight Checklist — DynaMol (`v2.0.0`)

This checklist audits **DynaMol** against the official [Journal of Open Source Software (JOSS) Review Criteria](https://joss.readthedocs.io/en/latest/review_criteria.html) before formal submission.

## 1. General & Open-Source Governance
- [x] **OSI-approved License**: Root [`LICENSE`](../LICENSE) (`MIT License`) + matching `license = "MIT"` across `Cargo.toml`, `packaging/pypi/pyproject.toml`, `npm/package.json`, and `CITATION.cff`.
- [x] **Open Repository & Issue Tracker**: Public GitHub repository `https://github.com/yangdw2024/DynaMol` with transparent multi-commit engineering history and [`docs/FAILURE_LEDGER.md`](FAILURE_LEDGER.md).
- [x] **Community Guidelines**: [`CONTRIBUTING.md`](../CONTRIBUTING.md) documenting bug reports, feature proposals, physics verification rules, and pull request workflow.
- [x] **Citation Metadata**: Valid [`CITATION.cff`](../CITATION.cff) aligned with `v2.0.0` and `paper/paper.md`.
- [x] **Zero Hardcoded Local Paths / Zero Secrets**: Continuously enforced by automated redline hygiene check in `.github/workflows/ci.yml`.

## 2. Functionality & Installation
- [x] **Cross-Platform Pre-Compiled Binaries**: GitHub Releases ship Linux x86_64 (`-cpu` and self-contained `-cuda` with bundled `libcudart` + `libcufft`), Windows x86_64 (`-cpu` and `-cuda`), and macOS ARM64 (`-cpu`) with `SHA256SUMS.txt`.
- [x] **Zero-Compile Package Managers**: Published on PyPI (`pip install dynamol`) and npm (`npx @yangdw2024/dynamol`), both auto-detecting local NVIDIA drivers with graceful CPU fallback.
- [x] **Zero-Install Cloud Reproducibility**: One-click Google Colab T4 GPU notebook [`notebooks/DynaMol_OPV_Quickstart_Colab.ipynb`](../notebooks/DynaMol_OPV_Quickstart_Colab.ipynb).
- [x] **High-Level Python SDK**: Object-oriented `Simulation`, `EvaporationProtocol`, `OPVTransportPipeline`, `ReplicaExchangeWorkflow`, `FreeEnergyReport`, `doctor`, `convert_structure`, `make_ndx`, `read_telemetry_jsonl`, and `telemetry_to_dataframe` in `dynamol.workflows`.
- [x] **GROMACS Ecosystem Interoperability**: Native `.gro`, `.top`/`.itp` (full C-preprocessor + `$GMXLIB`), `.mdp`, `.ndx` index groups, `.xtc` / `.dmtj`, and `.xvg` outputs.

## 3. Automated Testing & Scientific Verification
- [x] **Multi-Platform Continuous Integration**: `.github/workflows/ci.yml` executes Linux, Windows, macOS ARM64, and cloud `nvcc` CUDA compile gates on every push/PR (`cargo clippy -- -D warnings`, Rust workspace tests, Tier L1 finite-difference/virial/NVE checks, ORCA 6.1.1 B3LYP/def2-SVP FMO slip-scan check, and 8-repo ecosystem contract E2E check).
- [x] **Three-Tier Scientific Validation**:
  - **Tier L1**: Analytic force finite differences `< 4.3e-8`, affine box-perturbation virial checks, and symplectic NVE convergence.
  - **Tier L2**: Bit-independent CPU vs `dynamol-oracle` ($O(N^2)$) parity (`4.66e-15 kJ/(mol·nm)`), double-precision **GROMACS 2026.3 (`gmx_d`)** single-point energy/force/virial/FEP parity, and **ORCA 6.1.1 B3LYP/def2-SVP** dimer electronic-coupling slip-scan benchmark (`verification/verify_fmo_vs_dft.py`).
  - **Tier L3**: Side-by-side **GROMACS 2026.3 CUDA** NPT bulk-liquid benchmarks (`TIP3P` water `0.90%` density match; OPLS-AA `CHCl3` `2.34%` density match under `--lj-modifier shift`), native CUDA `HREX -> MBAR` methane hydration free energy (`+10.71 ± 0.85 kJ/mol`, `0` overlap warnings, `24.98 s`), plus full-atom explicit-alkyl **Binary `PM6:Y6`** & **Ternary `PM6:Y6:L8-BO`** (`3,512` atoms each) OPV thin-film evaporation & MLJ-recombination transport kits.
- [x] **Honest Scope & Limitations Disclosure**: Experimental status of single-point 1D Z-slab domain decomposition (`dynamol-core::dd`) and semi-empirical scope of `FmoSlaterKoster` vs DFT couplings are disclosed prominently in `README.md`, `docs/VALIDATION.md`, and `paper/paper.md`.

## 4. Paper (`paper/paper.md` & `paper/paper.bib`)
- [x] **Statement of Need**: Clearly contrasts DynaMol with GROMACS, OpenMM, LAMMPS, Molly.jl, VOTCA-XTP, MorphCT, and archived PlanckTon.
- [x] **References with DOIs**: All citations in [`paper/paper.bib`](../paper/paper.bib) carry verified DOIs.
- [x] **Zenodo Archival Metadata (`.zenodo.json`)**: Root `.zenodo.json` configured with ORCID `0009-0006-6247-4924` and MIT license (ready for one-click GitHub–Zenodo DOI minting on submission).
- [ ] **Word Count & OpenJournals PDF Preview** *(pre-submission step)*: Run `openjournals/inara` Docker action on `paper/paper.md` to verify final formatted PDF (`~1,000` words target).
