# JOSS Submission Pre-Flight Checklist — DynaMol (`v2.0.x`, 2026 Criteria)

This checklist audits **DynaMol** against the current **2026** [Journal of Open Source Software (JOSS) Review Criteria](https://joss.readthedocs.io/en/latest/review_criteria.html) before formal submission.

## 1. General & Open-Source Governance
- [x] **OSI-approved License**: Root [`LICENSE`](../LICENSE) (`MIT License`) + matching `license = "MIT"` across `Cargo.toml`, `packaging/pypi/pyproject.toml`, `npm/package.json`, and `CITATION.cff`.
- [x] **Third-Party Runtime Redistribution Notice**: [`../THIRD_PARTY_LICENSES/NVIDIA_CUDA.txt`](../THIRD_PARTY_LICENSES/NVIDIA_CUDA.txt) and [`THIRD_PARTY_ATTRIBUTION.md`](THIRD_PARTY_ATTRIBUTION.md) document that bundled `cudart`/`cufft` libraries are redistributed under the NVIDIA CUDA Toolkit EULA (not MIT).
- [x] **Open Repository & Issue Tracker**: Public GitHub repository `https://github.com/yangdw2024/DynaMol` with transparent commit history and [`FAILURE_LEDGER.md`](FAILURE_LEDGER.md).
- [x] **Community Guidelines**: [`CONTRIBUTING.md`](../CONTRIBUTING.md) documenting bug reports, feature proposals, physics verification rules, and pull request workflow.
- [x] **Citation Metadata**: Valid [`CITATION.cff`](../CITATION.cff) aligned with `paper/paper.md`.
- [x] **Zero Hardcoded Local Paths / Zero Secrets**: Continuously enforced by automated redline hygiene check in `.github/workflows/ci.yml`.

## 2. Functionality & Installation
- [x] **Cross-Platform Pre-Compiled Binaries**: GitHub Releases ship Linux x86_64 (`-cpu` and `-cuda`), Windows x86_64 (`-cpu` and `-cuda`), and macOS (`x86_64`/`arm64` `-cpu`) with `SHA256SUMS.txt`.
- [x] **Zero-Compile Package Managers**: Published on PyPI (`pip install dynamol`) and npm (`npx @yangdw2024/dynamol`, Node `>=20`).
- [x] **Zero-Install Cloud Reproducibility**: Google Colab notebook [`../notebooks/DynaMol_OPV_Quickstart_Colab.ipynb`](../notebooks/DynaMol_OPV_Quickstart_Colab.ipynb).
- [x] **High-Level Python SDK**: `Simulation`, `EvaporationProtocol`, `OPVTransportPipeline`, `ReplicaExchangeWorkflow`, `FreeEnergyReport`, `doctor`, `convert_structure`, `make_ndx`, `read_telemetry_jsonl`, and `telemetry_to_dataframe`.
- [x] **GROMACS Ecosystem Interoperability**: Native `.gro`, `.top`/`.itp` (with preprocessor + `$GMXLIB`), `.mdp`, `.ndx`, `.pdb`, `.xtc` / `.dmtj`, and `.xvg` outputs.

## 3. Automated Testing & Scientific Verification
- [x] **Multi-Platform CPU & CUDA Compile CI**: `.github/workflows/ci.yml` runs Linux (`ubuntu-latest`), macOS (`macos-15-intel`), Windows (`windows-latest`), and cloud `nvcc` compile checks (`sm_80–sm_90`, no physical GPU attached).
- [x] **Three-Tier Scientific Validation**: Tier L1 dual-oracle/FD/NVE checks, Tier L2 `gmx_d` parity, and Tier L3 bulk-liquid/HREX benchmarks documented honestly in [`VALIDATION.md`](VALIDATION.md).
- [x] **Honest Scope & Simplified-Fragment Disclosure**: `paper/paper.md`, `examples/opv_pm6_y6_fullatom/README.md`, and `verification/run_opv_binary_vs_ternary_benchmark.py` explicitly disclose that the `3,512`-atom binary/ternary scripts use simplified 54/59-atom fragments and a 4-atom charge-perturbed `L8B` proxy at `1.5 ps` (not real 187-atom Y6 or 2-butyloctyl L8-BO).
- [ ] **Public GPU Runtime Regression CI** *(pending)*: `cuda-self-hosted-gpu-gate` in `ci.yml` is opt-in (`vars.ENABLE_SELF_HOSTED_GPU_CI == 'true'`); release smoke tests on cloud runners currently exercise CPU fallback only.
- [ ] **CH₄ Hydration `gmx_d` Same-Parameter Control** *(pending, Wave 2)*: Run double-precision `gmx_d` with identical CH₄/TIP3P parameters to isolate force-field vs. sampling contribution to the `+2.31 kJ/mol` offset vs. experiment.
- [ ] **Independent External Reproduction** *(pending)*: No external research group has yet independently reproduced a multi-nanosecond real full-molecule (187-atom Y6) benchmark via README.

## 4. Paper (`paper/paper.md` & `paper/paper.bib`) — JOSS 2026 Required Sections
- [x] **`Summary`** & **`Statement of Need`**
- [x] **`State of the field`** (contrasts GROMACS, OpenMM, LAMMPS, Molly.jl, VOTCA-XTP, MorphCT, and archived PlanckTon)
- [x] **`Software design`** (workspace architecture, GPU/CUDA scope, NVIDIA EULA notice, verification boundaries)
- [x] **`Research impact statement`** (honest early-stage single-maintainer status; zero fabricated external citations or users)
- [x] **`AI usage disclosure`** (transparently discloses AI coding/drafting assistance and human/oracle verification)
- [x] **Word Count Budget (`<= 1,750` words)**: Verified under the JOSS 2026 limit.
- [x] **References with DOIs**: All citations in [`../paper/paper.bib`](../paper/paper.bib) carry verified DOIs.
- [ ] **OpenJournals `inara` PDF Preview** *(pending, pre-submission)*: Run `openjournals/inara` Docker action on `paper/paper.md` to confirm clean PDF compilation.
- [ ] **Zenodo DOI Minting** *(pending, pre-submission)*: `.zenodo.json` is configured with ORCID `0009-0006-6247-4924` and MIT license; mint archival DOI at submission release tag.
