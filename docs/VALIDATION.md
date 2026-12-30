# DynaMol Scientific Validation & Cross-Engine Benchmark Report

> **Engine Version**: DynaMol **`v2.0.0`**  
> **External Reference Baseline**: **GROMACS `2026.3`** (double-precision `gmx_d` for L2 numerical accuracy; CUDA `sm_120` `gmx` for GPU throughput & L3 ensemble parity)  
> **Frozen Governance Specs**: [`../PHYSICS_SPEC.md`](../PHYSICS_SPEC.md) · [`../ACCEPTANCE_CRITERIA.md`](../ACCEPTANCE_CRITERIA.md) · [`../FAILURE_LEDGER.md`](../FAILURE_LEDGER.md) (`OPEN = 0`)  
> **Automated Suites**: `cargo test --release --workspace --locked`, [`../verification/verify_l1.py`](../verification/verify_l1.py), [`../verification/check_lj_reference.py`](../verification/check_lj_reference.py)

DynaMol enforces a strict separation between **software unit tests** and **three-tier scientific adjudication**:
- **Tier L1 (Mathematical & Calculus Self-Consistency)**: Dual independent backends (`dynamol-cpu` spatial neighbor list vs. `dynamol-oracle` brute-force 27-image $O(N^2)$ reference), analytical vs. central finite-difference forces, affine box-perturbation virial tensors, and symplectic $\Delta t^2$ NVE Hamiltonian convergence.
- **Tier L2 (Cross-Engine Reference Parity)**: Pointwise potential energy, per-atom Cartesian force vector, and $3\times 3$ virial tensor comparison against **GROMACS 2026.3 double precision (`gmx_d`)**.
- **Tier L3 (Statistical Ensembles, Free Energy & Multiscale Physics)**: Long-time NVE conservation, NVT/NPT radial distribution functions and densities, `WHAM`/`MBAR`/`BAR`/`TI`, replica exchange (`T-REMD`/`REST2`/`HREX`/`REUS`), hybrid `PME-ML/MM`, and OPV charge/exciton transport benchmarks.

---

## 1. Tier L1 · Dual-Oracle & Differential Self-Consistency (Zero External Binary Required)

Executed on every push and pull request across **Linux (`ubuntu-latest`)**, **macOS (`macos-15-intel`)**, and **Windows (`windows-latest`)**:

| Subsystem | Test Fixture / Protocol | Measured Error | Acceptance Gate | Status |
| :--- | :--- | :--- | :--- | :---: |
| Dual-backend LJ parity (`CPU` vs $O(N^2)$ `Oracle`) | `S0_DIMER`, `S1_ORTHO_64`, `S2_TRICLINIC_256` (`bx = 0.45 ax`) | Max force diff **`4.663e-15 kJ/(mol·nm)`** | `< 1.0e-12` | PASS |
| High-precision analytical force derivative | `S2_TRICLINIC_256` (966 components vs 85-digit extrapolation) | Max rel. error **`6.39e-12`** | `< 1.0e-8` | PASS |
| Triclinic affine box-strain virial tensor $\Xi_{\alpha\beta}$ | Orthogonal, skewed triclinic, cross-PBC dimer, 2D WT-MetaD | Rel. error **`< 2.6e-9`** (`< 1e-6` MetaD) | `< 1.0e-6` | PASS |
| Bonded + CHARMM CMAP + Virtual Sites (`2/3/4`) | Harmonic/UB angles, proper/RB/improper/`funct=9`, 24×24 CMAP | Central FD **`< 1.0e-8`** | `< 1.0e-7` | PASS |
| 3D SPME + `3dc` slab dipole + 9-3 Z-walls | Charged triclinic & XY-periodic slab cells | Force & virial FD **`< 3.0e-8`** | `< 1.0e-6` | PASS |
| Unconstrained & LINCS/SETTLE Leapfrog NVE | 500-step NVE total linear momentum drift `\|ΔP\|` | **`5.47e-14 amu·nm/ps`** | `< 1.0e-10` | PASS |
| PME-ML/MM reciprocal ML $\leftrightarrow$ MM backreaction | Central FD (`h = 1e-5 nm`) across ML + MM atoms & cross-virial | **`2.57e-9`** (`4.29e-8` SHM v3) | `< 1.0e-6` | PASS |
| Moving-system PME-ML/MM NVE $\Delta t^2$ convergence | `dt = 0.8 / 0.4 / 0.2 fs` over `0.032 ps` (CPU & CUDA) | Drift ratios **`5.82×` / `4.51×`** (~2nd order) | `> 3.5×` | PASS |

---

## 2. Tier L2 · Cross-Engine Single-Point & Alchemical Parity vs. GROMACS 2026.3 (`gmx_d`)

| Physical Term / Benchmark | GROMACS 2026.3 Reference | DynaMol (`CPU f64` / `CUDA f64`) Delta | Gate | Status |
| :--- | :--- | :--- | :--- | :---: |
| Triclinic LJ (`plain` / `Potential-shift` / `Force-switch`) | `gmx_d mdrun -rerun` (6 molecular & triclinic cases) | `\|ΔE\| < 1e-10 kJ/mol`, force `< 1e-9` | `< 1e-7` | PASS |
| `DispCorr = EnerPres` (with `nrexcl` excluded-pair `<C6>`) | `gmx_d` analytical dispersion energy & pressure | Exact formula alignment (`< 1e-10`) | `< 1e-7` | PASS |
| 1-4 Electrostatic + SPME chain (`chain-14` fixture) | `gmx_d` (`Coulomb-14 = -14.781460360013 kJ/mol`) | Total potential `\|ΔE\| =` **`5.16e-10 kJ/mol`** | `< 1e-6` | PASS |
| Alchemical Beutler soft-core FEP/TI ($\lambda_{\text{vdW}}, \lambda_{\text{Coul}}$ + `--3dc`) | WSL `gmx_d` free-energy $\partial H/\partial\lambda$ & $\Delta U$ | **`< 6.40e-7 kJ/mol`** | `< 1e-4` | PASS |
| Weighted Histogram Analysis (`dynamol wham`) | `gmx_d wham` PMF profile | `RMSE =` **`0.0054 kJ/mol`** | `< 0.05` | PASS |
| Bennett Acceptance Ratio & MBAR (`dynamol mbar`) | `gmx_d bar` $\Delta G$ | `\|ΔΔG\| =` **`7.45e-7 kJ/mol`** | `< 0.01` | PASS |

---

## 3. Tier L3 · GPU Performance, Enhanced Sampling, Hybrid ML/MM & OPV Device Benchmarks

### 3.1 GPU-Resident CUDA Graph Throughput (NVIDIA RTX 5060 Ti 16 GB · Ryzen 7 9700X)

| Benchmark System | Atoms | Setup | Throughput / Result |
| :--- | ---: | :--- | :--- |
| Dense bulk Lennard-Jones liquid (1M-step NVE + RDF verified) | `100,000` | `--device cuda --fast` (8×8 cluster tiling, `191.9 MiB` VRAM) | **`241.0 ns/day`** (**+18% to +21.5%** over GROMACS 2026.3 CUDA) |
| Ternary OPV blend (`PM6:NFA-A:NFA-B`, full SPME + LINCS + HMR) | `83,930` | `--device cuda --fast --hmr 3.0 --dt 0.004` (`1,387.6 MiB` VRAM) | **`145.70 ns/day`** un-contended (`134.75 ns/day` Graph vs `125.41` non-Graph) |
| Streaming chunked `.xtc` analysis (`210` frames, 9 CSV outputs) | `83,930` | `dynamol analyze` bounded-memory chunked reader | Peak RSS reduced **`545.8 MiB → 162.5 MiB`** (`< 1e-12` numerical parity) |

### 3.2 Replica Exchange, Metadynamics & Hybrid ML/MM

- **1D & 2D Well-Tempered Metadynamics (`--cv dist,dihedral` / `z,dist`)**: **`0.000e+00`** hill & FES parity between CPU `f64` and CUDA `f64` (`1.82e-12 kJ/mol` step-0 energy diff).
- **REMD Bit-Exact Checkpoint Resume & Multi-Stream Scaling**:
  - 200-step continuous vs. `100 + 100` checkpoint resume: **bit-for-bit identical** (`fnv64` match) on CPU; `max|dr| = 3.36e-13 nm` with identical RNG/swap states on CUDA.
  - Non-blocking per-replica `cudaStreamNonBlocking` + polystate CUDA Graph slots: **`10,261 step/s`** on GPU REST2 (`48` graph captures across `1,600` launches) and **`3.00×`** HREX `--fast` speedup (`|ΔG_fast - ΔG_f64| = 0.0257 kJ/mol`).
- **Hybrid ML/MM (`TorchMLIPAdapter` / `OnnxMLIPAdapter` / `SubtractiveONIOMAdapter` / `--external-force-onnx`)**:
  - GPU environment cutoff gathering (`k_gather_env_atoms`): **`95.3%` D2H bandwidth reduction** (`99 / 2,104` atoms transferred, `0.00e+00` coordinate/charge error).
  - Native in-process `OrtApi` v14 C-ABI (`--external-force-onnx`) vs. Python SHM v3 on 4,002-atom CUDA water box: **`1.50×` MD throughput speedup** (`1,882.5` vs `1,258.1 step/s`).

### 3.3 Multiscale OPV Morphology-to-Device Validation

- **Sub-Molecular Thole Polarizable Environment (`--polarizable`)**: Across `Binary` + `BT1..BT4` OPV blends, static energetic disorder $\sigma_E$ (`61.6–72.6 meV`) screens consistently by **34%–43%** (`35.5–48.2 meV`) with stabilization energies $P^+ \approx -0.28\text{ eV}$ and $P^- \approx -0.41\text{ eV}$.
- **Linear-Scaling Chebyshev KPM-TLT (`--dynamic-disorder`)**: Matches exact Householder/QL diagonalization within **`< 2%`** while scaling as $O(N_{\text{Cheb}} \cdot |E|)$ to $M_c \ge 2,662$ sites, reproducing band-like $d\mu_{\text{TLT}}/dT < 0$ in ordered NFA blends (`Est. IQE = 0.7623`) vs. `IQE = 0.0000` in morphology-trapped disordered blends.

### 3.4 v1.18.0 End-to-End OPV Conjugated-Core Slab Benchmark (RTX 5060 Ti `sm_120`)

Reproducible runner: [`../verification/verify_v1_18_opv_e2e.py`](../verification/verify_v1_18_opv_e2e.py)  
Hardware & software baseline: NVIDIA GeForce RTX 5060 Ti (`sm_120`, `8151 MiB` VRAM, driver `591.86`), `dynamol 1.18.0` (commit `0ee896c`, CI `52096632017` 5/5 green, Release `52096640838` 9/9 green).  
System: `8.40 × 3.60 × 9.20 nm` wet slab (`1,296` atoms: `36 PM6` 12-atom planar BDT-F donor cores + `36 BTP` 14-atom planar benzothiadiazole A-DA'D-A acceptor cores + `72 CF` 5-atom CHCl3 molecules; `min_intermol_dist = 0.3954 nm`).

| Stage / Metric | Observed Value | Status / Note |
| :--- | :--- | :--- |
| CPU `f64` vs. CUDA `--deterministic` `\|ΔU\|` | `4.55 × 10^-12 kJ/mol` (`rel_du = 2.00 × 10^-15`) | Machine precision |
| CPU `f64` vs. CUDA force RMSD / max diff | `1.77 × 10^-11` / `3.12 × 10^-10 kJ/(mol·nm)` | Machine precision |
| EM wall time / peak VRAM | `340.53 ms` / `1,161.56 MiB` | `0.45 s` single-point CUDA |
| Stage 2 evaporation (`--evap-z 4.85`, `330 K`, `1,000` steps) | `165.42 ns/day` (peak `316.52 ns/day`) / `1,169.56 MiB` | `522.31 ms`, `103` NB rebuilds |
| GPU evaporation D2H probe skips | `31 / 40` (`77.5%`) | Eliminates redundant host probes |
| Solvent removal & charge conservation | `1,296 → 1,056` atoms (`48 CF`, `9` events, `ΔDoF = 720`, `max \|Δq\| = 6.66 × 10^-16 e`) | `topology_version = 9` |
| Stage 3 annealing (`--anisotropic-xy --3dc --z-walls`, `350→300 K`) | `156.18 ns/day` (peak `223.72 ns/day`), `8.3968 × 3.5990 × 9.2000 nm` | `331.94 ms`, exact `Lz` lock |
| Morphology & polarizable disorder | Purity `0.9974`, mixed voxel `0.0066`, D/A area `2.284 nm²`; donor `σ_E`: `0.1921 → 0.1420 eV` | `BTP` `P2 = 0.8230`, `PM6` `P2 = 0.5653` |

Controlled A/B transport ablation on the identical trajectory (`--kmc-mode all --kmc-carriers 12 --kmc-steps 40 --e-field 5.0e5 --tlt-kpm-threshold 24 --tlt-kpm-order 160 --tlt-kpm-vectors 20`):

| Observable (`300 K`) | Config A: `v1.18.0` FMO + `--electrode-images --mode-specific-tlt` | Config B: Legacy Empirical + `--no-electrode-images --no-mode-specific-tlt` |
| :--- | :--- | :--- |
| Dynamic coupling disorder `σ_J` (`h+` / `e-`, eV) | `4.727 × 10^-3` / `3.944 × 10^-3` | `7.305 × 10^-4` / `5.681 × 10^-4` |
| Vibrational correlation `τ_vib` (`h+` / `e-`, ps) | `0.01403` / `0.01261` | `0.07522` / `0.06978` |
| Polaron band narrowing (`h+` / `e-`) | `0.99237` / `0.99363` | `1.00000` / `1.00000` |
| TLT `μ_iso` / `μ_z` (`e-`, cm²/Vs) | `2.137 × 10^-2` / `5.155 × 10^-2` | `6.730 × 10^-2` / `4.243 × 10^-2` |
| TLT `μ_iso` / `μ_z` (`h+`, cm²/Vs) | `3.255 × 10^-3` / `7.025 × 10^-3` | `1.873 × 10^-3` / `3.029 × 10^-3` |
| `μ_h / μ_e` balance ratio | `0.1523` | `0.0278` |
| Bipolar ToF `recombined_frac` / `t_transit` | `0.4412` / `19.80 ns` (`136.83 s` wall) | `0.2608` / `3.84 ns` (`15.10 s` wall) |
| Exciton `L_D` / `η_CT` | `3.626 nm` / `0.9858` | `3.554 nm` / `0.9853` |

In Config B (without mode-specific quantum TLT), electron `μ1_z` exhibits an unphysical finite-frequency AC peak (`0.1265 cm²/Vs` at `0.04 eV`).

**Scope & Physical Assumptions**: This benchmark verifies numerical engine correctness (CPU/CUDA `f64` parity, transactional evaporation charge conservation, `Lz` lock, and reproducible A/B physics ablation). Because it uses **side-chain-free planar conjugated core fragments** (`12`-atom `PM6`, `14`-atom `BTP`) and an **accelerated `1.0 ps` (`1,000`-step) evaporation protocol** at `330 K`, its absolute mobilities, `σ_J`, and `P2` values should be interpreted as method-verification observables rather than experimental OPV thin-film calibration benchmarks.

### 3.5 v1.19.0 Parry/Ewald LUT Acceleration, ORCA 6.1.1 DFT FMO Calibration & Bulk-Liquid L3 Parity

Reproducible runners: [`../verification/verify_fmo_vs_dft.py`](../verification/verify_fmo_vs_dft.py) (fixture: [`../verification/fixtures/dft_dimer_j_ref.json`](../verification/fixtures/dft_dimer_j_ref.json)) and [`../verification/verify_l3_bulk_liquids.py`](../verification/verify_l3_bulk_liquids.py).

| Benchmark / Calibration | Reference Ground Truth | DynaMol `v1.19.0` Measured Result | Gate | Status |
| :--- | :--- | :--- | :--- | :---: |
| `Parry2dLut` 3D periodic + exact 3×3 shell | Exact 2D Parry/Ewald + 5-mirror series (ortho, `8.4×3.6`, triclinic `bx=1.1`) | Max error **`< 1.0e-4 eV`** (`< 0.1 meV`); Stage 4 wall time **`136.83 s → 4.89 s`** (**`28×`** CUDA / **`34×`** CPU) | `< 1e-4 eV` | PASS |
| FMO Slater–Koster vs DFT (Ethene `C2H4`2 slip, `dz = 3.50 Å`) | **ORCA 6.1.1 B3LYP/def2-SVP ESD** (`8` slip points) | HOMO **`R = 0.9999`** (`MAE = 6.76 meV`), LUMO **`R = 0.9420`** (nodal sign flip) vs empirical `R = 0.1736` | `R > 0.90` | PASS |
| FMO Slater–Koster vs DFT (Thiophene `C4H4S`2 slip, `dz = 3.50 Å`) | **ORCA 6.1.1 B3LYP/def2-SVP ESD** (`[FL-008]` `h_S = 1.15`) | LUMO **`R = 0.9977`** vs empirical `-0.1491`; $a_2$ HOMO nodal zero **`1.60 Å`** (`0.00 Å` vs DFT) | `\|Δx_node\| ≤ 0.4 Å` | PASS |
| Bulk TIP3P Water NPT (`343` mol, `300 K`, `1 bar`, `50 ps`) | **GROMACS 2026.3 CUDA** (`984.40 ± 13.98 kg/m³`) | **`986.14 ± 12.07 kg/m³`** (`T = 298.27 K`, `623.97 ns/day`, **`0.177%`** vs GROMACS) | `< 2.5%` | PASS |
| Bulk OPLS-AA Chloroform `CHCl3` NPT (`125` mol, `300 K`, `80 ps`) | **GROMACS 2026.3 CUDA** (`1412.40 ± 32.33 kg/m³`) | **`1430.16 ± 36.39 kg/m³`** (`T = 300.03 K`, `342.25 ns/day`, **`1.257%`** vs GROMACS) | `< 2.5%` | PASS |

### 3.6 v1.20.0 Full-Atom Explicit-Alkyl PM6:Y6 + CHCl₃ Benchmark Kit & 8-Repo Ecosystem E2E

Reproducible runners: [`../verification/run_opv_fullatom_benchmark.py`](../verification/run_opv_fullatom_benchmark.py) (self-contained MIT kit under [`../examples/opv_pm6_y6_fullatom/`](../examples/opv_pm6_y6_fullatom/)) and [`../verification/verify_ecosystem_e2e_contracts.py`](../verification/verify_ecosystem_e2e_contracts.py).

| Stage / Contract | Setup / Scope | Observed Value (`RTX 5060 Ti sm_120`) | Status |
| :--- | :--- | :--- | :---: |
| Full-atom explicit-alkyl PM6:Y6 + CHCl₃ slab | `24` PM6-alkyl (`54` at/mol) + `24` Y6-alkyl (`59` at/mol) + `160` CHCl₃ (`10.8×5.4×10.4 nm`) | **`3,512` explicit atoms**, min contact `0.323 nm`, GROMACS `index.ndx` | PASS |
| In-situ solvent evaporation (`--evap-z 5.6`, `340 K`) | `1,500` steps (`dt = 1 fs`), `--3dc --z-walls --lincs --fast` | **`176.75 ns/day`**, `80` CHCl₃ removed (`14` updates), `max \|Δq\| = 6.11 × 10^-16 e` | PASS |
| 2D Anisotropic-XY annealing (`350 → 300 K`, `1 bar`) | `600` steps (`--anisotropic-xy --3dc --z-walls`), exports `molnova.scene.v1` | **`103.68 ns/day`**, XY relaxed (`10.797 × 5.399 nm`), **`ΔLz = 0.000 nm`** | PASS |
| `--ndx` FMO KPM-TLT + 3D Bipolar ToF kMC | `--ndx post_evap.ndx --donor-group Donor --acceptor-group Acceptor` (`[FL-008]` `sp3` filter) | **`6.683 s`** wall; `300 K` `μ_TLT,z(h+) = 7.81 × 10^-2`, `μ_TLT,z(e-) = 4.42 × 10^-2` (`μ_h/μ_e = 1.67`) | PASS |
| 8-Repo Ecosystem JSON Contracts & Python SDK | `dynamol.run_bundle.v1`, `molforge.provenance.v1`, `dynamol.telemetry.v1`, `molnova.scene.v1`, `ecofig.style.v1`, `Simulation`/`OPVTransportPipeline` | All 6 contracts verified end-to-end in CI (`verify_ecosystem_e2e_contracts.py`) | PASS |

### 3.7 v2.0.0 Full-Atom Binary vs. Ternary OPV, MLJ Recombination, L3 GROMACS 2026.3 Parity & CUDA `HREX -> MBAR`

Reproducible runners: [`../verification/verify_l3_bulk_liquids.py`](../verification/verify_l3_bulk_liquids.py) and [`../verification/run_opv_binary_vs_ternary_benchmark.py`](../verification/run_opv_binary_vs_ternary_benchmark.py) (RTX 5060 Ti `sm_120`).

| Benchmark / Capability | Setup / Ground Truth | Measured Result (`v2.0.0`) | Status |
| :--- | :--- | :--- | :---: |
| Bulk TIP3P Water NPT (`343` mol, `50 ps`, `--lj-modifier shift`) | **GROMACS 2026.3 CUDA** (`997.95 ± 16.95 kg/m³`) | **`988.97 ± 13.03 kg/m³`** (`T = 297.74 K`, **`0.90%`** vs GROMACS) | PASS |
| Bulk OPLS-AA `CHCl3` NPT (`125` mol, `150 ps`, `--lj-modifier shift`) | **GROMACS 2026.3 CUDA** (`1455.34 ± 21.97 kg/m³`) | **`1489.41 ± 21.28 kg/m³`** (`T = 300.05 K`, **`2.34%`** vs GROMACS) | PASS |
| CUDA `HREX -> MBAR` `CH4` Hydration (`6` λ states, `4,000` steps/rep) | Exp. `ΔG_hyd ≈ +8.4 kJ/mol`; `[FL-009]` `energy_only` cross-state fix | **`+10.71 ± 0.85 kJ/mol`**, mean accept **`42.5%`**, `0` overlap warnings, **`24.98 s`** (`961 step/s`) | PASS |
| Binary `PM6:Y6:CHCl3` (`3,512` at) + MLJ CT→S₀ (`ΔG = -1.35 eV`) | `dynamol make-ndx` (`[FL-010]` fix) + `FmoSlaterKoster` DFT scaling (`1.05/1.10`) | Evap **`178.3 ns/day`** (`80` CHCl₃), 2D anneal **`115.9 ns/day`**, TLT+kMC **`6.75 s`** (`μ_z(h+)=8.44e-2`, `μ_z(e-)=4.94e-2`, `f_rec=0.16`) | PASS |
| Ternary `PM6:Y6:L8-BO:CHCl3` (`3,512` at) + MLJ (`ΔG = -1.42 eV`) | `24 PM6 + 16 Y6 + 8 L8-BO + 160 CHCl3`, `--ndx` post-evap groups | Evap **`167.3 ns/day`** (`80` CHCl₃), 2D anneal **`101.2 ns/day`**, TLT+kMC **`5.07 s`** (`μ_z(h+)=2.42e-1`, `μ_z(e-)=4.55e-2`, `f_rec=0.00`) | PASS |

> **Honesty Note**: On the accelerated `1.5 ps` binary/ternary benchmark slabs, post-evaporation Thole polarizable disorder (`σ_E`) increases relative to the unscreened static baseline (`58.7 → 74.5 meV` donor, `60.3 → 98.6 meV` acceptor in Binary; `50.9 → 75.9 meV` donor, `54.7 → 84.6 meV` acceptor in Ternary) due to instantaneous interfacial dipole fluctuations before multi-nanosecond relaxation. Also note that `CH4` `HREX -> MBAR` (`+10.71 ± 0.85 kJ/mol`) reports `ΔG_hyd = -total_dg_kj_mol` because `λ=0` is coupled in water and `λ=1` is decoupled gas.

> **Windows `gmx_d` Reference Gap (Wave 2B)**: The local Windows validation host only provides the single-precision CUDA `gmx.exe` build of GROMACS 2026.3 and **no `gmx_d` double-precision executable**, so no same-parameter `gmx_d` cross-engine reference for the `CH4`/TIP3P `HREX -> MBAR` hydration free energy exists on this machine and none is reported here; the `+10.71 ± 0.85 kJ/mol` entry above is a DynaMol-only result benchmarked against experiment, and the matching `gmx_d` comparison will be appended to this table once a `gmx_d`-equipped environment is available (no `gmx_d` number is fabricated in the interim).

---

## 4. Reproducing the Validation Suite Locally

```bash
# 1. All unit, dual-oracle, finite-difference, WHAM/MBAR, REMD, and morphology tests (CPU, 3 OSes)
cargo test --release --workspace --exclude dynamol-cuda --locked

# 2. Tier L1 analytical calculus & reference LJ checks
python3 -B verification/verify_l1.py
python3 -B verification/check_lj_reference.py

# 3. Full CUDA GPU parity & resident engine tests (requires NVIDIA GPU + CUDA Toolkit)
cargo test --release --workspace --all-features --locked
```

---

## 5. Honest Method Boundaries & Known Limitations

1. **Single-GPU Domain Scope**: `dynamol-cuda` executes the entire simulation box inside a single GPU's memory (or runs independent replicas across streams). Multi-GPU / multi-node spatial domain decomposition (MPI PME Halo exchange) is not yet implemented.
2. **2D Slab Cell Orthogonality**: When `--3dc` (Yeh–Berkowitz 2D dipole correction, which is 3D SPME with a vacuum gap + $M_z^2$ slab correction rather than exact 2D Bessel Ewald) or `--z-walls` are enabled, the $\mathbf{c}$ lattice vector must be orthogonal to XY (`cx = cy = 0`), full 3×3 Z-tilting `--anisotropic` is disallowed, while 2×2 in-plane monoclinic/hexagonal shear relaxation (`--anisotropic-xy`, `bx != 0` with `cx = cy = 0`) is natively supported.
3. **Non-Equilibrium Evaporation Protocol**: `--evap-z` performs transactional whole-molecule removal inside the top vacuum sink zone (`z >= evap_z`), preserving exact intra-molecular connectivity and multi-segment `.top` accounting. Physical evaporation rates still depend on user-chosen vacuum thickness, thermostat coupling (`tau_t`), and removal cadence.
4. **Classical Force-Field Boundaries**: Explicit electronic polarizability during MD integration (Drude oscillators / fluctuating charges) and custom tabulated pair splines are not yet supported; use hybrid ML/MM (`--external-force-onnx` / `MLMMForceServer`) or post-MD Thole polarization (`transport --polarizable`) when polarization effects are critical.
