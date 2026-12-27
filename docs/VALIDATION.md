# DynaMol Scientific Validation & Cross-Engine Benchmark Report

> **Engine Version**: DynaMol **`v1.18.0`**  
> **External Reference Baseline**: **GROMACS `2026.3`** (double-precision `gmx_d` for L2 numerical accuracy; CUDA `sm_120` `gmx` for GPU throughput & L3 ensemble parity)  
> **Frozen Governance Specs**: [`../PHYSICS_SPEC.md`](../PHYSICS_SPEC.md) · [`../ACCEPTANCE_CRITERIA.md`](../ACCEPTANCE_CRITERIA.md) · [`../FAILURE_LEDGER.md`](../FAILURE_LEDGER.md) (`OPEN = 0`)  
> **Automated Suites**: `cargo test --release --workspace --locked`, [`../verification/verify_l1.py`](../verification/verify_l1.py), [`../verification/check_lj_reference.py`](../verification/check_lj_reference.py)

DynaMol enforces a strict separation between **software unit tests** and **three-tier scientific adjudication**:
- **Tier L1 (Mathematical & Calculus Self-Consistency)**: Dual independent backends (`dynamol-cpu` spatial neighbor list vs. `dynamol-oracle` brute-force 27-image $O(N^2)$ reference), analytical vs. central finite-difference forces, affine box-perturbation virial tensors, and symplectic $\Delta t^2$ NVE Hamiltonian convergence.
- **Tier L2 (Cross-Engine Reference Parity)**: Pointwise potential energy, per-atom Cartesian force vector, and $3\times 3$ virial tensor comparison against **GROMACS 2026.3 double precision (`gmx_d`)**.
- **Tier L3 (Statistical Ensembles, Free Energy & Multiscale Physics)**: Long-time NVE conservation, NVT/NPT radial distribution functions and densities, `WHAM`/`MBAR`/`BAR`/`TI`, replica exchange (`T-REMD`/`REST2`/`HREX`/`REUS`), hybrid `PME-ML/MM`, and OPV charge/exciton transport benchmarks.

---

## 1. Tier L1 · Dual-Oracle & Differential Self-Consistency (Zero External Binary Required)

Executed on every push and pull request across **Linux (`ubuntu-latest`)**, **macOS (`macos-latest`)**, and **Windows (`windows-latest`)**:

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
| Ternary OPV blend (`PM6:HDO:BT1`, full SPME + LINCS + HMR) | `83,930` | `--device cuda --fast --hmr 3.0 --dt 0.004` (`1,387.6 MiB` VRAM) | **`145.70 ns/day`** un-contended (`134.75 ns/day` Graph vs `125.41` non-Graph) |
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
