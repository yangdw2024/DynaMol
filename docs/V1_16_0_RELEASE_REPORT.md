# DynaMol v1.16.0 Release & Verification Report

**Release Date**: 2026-12-15  
**Version**: `1.16.0` (Cargo workspace, PyPI `dynamol`, npm `@yangdw2024/dynamol`)  
**Summary Artifact**: `docs/images/v1_16_0_pme_guard_polystate_opv.png`

---

## 1. Executive Summary

DynaMol v1.16.0 closes all P0 CI/packaging alignment items and introduces four integrated scientific and performance capabilities:

1. **P0 CI & PyPI Export Alignment (`.github/workflows/ci.yml`, `packaging/pypi/src/dynamol/__init__.py`)**: Dynamic SemVer synchronization across Cargo, PyPI, npm, `dynamol.__version__`, and `dynamol --version`, plus CI import verification of `EXTERNAL_FORCE_SHM_ABI_V3`, `shm_layout_offsets_v3`, and `PmeElectrostaticWrapper`.
2. **PME-ML/MM Zero-Double-Counting Guardrails & Bidirectional Polarization (`dynamol-cpu`, `dynamol-cuda`, `dynamol-cli`, `mlmm.py`)**: `--mlmm-zero-subset-charges`, `--mlmm-strict-charges`, automatic `e_self` recomputation, bidirectional ML ↔ MM reciprocal backreaction forces & cross-virials on CPU and CUDA (`f64` and `--fast`), and SPME-only `--spme-zero-net-force` preserving walls/restraints.
3. **GPU Polystate CUDA Graph Slots & In-Process ONNX C-ABI (`resident_m3.cu`, `remd.rs`, `external_force.rs`, `mlmm.py`)**: Pre-allocated GPU REST2 & HREX `--fast` parameter state slots indexed by `active_state_id` (eliminating `clear_graph_cache` / H2D re-uploads on swaps) and zero-dependency `OrtApi` v14 dynamic C-ABI MLIP evaluation (`--external-force-onnx`) with graceful Python SHM v2/v3 fallback.
4. **OPV KPM-TLT Optical Conductivity & Onsager–Braun Closed Loop (`morphology.rs`, `analyze.rs`, `sdk.py`)**: Kubo–Greenwood $\sigma_1(\hbar\omega)$ (`peierls_conductivity.csv`), multi-temperature $\mu_{\text{TLT}}(T)$ (`tlt_temperature_dependence.csv`), and closed-loop OPV efficiency estimation (`opv_device_efficiency` / `opv_device_report.csv`).

---

## 2. Quantitative Verification Results (`verification/verify_v1_16_0_features.py`)

![DynaMol v1.16.0 Verification Summary](images/v1_16_0_pme_guard_polystate_opv.png)

### 2.1 P0 CI & Exports
- Verified exact version equality `Cargo.toml == pyproject.toml == npm/package.json == dynamol.__version__ == dynamol --version` (`1.16.0`).
- Verified PyPI exports: `EXTERNAL_FORCE_SHM_ABI_V3 == 3`, `shm_layout_offsets_v3`, `PmeElectrostaticWrapper`, `detect_ort_capi_library`, and `resolve_onnx_mlmm_backend`.

### 2.2 PME-ML/MM Guardrails & Bidirectional Moving-System NVE
- Verified explicit non-zero classical subset charge warning (`mlmm_nonzero_classical_charges_count == 3`) when `--mlmm-zero-subset-charges` is omitted under `--external-force-pme`, and hard rejection under `--mlmm-strict-charges`.
- Finite-difference check of `evaluate_spme_ml_backreaction` on CPU (`h = 1e-5 nm`) matched analytical forces across both ML and MM atoms (`max err = 2.57e-9`).
- Moving-system ML+MM free NVE convergence (`0.0008 / 0.0004 / 0.0002 ps` over `0.032 ps`):
  - Max total energy drifts: `1.3695e+00 / 2.3517e-01 / 5.2185e-02 kJ/mol` (convergence ratios **`5.82x`**, **`4.51x`**, second-order accurate).
  - Linear momentum conservation (`|ΔP|`):
    - CPU `f64`: `8.29e-14 amu·nm/ps`
    - CUDA `f64`: `4.44e-14 amu·nm/ps`
    - CUDA `--fast`: `1.86e-06 amu·nm/ps`

### 2.3 GPU Polystate REST2/HREX & 4,002-Atom In-Process ONNX C-ABI
- **GPU REST2 (`--exchange-every 20`, 100 rounds)**: Polystate CUDA Graph caching achieved **`10,261` vs `8,655` step/s** (`48` graph captures, `1,600` graph launches, `1.19x` throughput improvement over uncached baseline).
- **GPU HREX (`--fast`)**: **`935 step/s`** with `18` graph captures across `800` launches.
- **4,002-atom CUDA Water Box ML/MM (`800` steps)**:
  - Python SHM ABI v3: `1,258.1 step/s` (`1,189.7 step/s` wall).
  - In-Process Native ONNX C-ABI (`--external-force-onnx`): **`1,882.5 step/s`** (`1,607.1 step/s` wall), **`1.50x` MD throughput speedup** with identical step-0 MLIP energy (`E0 = 0.0726 kJ/mol`).

### 2.4 Large-Scale OPV Blend Screening ($M_c \ge 2500$)
- **Ordered NFA-BHJ (`M_c = 2,662`)**: `purity = 1.000`, `S/V = 0.133 nm^-1`, `mu_h = 0.034 cm^2/(V·s)`, `mu_e = 0.041 cm^2/(V·s)`, `eta_CT = 0.993`, `eta_OB = 0.768`, `eta_coll = 1.000`, **`Est. IQE = 0.7623`**, confirming band-like TLT temperature decay ($d\mu/dT < 0$).
- **Disordered Mixed BHJ (`M_c = 2,522`)**: `purity = 0.759`, `S/V = 1.489 nm^-1`, `mu_h = 0.001 cm^2/(V·s)`, `mu_e = 0.000 cm^2/(V·s)`, `eta_CT = 0.998`, `eta_OB = 0.001`, `eta_coll = 0.000`, **`Est. IQE = 0.0000`**.

---

## 3. Independent Audit & Redline Compliance

Two independent read-only audit passes reviewed every v1.16.0 subsystem against `PHYSICS_SPEC.md`, `ACCEPTANCE_CRITERIA.md`, `AGENTS.md`, and `oss-engineering-redlines`. All CRITICAL (1) and MEDIUM (6) findings — including `GetTensorShapeElementCount` slot 64 tensor length validation, finite value guards on ONNX virial/env-forces/ML-charges, CUDA Graph cache clearing on pair-matrix/REST2 slot updates, GPU ML↔MM reciprocal cross-virial accumulation, SPME-only drift zeroing (preserving walls/restraints and vsite order), Jackson damping on KPM Lorentzian moments, removal of the silent `1e-4` floor in `onsager_braun_dissociation`, and SHM ABI mismatch detection — were resolved and re-verified before final sign-off.
