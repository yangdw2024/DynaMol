# DynaMol v1.6 / v1.0.0 Release Readiness Report

- **Date**: 2026-12-07
- **Workspace Version**: `1.0.0` (Branch: `main`)
- **Governance Baseline**: `AGENTS.md`, `PHYSICS_SPEC.md`, `ACCEPTANCE_CRITERIA.md`, `docs/FAILURE_LEDGER.md` (`OPEN = 0`)

---

## 1. Scientific & Performance Verification Matrix

| Verification Domain | Test System & Baseline | Observed Result | Threshold / Target |
| :--- | :--- | :--- | :--- |
| **L1 Differential Self-Consistency** | `verify_l1.py` (force & virial FD) | All checks PASS | Strict `ACCEPTANCE_CRITERIA.md` |
| **LJ Reference Benchmarks** | `check_lj_reference.py` | All checks PASS | Exact oracle agreement |
| **GROMACS `DispCorr=EnerPres` Single-Point** | 1,287-atom `PM6:HDO:BT1` vs WSL `gmx_d` | `1.03e-6 kJ/mol` (`f64`), `8.98e-4` Force RMSD (`--fast`) | `< 1e-5` rel PE / `< 2e-3` Force RMSD |
| **Dense Dry-Bulk GPU Throughput** | 83,930-atom `PM6:HDO:BT1` @ `dt = 2 fs` | `52.42 ns/day` (`< 1.31 GiB` peak VRAM) | `45–55+ ns/day`, `< 2.5 GiB` VRAM |
| **Pure-Rust `.xtc` Parity vs `gmx_d`** | 1,287-atom 5-frame `.xtc` vs `gmx_d trjconv` | `0.0 nm` max coordinate & box diff (`5` full / `2` strided) | Exact XTC 1995/2023 parity |
| **Real Production `.xtc` Smoke** | 69,110-atom `ClFFCl_md02.xtc` (read-only) | `FVR = 0.4663`, `ACC--ACC` peak `0.45 nm` (`g=0.760`) | Clean decode & CSV/metric output |
| **200 ps Long-Range GPU NPT Stability** | 2,606-atom `PM6:HDO:BT1`, 100,000 steps (`50k+50k` resume) | `<T> = 300.105 K` (`Var ratio = 1.090`), `<P> = -2.47 ± 4.18 bar`, `rho = 0.10224 g/cm³`, COM `|v| = 3.01e-17 nm/ps`, LINCS max `3.21e-5 nm` | `~300 K`, `~1 bar`, zero COM drift, LINCS `< 1e-4 nm` |

---

## 2. Physics Audit & Honest Disclosures

1. All numerical bugs surfaced during the 200 ps NPT stress test (GPU LINCS constraint virial, linear COM drift removal, and symplectic `b_old` LINCS projection) plus all Critical/High static audit issues in CUDA (`__syncwarp()`, dynamic stencil, `isfinite`/overflow guards, instantaneous `run_burst` V-rescale/C-rescale coupling, `--lj-modifier plain` & `--no-coul-shift`) and IO (`MAGICINTS[57]`, `smallnum`/`smaller` clamp, `nbytes` checked bounds) were resolved and re-verified (`verify_v1_6_xtc_and_stability.py` exit `0`).
2. **External OpenAI Codex Disclosure**: Invoking external OpenAI `codex` CLI was blocked by account quota (`Jan 1st, 2027 6:44 AM`), so independent static auditing was performed by isolated read-only research agents and logged in `docs/2026-12-07_v1_6_Physics_Audit_Report.md`. Re-running `codex exec --sandbox read-only` after quota reset is documented as an explicit follow-up.
3. **Explicit Fail-Closed Boundaries**: Orthogonal box validation in `ResidentGpuEngine::new` & `dynamol analyze`, and CPU fallback requirement for `Modifier::ForceSwitch`.

---

## 3. Release Engineering Gates

- Dual-mode workspace builds verified:
  - CPU-only (`--workspace --exclude dynamol-cuda --locked --offline`) tests + strict `clippy -D warnings`
  - Full CUDA (`--workspace --all-features --locked --offline`) tests + strict `clippy -D warnings`
- `dynamol.exe --version` outputs `dynamol 1.0.0`.
- Engineering redlines audit (`repo_redlines_audit.py`) verified at `ERRORS=0 | WARNS=0`.
- Failure ledger (`docs/FAILURE_LEDGER.md`) verified at `OPEN = 0`.
