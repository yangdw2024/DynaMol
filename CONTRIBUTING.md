# Contributing to DynaMol

Thank you for contributing to **DynaMol**! Because DynaMol serves as a quantitative molecular dynamics engine for scientific publications, all contributions follow strict numerical verification and clean-room rules.

## Clean-Room & Specification Discipline

- **Clean-room implementation**: GROMACS (`LGPL-2.1`) and LAMMPS (`GPL-2.0`) source code must **never** be copied or translated line-by-line. Implement algorithms from published papers and [`PHYSICS_SPEC.md`](PHYSICS_SPEC.md) in native Rust and CUDA.
- **Frozen acceptance gates**: Do not relax tolerances in [`ACCEPTANCE_CRITERIA.md`](ACCEPTANCE_CRITERIA.md) or share neighbor-list code between `dynamol-cpu` and `dynamol-oracle` (the $O(N^2)$ brute-force reference oracle must remain algorithmically independent).

## Local Verification Workflow

1. **CPU Core, Verification Suite & Strict Clippy** (runs on Linux, macOS, and Windows without a GPU):

   ```bash
   cargo clippy --release --workspace --exclude dynamol-cuda --all-targets --locked -- -D warnings
   cargo test --release --workspace --exclude dynamol-cuda --locked
   python3 -B verification/verify_l1.py
   python3 -B verification/check_lj_reference.py
   ```

2. **CUDA GPU Backend** (optional; auto-detects local GPU `sm_*` or respects `DYNAMOL_CUDA_ARCH=sm_89`):

   ```bash
   cargo test --release --workspace --all-features --locked
   ```

3. **Hygiene & Packaging Standards**:
   - Zero `.unwrap()` in production library/CLI source (`crates/*/src/**/*.rs`).
   - Zero hardcoded machine paths, usernames, tokens, or binary trajectory artifacts.
   - Update [`README.md`](README.md), [`README_ZH.md`](README_ZH.md), [`docs/VALIDATION.md`](docs/VALIDATION.md), and [`CHANGELOG.md`](CHANGELOG.md) when adding user-facing commands or physics capabilities.
