# Contributing to DynaMol

Thank you for contributing to **DynaMol**! Because DynaMol serves as a quantitative molecular dynamics and organic-optoelectronic transport engine for peer-reviewed scientific publications, all contributions enforce strict clean-room, modularity, and numerical verification gates.

## Clean-Room, Architecture & Modularity Rules

- **Clean-room implementation**: GROMACS (`LGPL-2.1`) and LAMMPS (`GPL-2.0`) source code must **never** be copied or translated line-by-line. Implement algorithms directly from published literature and [`PHYSICS_SPEC.md`](PHYSICS_SPEC.md) in native Rust and CUDA.
- **Frozen acceptance gates**: Never relax tolerances in [`ACCEPTANCE_CRITERIA.md`](ACCEPTANCE_CRITERIA.md) or share neighbor-list code between `dynamol-cpu` and `dynamol-oracle` (the $O(N^2)$ brute-force reference oracle must remain algorithmically independent).
- **8-Crate workspace boundaries & `<= 3,500` LOC file budget**:
  - Reusable sampling/free-energy solvers (`REMD`, `WHAM`, `MBAR`) belong in `crates/dynamol-sampling`.
  - Reusable morphology, frontier-orbital (`FmoSlaterKoster`), 2D Parry/Ewald electrode electrostatics, Thole polarization, and `KPM-TLT` polaron solvers belong in `crates/dynamol-transport`.
  - Spatial domain decomposition (`dd`) and core types belong in `crates/dynamol-core`; `rayon` + unfused IEEE-754 SIMD (`AVX-512F`/`AVX2`) kernels belong in `crates/dynamol-cpu`; CUDA Graph / multi-GPU kernels belong in `crates/dynamol-cuda`.
  - Keep every source file under `crates/` (`*.rs`, `*.cu`, `*.cuh`) at or below **3,500 lines** (enforced automatically in CI).

## Local Verification Workflow

Redirect `CARGO_TARGET_DIR`, `TEMP`, `TMP`, and `CUDA_CACHE_PATH` to `<WORKSPACE_ROOT>/.cache/` before building so system drives remain clean.

1. **CPU Core, Verification Suite & Strict Clippy** (Linux, macOS, Windows):

   ```bash
   cargo clippy --release --workspace --exclude dynamol-cuda --all-targets --locked -- -D warnings
   cargo test --release --workspace --exclude dynamol-cuda --locked
   python3 -B verification/verify_l1.py
   python3 -B verification/check_lj_reference.py
   ```

2. **CUDA GPU Backend & All-Features Clippy** (auto-detects local GPU `sm_*` or respects `DYNAMOL_CUDA_ARCH=sm_89`):

   ```bash
   cargo clippy --release --workspace --all-features --all-targets --locked -- -D warnings
   cargo test --release --workspace --all-features --locked
   ```

3. **Hygiene, Packaging & Redlines Gate**:
   - Zero `.unwrap()` in production library/CLI source (`crates/*/src/**/*.rs` before `#[cfg(test)]`).
   - Zero hardcoded machine drive paths (construct synthetic drive prefixes dynamically in path-sanitization unit tests), usernames, tokens, or binary trajectory artifacts.
   - Verify packaging with `npm --prefix npm pack --dry-run` and `python3 -m build packaging/pypi`, and keep [`README.md`](README.md), [`README_ZH.md`](README_ZH.md), [`docs/VALIDATION.md`](docs/VALIDATION.md), [`paper/paper.md`](paper/paper.md), [`CITATION.cff`](CITATION.cff), and [`CHANGELOG.md`](CHANGELOG.md) synchronized.
