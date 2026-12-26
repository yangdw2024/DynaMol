## Motivation & Scope

- **Problem / Feature**:
- **Physics / Specification Reference** (`PHYSICS_SPEC.md` section, if applicable):

## Verification Checklist

- [ ] `cargo test --release --workspace --exclude dynamol-cuda --locked` passes
- [ ] `cargo clippy --release --workspace --exclude dynamol-cuda --all-targets --locked -- -D warnings` passes (`0` warnings, `0` production `.unwrap()`)
- [ ] Force & affine box-strain virial finite-difference tests pass (if force-field, PME, restraint, or ML/MM code changed)
- [ ] Zero hardcoded local drive paths, credentials, or build/trajectory artifacts committed
- [ ] `PHYSICS_SPEC.md` and `ACCEPTANCE_CRITERIA.md` tolerances were **not** weakened
