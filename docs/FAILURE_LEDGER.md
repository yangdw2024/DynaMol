# Scientific Failure Ledger Index (`OPEN = 0`)

The authoritative failure ledger and regression index is maintained at root [`../FAILURE_LEDGER.md`](../FAILURE_LEDGER.md) (validated automatically by `verification/run_suite.py` and `.github/workflows/ci.yml`).

All recorded numerical and physical audit items (`FL-000` through `FL-010`, including parallel pair-order associativity `[FL-006]`, triclinic Parry 2D LUT Wigner–Seitz continuity `[FL-007]`, Streitwieser thiophene Hückel $h_S$ + explicit-H `sp³` alkyl exclusion `[FL-008]`, CUDA HREX cross-state `energy_only` force guard `[FL-009]`, and `dynamol make-ndx` 0-based index alignment `[FL-010]`) are **`RESOLVED`** with permanent regression tests under [`../verification/`](../verification/) and `crates/`. Current open blockers: **`OPEN = 0`**.
