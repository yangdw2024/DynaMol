# DynaMol v2.0.x Evolution Playbook

Append-only engineering record for scheduled self-evolving governance loops on `E:\YDW\DynaMol` (`main`). Never rewrite prior entries; append new rounds at the bottom.

## Baseline Context (Pre-Scheduled)

- **Wave 1 (`67731a7`)**: Aligned scientific claims (`3,512/59` atoms in OPV demo benchmark), JOSS 2026 mandatory sections in `paper/paper.md` (858/1,750 words, 16/16 citations), `THIRD_PARTY_LICENSES/NVIDIA_CUDA.txt`, `npm/package.json` `engines.node >= 20`, `docs/VALIDATION.md` `macos-15-intel`, and added `verification/check_governance_drift.py`.
- **Wave 2A/2B (`36bcf39`)**: Split `crates/dynamol-transport/src/morphology/mod.rs` into 10 cohesive submodules (inline unit tests preserved inside `mod.rs`), documented missing local `gmx_d` in `docs/VALIDATION.md`, and split `crates/dynamol-cli/src/analyze.rs` (3,128 lines) into `analyze/{mod.rs (2,102), topology.rs (317), fvr.rs (234), pairs.rs (406), stats.rs (98)}`.

## Round 1 — 2026-12-30 (Scheduled Hourly Run)

- **Diagnosis**: `crates/dynamol-cli/src/analyze/mod.rs` remained at `2,102` lines, with CLI argument parsing & validation occupying lines `46–446`.
- **Decision & Execution Mode**: Locked Priority 1 (`analyze::args` extraction). Attempted synchronous read-only plan via `doubao.cmd`, which timed out (`DEADLINE_EXCEEDED`); cleaned up temp prompt file and completed the deterministic extraction directly via orchestrator.
- **Changes**:
  - Created `crates/dynamol-cli/src/analyze/args.rs` (`457` lines) exporting `pub(crate) struct AnalyzeArgs` and `parse_args`.
  - Slimmed `crates/dynamol-cli/src/analyze/mod.rs` from `2,102` lines to `1,731` lines (net `-371` lines), delegating argument parsing to `self::args::parse_args`.
  - Removed unused imports (`CouplingModel`, `MorphologyConfig` from `mod.rs`; `ExternalCouplingTable`, `KmcMode` from `args.rs`) and marked `morph_cfg` as `mut`.
- **Gate Results**:
  - `cargo check -p dynamol-cli --locked`: PASS (0 warnings, 0 errors, `6.56s`).
  - `cargo test --release -p dynamol-cli --locked`: PASS (`17 passed; 0 failed`: bin `8`, `ecosystem_bundle` `2`, `inspect` `3`, `molecular` `4`).
  - `python -X utf8 -B verification/check_governance_drift.py`: `GOVERNANCE_DRIFT_CHECK_PASS (paper_words=858/1750, citations=16/16, node=>=20)`.
  - `repo_redlines_audit.py . --strict`: `TrackedFiles=451 | ERRORS=0 | WARNS=0`.
- **Pattern Learned**: Avoid synchronous `local_run_command` calls to `doubao.cmd` (prone to `DEADLINE_EXCEEDED`); dispatch Doubao asynchronously via `agent_dispatch_task(agent="shell")` when delegating multi-step proposals/edits. On Windows CRLF files, prefer single-line `local_edit_file` blocks or temporary UTF-8 Python scripts.
- **Next Milestone Candidate (Round 2)**: Extract CSV/JSON export helpers from `crates/dynamol-cli/src/analyze/mod.rs` into `crates/dynamol-cli/src/analyze/outputs.rs` (approx. `320+` lines) and continue trimming `mod.rs` toward `<1,000` lines while keeping inline `#[cfg(test)] mod tests` inside `mod.rs`.
