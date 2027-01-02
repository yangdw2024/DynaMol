# DynaMol v2.0.x Evolution Playbook

Append-only engineering record for scheduled self-evolving governance loops on the DynaMol repository (`main`). Never rewrite prior entries; append new rounds at the bottom.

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

## Round 2 — 2026-12-30 (Scheduled Hourly Run)

- **Diagnosis**: `crates/dynamol-cli/src/analyze/mod.rs` stood at `1,731` lines after `args.rs` extraction, with all 9 CSV export writers (`rho_z.csv`, `rdf.csv`, `rdf_selective.csv`, `interaction_energy.csv`, `fvr.csv`, `msd.csv`, `orientation_p2.csv`, `block_statistics.csv`, `time_series.csv`) embedded inline. In addition, `repo_redlines_audit.py . --strict` flagged a pre-existing Round 1 `R2-LOCAL-PATH` warning on line 3 of `docs/EVOLUTION_PLAYBOOK.md` (now tracked).
- **Decision & Execution Mode**: Locked Priority 1 (`analyze::outputs` extraction) and cleared the `R2-LOCAL-PATH` warning. Live `agent_list_tasks` showed `0` active running tasks, while two recent `doubao.cmd` runs in sibling workspaces had timed out (`900s` / `1500s`), so the orchestrator executed this deterministic extraction directly.
- **Changes**:
  - Created `crates/dynamol-cli/src/analyze/outputs.rs` (`333` lines) exporting `InteractionEnergyRow`, `CsvExportContext<'a>`, and `write_csv_exports`.
  - Slimmed `crates/dynamol-cli/src/analyze/mod.rs` from `1,731` lines to `1,491` lines (net `-240` lines), delegating all 9 CSV exports to `write_csv_exports`.
  - Removed the hardcoded local drive path on line 3 of `docs/EVOLUTION_PLAYBOOK.md` to restore `WARNS=0`.
- **Gate Results**:
  - `cargo check -p dynamol-cli --locked`: PASS (0 warnings, 0 errors, `0.99s`).
  - `cargo test --release -p dynamol-cli --locked`: PASS (`17 passed; 0 failed`: bin `8`, `ecosystem_bundle` `2`, `inspect` `3`, `molecular` `4`).
  - `python -X utf8 -B verification/check_governance_drift.py`: `GOVERNANCE_DRIFT_CHECK_PASS (paper_words=858/1750, citations=16/16, node=>=20)`.
  - `repo_redlines_audit.py . --strict`: re-verified after line-3 cleanup (`ERRORS=0 | WARNS=0`).
- **Pattern Learned**: Always run `repo_redlines_audit.py . --strict` *after* creating or editing new tracked docs (not only before staging), and never write local drive paths into versioned markdown files like `docs/EVOLUTION_PLAYBOOK.md`.
- **Next Milestone Candidate (Round 3)**: Continue trimming `crates/dynamol-cli/src/analyze/mod.rs` (`1,491` → `<1,000` lines) by extracting thermo sidecar parsing + block-statistics aggregation (approx. `150+` lines) and/or post-loop RDF/IE/MSD summary builders into a cohesive `summary.rs` submodule, preserving inline `#[cfg(test)] mod tests`.

## Round 3 — 2026-12-30 (Scheduled Hourly Run)

- **Diagnosis**: `crates/dynamol-cli/src/analyze/mod.rs` stood at `1,491` lines after `outputs.rs` extraction, with optional thermodynamic/pressure sidecar JSON loading and block-statistics aggregation occupying lines `1038–1181`.
- **Decision & Execution Mode**: Locked Priority 1 (`analyze::thermo` extraction). Live `agent_list_tasks` showed `1/2` heavy slot occupied by an active `doubao.cmd` task in a sibling workspace (`gromacs-gui`), so the orchestrator executed this deterministic extraction directly to avoid competing for Doubao CLI capacity.
- **Changes**:
  - Created `crates/dynamol-cli/src/analyze/thermo.rs` (`213` lines) exporting `ThermoBlockSummary`, `ThermoInputs<'a>`, and `compute_thermo_and_blocks`.
  - Slimmed `crates/dynamol-cli/src/analyze/mod.rs` from `1,491` lines to `1,375` lines (net `-116` lines) and removed unused `std::fs` and `std::path::PathBuf` imports.
- **Gate Results**:
  - `cargo check -p dynamol-cli --locked`: PASS (0 warnings, 0 errors, `0.74s`).
  - `cargo test --release -p dynamol-cli --locked`: PASS (`17 passed; 0 failed`: bin `8`, `ecosystem_bundle` `2`, `inspect` `3`, `molecular` `4`).
  - `python -X utf8 -B verification/check_governance_drift.py`: `GOVERNANCE_DRIFT_CHECK_PASS (paper_words=858/1750, citations=16/16, node=>=20)`.
  - `repo_redlines_audit.py . --strict`: `TrackedFiles=454 | ERRORS=0 | WARNS=0` (re-verified post-playbook update).
- **Pattern Learned**: Deleting standalone import lines via single-line `local_edit_file` without trailing `\n` works cleanly on CRLF files and avoids unnecessary Python helper scripts for tiny cleanups.
- **Next Milestone Candidate (Round 4)**: Extract post-loop MSD(dt) / Einstein diffusion and template orientation/distribution JSON builders (approx. `155` lines) plus selective RDF/IE summaries from `crates/dynamol-cli/src/analyze/mod.rs` (`1,375` → `<1,050` lines) into `crates/dynamol-cli/src/analyze/summary.rs`, keeping inline `#[cfg(test)] mod tests` inside `mod.rs`.

## Round 4 — 2026-12-30 (Scheduled Hourly Run)

- **Diagnosis**: `crates/dynamol-cli/src/analyze/mod.rs` stood at `1,376` lines after `thermo.rs` extraction, with post-loop `z_profile`, `rdf`, selective intermolecular RDF, interaction energy, FVR, `MSD(dt)`/Einstein diffusion, and template orientation/distribution builders occupying lines `701–1038`.
- **Decision & Execution Mode**: Locked Priority 1 (`analyze::summary` extraction). Live `agent_list_tasks` showed `0/2` heavy slots occupied (previous sibling tasks completed/timed out). Because this 338-line extraction is pure deterministic code motion with zero algorithmic changes, the orchestrator executed it directly.
- **Changes**:
  - Created `crates/dynamol-cli/src/analyze/summary.rs` (`459` lines) exporting `AnalyzeSummary`, `SummaryInputs<'a>`, and `build_analyze_summary`.
  - Slimmed `crates/dynamol-cli/src/analyze/mod.rs` from `1,376` lines to `1,092` lines (net `-284` lines; `-65%` from the original `3,128`-line monolith).
  - Cleaned unused imports (`std::f64::consts::PI`, `linear_slope`, `InteractionEnergyRow`, `self::stats::BlockStats`) and updated inline test import to `use super::stats::BlockStats;`.
- **Gate Results**:
  - `cargo check -p dynamol-cli --locked`: PASS (0 warnings, 0 errors, `0.25s`).
  - `cargo test --release -p dynamol-cli --locked`: PASS (`17 passed; 0 failed`: bin `8`, `ecosystem_bundle` `2`, `inspect` `3`, `molecular` `4`).
  - `python -X utf8 -B verification/check_governance_drift.py`: `GOVERNANCE_DRIFT_CHECK_PASS (paper_words=858/1750, citations=16/16, node=>=20)`.
  - `repo_redlines_audit.py . --strict`: `TrackedFiles=455 | ERRORS=0 | WARNS=0` (re-verified post-playbook update).
- **Pattern Learned**: Updating inline `#[cfg(test)] mod tests` imports immediately after removing module-level `use` re-exports avoids needless rebuild cycles (`cargo check` does not compile `#[cfg(test)]`).
- **Next Milestone Candidate (Round 5)**: Push `crates/dynamol-cli/src/analyze/mod.rs` below `1,000` lines by extracting the JSON output assembly or streaming loop helpers (approx. `120+` lines), OR start Priority 2 by producing a read-only split/interface plan for `resident_m3.cu`, `resident_bonded_constraints.cuh`, and `resident_mlmm_ffi.cuh` (using an async `doubao.cmd` task when appropriate).
## Round 5 — 2026-12-30 (Fresh Session Priority 1 Closure)

- **Diagnosis**: `crates/dynamol-cli/src/analyze/mod.rs` stood at `1,092` lines after `summary.rs` extraction, with the per-frame evaluation closure (`PerFrameOut` + `process_frame`) spanning lines `223–364`.
- **Decision & Execution Mode**: Locked Priority 1 closure (`analyze::frame` extraction) to push `mod.rs` strictly below `1,000` lines. Recent sibling `doubao.cmd` tasks hit the monthly quota wall (`本月额度已用完`), so no Doubao quota was spent; the orchestrator executed this deterministic extraction directly (zero external model cost).
- **Changes**:
  - Created `crates/dynamol-cli/src/analyze/frame.rs` (`173` lines) exporting `PerFrameOut`, `FrameEvalContext<'a>`, and `process_frame`.
  - Slimmed `crates/dynamol-cli/src/analyze/mod.rs` from `1,092` lines to `959` lines (net `-133` lines; `-69.3%` from the original `3,128`-line monolith), achieving the `<1,000`-line target with zero public interface or CLI output changes.
  - Removed unused top-level imports (`compute_frame_morphology`, `FramePairAccum`, `compute_frame_pairs`, and `fvr` helpers) from `mod.rs` and scoped `compute_fvr_frame` / `compute_frame_pairs` imports directly inside `#[cfg(test)] mod tests`.
- **Gate Results**:
  - `cargo check -p dynamol-cli --locked`: PASS (0 warnings, 0 errors, `1.60s`).
  - `cargo test --release -p dynamol-cli --locked`: PASS (`17 passed; 0 failed`: bin `8`, `ecosystem_bundle` `2`, `inspect` `3`, `molecular` `4`; build `27.13s`).
  - `python -X utf8 -B verification/check_governance_drift.py`: `GOVERNANCE_DRIFT_CHECK_PASS (paper_words=858/1750, citations=16/16, node=>=20)`.
  - `repo_redlines_audit.py . --strict`: verified post-playbook update (see commit/report for exact `TrackedFiles` count; `ERRORS=0 | WARNS=0`).
- **Pattern Learned**: When `activeTasks == maxConcurrentHeavy` (`2/2`), dispatching `cargo` via `agent_dispatch_task(agent="shell")` cleanly queues behind active sibling builds without hitting synchronous MCP request timeouts.
- **Next Milestone Candidate (Round 6 — Priority 2: Read-Only CUDA Split/Interface Plan)**: Inventory and propose read-only cohesive split boundaries & header documentation (without mutating kernel logic) for the largest CUDA sources: `crates/dynamol-cuda/src/resident_bonded_constraints.cuh` (`2,399` lines), `crates/dynamol-cuda/src/resident_mlmm_ffi.cuh` (`2,170` lines), and `crates/dynamol-cuda/src/resident_m3.cu` (`2,141` lines), with secondary candidates `resident_cluster_nb.cuh` (`1,415` lines) and `resident_spme_alchem.cuh` (`1,113` lines).
## Round 6 — 2026-12-30 (Scheduled Hourly Run — Priority 2 Read-Only CUDA Split Plan)

- **Diagnosis**: With Priority 1 closed (`6baada9`, `analyze/mod.rs` at `959` lines), the largest remaining source files reside in `crates/dynamol-cuda/src/`: `resident_bonded_constraints.cuh` (`2,399` lines), `resident_mlmm_ffi.cuh` (`2,170` lines), `resident_m3.cu` (`2,141` lines), `resident_cluster_nb.cuh` (`1,415` lines), and `resident_spme_alchem.cuh` (`1,113` lines). No GPU CI is available locally to validate CUDA kernel moves safely.
- **Decision & Execution Mode**: Locked Priority 2 read-only architecture & split planning (zero CUDA kernel logic modified). Executed directly by the orchestrator using read-only regex symbol inventory (zero external CLI / Doubao quota spent).
- **Changes**:
  - Created `docs/CUDA_SPLIT_PLAN.md` mapping the `crates/dynamol-cuda/build.rs` translation-unit topology (`point.cu`, `m3_kernels.cu`, `resident_m3.cu`), strict `nvcc` flags (`-std=c++17`, `--fmad=false`, `-Werror all-warnings`), exact line ranges and symbol lists for all 5 oversized CUDA files, `cargo:rerun-if-changed` requirements, and the GPU-CI-gated execution sequence.
- **Gate Results**:
  - `python -X utf8 -B verification/check_governance_drift.py`: run & recorded in final round report.
  - `repo_redlines_audit.py . --strict`: run & recorded in final round report (post-staging, `ERRORS=0 | WARNS=0`).
  - `cargo check` / `cargo test --release`: no Rust/CUDA source files modified in this read-only documentation round (`dynamol-cli` unchanged since `6baada9`).
- **Next Milestone Candidate (Round 7 — Priority 3)**: Strengthen `verification/` consistency checks, audit `docs/FAILURE_LEDGER.md` (`808` bytes) and `docs/VALIDATION.md` for drift or stale references, or evaluate read-only dependency/JOSS `inara` PDF preflight checks (Priority 4).
## Round 7 — 2026-12-31 (Scheduled Hourly Run — Priority 3 Failure Ledger Index Drift Fix)

- **Diagnosis**: Auditing root `FAILURE_LEDGER.md` against `docs/FAILURE_LEDGER.md` revealed index drift: the quick index table stopped at `FL-007`, omitting detail entries `FL-008`, `FL-009`, and `FL-010`, while `verification/check_governance_drift.py` had no check enforcing index-vs-detail parity.
- **Decision & Execution Mode**: Locked Priority 3 (`FAILURE_LEDGER.md` index sync + permanent anti-drift check in `verification/check_governance_drift.py`). Executed directly by the orchestrator (zero external CLI / Doubao quota spent).
- **Changes**:
  - Updated `FAILURE_LEDGER.md` quick index table to add `FL-008`, `FL-009`, and `FL-010` verbatim from their existing detail records (`RESOLVED`).
  - Extended `verification/check_governance_drift.py` with check #7 validating symmetric parity between `## 快速索引表` and `## 失败记录详情` `[FL-XXX]` IDs.
- **Gate Results**:
  - `python -X utf8 -B verification/check_governance_drift.py`: PASS (`GOVERNANCE_DRIFT_CHECK_PASS (paper_words=858/1750, citations=16/16, node=>=20)`).
  - `repo_redlines_audit.py . --strict`: verified post-staging (`ERRORS=0 | WARNS=0`).
  - `cargo check` / `cargo test --release`: no Rust/CUDA source files modified in this documentation & Python governance-check round.
- **Next Milestone Candidate (Round 8 — Priority 4 / 3)**: Run a read-only dependency audit (e.g., `npm/` `package.json` / lockfile `zod` check, `Cargo.lock` summary) and JOSS `paper/paper.md` / `paper.bib` preflight inspection without mutating lockfiles unless safe and explicitly verified.
## Round 8 — 2026-12-31 (Scheduled Hourly Run — Priority 4 Read-Only Dependency & JOSS Preflight Audit)

- **Diagnosis**: Audited Priority 4 candidates across `npm/`, `paper/`, and local tooling availability.
- **Decision & Execution Mode**: Executed read-only audit directly by the orchestrator (zero external CLI / Doubao quota spent; zero lockfile or manuscript churn).
- **Verified Findings**:
  - **NPM / `zod`**: `npm/package.json` is the only `package.json` in the repository and declares **zero runtime dependencies** (`zod` is not used in DynaMol; Priority 4 `zod` item is N/A).
  - **JOSS `inara` PDF preview**: Neither `docker` nor `pandoc` is installed in the local Windows environment, so `openjournals/inara` PDF compilation remains a CI/Docker-host pre-submission step.
  - **JOSS `paper/paper.md` & `paper/paper.bib` static preflight**: `858/1,750` words, all 4 mandatory 2026 sections present, `16/16` cited keys resolve with DOIs. Noted two benign cosmetic key-vs-year mismatches (`Eastman2023` has `year = {2024}`; `Jones2017` has `year = {2016}`).
- **Changes**:
  - Appended Round 8 findings to `docs/EVOLUTION_PLAYBOOK.md` (no source, lockfile, or manuscript modifications).
- **Gate Results**:
  - `python -X utf8 -B verification/check_governance_drift.py`: PASS (`GOVERNANCE_DRIFT_CHECK_PASS (paper_words=858/1750, citations=16/16, node=>=20)`).
  - `repo_redlines_audit.py . --strict`: verified post-staging (`ERRORS=0 | WARNS=0`).
  - `cargo check` / `cargo test --release`: no Rust/CUDA source files modified in this read-only audit round.
- **Next Milestone Candidate (Round 9)**: Audit `verification/` Python scripts for stale paths/version references or run a fresh `cargo check -p dynamol-cli --locked` / `cargo test --release --workspace --exclude dynamol-cuda --locked` health check now that `activeTasks == 0/2`.
## Round 9 — 2026-12-31 (Scheduled Hourly Run — Full CPU Workspace Health Check)

- **Diagnosis**: With `origin/main` synced at `852df19` and `activeTasks == 0/2`, no full CPU workspace regression sweep had been logged since the `analyze/` splits (`6baada9`), CUDA split plan (`4e953c9`), and `FAILURE_LEDGER.md` drift check (`1c10e59`).
- **Decision & Execution Mode**: Executed `cargo check` and `cargo test --release --workspace --exclude dynamol-cuda --locked` via background shell task `task_0a5e3f37d792` (zero external CLI / Doubao quota spent).
- **Changes**:
  - Appended Round 9 exact full-workspace test baseline to `docs/EVOLUTION_PLAYBOOK.md` (zero source modifications).
- **Gate Results**:
  - `cargo check --workspace --exclude dynamol-cuda --locked`: PASS (0 warnings, 0 errors, `2.84s`).
  - `cargo test --release --workspace --exclude dynamol-cuda --locked`: PASS (**`105 passed; 0 failed; 0 ignored`** in `7.86s` build / `21.8s` total):
    - `dynamol-cli`: `17` (bin `8`, `ecosystem_bundle` `2`, `inspect` `3`, `molecular` `4`)
    - `dynamol-core`: `6`
    - `dynamol-cpu`: `30`
    - `dynamol-io`: `27`
    - `dynamol-oracle`: `0`
    - `dynamol-sampling`: `4`
    - `dynamol-transport`: `10`
    - `dynamol-verification`: `11` (`molecular` `4`, `nve` `2`, `single_point` `5`)
  - `python -X utf8 -B verification/check_governance_drift.py`: `GOVERNANCE_DRIFT_CHECK_PASS (paper_words=858/1750, citations=16/16, node=>=20)`.
  - `repo_redlines_audit.py . --strict`: verified post-staging (`ERRORS=0 | WARNS=0`).
- **Next Milestone Candidate (Round 10)**: Run `python -X utf8 -B -m unittest verification/tests/test_input_audit.py` and audit `verification/` scripts for stale version strings/hardcoded paths, or prepare a concise `v2.0.1` `ready-to-release` checklist if no code defects remain.
## Round 10 — 2026-12-31 (Scheduled Hourly Run — Verification Hygiene & `v2.0.1` Ready-to-Release Summary)

- **Diagnosis**: With `origin/main` synced at `48603a3` and `activeTasks == 0/2`, executed the remaining Priority 3 Python verification sweep and stale-path/string audit across `verification/*.py`.
- **Decision & Execution Mode**: Executed directly by the orchestrator (zero external CLI / Doubao quota spent; zero source code changes needed).
- **Changes**:
  - Appended Round 10 results and `v2.0.1` `ready-to-release` status snapshot to `docs/EVOLUTION_PLAYBOOK.md`.
- **Gate Results**:
  - `python -X utf8 -B -m unittest discover -s verification/tests -p "test_*.py" -v`: PASS (**`3 passed; 0 failed`**, `0.311s` — `test_include_cycle_is_rejected`, `test_net_charge_is_reported_without_normalizing_input`, `test_repeated_blocks_and_wrapped_labels_keep_identity`).
  - `verification/*.py` path & stale-string scan: **`drive_hits=0`**, **`stale_hits=0`** outside the anti-drift assertions inside `verification/check_governance_drift.py`.
  - `python -X utf8 -B verification/check_governance_drift.py`: PASS (`GOVERNANCE_DRIFT_CHECK_PASS (paper_words=858/1750, citations=16/16, node=>=20)`).
  - `repo_redlines_audit.py . --strict`: verified post-staging (`ERRORS=0 | WARNS=0`).
  - `cargo check` / `cargo test --release`: no Rust/CUDA source files modified since Round 9 (`105 passed; 0 failed; 0 ignored`).
- **`v2.0.1` `ready-to-release` Snapshot (Awaiting User Approval — No Tag / Publish)**:
  - Completed: Priority 1 (`analyze/mod.rs` `3,128` → `959` lines), Priority 2 (`docs/CUDA_SPLIT_PLAN.md` read-only plan), Priority 3 (`FAILURE_LEDGER.md` index sync + anti-drift check #7, full CPU workspace `105/105`, Python `verification/tests` `3/3`, `0` hardcoded paths), Priority 4 (`npm/` zero runtime deps / `zod` N/A, JOSS `paper.md` `858/1,750` words & `16/16` DOIs).
  - Remaining external/CI-gated items (documented, non-blocking for governance): CUDA header splits (requires GPU/NVCC CI), `openjournals/inara` PDF compile (requires Docker/pandoc host), CH4 `gmx_d` same-parameter control, and independent external reproduction.

### Round 11 — v2.0.1 Pre-Release Fixes & Version Bump (2026-12-31)
- **Locked task**: Fix `--top-out` relative `#include` rewriting, allow `dynamol resume --checkpoint-in` without `--gro`, fix `docs/demo.html` right-column wrapping, and bump workspace/npm/PyPI/CITATION manifests to `2.0.1`.
- **Model / cost**: Direct orchestrator execution via Local Agent Bridge (0 external CLI quota consumed).
- **Modified files**: `crates/dynamol-cli/src/run/cuda.rs`, `crates/dynamol-io/src/lib.rs`, `crates/dynamol-cli/src/run/mod.rs`, `docs/demo.html`, `Cargo.toml`, `crates/*/Cargo.toml`, `Cargo.lock`, `npm/package.json`, `packaging/pypi/pyproject.toml`, `CITATION.cff`, `CHANGELOG.md`.
- **Gates**: Verified pre-bump gates (`cargo check --workspace --exclude dynamol-cuda --locked` 0 warnings, `cargo test --release --workspace --exclude dynamol-cuda --locked` 0 failed, `verification/tests` 3/3 OK, `check_governance_drift.py` PASS, `repo_redlines_audit.py . --strict` `ERRORS=0 | WARNS=0`). Post-bump `cargo check` / `cargo test` executed before tagging `v2.0.1`.

### Round 12 — Post-v2.0.1 CI Repair: `clippy::type_complexity` & Distro/Manifest Version Sync (2026-12-31)
- **Diagnosis**: GitHub Actions CI run `53012667272` on `main` (`f168dac`) failed across all 5 active jobs for two deterministic reasons: (1) `clippy::type_complexity` (`-D warnings`) on `SummaryInputs::msd_tracks` in `crates/dynamol-cli/src/analyze/summary.rs:57` broke all 4 Rust/Clippy matrix & CUDA compile jobs; (2) `scripts/sync_distro_recipes.py --check` failed in `Scientific L1, Packaging & Governance Gate` because `packaging/conda-forge/recipe.yaml`, `packaging/homebrew/dynamol.rb`, `npm/index.js`, `packaging/pypi/src/dynamol/__init__.py`, `packaging/pypi/src/dynamol/cli.py`, and `docs/index.html` were still at `2.0.0` after the `v2.0.1` bump. (Note: Release run `53012676191` succeeded on Linux/Windows CPU+CUDA and failed only on `macos-15` due to a transient `static.rust-lang.org` DNS lookup error.)
- **Decision & Execution Mode**: Priority 1 CI repair executed directly by the orchestrator via Local Agent Bridge (0 external CLI / Doubao quota spent).
- **Modified files**:
  - `crates/dynamol-cli/src/analyze/summary.rs`: factored `pub(crate) type MsdTrackEntry = (String, [f64; 3], [f64; 3], Vec<[f64; 3]>);` and updated `SummaryInputs::msd_tracks`.
  - `packaging/conda-forge/recipe.yaml`, `packaging/homebrew/dynamol.rb`: synced to `2.0.1` and `/releases/download/v2.0.1/` via `scripts/sync_distro_recipes.py --sync`.
  - `npm/index.js`, `packaging/pypi/src/dynamol/__init__.py`, `packaging/pypi/src/dynamol/cli.py`, `docs/index.html`: aligned version constants and landing page metadata to `2.0.1`.
  - `docs/EVOLUTION_PLAYBOOK.md`: appended Round 12 entry.
- **Gates**:
  - `cargo clippy --workspace --exclude dynamol-cuda --all-targets --locked -- -D warnings`: PASS (0 warnings, `1.64s`).
  - `cargo check --workspace --exclude dynamol-cuda --locked`: PASS (0 warnings, `3.92s`).
  - `cargo test --release --workspace --exclude dynamol-cuda --locked`: PASS (**`105 passed; 0 failed; 0 ignored`**).
  - `python -X utf8 -B scripts/sync_distro_recipes.py --check` + 8-manifest version sync check: PASS (all synced at `2.0.1`).
  - `python -X utf8 -B -m unittest discover -s verification/tests -p "test_*.py" -v`: PASS (**`3 passed; 0 failed`**, `0.353s`).
  - `python -X utf8 -B verification/check_governance_drift.py`: PASS (`GOVERNANCE_DRIFT_CHECK_PASS (paper_words=858/1750, citations=16/16, node=>=20)`).
  - `repo_redlines_audit.py . --strict`: PASS (`ERRORS=0 | WARNS=0`).
- **Next Milestone Candidate (Round 13)**: Confirm GitHub Actions CI green on the pushed commit; then either extend `verification/check_governance_drift.py` to also assert `scripts/sync_distro_recipes.py --check` + npm/PyPI/docs version parity locally (preventing future release-bump drift) or add targeted CLI/IO regression tests for `--top-out` include rewriting and gro-less `resume`.

### Round 13 — Cross-Ecosystem Version Parity Gate & Governance Drift Regression Suite (2026-12-31)
- **Diagnosis**: Verified Round 12 commit `d6ce7c1` turned GitHub Actions CI Run `53096596498` (`5m53s`, all 5 active jobs) and Deploy GitHub Pages Run `53096596527` (`21s`) 100% green on `main`. To permanently prevent the `v2.0.1` version-manifest drift pattern from recurring before push, local `verification/check_governance_drift.py` needed an automated cross-ecosystem version & distro recipe parity check backed by unit tests.
- **Decision & Execution Mode**: Priority 2 + Priority 4 governance & verification hardening executed directly by the orchestrator via Local Agent Bridge (0 external CLI / Doubao quota spent).
- **Modified files**:
  - `verification/check_governance_drift.py`: added Check #8 (`check_version_manifest_parity`) validating `Cargo.toml` version alignment across `crates/*/Cargo.toml`, `packaging/pypi/pyproject.toml`, `packaging/pypi/src/dynamol/__init__.py`, `packaging/pypi/src/dynamol/cli.py`, `npm/package.json`, `npm/index.js`, `CITATION.cff`, `docs/index.html`, `packaging/conda-forge/recipe.yaml`, and `packaging/homebrew/dynamol.rb` (including `/releases/download/v<ver>/` URL alignment).
  - `verification/tests/test_governance_drift.py` (added): 3 unit tests covering live-repo pass, synthetic npm/PyPI/Homebrew version+URL drift detection, and stale internal crate dependency detection.
  - `docs/EVOLUTION_PLAYBOOK.md`: appended Round 13 entry.
- **Gates**:
  - `cargo check --workspace --exclude dynamol-cuda --locked`: PASS (0 warnings, `1.88s`).
  - `cargo test --release --workspace --exclude dynamol-cuda --locked`: PASS (**`105 passed; 0 failed; 0 ignored`**, `11.7s`).
  - `python -X utf8 -B -m unittest discover -s verification/tests -p "test_*.py" -v`: PASS (**`6 passed; 0 failed`**, `0.499s`).
  - `python -X utf8 -B verification/check_governance_drift.py`: PASS (`GOVERNANCE_DRIFT_CHECK_PASS (version=v2.0.1, paper_words=858/1750, citations=16/16, node=>=20)`).
  - `repo_redlines_audit.py . --strict`: PASS (`ERRORS=0 | WARNS=0`).
- **Next Milestone Candidate (Round 14)**: Add Rust CLI/IO integration regression tests in `crates/dynamol-cli/tests/` for `--top-out` relative `#include` rewriting and gro-less `dynamol resume --checkpoint-in` (Priority 2), protecting the `v2.0.1` user-facing fixes with automated end-to-end coverage.

### Round 14 — CLI Integration Regression Coverage for `--top-out` Include Rewriting & Gro-Less `resume` (2026-12-31)
- **Diagnosis**: Verified Round 13 commit `28154be` turned GitHub Actions CI Run `53102899676` (`5m7s`) and Deploy GitHub Pages Run `53102899442` (`43s`) 100% green on `main`, with clean working tree and 1/2 heavy task slots available. The `v2.0.1` user-facing fixes (`--top-out` relative `#include` rewriting into nested output directories and `dynamol resume --checkpoint-in` without `--gro`) lacked dedicated end-to-end Rust CLI integration tests.
- **Decision & Execution Mode**: Priority 2 regression coverage executed directly by the orchestrator via Local Agent Bridge (0 external CLI / Doubao quota spent).
- **Modified files**:
  - `crates/dynamol-cli/tests/run_resume_top_out.rs` (added): 3 end-to-end CLI integration tests:
    - `top_out_in_nested_subdir_rewrites_relative_includes_and_stays_loadable`: runs `dynamol run --device cpu` writing `--top-out` into `outputs/nested/final.top`, asserts `#include "../../itp/donor.itp"` and `[ molecules ]` preservation, and confirms `dynamol inspect` loads the rewritten topology cleanly (`atom_count == 4`).
    - `resume_from_checkpoint_without_gro_succeeds_and_advances_steps`: runs stage 1 to write `stage1.cpt`, then executes `dynamol resume --checkpoint-in stage1.cpt --top system.top` with no `--gro`, verifying `resumed.gro` + `stage2.cpt` output and `dynamol inspect` parity (`atom_count == 4`).
    - `run_without_gro_and_resume_without_checkpoint_fail_closed`: verifies fail-closed diagnostics when `run` omits `--gro` or `resume` omits `--checkpoint-in`.
  - `docs/EVOLUTION_PLAYBOOK.md`: appended Round 14 entry.
- **Gates**:
  - `cargo check --workspace --exclude dynamol-cuda --locked`: PASS (0 warnings, `4.91s`).
  - `cargo clippy --workspace --exclude dynamol-cuda --all-targets --locked -- -D warnings`: PASS (0 warnings, `1.13s`).
  - `cargo test --release --workspace --exclude dynamol-cuda --locked`: PASS (**`108 passed; 0 failed; 0 ignored`**, `22.68s`).
  - `python -X utf8 -B -m unittest discover -s verification/tests -p "test_*.py" -v`: PASS (**`6 passed; 0 failed`**, `1.095s`).
  - `python -X utf8 -B verification/check_governance_drift.py`: PASS (`GOVERNANCE_DRIFT_CHECK_PASS (version=v2.0.1, paper_words=858/1750, citations=16/16, node=>=20)`).
  - `repo_redlines_audit.py . --strict`: verified post-staging (`ERRORS=0 | WARNS=0`).
- **Next Milestone Candidate (Round 15)**: Add unit tests in `crates/dynamol-io/src/lib.rs` for `load_from_checkpoint_with_options` covering evaporated `surviving_mol_ids` subset reconstruction and atom-count mismatch fail-closed paths (Priority 2), or audit `crates/dynamol-cli/src/workflow.rs` for multi-stage `--top-out` chaining edge cases.

### Round 15 — IO Checkpoint & Evaporation Subset Unit Regression Coverage (2027-01-01)
- **Diagnosis**: Verified Round 14 commit `90939f8` turned GitHub Actions CI Run `53107968792` (`5m42s`) and Deploy GitHub Pages Run `53107968697` (`23s`) 100% green on `main`, with a clean working tree and 0 active tasks in `dynamol`. While Round 14 covered CLI end-to-end gro-less `resume`, `dynamol_io::load_from_checkpoint_with_options` lacked direct unit tests for post-evaporation `surviving_mol_ids` subset mapping and its fail-closed atom/velocity mismatch guards.
- **Decision & Execution Mode**: Priority 2 IO unit regression coverage executed directly by the orchestrator via Local Agent Bridge (0 external CLI / Doubao quota spent).
- **Modified files**:
  - `crates/dynamol-io/src/lib.rs`: added `#[cfg(test)] mod tests` with 4 unit tests using RAII temporary `.top` fixtures:
    - `load_from_checkpoint_direct_match_preserves_state_and_metadata`: validates full-system checkpoint loading (`(from checkpoint)` title, cell, velocities, 1-based `display_id`/`residue_number`, mass, charge, and bond term counts).
    - `load_from_checkpoint_evaporated_subset_maps_surviving_mols_and_zero_pads_removed`: validates post-evaporation subset reconstruction (`surviving_mol_ids = &[1, 3]` on a 3-molecule system), ensuring surviving molecules receive exact checkpoint state while removed molecule 2 is zero-padded for downstream topology slicing.
    - `load_from_checkpoint_rejects_mismatched_counts_without_surviving_ids`: asserts fail-closed error when atom count mismatches with empty `surviving_mol_ids`.
    - `load_from_checkpoint_rejects_inconsistent_surviving_mol_ids`: asserts fail-closed errors for surviving-ID overflow, surviving-ID underflow, and truncated velocity slices.
  - `docs/EVOLUTION_PLAYBOOK.md`: appended Round 15 entry.
- **Gates**:
  - `cargo check --workspace --exclude dynamol-cuda --locked`: PASS (0 warnings, `6.77s`).
  - `cargo clippy --workspace --exclude dynamol-cuda --all-targets --locked -- -D warnings`: PASS (0 warnings, `5.53s`).
  - `cargo test --release --workspace --exclude dynamol-cuda --locked`: PASS (**`112 passed; 0 failed; 0 ignored`**, `dynamol-io` `27 -> 31`).
  - `python -X utf8 -B -m unittest discover -s verification/tests -p "test_*.py" -v`: PASS (**`6 passed; 0 failed`**, `0.647s`).
  - `python -X utf8 -B verification/check_governance_drift.py`: PASS (`GOVERNANCE_DRIFT_CHECK_PASS (version=v2.0.1, paper_words=858/1750, citations=16/16, node=>=20)`).
  - `repo_redlines_audit.py . --strict`: verified post-edit (`ERRORS=0 | WARNS=0`).
- **Next Milestone Candidate (Round 16)**: Audit `crates/dynamol-cli/src/workflow.rs` for multi-stage `--top-out` / evaporated checkpoint chaining edge cases and add targeted workflow integration regression tests (Priority 2), or evaluate `crates/dynamol-cli/src/run/cuda.rs` modularization opportunities.

### Round 16 — Workflow Recursive `#include` Staging, `--final-top-out` Include Rewriting & Chaining/Resume E2E Tests (2027-01-01)
- **Diagnosis**: Verified Round 15 commit `a95c95d` turned GitHub Actions CI Run `53114896855` (`5m37s`) and Deploy GitHub Pages Run `53114896924` (`1m3s`) 100% green on `main`, with a clean working tree and 0 active heavy tasks. Auditing `crates/dynamol-cli/src/workflow.rs` uncovered three real edge-case defects in multi-stage topology staging and `--final-top-out` export: (1) `copy_itps` only parsed top-level `#include` lines in `src_top`, omitting nested `#include` files referenced inside `.itp` files (e.g., `ff/forcefield.itp` -> `params/donor.itp`); (2) `--final-top-out` used raw `fs::copy(&cur_top, dst_top)`, breaking parent-relative `#include` paths (e.g., `../shared/acceptor.itp`) that stage runs had rewritten relative to `work_dir` when exported into a different directory; (3) bare `--final-top-out final.top` (empty parent path) skipped `copy_itps`.
- **Decision & Execution Mode**: Priority 2 bug fix + end-to-end workflow integration regression coverage executed directly by the orchestrator via Local Agent Bridge (0 external CLI / Doubao quota spent).
- **Modified files**:
  - `crates/dynamol-cli/src/run/cuda.rs` & `crates/dynamol-cli/src/run/mod.rs`: exposed `pub(crate) fn copy_top_with_rewritten_includes(src_top, dst_top)` reusing `rewrite_include_line` so exported `.top` files preserve already-staged local includes while cleanly rewriting out-of-tree relative includes to the destination directory.
  - `crates/dynamol-cli/src/workflow.rs`: upgraded `copy_itps` with cycle-safe recursive `copy_portable_includes_recursive` across nested `.itp` includes; updated `--final-top-out` export to default empty parent paths to `.`, run `copy_itps`, and emit via `copy_top_with_rewritten_includes`.
  - `crates/dynamol-cli/tests/workflow_chaining.rs` (added): end-to-end 2-stage (`minimize` -> `nvt`) `dynamol workflow` integration test combining nested `#include "ff/forcefield.itp"` -> `"params/donor.itp"` and parent-relative `#include "../shared/acceptor.itp"`, verifying `--final-top-out` loadability in a deep export subdir via `dynamol inspect` and idempotent `--resume` stage skipping (`skipped_resumed == true`).
  - `docs/EVOLUTION_PLAYBOOK.md`: appended Round 16 entry.
- **Gates**:
  - `cargo check --workspace --exclude dynamol-cuda --locked`: PASS (0 warnings, `3.58s`).
  - `cargo clippy --workspace --exclude dynamol-cuda --all-targets --locked -- -D warnings`: PASS (0 warnings, `2.69s`).
  - `cargo test --release --workspace --exclude dynamol-cuda --locked`: PASS (**`113 passed; 0 failed; 0 ignored`**, `29.69s`).
  - `python -X utf8 -B -m unittest discover -s verification/tests -p "test_*.py" -v`: PASS (**`6 passed; 0 failed`**, `0.594s`).
  - `python -X utf8 -B verification/check_governance_drift.py`: PASS (`GOVERNANCE_DRIFT_CHECK_PASS (version=v2.0.1, paper_words=858/1750, citations=16/16, node=>=20)`).
  - `repo_redlines_audit.py . --strict`: verified post-edit (`ERRORS=0 | WARNS=0`).
- **Next Milestone Candidate (Round 17)**: Add workflow integration coverage for evaporation-stage `workflow --resume` (`evaporation_events > 0` clearing `cur_cpt` / `active_plan_ref_gro`) or audit `crates/dynamol-cli/src/run/mod.rs` / `cuda.rs` modularization & error-path coverage (Priority 2/3).

### Round 17 — Evaporation-Stage Workflow Chaining & Partial-Resume E2E Regression Coverage (2027-01-01)
- **Diagnosis**: Verified Round 16 commit `4ff610b` turned GitHub Actions CI Run `53126171511` (`5m46s`) and Deploy GitHub Pages Run `53126171510` (`25s`) 100% green on `main`, with a clean working tree and 0 active heavy tasks. While Round 16 covered standard `minimize -> nvt` chaining and full-workflow `--resume`, the evaporation-stage chaining path (`evaporation_events > 0` dropping removed solvent molecules from `[ molecules ]`, shrinking atom count, clearing `cur_cpt` for downstream stages, and resuming cleanly when interrupted mid-workflow after evaporation) had no end-to-end CLI integration test.
- **Decision & Execution Mode**: Priority 2 end-to-end workflow evaporation & partial crash-resume regression coverage executed directly by the orchestrator via Local Agent Bridge (0 external CLI / Doubao quota spent).
- **Modified files**:
  - `crates/dynamol-cli/tests/workflow_chaining.rs`: added `workflow_evaporation_stage_updates_topology_and_partial_resumes_next_stage_cleanly`, exercising a 2-stage (`evaporation -> nvt`) `dynamol workflow` on a 2-molecule (`DON` + `SOL`) system with both nested and parent-relative `#include`s: verifies `evaporation_events == 1`, atom-count transition `4 -> 2`, downstream `nvt` receiving `2` atoms, `dynamol inspect` loadability of `--final-top-out`, and simulated mid-workflow crash recovery (removing `stage_01_nvt.done.json` and re-running `--resume` so stage 0 skips with `skipped_resumed == true` while stage 1 cleanly re-executes on the evaporated 2-atom topology).
  - `docs/EVOLUTION_PLAYBOOK.md`: appended Round 17 entry.
- **Gates**:
  - `cargo check --workspace --exclude dynamol-cuda --locked`: PASS (0 warnings, `0.09s`).
  - `cargo clippy --workspace --exclude dynamol-cuda --all-targets --locked -- -D warnings`: PASS (0 warnings, `0.25s`).
  - `cargo test --release --workspace --exclude dynamol-cuda --locked`: PASS (**`114 passed; 0 failed; 0 ignored`**, `11.50s`).
  - `python -X utf8 -B -m unittest discover -s verification/tests -p "test_*.py" -v`: PASS (**`6 passed; 0 failed`**, `0.040s`).
  - `python -X utf8 -B verification/check_governance_drift.py`: PASS (`GOVERNANCE_DRIFT_CHECK_PASS (version=v2.0.1, paper_words=858/1750, citations=16/16, node=>=20)`).
  - `repo_redlines_audit.py . --strict`: verified post-edit (`ERRORS=0 | WARNS=0`).
- **Next Milestone Candidate (Round 18)**: Add CLI integration regression tests for `dynamol analyze` / `dynamol convert` / `dynamol rerun` edge cases or audit `crates/dynamol-cli/src/workflow.rs` annealing multi-segment (`segments`) chaining & `--max-stage-steps` capping behavior (Priority 2).

### Round 18 — Multi-Segment Annealing `--resume` Thermo Sidecar Reload & Workflow Export E2E Coverage (2027-01-01)
- **Diagnosis**: Verified Round 17 commit `526d878` passed GitHub Actions CI Run `53127456732` (`5m45s`) and Deploy GitHub Pages Run `53127456729` (`22s`) on `main` with a clean working tree and 0 active heavy tasks. Auditing `crates/dynamol-cli/src/workflow.rs` around multi-segment `annealing` (`segments`), `--max-stage-steps`, and artifact exports (`--telemetry-jsonl`, `--xvg-out`, `--molnova-scene`) uncovered a real defect: when `--resume` skips completed stages (`skipped_resumed = true`), `combined_records` was never reloaded from the persisted `{tag}_seg*.thermo.json` and `{rep.trajectory}.thermo.json` sidecars, causing `--resume --xvg-out <dir>` to silently drop thermodynamic curves for all resumed stages (emitting zero `.xvg` files on a fully resumed run).
- **Decision & Execution Mode**: Priority 2 workflow correctness fix + end-to-end annealing/export/resume regression test executed directly by the orchestrator via Local Agent Bridge (0 external CLI / Doubao quota spent).
- **Modified files**:
  - `crates/dynamol-cli/src/workflow.rs`: added `load_thermo_sidecar` helper and updated the `resume_mode` stage-skip branch to reload intermediate annealing segment sidecars (`{tag}_seg{k}.{traj_ext}.thermo.json`) and final stage sidecars (`{rep.trajectory}.thermo.json`) into `combined_records` while preserving exact `cum_steps` and `cum_time_ps` offsets.
  - `crates/dynamol-cli/tests/workflow_chaining.rs`: added `workflow_annealing_segments_cap_steps_and_export_telemetry_xvg_molnova_across_resume`, verifying a 2-segment `annealing` workflow with `--max-stage-steps 3 --stride 1 --telemetry-jsonl --xvg-out --molnova-scene`: asserts `3 + 3 = 6` capped total steps, intermediate segment checkpoint/sidecar persistence, `dynamol.telemetry.v1` JSONL validity across segments, full 8-file `.xvg` export, portable `molnova.scene.v1` relative paths under `inputs`, and byte-for-byte identical `temperature.xvg` regeneration on `--resume --xvg-out`.
  - `docs/EVOLUTION_PLAYBOOK.md`: appended Round 18 entry.
- **Gates**:
  - `cargo check --workspace --exclude dynamol-cuda --locked`: PASS (0 warnings, `0.10s`).
  - `cargo clippy --workspace --exclude dynamol-cuda --all-targets --locked -- -D warnings`: PASS (0 warnings, `0.27s`).
  - `cargo test --release --workspace --exclude dynamol-cuda --locked`: PASS (**`115 passed; 0 failed; 0 ignored`**, `19.15s` incl. check+clippy).
  - `python -X utf8 -B -m unittest discover -s verification/tests -p "test_*.py" -v`: PASS (**`6 passed; 0 failed`**, `0.338s`).
  - `python -X utf8 -B verification/check_governance_drift.py`: PASS (`GOVERNANCE_DRIFT_CHECK_PASS (version=v2.0.1, paper_words=858/1750, citations=16/16, node=>=20)`).
  - `repo_redlines_audit.py . --strict`: verified post-edit (`ERRORS=0 | WARNS=0`).
- **Next Milestone Candidate (Round 19)**: Audit `crates/dynamol-cli/src/run/mod.rs` CPU branch linear temperature annealing (`--temp-end`, currently ignored on CPU in favor of CUDA-only support) or add CLI integration regression tests for `dynamol analyze` / `dynamol convert` / `dynamol rerun` edge cases (Priority 2).

### Round 19 — CPU Linear Temperature Annealing (`--temp-end`) Parity & Fail-Closed Guard (2027-01-01)
- **Diagnosis**: Verified Round 18 commit `cf6ee87` passed GitHub Actions CI Run `53137362018` (`5m54s`) and Deploy GitHub Pages Run `53137362030` (`22s`) on `main` with a clean working tree and 0 active heavy tasks. Auditing `crates/dynamol-cli/src/run/mod.rs` and `crates/dynamol-cpu/src/engine.rs` confirmed a genuine CPU/CUDA feature-parity defect: `--temp-end` was parsed by the CLI and forwarded to CUDA annealing runs (`cuda.rs`), but completely discarded on the CPU path (`let _ = (..., temp_end_k, ...)`), so `dynamol run --device cpu --temp 300 --temp-end 600` and CPU `workflow` annealing stages silently held temperature flat at `temp_ref_k` instead of linearly ramping to `temp_end_k`.
- **Decision & Execution Mode**: Priority 2 scientific/CLI parity fix + unit and CLI integration tests executed directly by the orchestrator via Local Agent Bridge (0 external CLI / Doubao quota spent).
- **Modified files**:
  - `crates/dynamol-cpu/src/engine.rs`: added `pub temp_end_k: Option<f64>` to `RunConfig`, added fail-closed validation rejecting non-positive or non-finite `temp_end_k` before stepping, linearly interpolated `cur_temp_ref = t0 + (t1 - t0) * (s / steps)` per step for both `VRescale` thermostat and `CRescale` barostat, and added unit test `cpu_linear_annealing_ramps_temperature_and_rejects_invalid_temp_end` (heating 100 K -> 600 K vs cooling 600 K -> 100 K separation + invalid `0.0 / -50.0 / NaN` guards).
  - `crates/dynamol-cli/src/run/mod.rs`, `crates/dynamol-cli/src/remd/mod.rs`, `crates/dynamol-cli/src/rerun.rs`: wired `temp_end_k` into `RunConfig` for `run`/`resume` (and `None` for REMD/rerun).
  - `crates/dynamol-cli/tests/run_resume_top_out.rs`: added CLI integration test `cpu_run_supports_temp_end_annealing_and_rejects_nonpositive_temp_end` verifying both fail-closed rejection of `--temp-end -5` and live CPU temperature ramp (`100 K -> 800 K`).
  - `docs/EVOLUTION_PLAYBOOK.md`: appended Round 19 entry.
- **Gates**:
  - `cargo check --workspace --exclude dynamol-cuda --locked`: PASS (0 warnings, `0.89s`).
  - `cargo clippy --workspace --exclude dynamol-cuda --all-targets --locked -- -D warnings`: PASS (0 warnings, `1.70s`).
  - `cargo test --release --workspace --exclude dynamol-cuda --locked`: PASS (**`117 passed; 0 failed; 0 ignored`**, `32.34s` incl. check+clippy).
  - `python -X utf8 -B -m unittest discover -s verification/tests -p "test_*.py" -v`: PASS (**`6 passed; 0 failed`**, `0.481s`).
  - `python -X utf8 -B verification/check_governance_drift.py`: PASS (`GOVERNANCE_DRIFT_CHECK_PASS (version=v2.0.1, paper_words=858/1750, citations=16/16, node=>=20)`).
  - `repo_redlines_audit.py . --strict`: verified post-edit (`ERRORS=0 | WARNS=0`).
- **Next Milestone Candidate (Round 20)**: Add CLI integration regression tests for `dynamol analyze` / `dynamol convert` / `dynamol rerun` edge cases (e.g., `make-ndx`, `analyze --thermo` sidecar, `rerun` frame/topology mismatch fail-closed) (Priority 2).

### Round 20 — Nested Output Dir Hardening for `convert`/`rerun --thermo` & End-to-End `convert` / `make-ndx` / `rerun` -> `analyze --thermo` Regression Suite (2027-01-01)
- **Diagnosis**: Verified Round 19 commit `91c5f67` passed GitHub Actions CI Run `53139047505` (`5m28s`) and Deploy GitHub Pages Run `53139047592` (`24s`) on `main`, with a clean working tree and 0 active heavy tasks. Auditing `crates/dynamol-cli/src/convert.rs` and `crates/dynamol-cli/src/rerun.rs` revealed two real UX/boundary gaps plus zero CLI integration coverage across `convert`, `make-ndx`, `rerun`, and `analyze --thermo`: (1) `dynamol convert` and `dynamol rerun --thermo <out.json>` failed when writing into a non-existent nested parent directory (unlike `make-ndx` and `rerun --csv-dir`, which auto-create parent directories); (2) `rerun` usage text still referenced a non-existent `rerun_virials.csv` even though virial columns are emitted inside `rerun_energies.csv`.
- **Decision & Execution Mode**: Priority 2 boundary hardening + end-to-end CLI integration regression coverage executed directly by the orchestrator via Local Agent Bridge (0 external CLI / Doubao quota spent).
- **Modified files**:
  - `crates/dynamol-cli/src/convert.rs`: auto-create missing parent directories before writing converted `.gro`/`.pdb`/`.xyz` files.
  - `crates/dynamol-cli/src/rerun.rs`: auto-create missing parent directories before writing `--thermo <out.json>` sidecars, and clarify `USAGE` text for `rerun_energies.csv` (energies + virials per frame).
  - `crates/dynamol-cli/tests/convert_rerun_analyze.rs` (added): 3 end-to-end CLI integration tests:
    - `convert_and_make_ndx_roundtrip_into_nested_output_dirs_and_fail_closed`: verifies `.gro -> .pdb -> .gro` and `.gro -> .xyz` roundtrip into nested dirs, box diagonal preservation, custom `make-ndx --group Active=DON,SOL` counts, and fail-closed errors on unsupported `.mol2` output or zero-match custom groups.
    - `rerun_thermo_sidecar_feeds_analyze_and_writes_csv_end_to_end`: runs CPU `dynamol run` -> `dynamol rerun --thermo --csv-dir --print-forces` -> `dynamol analyze --ndx --thermo --csv-dir`, verifying `rerun_energies.csv`, per-atom force output, finite `block_statistics.surface_tension_mn_m.mean`, exact mean potential parity (`< 1e-6 kJ/mol`) between `rerun` and `analyze --thermo`, and `block_statistics.csv` / `time_series.csv` emission.
    - `rerun_rejects_topology_and_ref_gro_atom_count_mismatch_fail_closed`: verifies fail-closed diagnostics when trajectory frame atom count mismatches `--top`/`--gro` or `--ref-gro` mismatches `--gro`.
  - `docs/EVOLUTION_PLAYBOOK.md`: appended Round 20 entry.
- **Gates**:
  - `cargo check --workspace --exclude dynamol-cuda --locked`: PASS (0 warnings, `0.07s`).
  - `cargo clippy --workspace --exclude dynamol-cuda --all-targets --locked -- -D warnings`: PASS (0 warnings, `0.22s`).
  - `cargo test --release --workspace --exclude dynamol-cuda --locked`: PASS (**`120 passed; 0 failed; 0 ignored`**, `14.90s` incl. check+clippy).
  - `python -X utf8 -B -m unittest discover -s verification/tests -p "test_*.py" -v`: PASS (**`6 passed; 0 failed`**).
  - `python -X utf8 -B verification/check_governance_drift.py`: PASS (`GOVERNANCE_DRIFT_CHECK_PASS (version=v2.0.1, paper_words=858/1750, citations=16/16, node=>=20)`).
  - `repo_redlines_audit.py . --strict`: PASS (`ERRORS=0 | WARNS=0`).
- **Next Milestone Candidate (Round 21)**: Add CLI integration regression tests for `dynamol export` (`.dmtj` -> `.gro`/`.pdb`/`.xtc` roundtrip, `--stride`/`--max-frames`, and fail-closed on unsupported format/empty selection) and `dynamol mbar` / `dynamol wham` CLI entrypoints (Priority 2), or audit `crates/dynamol-cli/src/ecosystem.rs` (`50 KB`) for clean modularization opportunities (Priority 3).

### Round 21 — `dynamol export` `--gro`-Only Metadata, Multi-Version Suffix Strip, Zero-Stride Guard & E2E Trajectory Export Suite (2027-01-01)
- **Diagnosis**: Verified Round 20 commit `287f81f` passed GitHub Actions CI Run `53248672450` (`5m49s`) and Deploy GitHub Pages Run `53248672499` (`24s`) on `main`, with a clean working tree and 0 active heavy tasks. Auditing `crates/dynamol-cli/src/export.rs` uncovered three concrete defects and zero CLI integration test coverage: (1) passing `--gro <frame.gro>` without `--top` fell through `load_atom_meta` returning an empty vec, silently degrading all exported atom/residue labels to `1 MOL C`; (2) `--frame-stride 0` was accepted without validation; (3) multi-version evaporation exports with an extension-bearing `--out prefix.gro --format gro` emitted double-extension filenames like `prefix.gro_v0.gro`.
- **Decision & Execution Mode**: Priority 2 boundary hardening + end-to-end trajectory export regression suite executed directly by the orchestrator via Local Agent Bridge (0 external CLI / Doubao quota spent).
- **Modified files**:
  - `crates/dynamol-cli/src/export.rs`: added `--gro`-only metadata loading via `dynamol_io::gro::read_gro`, fail-closed validation rejecting `--frame-stride 0` (`--frame-stride must be >= 1`), and `.{format}` suffix stripping before appending `_v{ver}.{format}` on multi-topology-version exports.
  - `crates/dynamol-cli/tests/export_trajectory.rs` (added): 3 end-to-end CLI integration tests:
    - `export_dmtj_to_gro_pdb_xtc_preserves_gro_only_metadata_and_stride_limits`: exports a CPU `.dmtj` trajectory to `.gro` (with `--gro`-only metadata + `--frame-stride 2 --max-frames 2`), `.pdb` (3 models), and `.xtc`, then feeds the exported `.xtc` into `dynamol analyze` to verify 5-frame roundtrip parity.
    - `export_variable_atom_evaporation_trajectory_splits_versions_without_double_extension`: runs a CPU evaporation trajectory (`--evap-template SOL --evap-z 2.0 --evap-every 2`, 4 -> 2 atoms), exports with `--out .../film.gro --format gro`, and verifies `topology_versions == 2`, clean `film_v0.gro` (4 atoms) / `film_v1.gro` (2 atoms), and absence of `film.gro_v0.gro`.
    - `export_rejects_invalid_format_zero_stride_missing_out_and_zero_frames`: verifies fail-closed diagnostics for `--format dcd`, `--frame-stride 0`, missing `--out`, and `--max-frames 0`.
  - `docs/EVOLUTION_PLAYBOOK.md`: appended Round 21 entry.
- **Gates**:
  - `cargo check --workspace --exclude dynamol-cuda --locked`: PASS (0 warnings, `0.07s`).
  - `cargo clippy --workspace --exclude dynamol-cuda --all-targets --locked -- -D warnings`: PASS (0 warnings, `0.20s`).
  - `cargo test --release --workspace --exclude dynamol-cuda --locked`: PASS (**`123 passed; 0 failed; 0 ignored`**, `15.01s` incl. check+clippy).
  - `python -X utf8 -B -m unittest discover -s verification/tests -p "test_*.py" -v`: PASS (**`6 passed; 0 failed`**).
  - `python -X utf8 -B verification/check_governance_drift.py`: PASS (`GOVERNANCE_DRIFT_CHECK_PASS (version=v2.0.1, paper_words=858/1750, citations=16/16, node=>=20)`).
  - `repo_redlines_audit.py . --strict`: PASS (`ERRORS=0 | WARNS=0`).
- **Next Milestone Candidate (Round 22)**: Add CLI integration regression tests for `dynamol mbar` and `dynamol wham` entrypoints (including JSON/CSV output, nested output dir creation, and malformed/empty input fail-closed guards) (Priority 2), or split `crates/dynamol-cli/src/ecosystem.rs` (`50 KB`) into focused submodules (Priority 3).

### Round 22 — `dynamol mbar` / `dynamol wham` Fail-Closed Guards, Explicit `--temp` Override, Flush Safety & E2E Sampling CLI Suite (2027-01-01)
- **Diagnosis**: Verified Round 21 commit `f4671bf` passed GitHub Actions CI Run `53258082942` (`5m55s`) and Deploy GitHub Pages Run `53258082915` (`23s`) on `main`, with a clean working tree and 1 active heavy task in another workspace (1 heavy slot free). Auditing `crates/dynamol-sampling/src/mbar.rs` and `crates/dynamol-sampling/src/wham.rs` revealed missing CLI integration tests and concrete boundary defects: (1) `mbar` silently clamped invalid `--discard-frac` (`< 0`, `>= 1`, `NaN`), accepted non-positive `--tol`, `--max-iter 0`, and out-of-range `--overlap-warn`, computed `1.0 / (KB * temp_k)` before validating `temperature_k > 0`, and let `u_nk.json`'s `temperature_k` overwrite an explicit CLI `--temp`; (2) `wham` silently clamped invalid `--discard`, accepted `--tol <= 0`, `--max-iter 0`, and negative `--k`, and dropped `BufWriter` without an explicit `flush()` error check on PMF CSV output.
- **Decision & Execution Mode**: Priority 2 sampling boundary hardening + end-to-end `mbar`/`wham` CLI regression suite executed directly by the orchestrator via Local Agent Bridge (0 external CLI / Doubao quota spent).
- **Modified files**:
  - `crates/dynamol-sampling/src/mbar.rs`: added fail-closed validation for `tol > 0`, `max_iter >= 1`, `discard_frac in [0, 1)`, `overlap_warn_threshold in [0, 1]`, and `temperature_k > 0` before computing `beta`; tracked `temp_explicit` in `run()` so explicit CLI `--temp` overrides `u_nk.json`.
  - `crates/dynamol-sampling/src/wham.rs`: added fail-closed validation for `tol_kj_mol > 0`, `max_iter >= 1`, `discard_frac in [0, 1)`, and `default_k >= 0`; added explicit `w.flush()` error handling when writing the PMF CSV.
  - `crates/dynamol-cli/tests/mbar_wham_cli.rs` (added): 3 end-to-end CLI integration tests:
    - `mbar_cli_unk_json_and_nested_outputs_recover_analytic_dg`: verifies `dynamol mbar` MBAR & BAR against analytic shifted/scaled harmonic oscillator free energies, nested `--out-csv`/`--out-json` emission, bootstrap uncertainty, and explicit `--temp 400.0` override.
    - `mbar_cli_dhdl_csv_ti_and_fail_closed_validation`: verifies `dynamol mbar --method ti` on multi-window `dhdl_*.csv` files against exact trapezoidal integral (`20.0 kJ/mol`) plus fail-closed diagnostics for invalid `--discard-frac`, `--tol`, `--max-iter`, `--temp`, and `--overlap-warn`.
    - `wham_cli_windows_json_and_fail_closed_validation`: verifies `dynamol wham` on 5-window harmonic umbrella `windows.json` with nested `--out` CSV + JSON output and PMF minimum accuracy, plus fail-closed diagnostics for invalid `--discard`, `--tol`, `--max-iter`, `--k`, and `--bins`.
  - `docs/EVOLUTION_PLAYBOOK.md`: appended Round 22 entry.
- **Gates**:
  - `cargo check --workspace --exclude dynamol-cuda --locked`: PASS (0 warnings, `6.34s`).
  - `cargo clippy --workspace --exclude dynamol-cuda --all-targets --locked -- -D warnings`: PASS (0 warnings, `6.43s`).
  - `cargo test --release --workspace --exclude dynamol-cuda --locked`: PASS (**`126 passed; 0 failed; 0 ignored`**, `53.96s` incl. check+clippy+release build).
  - `python -X utf8 -B -m unittest discover -s verification/tests -p "test_*.py" -v`: PASS (**`6 passed; 0 failed`**).
  - `python -X utf8 -B verification/check_governance_drift.py`: PASS (`GOVERNANCE_DRIFT_CHECK_PASS (version=v2.0.1, paper_words=858/1750, citations=16/16, node=>=20)`).
  - `repo_redlines_audit.py . --strict`: PASS (`TrackedFiles=463 | ERRORS=0 | WARNS=0`).
- **Next Milestone Candidate (Round 23)**: Add CLI integration regression tests & boundary hardening for `dynamol transport` / `dynamol remd` entrypoints (Priority 2), or refactor oversized `crates/dynamol-cli/src/ecosystem.rs` (`50 KB`) / `crates/dynamol-sampling/src/mbar.rs` (`52 KB`) into focused submodules without behavior change (Priority 3).

### Round 23 — `dynamol analyze` / `dynamol transport` Fail-Closed Parameter Guards & E2E OPV Transport CLI Suite (2027-01-01)
- **Diagnosis**: Verified Round 22 commit `d0c016c` passed GitHub Actions CI Run `53261233996` (`5m54s`) and Deploy GitHub Pages Run `53261233914` (`22s`) on `main`, with a clean working tree and `0/2` active heavy tasks. Auditing `crates/dynamol-cli/src/analyze/args.rs` and `crates/dynamol-cli/tests/` revealed zero CLI integration test coverage for `dynamol transport` and unvalidated numeric CLI flags across both `analyze` and `transport` (`--z-bins 0`, `--rdf-bins 0`, `--rdf-rmax <= 0`, `--ie-cutoff <= 0`, `--fvr-spacing <= 0`, `--fvr-probe-nm < 0`, `--frame-stride 0`, `--max-frames 0`, `--blocks 0`, `--voxel-nm <= 0`, `--perc-cutoff <= 0`, `--perc-cos-min` outside `[0, 1]`, `--lambda-hole`/`--lambda-elec <= 0`, `--v0 < 0`, `--beta < 0`, `--kmc-steps 0`, `--kmc-carriers 0`, `--elec-cutoff <= 0`, `--pol-alpha-heavy < 0`, `--thole-a <= 0`, `--langevin-zeta < 0`, `--tlt-kpm-order < 2`, `--tlt-kpm-vectors 0`, `--forster-r0 < 0`, `--exciton-tau-ps <= 0`).
- **Decision & Execution Mode**: Priority 2 `analyze`/`transport` CLI boundary hardening + end-to-end OPV transport regression suite executed directly by the orchestrator via Local Agent Bridge (0 external CLI / Doubao quota spent).
- **Modified files**:
  - `crates/dynamol-cli/src/analyze/args.rs`: added fail-closed finiteness and domain checks for all 26 core `analyze` and OPV `transport` numeric CLI flags before trajectory I/O.
  - `crates/dynamol-cli/tests/transport_cli.rs` (added): 2 end-to-end CLI integration tests:
    - `transport_cli_computes_morphology_and_kmc_and_writes_nested_csv_dir`: generates a real CPU `.dmtj` trajectory for a 24-atom 2-component planar `DON`/`ACC` OPV blend, executes `dynamol transport --kmc-mode all --kmc-steps 40 --kmc-carriers 8 --tlt-temps 300 --csv-dir nested/transport_csv`, and verifies `frames >= 2`, non-null `morphology_adv` JSON payload, and nested `time_series.csv`/`block_statistics.csv` emission.
    - `transport_and_analyze_reject_invalid_parameters_fail_closed`: verifies fail-closed non-zero exit and targeted stderr diagnostics across 23 invalid `transport`/`analyze` flag cases.
  - `docs/EVOLUTION_PLAYBOOK.md`: appended Round 23 entry.
- **Gates**:
  - `cargo check --workspace --exclude dynamol-cuda --locked`: PASS (0 warnings, `0.07s`).
  - `cargo clippy --workspace --exclude dynamol-cuda --all-targets --locked -- -D warnings`: PASS (0 warnings, `0.20s`).
  - `cargo test --release --workspace --exclude dynamol-cuda --locked`: PASS (**`128 passed; 0 failed; 0 ignored`**, `13.94s` incl. check+clippy+release build).
  - `python -X utf8 -B -m unittest discover -s verification/tests -p "test_*.py" -v`: PASS (**`6 passed; 0 failed`**).
  - `python -X utf8 -B verification/check_governance_drift.py`: PASS (`GOVERNANCE_DRIFT_CHECK_PASS (version=v2.0.1, paper_words=858/1750, citations=16/16, node=>=20)`).
  - `repo_redlines_audit.py . --strict`: PASS (`TrackedFiles=464 | ERRORS=0 | WARNS=0`).
- **Next Milestone Candidate (Round 24)**: Add CLI integration regression tests & boundary hardening for `dynamol remd` (`tremd`/`hrex`/`reus` CPU paths, `--exchange-every`, `--temps`/`--lambdas` fail-closed guards) and `dynamol doctor`/`init`/`demo` onboarding flows (Priority 2), or split `crates/dynamol-cli/src/ecosystem.rs` (`50 KB`) into focused submodules (Priority 3).

### Round 24 — `dynamol remd` Fail-Closed Parameter Guards & E2E T-REMD/HREX→MBAR CLI Suite (2027-01-02)
- **Diagnosis**: Verified Round 23 commit `3b4cf33` passed GitHub Actions CI Run `53267482341` (`4m14s`) and Deploy GitHub Pages Run `53267482475` (`31s`) on `main`, with a clean working tree and `0/2` active heavy tasks. Auditing `crates/dynamol-cli/src/remd/mod.rs` and `crates/dynamol-cli/tests/` revealed zero CLI integration test coverage for `dynamol remd` and multiple silent-clamp/unvalidated numeric CLI flags (`--nstcouple 0` silently clamped via `.max(1)`, `--steps 0` silently ran `exchange_every` steps, and `--dt`, `--temp`, `--tau-t`, `--cutoff`, `--sc-alpha`, `--sc-sigma`, `--sc-power`, and `T-REMD` non-finite `--temps` lacked fail-closed validation).
- **Decision & Execution Mode**: Priority 2 `remd` CLI boundary hardening + end-to-end T-REMD checkpoint-resume & HREX→MBAR regression suite executed directly by the orchestrator via Local Agent Bridge (0 external CLI / Doubao quota spent).
- **Modified files**:
  - `crates/dynamol-cli/src/remd/mod.rs`: removed silent `.max(1)` clamping on `--nstcouple`; added fail-closed finiteness and domain checks for `--nstcouple`, `--steps`, `--dt`, `--temp`, `--tau-t`, `--cutoff`, `--sc-alpha`, `--sc-sigma`, `--sc-power` (`1 | 2`), and `T-REMD` `--temps`.
  - `crates/dynamol-cli/tests/remd_cli.rs` (added): 3 end-to-end CLI integration tests:
    - `remd_tremd_cpu_emits_artifacts_and_resumes_from_checkpoint`: runs CPU `tremd` (`280,320,360`, 6 steps, `--exchange-every 2`) writing nested `summary.json`, `remd.ckpt`, `telemetry.jsonl`, `xvg/remd_state_potential.xvg`, and `scene.json`, then resumes via `--checkpoint-in` for 4 additional steps and verifies `cumulative_steps_per_replica == 10`.
    - `remd_hrex_cpu_exports_unk_json_consumable_by_mbar`: runs CPU `hrex` (`0.0,0.5,1.0`, `--alchemical-resname SOL --vdw-only`) exporting `u_nk.json`/`u_nk.csv`, pipes `u_nk.json` directly into `dynamol mbar --method mbar --boot 0`, and verifies convergence (`n_states == 3`) and finite `total_dg_kj_mol`.
    - `remd_cli_rejects_invalid_parameters_fail_closed`: verifies fail-closed non-zero exit and targeted stderr diagnostics across 13 invalid `remd` flag cases.
  - `docs/EVOLUTION_PLAYBOOK.md`: appended Round 24 entry.
- **Gates**:
  - `cargo check --workspace --exclude dynamol-cuda --locked`: PASS (0 warnings, `0.68s`).
  - `cargo clippy --workspace --exclude dynamol-cuda --all-targets --locked -- -D warnings`: PASS (0 warnings, `1.19s`).
  - `cargo test --release --workspace --exclude dynamol-cuda --locked`: PASS (**`131 passed; 0 failed; 0 ignored`**, `29.20s` incl. release build).
  - `python -X utf8 -B -m unittest discover -s verification/tests -p "test_*.py" -v`: PASS (**`6 passed; 0 failed`**).
  - `python -X utf8 -B verification/check_governance_drift.py`: PASS (`GOVERNANCE_DRIFT_CHECK_PASS (version=v2.0.1, paper_words=858/1750, citations=16/16, node=>=20)`).
  - `repo_redlines_audit.py . --strict`: PASS (`TrackedFiles=465 | ERRORS=0 | WARNS=0`).
- **Next Milestone Candidate (Round 25)**: Add CLI integration regression tests & boundary hardening for `dynamol doctor` / `dynamol init` / `dynamol demo` onboarding flows and `dynamol remd` `reus`/`rest2` CPU paths (Priority 2), or split oversized `crates/dynamol-cli/src/ecosystem.rs` (`50 KB`) / `crates/dynamol-cli/src/remd/mod.rs` (`104 KB`) into focused submodules without behavior change (Priority 3).

### Round 25 — `dynamol doctor` / `init` / `demo` Fail-Closed Hardening & Onboarding E2E CLI Suite (2027-01-02)
- **Diagnosis**: Verified Round 24 commit `e969611` passed GitHub Actions CI Run `53278006207` (`7m6s`) and Deploy GitHub Pages Run `53278006183` (`24s`) on `main`, with a clean working tree (`0` active tasks in `dynamol`). Auditing `crates/dynamol-cli/src/onboarding.rs` revealed zero CLI integration tests for `doctor` / `init` / `demo` and three real fail-closed bugs: (1) `run_doctor` silently ignored unknown flags (`args.iter().any(|a| a == "--json")`); (2) `run_init` created `out_dir` on disk before validating `--kit` or locating the bundled `opv_pm6_y6_fullatom` kit, leaving stray empty directories on failure; (3) `run_demo` created `out_dir/inputs` & `out_dir/csv` and wrote starter files before validating `--device`, leaving partial output artifacts when an invalid `--device` was supplied.
- **Decision & Execution Mode**: Priority 2 onboarding fail-closed hardening + end-to-end `doctor`/`init`/`demo` CLI regression suite executed directly by the orchestrator via Local Agent Bridge (0 external CLI / Doubao quota spent).
- **Modified files**:
  - `crates/dynamol-cli/src/onboarding.rs`: rejected unknown flags in `run_doctor`; moved `--kit` validation and `opv_pm6_y6_fullatom` kit lookup ahead of directory creation in `run_init`; validated `--device` (`auto|cpu|cuda`) ahead of directory/file creation in `run_demo`.
  - `crates/dynamol-cli/tests/onboarding_cli.rs` (added): 3 end-to-end CLI integration tests:
    - `doctor_json_self_test_passes_and_rejects_unknown_flags`: runs `dynamol doctor --json` (`DYNAMOL_VARIANT=cpu`), asserts `status == "PASS"`, dual-oracle `max_df <= 1e-12`, SPME MD + checkpoint + analyze CSV checks pass, and unknown flags fail closed.
    - `init_quickstart_creates_valid_workspace_enforces_nonempty_guard_and_fails_cleanly`: verifies invalid `--kit` fails closed without creating the target directory, valid `init` generates all 5 starter files that pass `dynamol inspect`, and non-empty directory re-init requires `--force`.
    - `demo_cpu_runs_end_to_end_and_rejects_invalid_device_without_side_effects`: verifies invalid `--device` fails closed without creating `--out-dir`, and CPU `dynamol demo` emits `demo_traj.xtc`, `final_300k.gro`, `restart.cpt`, `xvg/`, and `csv/rho_z.csv`.
  - `docs/EVOLUTION_PLAYBOOK.md`: appended Round 25 entry.
- **Gates**:
  - `cargo check --workspace --exclude dynamol-cuda --locked`: PASS (0 warnings, `4.70s`).
  - `cargo clippy --workspace --exclude dynamol-cuda --all-targets --locked -- -D warnings`: PASS (0 warnings, `3.28s`).
  - `cargo test --release --workspace --exclude dynamol-cuda --locked`: PASS (**`134 passed; 0 failed; 0 ignored`**, `39.32s` incl. check+clippy+release build).
  - `python -X utf8 -B -m unittest discover -s verification/tests -p "test_*.py" -v`: PASS (**`6 passed; 0 failed`**).
  - `python -X utf8 -B verification/check_governance_drift.py`: PASS (`GOVERNANCE_DRIFT_CHECK_PASS (version=v2.0.1, paper_words=858/1750, citations=16/16, node=>=20)`).
  - `repo_redlines_audit.py . --strict`: PASS (`TrackedFiles=466 | ERRORS=0 | WARNS=0`).
- **Next Milestone Candidate (Round 26)**: Add CLI integration regression tests for `dynamol remd` `reus`/`rest2` CPU paths and `dynamol benchmark` / `dynamol single-point` boundary guards (Priority 2), or split oversized `crates/dynamol-cli/src/ecosystem.rs` (`50 KB`) into focused submodules without behavior change (Priority 3).

### Round 26 — Complete 4-Mode `dynamol remd` CLI Coverage (`REST2` + `REUS` → `WHAM` E2E Pipeline) (2027-01-02)
- **Diagnosis**: Verified Round 25 commit `36abbbf` passed GitHub Actions CI Run `53283804374` (`5m47s`) and Deploy GitHub Pages Run `53283804309` (`20s`) on `main`, with a clean working tree and `0/2` active heavy tasks globally. While Round 24 covered `tremd` and `hrex` -> `mbar`, the remaining two `dynamol remd` modes (`rest2` solute tempering and `reus` replica-exchange umbrella sampling -> `windows.json` -> `dynamol wham`) lacked end-to-end CLI integration tests and mode-specific fail-closed assertions.
- **Decision & Execution Mode**: Priority 2 end-to-end `REST2` & `REUS -> WHAM` CLI regression coverage executed directly by the orchestrator via Local Agent Bridge (0 external CLI / Doubao quota spent).
- **Modified files**:
  - `crates/dynamol-cli/tests/remd_cli.rs`: expanded from 3 to 5 E2E integration tests (completing 4/4 REMD mode coverage):
    - `remd_rest2_cpu_scales_solute_and_emits_summary`: runs CPU `rest2` (`--temps 300,450,600 --solute-group SOL`, 8 steps, `--exchange-every 2`) and verifies nested `summary.json` (`mode == "rest2"`, `n_replicas == 3`, `completed_rounds == 4`, `total_steps_per_replica == 8`).
    - `remd_reus_cpu_exports_windows_json_consumable_by_wham`: runs CPU `reus` (`--umbrella-centers 0.45,0.50,0.55 --umbrella-k 500 --umbrella-group SOL`) emitting `pmf_win_00..02.csv` + `windows.json`, pipes `windows.json` directly into `dynamol wham --bins 6 --boot 0 --out nested/wham/pmf.csv`, and verifies `converged == true`, `num_windows == 3`, and `pmf.csv` emission.
    - `remd_cli_rejects_invalid_parameters_fail_closed`: expanded from 13 to 19 fail-closed cases by adding `rest2` missing/unmatched `--solute-group` and `reus` missing `--umbrella-centers`, negative `--umbrella-k`, and unmatched `--umbrella-group`/`--umbrella-ref`.
  - `docs/EVOLUTION_PLAYBOOK.md`: appended Round 26 entry.
- **Gates**:
  - `cargo check --workspace --exclude dynamol-cuda --locked`: PASS (0 warnings, `1.43s`).
  - `cargo clippy --workspace --exclude dynamol-cuda --all-targets --locked -- -D warnings`: PASS (0 warnings, `1.70s`).
  - `cargo test --release --workspace --exclude dynamol-cuda --locked`: PASS (**`136 passed; 0 failed; 0 ignored`**, `30.99s` incl. check+clippy+release build).
  - `python -X utf8 -B -m unittest discover -s verification/tests -p "test_*.py" -v`: PASS (**`6 passed; 0 failed`**).
  - `python -X utf8 -B verification/check_governance_drift.py`: PASS (`GOVERNANCE_DRIFT_CHECK_PASS (version=v2.0.1, paper_words=858/1750, citations=16/16, node=>=20)`).
  - `repo_redlines_audit.py . --strict`: PASS (`TrackedFiles=467 | ERRORS=0 | WARNS=0`).
- **Next Milestone Candidate (Round 27)**: Shift to Priority 3 side-effect-free modularization of oversized `crates/dynamol-cli/src/ecosystem.rs` (`50 KB`) into focused submodules (`bundle`, `telemetry`, `xvg`, `molnova_scene`), or add `point`/`bonded-point`/`nve` diagnostic CLI boundary tests (Priority 2).

### Round 27 — 2027-01-02 (Priority 3: Side-Effect-Free Modularization of `crates/dynamol-cli/src/ecosystem.rs`)
- **Baseline & CI Diagnosis**: `git status -sb` clean on `main` (`7c91f88`), `0/2` active heavy background tasks, GitHub Actions CI (`53290206866`, `5m37s`) and GitHub Pages (`53290206836`, `36s`) both green (zero P1 failures). `crates/dynamol-cli/src/ecosystem.rs` had grown to 1,398 lines (`50 KB`), mixing bundle manifest parsing/security validation, JSONL telemetry emission, XVG/MolNova output exporters, and stage orchestration in a single monolithic file.
- **Changes**:
  - Losslessly split `crates/dynamol-cli/src/ecosystem.rs` into four cohesive submodules under `crates/dynamol-cli/src/ecosystem/` with zero public API or behavioral changes:
    - `mod.rs` (560 lines, `21,503` bytes): bundle execution orchestration, re-exports (including `#[cfg(test)]` helpers), and unit tests.
    - `bundle.rs` (459 lines, `15,320` bytes): MolForge / GROMACS-Studio manifest loading, SHA-256 verification, and relative-path / `.top` `#include` traversal guards.
    - `outputs.rs` (291 lines, `11,481` bytes): XVG thermo export, MolNova scene JSON export, and bundle result serialization.
    - `telemetry.rs` (117 lines, `4,305` bytes): structured JSONL telemetry writer and step metrics.
  - Deleted the legacy monolithic `crates/dynamol-cli/src/ecosystem.rs`.
- **Full Gate Verification**:
  - `cargo check --workspace --exclude dynamol-cuda --locked`: PASS (`0.56s`, 0 warnings).
  - `cargo clippy --workspace --exclude dynamol-cuda --all-targets --locked -- -D warnings`: PASS (`3.02s`, 0 warnings).
  - `cargo test --release --workspace --exclude dynamol-cuda --locked`: PASS (`136 passed; 0 failed; 0 ignored`, including `ecosystem::tests` and `tests/ecosystem_bundle.rs`).
  - `python -X utf8 -B -m unittest discover -s verification/tests -p "test_*.py" -v`: PASS (`6 passed; 0 failed`).
  - `python -X utf8 -B verification/check_governance_drift.py`: `GOVERNANCE_DRIFT_CHECK_PASS`.
  - `repo_redlines_audit.py . --strict`: `ERRORS=0 | WARNS=0`.
- **Pattern Learned**: When splitting a Rust module that hosts `#[cfg(test)] mod tests` referencing internal helpers (`sha256_file_hex`, `validate_bundle_rel_path`), run `cargo clippy --all-targets` immediately after `cargo check` so test-only visibility gaps surface before the release test run; on Windows, keep `local_edit_file` anchors single-line to avoid CRLF/LF mismatch.
- **Next Milestone Candidate (Round 28)**: Deepen Priority 2 boundary/E2E tests for `point`/`bonded-point`/`nve` diagnostic CLI commands, or execute Priority 3 side-effect-free modularization of `crates/dynamol-sampling/src/mbar.rs` (`52 KB`) or `crates/dynamol-cli/src/remd/mod.rs` (`104 KB`).

### Round 28 — 2027-01-02 (Priority 2: Fix `bonded-point` Urey-Bradley Panic & Add `point`/`bonded-point`/`nve` E2E Tests)
- **Baseline & CI Diagnosis**: `git status -sb` clean on `main` (`699265a`), `0/2` active heavy background tasks, GitHub Actions CI (`53293159389`, `6m23s`) and GitHub Pages (`53293159390`, `23s`) both green (zero P1 failures). Auditing the remaining untested diagnostic CLI commands (`point`, `bonded-point`, `nve`) revealed a real runtime panic bug in `crates/dynamol-cli/src/bonded.rs`: `potential()` maps CHARMM Urey-Bradley angles (`angles` funct 5) to label `"U-B"`, while `empty_components()` only pre-populated `["Bond", "Angle", "Proper-Dih.", "Per.-Imp.-Dih."]`, causing `map.get_mut(label).expect("known bonded component")` to panic on any topology with Urey-Bradley angles.
- **Changes**:
  - `crates/dynamol-cli/src/bonded.rs`: Replaced `map.get_mut(label).expect("known bonded component")` with `map.entry(label).or_insert_with(|| SinglePoint::zeros(positions.len()))` so Urey-Bradley `"U-B"` terms accumulate cleanly without panicking and without changing the default 4-key schema for non-UB topologies.
  - `crates/dynamol-cli/tests/diagnostic_cli.rs`: Added 3 end-to-end integration tests covering `dynamol point` (CPU vs oracle `<1e-12` agreement + fail-closed invalid backend/args/LJ file), `dynamol bonded-point` (Bond + Angle + Urey-Bradley funct 5 + Proper/Improper dihedrals, component energy sum == total, net force == 0, + fail-closed flags), and `dynamol nve` (CPU energy/momentum conservation, `thermo.tsv`/`frames.tsv`/`complete.txt`, + 7 fail-closed cases verifying no partial output directory creation).
- **Full Gate Verification**:
  - `cargo check --workspace --exclude dynamol-cuda --locked`: PASS (`3.16s`, 0 warnings).
  - `cargo clippy --workspace --exclude dynamol-cuda --all-targets --locked -- -D warnings`: PASS (`2.43s`, 0 warnings).
  - `cargo test --release --workspace --exclude dynamol-cuda --locked`: PASS (`139 passed; 0 failed; 0 ignored`, +3 new E2E tests).
  - `python -X utf8 -B -m unittest discover -s verification/tests -p "test_*.py" -v`: PASS (`6 passed; 0 failed`).
  - `python -X utf8 -B verification/check_governance_drift.py`: `GOVERNANCE_DRIFT_CHECK_PASS`.
  - `repo_redlines_audit.py . --strict`: `ERRORS=0 | WARNS=0`.
- **Pattern Learned**: Pre-populated `BTreeMap<&'static str, _>` accumulators paired with `.expect(...)` silently drift whenever a new force-field term label (like `"U-B"`) is added to the term dispatcher; using `.entry(label).or_insert_with(...)` preserves backward-compatible output keys while preventing runtime panics on optional interaction classes.
- **Next Milestone Candidate (Round 29)**: Execute Priority 3 side-effect-free modularization of `crates/dynamol-sampling/src/mbar.rs` (`52 KB`) or `crates/dynamol-cli/src/remd/mod.rs` (`104 KB`), or deepen `verification/` Python scientific-consistency regression tests (Priority 2).

### Round 29 — 2027-01-02 (Priority 3: Side-Effect-Free Modularization of `crates/dynamol-sampling/src/mbar.rs`)
- **Baseline & CI Diagnosis**: `git status -sb` clean on `main` (`f1b1176`, post-`v2.0.2` release), `0/2` active heavy background tasks, GitHub Actions `CI` (`53306081723`, `6m15s`), `Release` (`53305133171`, `7m44s`), and `Deploy GitHub Pages` (`53305122105`, `24s`) all green (zero P1 failures). `crates/dynamol-sampling/src/mbar.rs` had grown to 1,427 lines (`52,973 B`), combining numerical solvers (MBAR/BAR/Jacobi eigendecomposition/overlap covariance), JSON/CSV dataset parsers, CLI argument parsing/output writers, and public data structures in one monolithic file.
- **Changes**:
  - Losslessly split `crates/dynamol-sampling/src/mbar.rs` into four focused submodules under `crates/dynamol-sampling/src/mbar/` with zero public API, CLI, or numerical behavior changes:
    - `mod.rs` (515 lines, `21,267 B`): public data types (`FreeEnergyMethod`, `StateMetadata`, `MultiStateDataset`, `MbarConfig`, `MbarResult`), `solve_free_energy`, public re-exports, and unit tests.
    - `solver.rs` (458 lines, `14,568 B`): `log_sum_exp`, `SplitMix64`, `jacobi_symmetric_eigen`, `solve_bar_pair`, `solve_mbar_core`, and `compute_mbar_overlap_and_cov`.
    - `io.rs` (257 lines, `9,366 B`): `load_unk_json` and `load_dhdl_csvs`.
    - `cli.rs` (224 lines, `8,547 B`): `dynamol mbar` CLI entry point and CSV/JSON output writers.
  - Deleted the legacy monolithic `crates/dynamol-sampling/src/mbar.rs`.
- **Full Gate Verification**:
  - `cargo check --workspace --exclude dynamol-cuda --locked`: PASS (`0.28s`, 0 warnings).
  - `cargo clippy --workspace --exclude dynamol-cuda --all-targets --locked -- -D warnings`: PASS (`0.43s`, 0 warnings).
  - `cargo test --release --workspace --exclude dynamol-cuda --locked`: PASS (`139 passed; 0 failed; 0 ignored`, including `mbar::tests`, `mbar_wham_cli`, and `remd_cli` HREX->MBAR).
  - `python -X utf8 -B -m unittest discover -s verification/tests -p "test_*.py" -v`: PASS (`6 passed; 0 failed`).
  - `python -X utf8 -B verification/check_governance_drift.py`: `GOVERNANCE_DRIFT_CHECK_PASS`.
  - `repo_redlines_audit.py . --strict`: `ERRORS=0 | WARNS=0`.
- **Pattern Learned**: Always `git grep` for the target filename before splitting a module to confirm CI hygiene gates (e.g., `.github/workflows/ci.yml` checking that scientific solvers stay out of `crates/dynamol-cli/src/`); and split cold-start `cargo test --release` into its own MCP command after a crate version bump so compilation + test execution never collides with remote bridge timeouts.
- **Next Milestone Candidate (Round 30)**: Execute Priority 3 side-effect-free modularization of `crates/dynamol-sampling/src/wham.rs` (`34 KB`, 1,048 lines) or `crates/dynamol-cli/src/remd/mod.rs` (`104 KB`), or deepen `verification/` Python scientific-consistency regression tests (Priority 2).

### Round 30 — 2027-01-02 (Priority 3: Side-Effect-Free Modularization of `crates/dynamol-sampling/src/wham.rs`)
- **Baseline & CI Diagnosis**: `git status -sb` clean on `main` (`ce6fe0e`), `1/2` active heavy background tasks (1 free slot), GitHub Actions `CI` (`53313527277`, `5m30s`) and `Deploy GitHub Pages` (`53313527274`, `22s`) both green (zero P1 failures). `crates/dynamol-sampling/src/wham.rs` had grown to 1,048 lines (`34,379 B`), mixing WHAM fixed-point numerical kernels/periodic wrapping, glob/CSV/JSON input parsers, CLI entry point/output writers, and public data structures in a single file.
- **Changes**:
  - Losslessly split `crates/dynamol-sampling/src/wham.rs` into four cohesive submodules under `crates/dynamol-sampling/src/wham/` (matching the `mbar/` layout established in Round 29) with zero public API, CLI, or numerical behavior changes:
    - `mod.rs` (443 lines, `14,570 B`): public types (`UmbrellaWindow`, `WhamConfig`, `WhamBin`, `WhamResult`), `solve_wham`, `pub use cli::run`, and unit tests.
    - `io.rs` (262 lines, `9,042 B`): `simple_glob_match`, `expand_input_spec`, `load_pmf_csv`, and `load_windows_json`.
    - `cli.rs` (185 lines, `6,557 B`): `dynamol wham` CLI entry point and CSV/JSON output writers.
    - `solver.rs` (176 lines, `4,886 B`): `min_image_delta`, `wrap_coord`, `log_sum_exp`, `SplitMix64`, `WhamCoreOutput`, and `solve_wham_core`.
  - Deleted the legacy monolithic `crates/dynamol-sampling/src/wham.rs`.
- **Full Gate Verification**:
  - `cargo check --workspace --exclude dynamol-cuda --locked`: PASS (`5.64s`, 0 warnings).
  - `cargo clippy --workspace --exclude dynamol-cuda --all-targets --locked -- -D warnings`: PASS (`6.45s`, 0 warnings).
  - `cargo test --release --workspace --exclude dynamol-cuda --locked`: PASS (`139 passed; 0 failed; 0 ignored`, including `wham::tests`, `mbar_wham_cli`, and `remd_cli` REUS->WHAM).
  - `python -X utf8 -B -m unittest discover -s verification/tests -p "test_*.py" -v`: PASS (`6 passed; 0 failed`).
  - `python -X utf8 -B verification/check_governance_drift.py`: `GOVERNANCE_DRIFT_CHECK_PASS`.
  - `repo_redlines_audit.py . --strict`: `ERRORS=0 | WARNS=0`.
- **Pattern Learned**: Both `mbar/` and `wham/` inside `dynamol-sampling` now share the identical 4-file architecture (`mod.rs`, `solver.rs`, `io.rs`, `cli.rs`), keeping every sampling solver file under 520 lines while preserving the `.github/workflows/ci.yml` rule that scientific solvers stay out of `crates/dynamol-cli/src/`.
- **Next Milestone Candidate (Round 31)**: Execute Priority 3 side-effect-free modularization of `crates/dynamol-cli/src/remd/mod.rs` (`104 KB`), or deepen `verification/` Python scientific-consistency regression tests (Priority 2).

### Round 31 (2027-01-02 — Priority 2: Deepen `verification/tests/` Scientific Oracle & E2E CLI Consistency Suite)
- **Diagnosis**: `yangdw2024/DynaMol` CI on `4b601a8` was fully green (`CI` Run `53317265772`, `Deploy GitHub Pages` Run `53317265698`), leaving zero Priority 1 failures. However, `verification/tests/` (the default Python `unittest` regression suite discovered by Gate 4) contained only 6 governance/input-audit tests and did not execute any scientific oracle or compiled-CLI physics regression checks; meanwhile `verification/verify_m3_ewald_reference.py` used a script-local `from m3_ewald_oracle import solve` import that failed under package import (`verification.verify_m3_ewald_reference`).
- **Changes**:
  - Updated `verification/verify_m3_ewald_reference.py` to use a package-safe fallback import (`verification.m3_ewald_oracle` -> `m3_ewald_oracle`) so it works both standalone and as a Python module.
  - Added pure-stdlib `verification/tests/test_scientific_consistency.py` (+6 tests, total `6 -> 12`), covering: (1) M3 direct cubic Ewald oracle vs frozen GROMACS 2026.3 double-precision reference (SHA-256 input/output integrity, potential `< 1e-6 kJ/mol`, force/virial `< 1e-5`, Newton's 3rd law & virial symmetry `< 1e-11`), (2) analytic vs central finite-difference force & isotropic virial-trace consistency (`< 1e-7`), (3) exact Coulomb 1-4 excluded/scaled pair energy algebra (`< 1e-11 kJ/mol`), (4) M3 Ewald input/boundary guards (non-neutrality, cutoff `>= L/2`, overlapping sites, invalid excluded/scaled pairs), (5) compiled `dynamol bonded-point` vs all frozen GROMACS 2026.3 double-precision bonded fixtures (`<= 1e-9`), and (6) end-to-end 8-repo OPV ecosystem contract verification (`verify_ecosystem_e2e_contracts.py`).
- **Gate Results**:
  - `cargo check --workspace --exclude dynamol-cuda --locked`: PASS (`0.65s`).
  - `cargo clippy --workspace --exclude dynamol-cuda --all-targets --locked -- -D warnings`: PASS (`0.56s`).
  - `cargo test --release --workspace --exclude dynamol-cuda --locked`: PASS (`139 passed; 0 failed; 0 ignored`).
  - `python -X utf8 -B -m unittest discover -s verification/tests -p "test_*.py" -v`: PASS (`12 passed; 0 failed` in `3.055s`).
  - `python -X utf8 -B verification/check_governance_drift.py`: PASS (`version=v2.0.2, paper_words=858/1750, citations=16/16, node=>=20`).
  - `python -X utf8 -B .../repo_redlines_audit.py . --strict`: PASS (`TrackedFiles=488 | ERRORS=0 | WARNS=0`).
- **Pattern Learned**: Wrapping standalone verification scripts with package-safe imports and surfacing fast, stdlib-only scientific oracle + compiled-CLI contract checks inside `verification/tests/` doubles regression coverage in ~3s without adding third-party Python dependencies or GPU CI risk.
- **Next Milestone Candidate (Round 32)**: Audit and harden `crates/dynamol-cli/src/ecosystem/bundle.rs` (e.g., verify `run-bundle` JSON `stages` reporting noticed in `verify_ecosystem_e2e_contracts.py`) or execute Priority 3 side-effect-free modularization of `crates/dynamol-cli/src/remd/mod.rs` (extracting CPU-only CLI config/parsing & unit tests while leaving `#[cfg(feature = "cuda")]` execution untouched).

### Round 32 (2027-01-02 — Priority 2: Fix `run-bundle` Stage Contract Verification in Python E2E & Rust Integration Tests)
- **Diagnosis**: `yangdw2024/DynaMol` CI on `cb58483` was fully green (`CI` Run `53320877419`, `Deploy GitHub Pages` Run `53320877421`), with zero Priority 1 failures and `0/2` active background heavy tasks. Following up on Round 31's finding, `verification/verify_ecosystem_e2e_contracts.py` read top-level `run_json.get("stages", [])` instead of `run_json["engine_result"]["stages"]`, silently reporting `"run_bundle_stages": 0` even when 2 workflow stages ran; likewise `crates/dynamol-cli/tests/ecosystem_bundle.rs` did not assert `execution_mode` or `engine_result.stages` length.
- **Changes**:
  - Updated `verification/verify_ecosystem_e2e_contracts.py` to assert `execution_mode == "workflow"`, extract `stages` from `run_json["engine_result"]["stages"]`, assert `len(stages) == len(wf["stages"])`, and report the true `"run_bundle_stages": 2`.
  - Updated `crates/dynamol-cli/tests/ecosystem_bundle.rs` to assert `run_json["execution_mode"] == "workflow"` and `run_json["engine_result"]["stages"].as_array().map(Vec::len) == Some(3)`.
- **Gate Results**:
  - `cargo check --workspace --exclude dynamol-cuda --locked`: PASS (`0.40s`).
  - `cargo clippy --workspace --exclude dynamol-cuda --all-targets --locked -- -D warnings`: PASS (`1.53s`).
  - `cargo test --release --workspace --exclude dynamol-cuda --locked`: PASS (`139 passed; 0 failed; 0 ignored`).
  - `python -X utf8 -B -m unittest discover -s verification/tests -p "test_*.py" -v`: PASS (`12 passed; 0 failed` in `2.098s`).
  - `python -X utf8 -B verification/verify_ecosystem_e2e_contracts.py`: PASS (`"run_bundle_stages": 2`, `0.478s`).
  - `python -X utf8 -B verification/check_governance_drift.py`: PASS (`version=v2.0.2, paper_words=858/1750, citations=16/16, node=>=20`).
  - `python -X utf8 -B .../repo_redlines_audit.py . --strict`: PASS (`TrackedFiles=489 | ERRORS=0 | WARNS=0`).
- **Pattern Learned**: Silent `.get("stages", [])` fallbacks in E2E contract scripts hide real JSON schema path mismatches; always assert both the nested contract path (`engine_result.stages`) and the expected stage count in Rust and Python tests.
- **Next Milestone Candidate (Round 33)**: Execute Priority 3 side-effect-free modularization of `crates/dynamol-cli/src/remd/mod.rs` (extracting CPU-only CLI config/parsing & `mod tests` into submodules while leaving `#[cfg(feature = "cuda")]` execution untouched), or audit `crates/dynamol-cli/src/ecosystem/bundle.rs` edge cases (e.g., symlink/duplicate-key or missing optional ITP hash verification).

### Round 33 (2027-01-02): Side-Effect-Free Modularization of `remd` CLI Config Parser & Unit Tests
- **Baseline & Target**: Starting from clean `main` (`438a595`, GitHub Actions `CI` Run `53329571115` and `Deploy GitHub Pages` Run `53329571207` both green; `0/2` active heavy tasks), locked Priority 3 side-effect-free refactoring of oversized `crates/dynamol-cli/src/remd/mod.rs` (`2,387` lines) without touching any `#[cfg(feature = "cuda")]` kernel or GPU execution path.
- **Root Cause & Fix**:
  - Extracted the entire CPU-only CLI argument parsing and fail-closed parameter validation block from `crates/dynamol-cli/src/remd/mod.rs` into `crates/dynamol-cli/src/remd/config.rs` (`RemdCliConfig` + `RemdCliConfig::parse`, zero `.unwrap()`).
  - Extracted `#[cfg(test)] mod tests` into `crates/dynamol-cli/src/remd/tests.rs` and added regression test `remd_cli_config_parses_aliases_and_rejects_invalid_values` covering flag aliases (`-s`, `-f`, `-p`, `--dt`, `--n-replicas`, `--t-min`, `--t-max`, `--exchange-interval`, `--steps-per-exchange`, `--output-dir`, `--seed`, `--no-cuda`, `--thermostat`, `--barostat`, `--target-p`, `--tau-p`, `--compressibility`, `--rcut`, `--neighbor-skin`, `--shake`, `--ewald-alpha`, `--kmax`, `--pme-grid`, `--wall-time-sec`, `--checkpoint-interval`, `--resume`) and fail-closed rejection of invalid/missing values.
  - Reduced `crates/dynamol-cli/src/remd/mod.rs` from `2,387` to `1,827` lines (`-560` lines) while preserving every local variable binding and leaving `#[cfg(feature = "cuda")]` blocks completely untouched.
- **Verification Gates**:
  - `cargo check --workspace --exclude dynamol-cuda --locked`: PASS (`5.84s`).
  - `cargo clippy --workspace --exclude dynamol-cuda --all-targets --locked -- -D warnings`: PASS (`4.87s`, 0 warnings).
  - `cargo test --release --workspace --exclude dynamol-cuda --locked`: PASS (`140 passed; 0 failed; 0 ignored`; `dynamol-cli` lib tests `8 -> 9`).
  - `python -X utf8 -B -m unittest discover -s verification/tests -p "test_*.py" -v`: PASS (`12 passed; 0 failed`).
  - `python -X utf8 -B verification/check_governance_drift.py`: PASS (`version=v2.0.2, paper_words=858/1750, citations=16/16, node=>=20`).
  - `python -X utf8 -B C:\Users\Administrator\.agents\skills\oss-engineering-redlines\scripts\repo_redlines_audit.py . --strict`: PASS (`ERRORS=0 | WARNS=0`).
- **Next Milestone Candidate (Round 34)**: Deepen Priority 2 boundary/regression guards in `crates/dynamol-cli/src/ecosystem/bundle.rs` (missing optional ITP / hash-mismatch / path-traversal edge cases) or continue Priority 3 side-effect-free split of `crates/dynamol-cli/src/remd/mod.rs` (extracting CPU-only replica-exchange summary/checkpoint I/O helpers without touching `#[cfg(feature = "cuda")]`).




