use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new(tag: &str) -> Self {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "dynamol_onboarding_cli_{}_{}_{}",
            tag,
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create scratch dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn doctor_json_self_test_passes_and_rejects_unknown_flags() {
    let out = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .env("DYNAMOL_VARIANT", "cpu")
        .args(["doctor", "--json"])
        .output()
        .expect("run dynamol doctor --json");
    assert!(
        out.status.success(),
        "dynamol doctor --json failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let report: serde_json::Value =
        serde_json::from_slice(&out.stdout).expect("parse doctor JSON");
    assert_eq!(report["status"], "PASS");
    assert_eq!(report["auto_selected_device"], "cpu");
    assert_eq!(report["checks"]["spme_md_and_checkpoint"], "PASS");
    assert_eq!(report["checks"]["streaming_analyze_csv"], "PASS");
    let max_df = report["checks"]["dual_oracle_lj_f64_max_force_diff"]
        .as_f64()
        .expect("dual_oracle_lj_f64_max_force_diff");
    assert!(max_df <= 1e-12, "unexpected max_df: {max_df}");

    let bad = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args(["doctor", "--bogus-flag"])
        .output()
        .expect("run dynamol doctor --bogus-flag");
    assert!(!bad.status.success(), "unknown doctor flag must fail closed");
    let stderr = String::from_utf8_lossy(&bad.stderr);
    assert!(
        stderr.contains("unknown flag for `dynamol doctor`"),
        "unexpected stderr: {stderr}"
    );
}

#[test]
fn init_quickstart_creates_valid_workspace_enforces_nonempty_guard_and_fails_cleanly() {
    let scratch = ScratchDir::new("init");
    let ws = scratch.path().join("my_quickstart");

    // Invalid --kit must fail closed without creating the target directory.
    let bad_dir = scratch.path().join("should_not_exist");
    let bad_kit = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args(["init", bad_dir.to_str().unwrap(), "--kit", "nonexistent"])
        .output()
        .expect("run dynamol init --kit nonexistent");
    assert!(!bad_kit.status.success(), "unknown --kit must fail closed");
    assert!(
        !bad_dir.exists(),
        "failed `dynamol init --kit nonexistent` must not create target directory"
    );
    let stderr = String::from_utf8_lossy(&bad_kit.stderr);
    assert!(stderr.contains("unknown --kit"), "unexpected stderr: {stderr}");

    // Valid quickstart init creates all expected starter files.
    let init_out = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args(["init", ws.to_str().unwrap()])
        .output()
        .expect("run dynamol init");
    assert!(
        init_out.status.success(),
        "dynamol init failed: {}",
        String::from_utf8_lossy(&init_out.stderr)
    );
    for fname in [
        "frame.gro",
        "system.top",
        "md.mdp",
        "workflow.json",
        "RUN_ME_FIRST.md",
    ] {
        assert!(ws.join(fname).is_file(), "missing generated file: {fname}");
    }

    // Generated quickstart inputs must pass `dynamol inspect`.
    let inspect_out = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args([
            "inspect",
            "--gro",
            ws.join("frame.gro").to_str().unwrap(),
            "--top",
            ws.join("system.top").to_str().unwrap(),
        ])
        .output()
        .expect("run dynamol inspect on quickstart");
    assert!(
        inspect_out.status.success(),
        "dynamol inspect failed on quickstart: {}",
        String::from_utf8_lossy(&inspect_out.stderr)
    );

    // Re-running init on a non-empty directory must fail without --force and succeed with --force.
    let second = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args(["init", ws.to_str().unwrap()])
        .output()
        .expect("re-run dynamol init without --force");
    assert!(!second.status.success(), "non-empty dir must require --force");
    assert!(
        String::from_utf8_lossy(&second.stderr).contains("--force"),
        "expected --force hint in stderr"
    );

    let forced = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args(["init", ws.to_str().unwrap(), "--force"])
        .output()
        .expect("re-run dynamol init with --force");
    assert!(
        forced.status.success(),
        "dynamol init --force failed: {}",
        String::from_utf8_lossy(&forced.stderr)
    );
}

#[test]
fn demo_cpu_runs_end_to_end_and_rejects_invalid_device_without_side_effects() {
    let scratch = ScratchDir::new("demo");

    // Invalid --device must fail closed before creating --out-dir.
    let bad_dir = scratch.path().join("bad_demo_out");
    let bad = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args([
            "demo",
            "--out-dir",
            bad_dir.to_str().unwrap(),
            "--device",
            "bogus",
        ])
        .output()
        .expect("run dynamol demo --device bogus");
    assert!(!bad.status.success(), "invalid --device must fail closed");
    assert!(
        !bad_dir.exists(),
        "failed `dynamol demo --device bogus` must not create --out-dir"
    );
    let stderr = String::from_utf8_lossy(&bad.stderr);
    assert!(
        stderr.contains("unknown --device"),
        "unexpected stderr: {stderr}"
    );

    // End-to-end CPU demo must emit trajectory, final gro, checkpoint, xvg, and CSV tables.
    let out_dir = scratch.path().join("nested/demo_out");
    let demo = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args([
            "demo",
            "--out-dir",
            out_dir.to_str().unwrap(),
            "--device",
            "cpu",
        ])
        .output()
        .expect("run dynamol demo --device cpu");
    assert!(
        demo.status.success(),
        "dynamol demo --device cpu failed: {}",
        String::from_utf8_lossy(&demo.stderr)
    );
    assert!(out_dir.join("demo_traj.xtc").is_file());
    assert!(out_dir.join("final_300k.gro").is_file());
    assert!(out_dir.join("restart.cpt").is_file());
    assert!(out_dir.join("csv").join("rho_z.csv").is_file());
    assert!(out_dir.join("xvg").is_dir());
}
