use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new(tag: &str) -> Self {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let ws_root = manifest_dir
            .parent()
            .and_then(Path::parent)
            .unwrap_or(&manifest_dir);
        let dir = ws_root
            .join(".cache")
            .join("tmp")
            .join(format!("test_remd_cli_{tag}_{}", std::process::id()));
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

fn write_minimal_lj_inputs(dir: &Path) -> (PathBuf, PathBuf) {
    let top = "\
[ defaults ]
; nbfunc  comb-rule  gen-pairs  fudgeLJ  fudgeQQ
  1       2          yes        0.5      0.8333

[ atomtypes ]
; name  mass    charge  ptype  sigma     epsilon
  ar    39.948  0.000   A      0.3405    0.9960

[ moleculetype ]
SOL  1

[ atoms ]
; nr type resnr res atom cgnr charge mass
  1  ar   1     SOL AR1  1    0.0    39.948

[ moleculetype ]
AR   1

[ atoms ]
; nr type resnr res atom cgnr charge mass
  1  ar   1     AR  AR1  1    0.0    39.948

[ system ]
Minimal REMD Fluid

[ molecules ]
SOL  1
AR   5
";

    let gro = "\
Minimal REMD Fluid
    6
    1SOL    AR1    1   0.500   0.500   0.500
    2AR     AR1    2   1.100   0.500   0.500
    3AR     AR1    3   1.700   0.500   0.500
    4AR     AR1    4   0.500   1.100   0.500
    5AR     AR1    5   1.100   1.100   0.500
    6AR     AR1    6   1.700   1.100   0.500
   2.40000   2.40000   2.40000
";

    let top_path = dir.join("sys.top");
    let gro_path = dir.join("sys.gro");
    fs::write(&top_path, top).expect("write sys.top");
    fs::write(&gro_path, gro).expect("write sys.gro");
    (gro_path, top_path)
}

#[test]
fn remd_tremd_cpu_emits_artifacts_and_resumes_from_checkpoint() {
    let scratch = ScratchDir::new("tremd");
    let (gro_path, top_path) = write_minimal_lj_inputs(scratch.path());

    let out_dir = scratch.path().join("nested/remd_out");
    let json_out = scratch.path().join("nested/remd_out/summary.json");
    let ckpt_out = scratch.path().join("nested/remd_out/remd.ckpt");
    let telem_out = scratch.path().join("nested/remd_out/telemetry.jsonl");
    let xvg_dir = scratch.path().join("nested/remd_out/xvg");
    let scene_out = scratch.path().join("nested/remd_out/scene.json");

    let out1 = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args([
            "remd",
            "--mode",
            "tremd",
            "--gro",
            gro_path.to_str().unwrap(),
            "--top",
            top_path.to_str().unwrap(),
            "--temps",
            "280,320,360",
            "--steps",
            "6",
            "--exchange-every",
            "2",
            "--dt",
            "0.001",
            "--cutoff",
            "0.9",
            "--no-spme",
            "--device",
            "cpu",
            "--seed",
            "42",
            "--out-dir",
            out_dir.to_str().unwrap(),
            "--json-out",
            json_out.to_str().unwrap(),
            "--checkpoint-out",
            ckpt_out.to_str().unwrap(),
            "--telemetry-jsonl",
            telem_out.to_str().unwrap(),
            "--xvg-out",
            xvg_dir.to_str().unwrap(),
            "--molnova-scene",
            scene_out.to_str().unwrap(),
        ])
        .output()
        .expect("run dynamol remd tremd");
    assert!(
        out1.status.success(),
        "dynamol remd tremd failed: {}",
        String::from_utf8_lossy(&out1.stderr)
    );

    let summary1: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&json_out).unwrap()).expect("parse summary1");
    assert_eq!(summary1["mode"], "tremd");
    assert_eq!(summary1["device"], "cpu");
    assert_eq!(summary1["n_replicas"], 3);
    assert_eq!(summary1["total_steps_per_replica"], 6);
    assert_eq!(summary1["cumulative_steps_per_replica"], 6);
    assert_eq!(summary1["n_rounds"], 3);
    assert!(ckpt_out.exists());
    assert!(telem_out.exists());
    assert!(xvg_dir.join("remd_state_potential.xvg").exists());
    assert!(scene_out.exists());

    // Resume from checkpoint for 4 more steps
    let json_out2 = scratch.path().join("nested/remd_resume/summary2.json");
    let out2 = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args([
            "remd",
            "--mode",
            "tremd",
            "--gro",
            gro_path.to_str().unwrap(),
            "--top",
            top_path.to_str().unwrap(),
            "--temps",
            "280,320,360",
            "--steps",
            "4",
            "--exchange-every",
            "2",
            "--dt",
            "0.001",
            "--cutoff",
            "0.9",
            "--no-spme",
            "--device",
            "cpu",
            "--seed",
            "42",
            "--checkpoint-in",
            ckpt_out.to_str().unwrap(),
            "--json-out",
            json_out2.to_str().unwrap(),
        ])
        .output()
        .expect("resume dynamol remd tremd");
    assert!(
        out2.status.success(),
        "dynamol remd resume failed: {}",
        String::from_utf8_lossy(&out2.stderr)
    );
    let summary2: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&json_out2).unwrap()).expect("parse summary2");
    assert_eq!(summary2["total_steps_per_replica"], 4);
    assert_eq!(summary2["cumulative_steps_per_replica"], 10);
}

#[test]
fn remd_hrex_cpu_exports_unk_json_consumable_by_mbar() {
    let scratch = ScratchDir::new("hrex_mbar");
    let (gro_path, top_path) = write_minimal_lj_inputs(scratch.path());

    let unk_json = scratch.path().join("nested/hrex/u_nk.json");
    let unk_csv = scratch.path().join("nested/hrex/u_nk.csv");
    let hrex_out = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args([
            "remd",
            "--mode",
            "hrex",
            "--gro",
            gro_path.to_str().unwrap(),
            "--top",
            top_path.to_str().unwrap(),
            "--lambdas",
            "0.0,0.5,1.0",
            "--alchemical-resname",
            "SOL",
            "--vdw-only",
            "--steps",
            "10",
            "--exchange-every",
            "2",
            "--dt",
            "0.001",
            "--cutoff",
            "0.9",
            "--no-spme",
            "--device",
            "cpu",
            "--seed",
            "99",
            "--unk-out",
            unk_json.to_str().unwrap(),
            "--csv-out",
            unk_csv.to_str().unwrap(),
        ])
        .output()
        .expect("run dynamol remd hrex");
    assert!(
        hrex_out.status.success(),
        "dynamol remd hrex failed: {}",
        String::from_utf8_lossy(&hrex_out.stderr)
    );
    assert!(unk_json.exists());
    assert!(unk_csv.exists());

    // Pipe HREX u_nk.json directly into `dynamol mbar`
    let mbar_out = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args([
            "mbar",
            "--inputs",
            unk_json.to_str().unwrap(),
            "--method",
            "mbar",
            "--boot",
            "0",
        ])
        .output()
        .expect("run dynamol mbar on hrex u_nk.json");
    assert!(
        mbar_out.status.success(),
        "dynamol mbar on hrex u_nk.json failed: {}",
        String::from_utf8_lossy(&mbar_out.stderr)
    );
    let mbar_val: serde_json::Value =
        serde_json::from_slice(&mbar_out.stdout).expect("parse mbar json");
    assert_eq!(mbar_val["converged"], true);
    assert_eq!(mbar_val["n_states"], 3);
    assert!(mbar_val["total_dg_kj_mol"].as_f64().is_some_and(f64::is_finite));
}

#[test]
fn remd_cli_rejects_invalid_parameters_fail_closed() {
    let scratch = ScratchDir::new("invalid");
    let (gro_path, top_path) = write_minimal_lj_inputs(scratch.path());

    let bad_cases: &[(&[&str], &str)] = &[
        (&["--mode", "tremd", "--temps", "300,320", "--exchange-every", "0"], "--exchange-every"),
        (&["--mode", "tremd", "--temps", "300,320", "--steps", "0"], "--steps"),
        (&["--mode", "tremd", "--temps", "300,320", "--nstcouple", "0"], "--nstcouple"),
        (&["--mode", "tremd", "--temps", "300,320", "--dt", "0"], "--dt"),
        (&["--mode", "tremd", "--temps", "300,320", "--tau-t", "-0.1"], "--tau-t"),
        (&["--mode", "tremd", "--temps", "300,320", "--cutoff", "0"], "--cutoff"),
        (&["--mode", "tremd", "--temps", "300,320", "--sc-alpha", "-0.5"], "--sc-alpha"),
        (&["--mode", "tremd", "--temps", "300,320", "--sc-sigma", "0"], "--sc-sigma"),
        (&["--mode", "tremd", "--temps", "300,320", "--sc-power", "3"], "--sc-power"),
        (&["--mode", "tremd", "--temps", "300"], "at least 2"),
        (&["--mode", "tremd", "--temps", "-10,300"], "--temps"),
        (&["--mode", "hrex", "--lambdas", "0.0,1.5", "--alchemical-resname", "SOL"], "--lambdas"),
        (&["--mode", "rest2", "--temps", "300,450"], "--solute-group"),
        (&["--mode", "rest2", "--temps", "300,450", "--solute-group", "NO_SUCH"], "matched 0 atoms"),
        (&["--mode", "reus", "--umbrella-group", "SOL"], "--umbrella-centers"),
        (&["--mode", "reus", "--umbrella-centers", "0.45,0.55", "--umbrella-k", "-10"], "--umbrella-k"),
        (&["--mode", "reus", "--umbrella-centers", "0.45,0.55", "--umbrella-group", "NO_SUCH"], "matched 0 atoms"),
        (&["--mode", "reus", "--umbrella-centers", "0.45,0.55", "--umbrella-ref", "NO_SUCH"], "matched 0 atoms"),
        (&["--mode", "bogus", "--temps", "300,320"], "unknown --mode"),
    ];

    for (extra, needle) in bad_cases {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_dynamol"));
        cmd.args([
            "remd",
            "--gro",
            gro_path.to_str().unwrap(),
            "--top",
            top_path.to_str().unwrap(),
            "--device",
            "cpu",
        ]);
        cmd.args(*extra);
        let out = cmd.output().expect("run invalid dynamol remd");
        assert!(
            !out.status.success(),
            "expected failure for args {extra:?}, got stdout={}",
            String::from_utf8_lossy(&out.stdout)
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.to_ascii_lowercase().contains(needle),
            "expected stderr to mention '{needle}' for {extra:?}, got: {stderr}"
        );
    }
}

#[test]
fn remd_rest2_cpu_scales_solute_and_emits_summary() {
    let scratch = ScratchDir::new("rest2");
    let (gro_path, top_path) = write_minimal_lj_inputs(scratch.path());
    let json_out = scratch.path().join("nested/rest2/summary.json");

    let out = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args([
            "remd",
            "--mode",
            "rest2",
            "--gro",
            gro_path.to_str().unwrap(),
            "--top",
            top_path.to_str().unwrap(),
            "--temps",
            "300,450,600",
            "--solute-group",
            "SOL",
            "--steps",
            "8",
            "--exchange-every",
            "2",
            "--dt",
            "0.001",
            "--cutoff",
            "0.9",
            "--no-spme",
            "--device",
            "cpu",
            "--seed",
            "77",
            "--json-out",
            json_out.to_str().unwrap(),
        ])
        .output()
        .expect("run dynamol remd rest2");
    assert!(
        out.status.success(),
        "dynamol remd rest2 failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(json_out.is_file());
    let summary: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&json_out).unwrap()).expect("parse rest2 json");
    assert_eq!(summary["mode"], "rest2");
    assert_eq!(summary["device"], "cpu");
    assert_eq!(summary["n_replicas"], 3);
    assert_eq!(summary["completed_rounds"], 4);
    assert_eq!(summary["total_steps_per_replica"], 8);
}

#[test]
fn remd_reus_cpu_exports_windows_json_consumable_by_wham() {
    let scratch = ScratchDir::new("reus_wham");
    let (gro_path, top_path) = write_minimal_lj_inputs(scratch.path());
    let reus_dir = scratch.path().join("nested/reus");
    let json_out = reus_dir.join("summary.json");

    let reus_out = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args([
            "remd",
            "--mode",
            "reus",
            "--gro",
            gro_path.to_str().unwrap(),
            "--top",
            top_path.to_str().unwrap(),
            "--umbrella-centers",
            "0.45,0.50,0.55",
            "--umbrella-k",
            "500",
            "--umbrella-group",
            "SOL",
            "--steps",
            "20",
            "--exchange-every",
            "2",
            "--dt",
            "0.001",
            "--cutoff",
            "0.9",
            "--no-spme",
            "--device",
            "cpu",
            "--seed",
            "123",
            "--out-dir",
            reus_dir.to_str().unwrap(),
            "--json-out",
            json_out.to_str().unwrap(),
        ])
        .output()
        .expect("run dynamol remd reus");
    assert!(
        reus_out.status.success(),
        "dynamol remd reus failed: {}",
        String::from_utf8_lossy(&reus_out.stderr)
    );

    let windows_json = reus_dir.join("windows.json");
    assert!(windows_json.is_file(), "REUS must emit windows.json");
    for s in 0..3 {
        assert!(
            reus_dir.join(format!("pmf_win_{s:02}.csv")).is_file(),
            "missing pmf_win_{s:02}.csv"
        );
    }

    // Pipe REUS windows.json directly into `dynamol wham`
    let pmf_csv = scratch.path().join("nested/wham/pmf.csv");
    let wham_out = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args([
            "wham",
            "--inputs",
            windows_json.to_str().unwrap(),
            "--bins",
            "6",
            "--boot",
            "0",
            "--out",
            pmf_csv.to_str().unwrap(),
        ])
        .output()
        .expect("run dynamol wham on reus windows.json");
    assert!(
        wham_out.status.success(),
        "dynamol wham on reus windows.json failed: {}",
        String::from_utf8_lossy(&wham_out.stderr)
    );
    let wham_val: serde_json::Value =
        serde_json::from_slice(&wham_out.stdout).expect("parse wham json");
    assert_eq!(wham_val["converged"], true);
    assert_eq!(wham_val["num_windows"], 3);
    assert!(pmf_csv.is_file(), "WHAM must emit pmf.csv");
}
