use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn make_scratch_dir(tag: &str) -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let ws_root = manifest_dir
        .parent()
        .and_then(Path::parent)
        .unwrap_or(&manifest_dir);
    let dir = ws_root
        .join(".cache")
        .join("tmp")
        .join(format!("test_run_resume_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("itp")).expect("create itp dir");
    fs::create_dir_all(dir.join("outputs").join("nested")).expect("create nested outputs dir");
    dir
}

fn write_minimal_inputs(dir: &Path) -> (PathBuf, PathBuf) {
    let itp = "\
[ moleculetype ]
; name  nrexcl
DON     1

[ atoms ]
; nr  type  resnr  residue  atom  cgnr  charge  mass
  1   CA    1      DON      C1    1     0.000   12.011
  2   CA    1      DON      C2    1     0.000   12.011

[ bonds ]
; ai  aj  funct  b0     kb
  1   2   1      0.140  250000.0
";
    let top = "\
[ defaults ]
; nbfunc  comb-rule  gen-pairs  fudgeLJ  fudgeQQ
  1       2          yes        0.5      0.8333

[ atomtypes ]
; name  at.num  mass    charge  ptype  sigma  epsilon
  CA    6       12.011  0.000   A      0.340  0.360

#include \"itp/donor.itp\"

[ system ]
DynaMol v2.0.1 Run Resume Regression

[ molecules ]
DON  2
";
    let gro = "\
DynaMol v2.0.1 Run Resume Regression
    4
    1DON     C1    1   1.000   1.000   1.000  0.0100  0.0000  0.0000
    1DON     C2    2   1.140   1.000   1.000 -0.0100  0.0000  0.0000
    2DON     C1    3   1.800   1.800   1.800  0.0000  0.0100  0.0000
    2DON     C2    4   1.940   1.800   1.800  0.0000 -0.0100  0.0000
   3.00000   3.00000   3.00000
";
    fs::write(dir.join("itp").join("donor.itp"), itp).expect("write donor.itp");
    let top_path = dir.join("system.top");
    let gro_path = dir.join("frame.gro");
    fs::write(&top_path, top).expect("write system.top");
    fs::write(&gro_path, gro).expect("write frame.gro");
    (gro_path, top_path)
}

#[test]
fn top_out_in_nested_subdir_rewrites_relative_includes_and_stays_loadable() {
    let dir = make_scratch_dir("top_out_includes");
    let (gro_path, top_path) = write_minimal_inputs(&dir);
    let out_gro = dir.join("outputs").join("nested").join("final.gro");
    let out_top = dir.join("outputs").join("nested").join("final.top");

    let run = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args(["run", "--device", "cpu", "--gro"])
        .arg(&gro_path)
        .arg("--top")
        .arg(&top_path)
        .args(["--steps", "2", "--dt", "0.001", "--cutoff", "1.0", "--gro-out"])
        .arg(&out_gro)
        .arg("--top-out")
        .arg(&out_top)
        .output()
        .expect("execute dynamol run");
    assert!(
        run.status.success(),
        "dynamol run failed: stderr={}",
        String::from_utf8_lossy(&run.stderr)
    );

    let rewritten_top = fs::read_to_string(&out_top).expect("read rewritten top");
    assert!(
        rewritten_top.contains("#include \"../../itp/donor.itp\""),
        "expected rewritten relative include in --top-out, got:\n{rewritten_top}"
    );
    assert!(
        rewritten_top.contains("DON 2") || rewritten_top.contains("DON  2"),
        "expected [ molecules ] count preserved, got:\n{rewritten_top}"
    );

    let inspect = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args(["inspect", "--gro"])
        .arg(&out_gro)
        .arg("--top")
        .arg(&out_top)
        .output()
        .expect("execute dynamol inspect on rewritten top");
    assert!(
        inspect.status.success(),
        "dynamol inspect failed on rewritten --top-out: stderr={}",
        String::from_utf8_lossy(&inspect.stderr)
    );
    let inspect_json: serde_json::Value =
        serde_json::from_slice(&inspect.stdout).expect("parse inspect json");
    assert_eq!(inspect_json["atom_count"], 4);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn resume_from_checkpoint_without_gro_succeeds_and_advances_steps() {
    let dir = make_scratch_dir("groless_resume");
    let (gro_path, top_path) = write_minimal_inputs(&dir);
    let stage1_cpt = dir.join("outputs").join("stage1.cpt");
    let stage2_cpt = dir.join("outputs").join("stage2.cpt");
    let resumed_gro = dir.join("outputs").join("resumed.gro");

    let run = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args(["run", "--device", "cpu", "--gro"])
        .arg(&gro_path)
        .arg("--top")
        .arg(&top_path)
        .args([
            "--steps",
            "2",
            "--dt",
            "0.001",
            "--cutoff",
            "1.0",
            "--checkpoint-out",
        ])
        .arg(&stage1_cpt)
        .output()
        .expect("execute stage1 run");
    assert!(
        run.status.success(),
        "stage1 run failed: stderr={}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert!(stage1_cpt.is_file(), "stage1 checkpoint must be written");

    // Resume directly from checkpoint + topology WITHOUT passing --gro
    let resume = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args(["resume", "--device", "cpu", "--checkpoint-in"])
        .arg(&stage1_cpt)
        .arg("--top")
        .arg(&top_path)
        .args([
            "--steps",
            "2",
            "--dt",
            "0.001",
            "--cutoff",
            "1.0",
            "--gro-out",
        ])
        .arg(&resumed_gro)
        .arg("--checkpoint-out")
        .arg(&stage2_cpt)
        .output()
        .expect("execute gro-less resume");
    assert!(
        resume.status.success(),
        "gro-less resume failed: stderr={}",
        String::from_utf8_lossy(&resume.stderr)
    );
    assert!(resumed_gro.is_file(), "resumed gro must be written");
    assert!(stage2_cpt.is_file(), "stage2 checkpoint must be written");

    let inspect = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args(["inspect", "--gro"])
        .arg(&resumed_gro)
        .arg("--top")
        .arg(&top_path)
        .output()
        .expect("inspect resumed gro");
    assert!(
        inspect.status.success(),
        "inspect on resumed gro failed: stderr={}",
        String::from_utf8_lossy(&inspect.stderr)
    );
    let inspect_json: serde_json::Value =
        serde_json::from_slice(&inspect.stdout).expect("parse inspect json");
    assert_eq!(inspect_json["atom_count"], 4);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn run_without_gro_and_resume_without_checkpoint_fail_closed() {
    let dir = make_scratch_dir("fail_closed");
    let (_gro_path, top_path) = write_minimal_inputs(&dir);

    let run_no_gro = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args(["run", "--top"])
        .arg(&top_path)
        .args(["--steps", "1"])
        .output()
        .expect("run without --gro");
    assert!(!run_no_gro.status.success());
    assert!(
        String::from_utf8_lossy(&run_no_gro.stderr).contains("missing --gro"),
        "expected missing --gro diagnostic, got: {}",
        String::from_utf8_lossy(&run_no_gro.stderr)
    );

    let resume_no_cpt = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args(["resume", "--top"])
        .arg(&top_path)
        .args(["--steps", "1"])
        .output()
        .expect("resume without --checkpoint-in");
    assert!(!resume_no_cpt.status.success());
    assert!(
        String::from_utf8_lossy(&resume_no_cpt.stderr).contains("--checkpoint-in"),
        "expected --checkpoint-in diagnostic, got: {}",
        String::from_utf8_lossy(&resume_no_cpt.stderr)
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cpu_run_supports_temp_end_annealing_and_rejects_nonpositive_temp_end() {
    let dir = make_scratch_dir("cpu_temp_end");
    let (gro_path, top_path) = write_minimal_inputs(&dir);

    let bad = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args(["run", "--device", "cpu", "--gro"])
        .arg(&gro_path)
        .arg("--top")
        .arg(&top_path)
        .args([
            "--steps",
            "4",
            "--dt",
            "0.001",
            "--cutoff",
            "1.0",
            "--temp",
            "300",
            "--temp-end",
            "-5",
        ])
        .output()
        .expect("execute dynamol run with invalid --temp-end");
    assert!(!bad.status.success());
    assert!(
        String::from_utf8_lossy(&bad.stderr).contains("temp_end_k"),
        "expected temp_end_k diagnostic, got: {}",
        String::from_utf8_lossy(&bad.stderr)
    );

    let ok_ramp = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args(["run", "--device", "cpu", "--gro"])
        .arg(&gro_path)
        .arg("--top")
        .arg(&top_path)
        .args([
            "--steps",
            "200",
            "--stride",
            "20",
            "--dt",
            "0.001",
            "--cutoff",
            "1.0",
            "--temp",
            "100",
            "--temp-end",
            "800",
            "--tau-t",
            "0.005",
            "--seed",
            "42",
        ])
        .output()
        .expect("execute dynamol run with valid CPU --temp-end");
    assert!(
        ok_ramp.status.success(),
        "CPU --temp-end run failed: stderr={}",
        String::from_utf8_lossy(&ok_ramp.stderr)
    );
    let out_json: serde_json::Value =
        serde_json::from_slice(&ok_ramp.stdout).expect("parse cpu annealing json");
    let traj = out_json["trajectory"]
        .as_array()
        .expect("trajectory array");
    let tail_start = traj.len().saturating_sub(4);
    let tail_t: f64 = traj[tail_start..]
        .iter()
        .map(|r| r["temperature_k"].as_f64().unwrap_or(0.0))
        .sum::<f64>()
        / ((traj.len() - tail_start) as f64);
    assert!(
        tail_t > 300.0,
        "expected CPU linear annealing 100 K -> 800 K to raise late-window temperature > 300 K, got {tail_t:.1} K"
    );

    let _ = fs::remove_dir_all(&dir);
}
