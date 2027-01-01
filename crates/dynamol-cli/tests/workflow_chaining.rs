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
        .join(format!("test_workflow_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("inputs").join("ff").join("params")).expect("create ff/params");
    fs::create_dir_all(dir.join("shared")).expect("create shared dir");
    dir
}

fn write_workflow_fixture(dir: &Path) -> PathBuf {
    let donor_itp = "\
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
    let ff_itp = "\
[ atomtypes ]
; name  at.num  mass    charge  ptype  sigma  epsilon
  CA    6       12.011  0.000   A      0.340  0.360

#include \"params/donor.itp\"
";
    let acc_itp = "\
[ moleculetype ]
; name  nrexcl
ACC     1

[ atoms ]
; nr  type  resnr  residue  atom  cgnr  charge  mass
  1   CA    1      ACC      A1    1     0.000   12.011
  2   CA    1      ACC      A2    1     0.000   12.011

[ bonds ]
; ai  aj  funct  b0     kb
  1   2   1      0.140  250000.0
";
    let top = "\
[ defaults ]
; nbfunc  comb-rule  gen-pairs  fudgeLJ  fudgeQQ
  1       2          yes        0.5      0.8333

#include \"ff/forcefield.itp\"
#include \"../shared/acceptor.itp\"

[ system ]
DynaMol Workflow Chaining Regression

[ molecules ]
DON  1
ACC  1
";
    let gro = "\
DynaMol Workflow Chaining Regression
    4
    1DON     C1    1   1.000   1.000   1.000  0.0100  0.0000  0.0000
    1DON     C2    2   1.140   1.000   1.000 -0.0100  0.0000  0.0000
    2ACC     A1    3   1.800   1.800   1.800  0.0000  0.0100  0.0000
    2ACC     A2    4   1.940   1.800   1.800  0.0000 -0.0100  0.0000
   3.00000   3.00000   3.00000
";
    let inputs = dir.join("inputs");
    fs::write(inputs.join("ff").join("params").join("donor.itp"), donor_itp)
        .expect("write nested donor.itp");
    fs::write(inputs.join("ff").join("forcefield.itp"), ff_itp).expect("write forcefield.itp");
    fs::write(dir.join("shared").join("acceptor.itp"), acc_itp).expect("write shared acceptor.itp");
    fs::write(inputs.join("system.top"), top).expect("write system.top");
    fs::write(inputs.join("frame.gro"), gro).expect("write frame.gro");

    let plan = serde_json::json!({
        "name": "workflow_chaining_regression",
        "gro": "inputs/frame.gro",
        "top": "inputs/system.top",
        "work_dir": "work_run",
        "device": "cpu",
        "cutoff": 1.0,
        "stages": [
            {
                "name": "em",
                "kind": "minimize",
                "steps": 4
            },
            {
                "name": "nvt",
                "kind": "nvt",
                "steps": 4,
                "dt_ps": 0.001,
                "temp_k": 300.0
            }
        ]
    });
    let plan_path = dir.join("plan.json");
    fs::write(
        &plan_path,
        serde_json::to_string_pretty(&plan).expect("serialize plan"),
    )
    .expect("write plan.json");
    plan_path
}

#[test]
fn workflow_chaining_preserves_nested_and_parent_includes_and_resumes_cleanly() {
    let dir = make_scratch_dir("chaining_resume");
    let plan_path = write_workflow_fixture(&dir);
    let final_gro = dir.join("export").join("deep").join("final.gro");
    let final_top = dir.join("export").join("deep").join("final.top");

    let run1 = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args(["workflow"])
        .arg(&plan_path)
        .args(["--device", "cpu", "--final-gro-out"])
        .arg(&final_gro)
        .arg("--final-top-out")
        .arg(&final_top)
        .output()
        .expect("execute dynamol workflow");
    assert!(
        run1.status.success(),
        "dynamol workflow run1 failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&run1.stdout),
        String::from_utf8_lossy(&run1.stderr)
    );
    assert!(final_gro.is_file(), "final.gro should exist");
    assert!(final_top.is_file(), "final.top should exist");

    let inspect1 = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args(["inspect", "--gro"])
        .arg(&final_gro)
        .arg("--top")
        .arg(&final_top)
        .output()
        .expect("execute dynamol inspect on workflow final outputs");
    assert!(
        inspect1.status.success(),
        "dynamol inspect failed on workflow --final-top-out: stderr={}",
        String::from_utf8_lossy(&inspect1.stderr)
    );
    let inspect1_json: serde_json::Value =
        serde_json::from_slice(&inspect1.stdout).expect("parse inspect1 json");
    assert_eq!(inspect1_json["atom_count"], 4);

    let report1_raw = fs::read_to_string(dir.join("work_run").join("workflow_report.json"))
        .expect("read workflow_report.json after run1");
    let report1: serde_json::Value =
        serde_json::from_str(&report1_raw).expect("parse workflow_report.json run1");
    let stages1 = report1["stages"].as_array().expect("stages array run1");
    assert_eq!(stages1.len(), 2);
    assert_eq!(stages1[0]["skipped_resumed"], false);
    assert_eq!(stages1[1]["skipped_resumed"], false);

    // Re-run with --resume and verify both stages skip idempotently while final outputs stay valid.
    let run2 = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args(["workflow"])
        .arg(&plan_path)
        .args(["--resume", "--device", "cpu", "--final-gro-out"])
        .arg(&final_gro)
        .arg("--final-top-out")
        .arg(&final_top)
        .output()
        .expect("execute dynamol workflow --resume");
    assert!(
        run2.status.success(),
        "dynamol workflow --resume failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&run2.stdout),
        String::from_utf8_lossy(&run2.stderr)
    );
    let report2_raw = fs::read_to_string(dir.join("work_run").join("workflow_report.json"))
        .expect("read workflow_report.json after run2");
    let report2: serde_json::Value =
        serde_json::from_str(&report2_raw).expect("parse workflow_report.json run2");
    let stages2 = report2["stages"].as_array().expect("stages array run2");
    assert_eq!(stages2.len(), 2);
    assert_eq!(stages2[0]["skipped_resumed"], true);
    assert_eq!(stages2[1]["skipped_resumed"], true);

    let inspect2 = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args(["inspect", "--gro"])
        .arg(&final_gro)
        .arg("--top")
        .arg(&final_top)
        .output()
        .expect("execute dynamol inspect after resume");
    assert!(
        inspect2.status.success(),
        "dynamol inspect failed after --resume: stderr={}",
        String::from_utf8_lossy(&inspect2.stderr)
    );
    let inspect2_json: serde_json::Value =
        serde_json::from_slice(&inspect2.stdout).expect("parse inspect2 json");
    assert_eq!(inspect2_json["atom_count"], 4);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn workflow_evaporation_stage_updates_topology_and_partial_resumes_next_stage_cleanly() {
    let dir = make_scratch_dir("evap_partial_resume");
    let donor_itp = "\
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
    let sol_itp = "\
[ moleculetype ]
; name  nrexcl
SOL     1

[ atoms ]
; nr  type  resnr  residue  atom  cgnr  charge  mass
  1   CA    1      SOL      S1    1     0.000   12.011
  2   CA    1      SOL      S2    1     0.000   12.011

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

#include \"ff/params/donor.itp\"
#include \"../shared/sol.itp\"

[ system ]
DynaMol Workflow Evaporation Resume Regression

[ molecules ]
DON  1
SOL  1
";
    let gro = "\
DynaMol Workflow Evaporation Resume Regression
    4
    1DON     C1    1   1.000   1.000   1.000  0.0100  0.0000  0.0000
    1DON     C2    2   1.140   1.000   1.000 -0.0100  0.0000  0.0000
    2SOL     S1    3   1.500   1.500   2.600  0.0000  0.0000  0.0100
    2SOL     S2    4   1.640   1.500   2.600  0.0000  0.0000  0.0100
   3.00000   3.00000   4.00000
";
    let inputs = dir.join("inputs");
    fs::write(inputs.join("ff").join("params").join("donor.itp"), donor_itp)
        .expect("write donor.itp");
    fs::write(dir.join("shared").join("sol.itp"), sol_itp).expect("write sol.itp");
    fs::write(inputs.join("system.top"), top).expect("write system.top");
    fs::write(inputs.join("frame.gro"), gro).expect("write frame.gro");

    let plan = serde_json::json!({
        "name": "workflow_evap_resume_regression",
        "gro": "inputs/frame.gro",
        "top": "inputs/system.top",
        "work_dir": "work_evap",
        "device": "cpu",
        "cutoff": 1.0,
        "stages": [
            {
                "name": "evap",
                "kind": "evaporation",
                "steps": 4,
                "dt_ps": 0.001,
                "temp_k": 300.0,
                "evap_z": 2.2,
                "evap_every": 1,
                "evap_template": "SOL"
            },
            {
                "name": "nvt",
                "kind": "nvt",
                "steps": 4,
                "dt_ps": 0.001,
                "temp_k": 300.0
            }
        ]
    });
    let plan_path = dir.join("plan_evap.json");
    fs::write(
        &plan_path,
        serde_json::to_string_pretty(&plan).expect("serialize plan_evap"),
    )
    .expect("write plan_evap.json");

    let final_gro = dir.join("export").join("evap").join("final.gro");
    let final_top = dir.join("export").join("evap").join("final.top");

    let run1 = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args(["workflow"])
        .arg(&plan_path)
        .args(["--device", "cpu", "--final-gro-out"])
        .arg(&final_gro)
        .arg("--final-top-out")
        .arg(&final_top)
        .output()
        .expect("execute dynamol workflow evap run1");
    assert!(
        run1.status.success(),
        "workflow evap run1 failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&run1.stdout),
        String::from_utf8_lossy(&run1.stderr)
    );

    let report1_raw = fs::read_to_string(dir.join("work_evap").join("workflow_report.json"))
        .expect("read workflow_report.json run1");
    let report1: serde_json::Value =
        serde_json::from_str(&report1_raw).expect("parse workflow_report.json run1");
    let stages1 = report1["stages"].as_array().expect("stages array run1");
    assert_eq!(stages1.len(), 2);
    assert_eq!(stages1[0]["evaporation_events"], 1);
    assert_eq!(stages1[0]["atoms_initial"], 4);
    assert_eq!(stages1[0]["atoms_final"], 2);
    assert_eq!(stages1[1]["atoms_initial"], 2);
    assert_eq!(stages1[1]["atoms_final"], 2);

    let inspect1 = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args(["inspect", "--gro"])
        .arg(&final_gro)
        .arg("--top")
        .arg(&final_top)
        .output()
        .expect("inspect final evap outputs");
    assert!(
        inspect1.status.success(),
        "dynamol inspect failed after evap workflow: stderr={}",
        String::from_utf8_lossy(&inspect1.stderr)
    );
    let inspect1_json: serde_json::Value =
        serde_json::from_slice(&inspect1.stdout).expect("parse inspect1 json");
    assert_eq!(inspect1_json["atom_count"], 2);

    // Simulate interruption before stage 1 finishes: remove stage_01_nvt.done.json and resume.
    fs::remove_file(dir.join("work_evap").join("stage_01_nvt.done.json"))
        .expect("remove stage_01_nvt.done.json");
    let run2 = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args(["workflow"])
        .arg(&plan_path)
        .args(["--resume", "--device", "cpu", "--final-gro-out"])
        .arg(&final_gro)
        .arg("--final-top-out")
        .arg(&final_top)
        .output()
        .expect("execute dynamol workflow evap partial resume");
    assert!(
        run2.status.success(),
        "workflow evap partial resume failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&run2.stdout),
        String::from_utf8_lossy(&run2.stderr)
    );

    let report2_raw = fs::read_to_string(dir.join("work_evap").join("workflow_report.json"))
        .expect("read workflow_report.json run2");
    let report2: serde_json::Value =
        serde_json::from_str(&report2_raw).expect("parse workflow_report.json run2");
    let stages2 = report2["stages"].as_array().expect("stages array run2");
    assert_eq!(stages2.len(), 2);
    assert_eq!(stages2[0]["skipped_resumed"], true);
    assert_eq!(stages2[0]["evaporation_events"], 1);
    assert_eq!(stages2[1]["skipped_resumed"], false);
    assert_eq!(stages2[1]["atoms_initial"], 2);
    assert_eq!(stages2[1]["atoms_final"], 2);

    let inspect2 = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args(["inspect", "--gro"])
        .arg(&final_gro)
        .arg("--top")
        .arg(&final_top)
        .output()
        .expect("inspect final evap outputs after partial resume");
    assert!(
        inspect2.status.success(),
        "dynamol inspect failed after evap partial resume: stderr={}",
        String::from_utf8_lossy(&inspect2.stderr)
    );
    let inspect2_json: serde_json::Value =
        serde_json::from_slice(&inspect2.stdout).expect("parse inspect2 json");
    assert_eq!(inspect2_json["atom_count"], 2);

    let _ = fs::remove_dir_all(&dir);
}
