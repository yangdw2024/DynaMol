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

#[test]
fn workflow_annealing_segments_cap_steps_and_export_telemetry_xvg_molnova_across_resume() {
    let dir = make_scratch_dir("annealing_exports_resume");
    let _ = write_workflow_fixture(&dir);

    let plan = serde_json::json!({
        "name": "workflow_annealing_exports_regression",
        "gro": "inputs/frame.gro",
        "top": "inputs/system.top",
        "work_dir": "work_anneal",
        "device": "cpu",
        "cutoff_nm": 1.0,
        "stages": [
            {
                "name": "anneal",
                "kind": "annealing",
                "dt_ps": 0.001,
                "segments": [
                    { "temp_start_k": 300.0, "temp_end_k": 400.0, "steps": 10 },
                    { "temp_start_k": 400.0, "temp_end_k": 300.0, "steps": 10 }
                ]
            }
        ]
    });
    let plan_path = dir.join("plan_anneal.json");
    fs::write(
        &plan_path,
        serde_json::to_string_pretty(&plan).expect("serialize plan_anneal"),
    )
    .expect("write plan_anneal.json");

    let telemetry_path = dir.join("out").join("telemetry.jsonl");
    let xvg_run1 = dir.join("out").join("xvg_run1");
    let scene_run1 = dir.join("out").join("scene_run1.json");
    let final_gro = dir.join("out").join("final.gro");
    let final_top = dir.join("out").join("final.top");

    let run1 = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args(["workflow"])
        .arg(&plan_path)
        .args([
            "--device",
            "cpu",
            "--max-stage-steps",
            "3",
            "--stride",
            "1",
            "--telemetry-jsonl",
        ])
        .arg(&telemetry_path)
        .arg("--xvg-out")
        .arg(&xvg_run1)
        .arg("--molnova-scene")
        .arg(&scene_run1)
        .arg("--final-gro-out")
        .arg(&final_gro)
        .arg("--final-top-out")
        .arg(&final_top)
        .output()
        .expect("execute dynamol workflow annealing run1");
    assert!(
        run1.status.success(),
        "workflow annealing run1 failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&run1.stdout),
        String::from_utf8_lossy(&run1.stderr)
    );

    let report1: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(dir.join("work_anneal").join("workflow_report.json"))
            .expect("read workflow_report.json run1"),
    )
    .expect("parse workflow_report.json run1");
    let stages1 = report1["stages"].as_array().expect("stages array run1");
    assert_eq!(stages1.len(), 1);
    assert_eq!(stages1[0]["name"], "anneal");
    assert_eq!(stages1[0]["kind"], "annealing");
    assert_eq!(stages1[0]["skipped_resumed"], false);
    assert_eq!(
        stages1[0]["steps"], 6,
        "each 10-step annealing segment should be capped to 3 steps (3 + 3 = 6)"
    );

    let work_dir = dir.join("work_anneal");
    assert!(work_dir.join("stage_00_anneal_seg0.cpt").is_file());
    assert!(
        work_dir
            .join("stage_00_anneal_seg0.dmtj.thermo.json")
            .is_file()
    );
    assert!(work_dir.join("stage_00_anneal.dmtj.thermo.json").is_file());

    // Validate telemetry.jsonl frames across both segments.
    let telemetry_raw = fs::read_to_string(&telemetry_path).expect("read telemetry.jsonl");
    let telemetry_lines: Vec<serde_json::Value> = telemetry_raw
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("parse telemetry JSONL line"))
        .collect();
    assert!(
        telemetry_lines.len() >= 2,
        "expected >= 2 telemetry JSONL lines across 2 annealing segments, got {}",
        telemetry_lines.len()
    );
    for entry in &telemetry_lines {
        assert_eq!(entry["schema"], "dynamol.telemetry.v1");
        assert_eq!(entry["stage"], "anneal");
    }

    // Validate full 8-file XVG suite export on initial run.
    let xvg_names = [
        "potential.xvg",
        "kinetic.xvg",
        "total_energy.xvg",
        "temperature.xvg",
        "pressure.xvg",
        "volume.xvg",
        "density.xvg",
        "energy_summary.xvg",
    ];
    for fname in xvg_names {
        assert!(
            xvg_run1.join(fname).is_file(),
            "missing exported XVG file on run1: {fname}"
        );
    }
    let temp_xvg_run1 =
        fs::read_to_string(xvg_run1.join("temperature.xvg")).expect("read run1 temperature.xvg");
    let temp_data_lines: Vec<&str> = temp_xvg_run1
        .lines()
        .filter(|l| !l.starts_with('#') && !l.starts_with('@') && !l.trim().is_empty())
        .collect();
    assert!(
        temp_data_lines.len() >= 6,
        "expected >= 6 data rows in temperature.xvg across 2 segments, got {}",
        temp_data_lines.len()
    );

    // Validate molnova.scene.v1 JSON schema and portable relative paths.
    let scene1: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&scene_run1).expect("read scene_run1.json"))
            .expect("parse scene_run1.json");
    assert_eq!(scene1["schema"], "molnova.scene.v1");
    let struct_rel = scene1["inputs"]["structure"].as_str().unwrap_or("");
    let traj_rel = scene1["inputs"]["trajectory"].as_str().unwrap_or("");
    let top_rel = scene1["inputs"]["topology"].as_str().unwrap_or("");
    assert!(!struct_rel.is_empty() && !struct_rel.contains(':'));
    assert!(!traj_rel.is_empty() && !traj_rel.contains(':'));
    assert!(!top_rel.is_empty() && !top_rel.contains(':'));

    // Re-run with --resume and verify XVG export reloads saved segment/stage thermo sidecars.
    let xvg_resume = dir.join("out").join("xvg_resume");
    let scene_resume = dir.join("out").join("scene_resume.json");
    let run2 = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args(["workflow"])
        .arg(&plan_path)
        .args([
            "--resume",
            "--device",
            "cpu",
            "--max-stage-steps",
            "3",
            "--stride",
            "1",
            "--xvg-out",
        ])
        .arg(&xvg_resume)
        .arg("--molnova-scene")
        .arg(&scene_resume)
        .output()
        .expect("execute dynamol workflow annealing --resume");
    assert!(
        run2.status.success(),
        "workflow annealing --resume failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&run2.stdout),
        String::from_utf8_lossy(&run2.stderr)
    );

    let report2: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(dir.join("work_anneal").join("workflow_report.json"))
            .expect("read workflow_report.json run2"),
    )
    .expect("parse workflow_report.json run2");
    assert_eq!(report2["stages"][0]["skipped_resumed"], true);
    for fname in xvg_names {
        assert!(
            xvg_resume.join(fname).is_file(),
            "missing exported XVG file after --resume: {fname}"
        );
    }
    let temp_xvg_resume = fs::read_to_string(xvg_resume.join("temperature.xvg"))
        .expect("read resume temperature.xvg");
    assert_eq!(
        temp_xvg_resume, temp_xvg_run1,
        "resumed temperature.xvg should match initial run byte-for-byte via sidecar reload"
    );

    let scene2: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&scene_resume).expect("read scene_resume.json"))
            .expect("parse scene_resume.json");
    assert_eq!(scene2["schema"], "molnova.scene.v1");

    let _ = fs::remove_dir_all(&dir);
}
