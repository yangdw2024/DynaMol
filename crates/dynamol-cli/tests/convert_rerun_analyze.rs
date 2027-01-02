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
            .join(format!("test_convert_rerun_analyze_{tag}_{}", std::process::id()));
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

fn write_two_component_inputs(dir: &Path) -> (PathBuf, PathBuf) {
    let top = "\
[ defaults ]
; nbfunc  comb-rule  gen-pairs  fudgeLJ  fudgeQQ
  1       2          yes        0.5      0.8333

[ atomtypes ]
; name  at.num  mass    charge  ptype  sigma  epsilon
  CA    6       12.011  0.000   A      0.340  0.360
  HA    1        1.008  0.000   A      0.250  0.125

[ moleculetype ]
DON     1

[ atoms ]
  1   CA    1      DON      C1    1     0.000   12.011
  2   HA    1      DON      H1    1     0.000    1.008

[ bonds ]
  1   2   1      0.110  280000.0

[ moleculetype ]
SOL     1

[ atoms ]
  1   CA    1      SOL      C1    1     0.000   12.011
  2   CA    1      SOL      C2    1     0.000   12.011

[ bonds ]
  1   2   1      0.140  250000.0

[ system ]
DynaMol Convert Rerun Analyze Regression

[ molecules ]
DON  1
SOL  1
";
    let gro = "\
DynaMol Convert Rerun Analyze Regression
    4
    1DON     C1    1   1.000   1.000   1.000  0.0100  0.0000  0.0000
    1DON     H1    2   1.110   1.000   1.000 -0.0100  0.0000  0.0000
    2SOL     C1    3   1.800   1.800   1.800  0.0000  0.0100  0.0000
    2SOL     C2    4   1.940   1.800   1.800  0.0000 -0.0100  0.0000
   3.00000   3.00000   3.00000
";
    let top_path = dir.join("system.top");
    let gro_path = dir.join("frame.gro");
    fs::write(&top_path, top).expect("write system.top");
    fs::write(&gro_path, gro).expect("write frame.gro");
    (gro_path, top_path)
}

#[test]
fn convert_and_make_ndx_roundtrip_into_nested_output_dirs_and_fail_closed() {
    let scratch = ScratchDir::new("convert_ndx");
    let (gro_path, _top_path) = write_two_component_inputs(scratch.path());

    // 1. .gro -> nested .pdb -> nested .gro + nested .xyz (auto-creates parent dirs)
    let nested_pdb = scratch.path().join("nested").join("pdb").join("frame.pdb");
    let nested_gro = scratch.path().join("nested").join("gro").join("rebuilt.gro");
    let nested_xyz = scratch.path().join("nested").join("xyz").join("frame.xyz");

    let to_pdb = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args(["convert"])
        .arg(&gro_path)
        .arg(&nested_pdb)
        .output()
        .expect("execute dynamol convert gro->pdb");
    assert!(
        to_pdb.status.success(),
        "convert gro->pdb failed: stderr={}",
        String::from_utf8_lossy(&to_pdb.stderr)
    );
    let pdb_json: serde_json::Value =
        serde_json::from_slice(&to_pdb.stdout).expect("parse convert gro->pdb json");
    assert_eq!(pdb_json["status"], "ok");
    assert_eq!(pdb_json["input_format"], "gro");
    assert_eq!(pdb_json["output_format"], "pdb");
    assert_eq!(pdb_json["atoms"], 4);
    assert!(nested_pdb.is_file());

    let to_gro = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args(["convert", "--in"])
        .arg(&nested_pdb)
        .arg("--out")
        .arg(&nested_gro)
        .output()
        .expect("execute dynamol convert pdb->gro");
    assert!(
        to_gro.status.success(),
        "convert pdb->gro failed: stderr={}",
        String::from_utf8_lossy(&to_gro.stderr)
    );
    let gro_json: serde_json::Value =
        serde_json::from_slice(&to_gro.stdout).expect("parse convert pdb->gro json");
    assert_eq!(gro_json["atoms"], 4);
    let diag = gro_json["box_diagonal_nm"]
        .as_array()
        .expect("box_diagonal_nm array");
    assert!((diag[0].as_f64().unwrap() - 3.0).abs() < 1e-3);
    assert!((diag[1].as_f64().unwrap() - 3.0).abs() < 1e-3);
    assert!((diag[2].as_f64().unwrap() - 3.0).abs() < 1e-3);

    let to_xyz = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args(["convert"])
        .arg(&gro_path)
        .arg(&nested_xyz)
        .output()
        .expect("execute dynamol convert gro->xyz");
    assert!(
        to_xyz.status.success(),
        "convert gro->xyz failed: stderr={}",
        String::from_utf8_lossy(&to_xyz.stderr)
    );
    let xyz_text = fs::read_to_string(&nested_xyz).expect("read xyz");
    assert!(xyz_text.starts_with("4\n"), "unexpected xyz header: {xyz_text}");

    // Fail-closed on unsupported output extension
    let bad_ext = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args(["convert"])
        .arg(&gro_path)
        .arg(scratch.path().join("bad.mol2"))
        .output()
        .expect("execute dynamol convert unsupported ext");
    assert!(!bad_ext.status.success());
    assert!(
        String::from_utf8_lossy(&bad_ext.stderr).contains("unsupported output structure format"),
        "unexpected stderr: {}",
        String::from_utf8_lossy(&bad_ext.stderr)
    );

    // 2. make-ndx with custom group + fail-closed on zero-match custom group
    let ndx_path = scratch.path().join("nested").join("ndx").join("index.ndx");
    let ndx = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args(["make-ndx", "--gro"])
        .arg(&gro_path)
        .arg("--out")
        .arg(&ndx_path)
        .args(["--group", "Active=DON,SOL"])
        .output()
        .expect("execute dynamol make-ndx");
    assert!(
        ndx.status.success(),
        "make-ndx failed: stderr={}",
        String::from_utf8_lossy(&ndx.stderr)
    );
    let ndx_json: serde_json::Value =
        serde_json::from_slice(&ndx.stdout).expect("parse make-ndx json");
    assert_eq!(ndx_json["total_atoms"], 4);
    let groups = ndx_json["groups"].as_array().expect("groups array");
    assert!(groups.iter().any(|g| g["name"] == "Heavy" && g["atoms"] == 3));
    assert!(groups.iter().any(|g| g["name"] == "Hydrogens" && g["atoms"] == 1));
    assert!(groups.iter().any(|g| g["name"] == "Active" && g["atoms"] == 4));

    let bad_group = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args(["make-ndx", "--gro"])
        .arg(&gro_path)
        .arg("--out")
        .arg(scratch.path().join("bad.ndx"))
        .args(["--group", "Empty=NOPE"])
        .output()
        .expect("execute dynamol make-ndx zero match");
    assert!(!bad_group.status.success());
    assert!(
        String::from_utf8_lossy(&bad_group.stderr).contains("matched 0 atoms"),
        "unexpected stderr: {}",
        String::from_utf8_lossy(&bad_group.stderr)
    );
}

#[test]
fn rerun_thermo_sidecar_feeds_analyze_and_writes_csv_end_to_end() {
    let scratch = ScratchDir::new("rerun_analyze");
    let (gro_path, top_path) = write_two_component_inputs(scratch.path());
    let traj_path = scratch.path().join("traj.dmtj");

    // 1. Produce a short CPU trajectory (steps 0..=4 -> 5 frames at stride 1)
    let run = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args(["run", "--device", "cpu", "--gro"])
        .arg(&gro_path)
        .arg("--top")
        .arg(&top_path)
        .args([
            "--steps",
            "4",
            "--stride",
            "1",
            "--dt",
            "0.001",
            "--cutoff",
            "1.0",
            "--traj-out",
        ])
        .arg(&traj_path)
        .output()
        .expect("execute dynamol run");
    assert!(
        run.status.success(),
        "dynamol run failed: stderr={}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert!(traj_path.is_file());

    // 2. Rerun with --thermo into nested subdir, --csv-dir, and --print-forces
    let thermo_path = scratch
        .path()
        .join("nested")
        .join("thermo")
        .join("rerun.thermo.json");
    let rerun_csv_dir = scratch.path().join("nested").join("rerun_csv");
    let rerun = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args(["rerun"])
        .arg(&traj_path)
        .arg("--gro")
        .arg(&gro_path)
        .arg("--top")
        .arg(&top_path)
        .args(["--device", "cpu", "--cutoff", "1.0", "--print-forces", "--thermo"])
        .arg(&thermo_path)
        .arg("--csv-dir")
        .arg(&rerun_csv_dir)
        .output()
        .expect("execute dynamol rerun");
    assert!(
        rerun.status.success(),
        "dynamol rerun failed: stderr={}",
        String::from_utf8_lossy(&rerun.stderr)
    );
    let rerun_json: serde_json::Value =
        serde_json::from_slice(&rerun.stdout).expect("parse rerun json");
    assert_eq!(rerun_json["device"], "cpu");
    assert_eq!(rerun_json["atoms"], 4);
    let frames = rerun_json["frames"].as_array().expect("frames array");
    assert!(frames.len() >= 4, "expected >=4 frames, got {}", frames.len());
    assert_eq!(
        frames[0]["forces_kj_mol_nm"]
            .as_array()
            .expect("forces array")
            .len(),
        4
    );
    assert!(
        rerun_json["mean_total_potential_kj_mol"]
            .as_f64()
            .expect("mean_total_potential_kj_mol")
            .is_finite()
    );
    assert!(thermo_path.is_file());

    let csv_text = fs::read_to_string(rerun_csv_dir.join("rerun_energies.csv"))
        .expect("read rerun_energies.csv");
    let csv_lines: Vec<&str> = csv_text.lines().collect();
    assert_eq!(csv_lines.len(), frames.len() + 1);
    assert!(csv_lines[0].starts_with("frame,step,time_ps,topology_version,"));

    // 3. Feed rerun's --thermo sidecar + generated .ndx into `dynamol analyze`
    let ndx_path = scratch.path().join("index.ndx");
    let ndx = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args(["make-ndx", "--gro"])
        .arg(&gro_path)
        .arg("--out")
        .arg(&ndx_path)
        .output()
        .expect("execute dynamol make-ndx");
    assert!(ndx.status.success());

    let analyze_csv_dir = scratch.path().join("analyze_csv");
    let analyze = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args(["analyze"])
        .arg(&traj_path)
        .arg("--top")
        .arg(&top_path)
        .arg("--ndx")
        .arg(&ndx_path)
        .arg("--thermo")
        .arg(&thermo_path)
        .arg("--csv-dir")
        .arg(&analyze_csv_dir)
        .output()
        .expect("execute dynamol analyze");
    assert!(
        analyze.status.success(),
        "dynamol analyze failed: stderr={}",
        String::from_utf8_lossy(&analyze.stderr)
    );
    let analyze_json: serde_json::Value =
        serde_json::from_slice(&analyze.stdout).expect("parse analyze json");
    assert_eq!(analyze_json["frames"].as_u64(), Some(frames.len() as u64));
    let blk = &analyze_json["block_statistics"];
    assert_eq!(blk["surface_tension_mn_m"]["n_samples"].as_u64(), Some(frames.len() as u64));
    assert!(
        blk["surface_tension_mn_m"]["mean"]
            .as_f64()
            .is_some_and(f64::is_finite),
        "expected finite block_statistics.surface_tension_mn_m.mean from rerun --thermo sidecar, got: {blk}"
    );
    let rerun_mean_pot = rerun_json["mean_total_potential_kj_mol"]
        .as_f64()
        .expect("rerun mean_total_potential_kj_mol");
    let analyze_mean_pot = blk["potential_kj_mol"]["mean"]
        .as_f64()
        .expect("analyze potential_kj_mol.mean");
    assert!(
        (rerun_mean_pot - analyze_mean_pot).abs() < 1e-6,
        "rerun mean potential ({rerun_mean_pot}) must match analyze --thermo ({analyze_mean_pot})"
    );
    assert!(analyze_csv_dir.join("block_statistics.csv").is_file());
    assert!(analyze_csv_dir.join("time_series.csv").is_file());
}

#[test]
fn rerun_rejects_topology_and_ref_gro_atom_count_mismatch_fail_closed() {
    let scratch = ScratchDir::new("rerun_mismatch");
    let (gro_path, top_path) = write_two_component_inputs(scratch.path());
    let traj_path = scratch.path().join("traj.dmtj");

    let run = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args(["run", "--device", "cpu", "--gro"])
        .arg(&gro_path)
        .arg("--top")
        .arg(&top_path)
        .args(["--steps", "2", "--stride", "1", "--dt", "0.001", "--cutoff", "1.0", "--traj-out"])
        .arg(&traj_path)
        .output()
        .expect("execute dynamol run");
    assert!(run.status.success());

    // 2-atom topology & gro (mismatches 4-atom trajectory)
    let small_gro = scratch.path().join("small.gro");
    let small_top = scratch.path().join("small.top");
    fs::write(
        &small_gro,
        "\
Small 2-atom system
    2
    1DON     C1    1   1.000   1.000   1.000
    1DON     H1    2   1.110   1.000   1.000
   3.00000   3.00000   3.00000
",
    )
    .expect("write small.gro");
    fs::write(
        &small_top,
        "\
[ defaults ]
  1       2          yes        0.5      0.8333

[ atomtypes ]
  CA    6       12.011  0.000   A      0.340  0.360
  HA    1        1.008  0.000   A      0.250  0.125

[ moleculetype ]
DON     1

[ atoms ]
  1   CA    1      DON      C1    1     0.000   12.011
  2   HA    1      DON      H1    1     0.000    1.008

[ bonds ]
  1   2   1      0.110  280000.0

[ system ]
Small

[ molecules ]
DON  1
",
    )
    .expect("write small.top");

    // 1. Frame vs topology atom count mismatch
    let bad_topo = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args(["rerun"])
        .arg(&traj_path)
        .arg("--gro")
        .arg(&small_gro)
        .arg("--top")
        .arg(&small_top)
        .output()
        .expect("execute dynamol rerun with mismatched topology");
    assert!(!bad_topo.status.success());
    let stderr_topo = String::from_utf8_lossy(&bad_topo.stderr);
    assert!(
        stderr_topo.contains("mismatches topology"),
        "expected topology mismatch diagnostic, got: {stderr_topo}"
    );

    // 2. --ref-gro vs --gro atom count mismatch
    let bad_ref = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args(["rerun"])
        .arg(&traj_path)
        .arg("--gro")
        .arg(&gro_path)
        .arg("--top")
        .arg(&top_path)
        .arg("--ref-gro")
        .arg(&small_gro)
        .output()
        .expect("execute dynamol rerun with mismatched --ref-gro");
    assert!(!bad_ref.status.success());
    let stderr_ref = String::from_utf8_lossy(&bad_ref.stderr);
    assert!(
        stderr_ref.contains("mismatches --gro"),
        "expected --ref-gro mismatch diagnostic, got: {stderr_ref}"
    );
}
