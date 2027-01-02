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
            .join(format!("test_export_traj_{tag}_{}", std::process::id()));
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
DynaMol Export Regression

[ molecules ]
DON  1
SOL  1
";
    let gro = "\
DynaMol Export Regression
    4
    1DON     C1    1   1.000   1.000   1.000  0.0100  0.0000  0.0000
    1DON     H1    2   1.110   1.000   1.000 -0.0100  0.0000  0.0000
    2SOL     C1    3   1.800   1.800   2.600  0.0000  0.0100  0.0000
    2SOL     C2    4   1.940   1.800   2.600  0.0000 -0.0100  0.0000
   3.00000   3.00000   3.00000
";
    let top_path = dir.join("system.top");
    let gro_path = dir.join("frame.gro");
    fs::write(&top_path, top).expect("write system.top");
    fs::write(&gro_path, gro).expect("write frame.gro");
    (gro_path, top_path)
}

#[test]
fn export_dmtj_to_gro_pdb_xtc_preserves_gro_only_metadata_and_stride_limits() {
    let scratch = ScratchDir::new("formats");
    let (gro_path, top_path) = write_two_component_inputs(scratch.path());
    let traj_path = scratch.path().join("traj.dmtj");

    // Run 4 steps at stride 1 -> 5 frames (steps 0..=4)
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

    // 1. Export to .gro using ONLY --gro (no --top) and verify residue/atom metadata is preserved
    let gro_prefix = scratch.path().join("nested").join("gro_out").join("vis");
    let exp_gro = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args(["export"])
        .arg(&traj_path)
        .arg("--out")
        .arg(&gro_prefix)
        .args(["--format", "gro", "--gro"])
        .arg(&gro_path)
        .args(["--frame-stride", "2", "--max-frames", "2"])
        .output()
        .expect("execute dynamol export gro");
    assert!(
        exp_gro.status.success(),
        "export gro failed: stderr={}",
        String::from_utf8_lossy(&exp_gro.stderr)
    );
    let gro_json: serde_json::Value =
        serde_json::from_slice(&exp_gro.stdout).expect("parse export gro json");
    assert_eq!(gro_json["format"], "gro");
    assert_eq!(gro_json["total_frames"], 2);
    assert_eq!(gro_json["topology_versions"], 1);
    let gro_out_file = scratch.path().join("nested").join("gro_out").join("vis.gro");
    let gro_text = fs::read_to_string(&gro_out_file).expect("read exported gro");
    assert!(
        gro_text.contains("DON") && gro_text.contains("SOL") && !gro_text.contains("MOL"),
        "expected --gro-only export to preserve DON/SOL metadata, got:\n{gro_text}"
    );
    assert_eq!(
        gro_text.matches("DynaMol export topo_v=").count(),
        2,
        "expected exactly 2 frames in exported .gro"
    );

    // 2. Export to .pdb with --gro + --top into nested dir
    let pdb_out_file = scratch.path().join("nested").join("pdb_out").join("vis.pdb");
    let exp_pdb = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args(["export"])
        .arg(&traj_path)
        .arg("--out")
        .arg(&pdb_out_file)
        .args(["--format", "pdb", "--gro"])
        .arg(&gro_path)
        .arg("--top")
        .arg(&top_path)
        .args(["--max-frames", "3"])
        .output()
        .expect("execute dynamol export pdb");
    assert!(
        exp_pdb.status.success(),
        "export pdb failed: stderr={}",
        String::from_utf8_lossy(&exp_pdb.stderr)
    );
    let pdb_text = fs::read_to_string(&pdb_out_file).expect("read exported pdb");
    assert_eq!(pdb_text.matches("MODEL ").count(), 3);
    assert_eq!(pdb_text.matches("ENDMDL").count(), 3);
    assert!(pdb_text.contains("DON") && pdb_text.contains("SOL"));

    // 3. Export to .xtc and verify exported .xtc is readable by `dynamol analyze`
    let xtc_prefix = scratch.path().join("nested").join("xtc_out").join("vis");
    let exp_xtc = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args(["export"])
        .arg(&traj_path)
        .arg("--out")
        .arg(&xtc_prefix)
        .args(["--format", "xtc"])
        .output()
        .expect("execute dynamol export xtc");
    assert!(
        exp_xtc.status.success(),
        "export xtc failed: stderr={}",
        String::from_utf8_lossy(&exp_xtc.stderr)
    );
    let xtc_file = scratch.path().join("nested").join("xtc_out").join("vis.xtc");
    assert!(xtc_file.is_file());

    let analyze = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args(["analyze"])
        .arg(&xtc_file)
        .arg("--top")
        .arg(&top_path)
        .output()
        .expect("execute dynamol analyze on exported xtc");
    assert!(
        analyze.status.success(),
        "analyze on exported xtc failed: stderr={}",
        String::from_utf8_lossy(&analyze.stderr)
    );
    let analyze_json: serde_json::Value =
        serde_json::from_slice(&analyze.stdout).expect("parse analyze json");
    assert_eq!(analyze_json["frames"], 5);
}

#[test]
fn export_variable_atom_evaporation_trajectory_splits_versions_without_double_extension() {
    let scratch = ScratchDir::new("multi_ver");
    let (gro_path, top_path) = write_two_component_inputs(scratch.path());
    let traj_path = scratch.path().join("evap.dmtj");

    // SOL sits at z=2.6 nm; evap-z=2.0 removes SOL so traj has topo_v=0 (4 atoms) and topo_v=1 (2 atoms)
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
            "--evap-template",
            "SOL",
            "--evap-z",
            "2.0",
            "--evap-every",
            "2",
            "--traj-out",
        ])
        .arg(&traj_path)
        .output()
        .expect("execute dynamol run with evaporation");
    assert!(
        run.status.success(),
        "evaporation run failed: stderr={}",
        String::from_utf8_lossy(&run.stderr)
    );

    // Pass `--out .../film.gro` with `--format gro` to ensure multi-version strips `.gro` before `_v{ver}.gro`
    let out_with_ext = scratch.path().join("evap_out").join("film.gro");
    let exp = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args(["export"])
        .arg(&traj_path)
        .arg("--out")
        .arg(&out_with_ext)
        .args(["--format", "gro", "--gro"])
        .arg(&gro_path)
        .output()
        .expect("execute dynamol export multi-version");
    assert!(
        exp.status.success(),
        "multi-version export failed: stderr={}",
        String::from_utf8_lossy(&exp.stderr)
    );
    let exp_json: serde_json::Value =
        serde_json::from_slice(&exp.stdout).expect("parse multi-version export json");
    assert_eq!(exp_json["topology_versions"], 2);
    let files = exp_json["exported_files"]
        .as_array()
        .expect("exported_files array");
    assert_eq!(files.len(), 2);
    assert_eq!(files[0]["atoms"], 4);
    assert_eq!(files[1]["atoms"], 2);

    let v0_path = scratch.path().join("evap_out").join("film_v0.gro");
    let v1_path = scratch.path().join("evap_out").join("film_v1.gro");
    assert!(v0_path.is_file(), "expected clean film_v0.gro without double extension");
    assert!(v1_path.is_file(), "expected clean film_v1.gro without double extension");
    assert!(
        !scratch.path().join("evap_out").join("film.gro_v0.gro").exists(),
        "must not emit double-extension filename"
    );
}

#[test]
fn export_rejects_invalid_format_zero_stride_missing_out_and_zero_frames() {
    let scratch = ScratchDir::new("fail_closed");
    let (gro_path, top_path) = write_two_component_inputs(scratch.path());
    let traj_path = scratch.path().join("traj.dmtj");

    let run = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args(["run", "--device", "cpu", "--gro"])
        .arg(&gro_path)
        .arg("--top")
        .arg(&top_path)
        .args(["--steps", "1", "--stride", "1", "--dt", "0.001", "--cutoff", "1.0", "--traj-out"])
        .arg(&traj_path)
        .output()
        .expect("execute dynamol run");
    assert!(run.status.success());

    // 1. Unsupported --format
    let bad_fmt = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args(["export"])
        .arg(&traj_path)
        .args(["--out", "out", "--format", "dcd"])
        .output()
        .expect("execute export bad format");
    assert!(!bad_fmt.status.success());
    assert!(String::from_utf8_lossy(&bad_fmt.stderr).contains("unsupported --format"));

    // 2. --frame-stride 0
    let zero_stride = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args(["export"])
        .arg(&traj_path)
        .arg("--out")
        .arg(scratch.path().join("out"))
        .args(["--frame-stride", "0"])
        .output()
        .expect("execute export zero stride");
    assert!(!zero_stride.status.success());
    assert!(String::from_utf8_lossy(&zero_stride.stderr).contains("--frame-stride must be >= 1"));

    // 3. Missing --out
    let missing_out = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args(["export"])
        .arg(&traj_path)
        .output()
        .expect("execute export missing out");
    assert!(!missing_out.status.success());
    assert!(String::from_utf8_lossy(&missing_out.stderr).contains("missing --out"));

    // 4. --max-frames 0 -> zero frames error
    let zero_frames = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args(["export"])
        .arg(&traj_path)
        .arg("--out")
        .arg(scratch.path().join("empty"))
        .args(["--max-frames", "0"])
        .output()
        .expect("execute export zero frames");
    assert!(!zero_frames.status.success());
    assert!(String::from_utf8_lossy(&zero_frames.stderr).contains("trajectory contains zero frames"));
}
