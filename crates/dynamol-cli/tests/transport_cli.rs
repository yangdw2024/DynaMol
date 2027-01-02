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
            .join(format!("test_transport_cli_{tag}_{}", std::process::id()));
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

fn write_opv_blend_inputs(dir: &Path) -> (PathBuf, PathBuf) {
    let top = "\
[ defaults ]
; nbfunc  comb-rule  gen-pairs  fudgeLJ  fudgeQQ
  1       2          yes        0.5      0.8333

[ atomtypes ]
; name  mass    charge  ptype  sigma     epsilon
  ca    12.011  0.000   A      0.3400    0.3600

[ moleculetype ]
DON  3

[ atoms ]
; nr type resnr res atom cgnr charge mass
  1  ca   1     DON C1   1    0.0    12.011
  2  ca   1     DON C2   1    0.0    12.011
  3  ca   1     DON C3   1    0.0    12.011

[ bonds ]
  1  2  1  0.140  350000.0
  2  3  1  0.140  350000.0
  1  3  1  0.242  150000.0

[ moleculetype ]
ACC  3

[ atoms ]
; nr type resnr res atom cgnr charge mass
  1  ca   1     ACC C1   1    0.0    12.011
  2  ca   1     ACC C2   1    0.0    12.011
  3  ca   1     ACC C3   1    0.0    12.011

[ bonds ]
  1  2  1  0.140  350000.0
  2  3  1  0.140  350000.0
  1  3  1  0.242  150000.0

[ system ]
Minimal OPV Donor/Acceptor Blend

[ molecules ]
DON  4
ACC  4
";

    let mut gro = String::from("Minimal OPV Blend\n   24\n");
    let mut atom_idx = 1usize;
    let mut res_idx = 1usize;
    for (resname, x0) in [("DON", 0.60f64), ("ACC", 1.20f64)] {
        for layer in 0..4 {
            let z = 0.40 + 0.40 * (layer as f64);
            let coords = [
                ("C1", x0, 0.60, z),
                ("C2", x0 + 0.14, 0.60, z),
                ("C3", x0 + 0.07, 0.72, z),
            ];
            for (aname, x, y, zv) in coords {
                gro.push_str(&format!(
                    "{res_idx:>5}{resname:<5}{aname:>5}{atom_idx:>5}{x:8.3}{y:8.3}{zv:8.3}\n"
                ));
                atom_idx += 1;
            }
            res_idx += 1;
        }
    }
    gro.push_str("   2.50000   2.50000   2.50000\n");

    let top_path = dir.join("opv.top");
    let gro_path = dir.join("opv.gro");
    fs::write(&top_path, top).expect("write opv.top");
    fs::write(&gro_path, gro).expect("write opv.gro");
    (gro_path, top_path)
}

#[test]
fn transport_cli_computes_morphology_and_kmc_and_writes_nested_csv_dir() {
    let scratch = ScratchDir::new("e2e");
    let (gro_path, top_path) = write_opv_blend_inputs(scratch.path());
    let traj_path = scratch.path().join("blend.dmtj");

    let run_out = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args([
            "run",
            "--device",
            "cpu",
            "--gro",
            gro_path.to_str().unwrap(),
            "--top",
            top_path.to_str().unwrap(),
            "--steps",
            "4",
            "--dt",
            "0.001",
            "--temp",
            "300",
            "--cutoff",
            "0.9",
            "--no-spme",
            "--traj-out",
            traj_path.to_str().unwrap(),
            "--stride",
            "2",
        ])
        .output()
        .expect("run cpu md for transport test");
    assert!(
        run_out.status.success(),
        "dynamol run failed: {}",
        String::from_utf8_lossy(&run_out.stderr)
    );
    assert!(traj_path.exists());

    let csv_dir = scratch.path().join("nested/transport_csv");
    let tr_out = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args([
            "transport",
            traj_path.to_str().unwrap(),
            "--top",
            top_path.to_str().unwrap(),
            "--donor-templates",
            "DON",
            "--acceptor-templates",
            "ACC",
            "--kmc-mode",
            "all",
            "--kmc-steps",
            "40",
            "--kmc-carriers",
            "8",
            "--tlt-temps",
            "300",
            "--seed",
            "42",
            "--csv-dir",
            csv_dir.to_str().unwrap(),
        ])
        .output()
        .expect("run dynamol transport");
    assert!(
        tr_out.status.success(),
        "dynamol transport failed: {}",
        String::from_utf8_lossy(&tr_out.stderr)
    );

    let val: serde_json::Value =
        serde_json::from_slice(&tr_out.stdout).expect("parse transport stdout json");
    assert!(
        val["frames"].as_u64().unwrap_or(0) >= 2,
        "expected >= 2 frames in transport output"
    );
    assert!(
        val["morphology_adv"].is_object(),
        "expected non-null morphology_adv object, got: {}",
        val["morphology_adv"]
    );
    assert!(csv_dir.join("time_series.csv").exists());
    assert!(csv_dir.join("block_statistics.csv").exists());
}

#[test]
fn transport_and_analyze_reject_invalid_parameters_fail_closed() {
    let scratch = ScratchDir::new("invalid");
    let dummy_traj = scratch.path().join("nonexistent.dmtj");

    let bad_cases: &[(&[&str], &str)] = &[
        (&["--voxel-nm", "0"], "--voxel-nm"),
        (&["--perc-cutoff", "-0.5"], "--perc-cutoff"),
        (&["--perc-cos-min", "1.5"], "--perc-cos-min"),
        (&["--lambda-hole", "0"], "--lambda-hole"),
        (&["--lambda-elec", "-0.1"], "--lambda-elec"),
        (&["--v0", "-0.01"], "--v0"),
        (&["--beta", "-1.0"], "--beta"),
        (&["--kmc-steps", "0"], "--kmc-steps"),
        (&["--kmc-carriers", "0"], "--kmc-carriers"),
        (&["--elec-cutoff", "0"], "--elec-cutoff"),
        (&["--pol-alpha-heavy", "-0.1"], "--pol-alpha-heavy"),
        (&["--thole-a", "0"], "--thole-a"),
        (&["--langevin-zeta", "-0.05"], "--langevin-zeta"),
        (&["--tlt-kpm-order", "1"], "--tlt-kpm-order"),
        (&["--tlt-kpm-vectors", "0"], "--tlt-kpm-vectors"),
        (&["--forster-r0", "-1.0"], "--forster-r0"),
        (&["--exciton-tau-ps", "0"], "--exciton-tau-ps"),
        (&["--frame-stride", "0"], "--frame-stride"),
        (&["--z-bins", "0"], "--z-bins"),
        (&["--rdf-bins", "0"], "--rdf-bins"),
        (&["--max-frames", "0"], "--max-frames"),
        (&["--blocks", "0"], "--blocks"),
        (&["--kmc-mode", "bogus"], "--kmc-mode"),
    ];

    for (extra, needle) in bad_cases {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_dynamol"));
        cmd.args(["transport", dummy_traj.to_str().unwrap()]);
        cmd.args(*extra);
        let out = cmd.output().expect("run invalid dynamol transport");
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
