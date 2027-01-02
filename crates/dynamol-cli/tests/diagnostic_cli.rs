use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};

fn unique_temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "dynamol-diag-{tag}-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn dynamol_bin() -> &'static str {
    env!("CARGO_BIN_EXE_dynamol")
}

fn write_lj_dimer(path: &Path) {
    // Orthogonal 3.0 nm box, LJ sigma=0.34 nm, epsilon=1.0 kJ/mol, cutoff=1.0 nm, force-switch 0.8 nm
    let content = "\
# orthogonal box: ax by cz bx cx cy
3.0 3.0 3.0 0.0 0.0 0.0
# sigma epsilon cutoff
0.34 1.0 1.0
# modifier
switch 0.8
# two atoms at 0.38 nm separation (near LJ minimum)
0.50 0.50 0.50
0.88 0.50 0.50
";
    fs::write(path, content).unwrap();
}

fn parse_point_energy(stdout: &str) -> f64 {
    let line = stdout
        .lines()
        .find(|l| l.starts_with("energy "))
        .expect("missing energy line");
    line.split_whitespace()
        .nth(1)
        .unwrap()
        .parse::<f64>()
        .unwrap()
}

#[test]
fn point_cpu_and_oracle_agree_and_fail_closed_on_invalid_inputs() {
    let dir = unique_temp_dir("point");
    let lj_path = dir.join("dimer.lj");
    write_lj_dimer(&lj_path);

    let help = Command::new(dynamol_bin())
        .args(["point", "--help"])
        .output()
        .unwrap();
    assert!(help.status.success());
    assert!(String::from_utf8_lossy(&help.stdout).contains("usage: dynamol point"));

    let cpu = Command::new(dynamol_bin())
        .args(["point", "cpu"])
        .arg(&lj_path)
        .output()
        .unwrap();
    assert!(
        cpu.status.success(),
        "point cpu failed: {}",
        String::from_utf8_lossy(&cpu.stderr)
    );
    let oracle = Command::new(dynamol_bin())
        .args(["point", "oracle"])
        .arg(&lj_path)
        .output()
        .unwrap();
    assert!(
        oracle.status.success(),
        "point oracle failed: {}",
        String::from_utf8_lossy(&oracle.stderr)
    );

    let cpu_stdout = String::from_utf8_lossy(&cpu.stdout);
    let oracle_stdout = String::from_utf8_lossy(&oracle.stdout);
    let e_cpu = parse_point_energy(&cpu_stdout);
    let e_oracle = parse_point_energy(&oracle_stdout);
    assert!(e_cpu.is_finite() && e_cpu < 0.0, "expected attractive LJ energy, got {e_cpu}");
    assert!(
        (e_cpu - e_oracle).abs() < 1e-12,
        "cpu ({e_cpu}) vs oracle ({e_oracle}) energy mismatch"
    );
    assert_eq!(cpu_stdout.lines().filter(|l| l.starts_with("force ")).count(), 2);
    assert_eq!(cpu_stdout.lines().filter(|l| l.starts_with("virial ")).count(), 3);

    // Fail-closed on invalid backend, extra args, and malformed LJ file
    let bad_lj = dir.join("bad.lj");
    fs::write(&bad_lj, "3.0 3.0 3.0 0 0 0\n0.34 1.0 1.0\nunknown_mod\n0 0 0\n").unwrap();
    for args in [
        vec!["point".to_string(), "bogus".to_string(), lj_path.to_string_lossy().into_owned()],
        vec!["point".to_string(), "cpu".to_string()],
        vec!["point".to_string(), "cpu".to_string(), bad_lj.to_string_lossy().into_owned()],
    ] {
        let out = Command::new(dynamol_bin()).args(&args).output().unwrap();
        assert!(!out.status.success(), "expected failure for {args:?}");
        assert!(out.stdout.is_empty(), "expected empty stdout on failure for {args:?}");
    }

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn bonded_point_evaluates_urey_bradley_and_standard_terms_and_fails_closed() {
    let dir = unique_temp_dir("bonded");
    let gro_path = dir.join("mol.gro");
    let top_path = dir.join("system.top");

    // 4-atom non-collinear chain with bond, Urey-Bradley angle (funct 5), and proper/improper dihedrals
    let gro = "\
four atom bonded test
4
    1MOL     C1    1   0.000   0.000   0.000
    1MOL     C2    2   0.150   0.000   0.000
    1MOL     C3    3   0.230   0.120   0.000
    1MOL     C4    4   0.320   0.120   0.110
   3.00000   3.00000   3.00000
";
    let top = "\
[ defaults ]
1 2 yes 0.5 0.8333

[ atomtypes ]
CT 12.011 0.0 A 0.35 0.276

[ moleculetype ]
MOL 3

[ atoms ]
1 CT 1 MOL C1 1 0.0 12.011
2 CT 1 MOL C2 2 0.0 12.011
3 CT 1 MOL C3 3 0.0 12.011
4 CT 1 MOL C4 4 0.0 12.011

[ bonds ]
1 2 1 0.152 250000.0
2 3 1 0.152 250000.0
3 4 1 0.152 250000.0

[ angles ]
1 2 3 5 110.0 400.0 0.25 10000.0
2 3 4 1 112.0 450.0

[ dihedrals ]
1 2 3 4 1 0.0 5.0 3
1 2 3 4 4 180.0 10.0 2

[ system ]
Urey-Bradley Bonded Test

[ molecules ]
MOL 1
";
    fs::write(&gro_path, gro).unwrap();
    fs::write(&top_path, top).unwrap();

    let help = Command::new(dynamol_bin())
        .args(["bonded-point", "--help"])
        .output()
        .unwrap();
    assert!(help.status.success());
    assert!(String::from_utf8_lossy(&help.stdout).contains("usage: dynamol bonded-point"));

    let out = Command::new(dynamol_bin())
        .args(["bonded-point", "--gro"])
        .arg(&gro_path)
        .arg("--top")
        .arg(&top_path)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "bonded-point failed on Urey-Bradley topology: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let json: serde_json::Value = serde_json::from_slice(&out.stdout).expect("valid JSON output");
    assert_eq!(json["schema_version"], 1);
    assert_eq!(json["atom_count"], 4);

    let total_e = json["energy_kj_mol"].as_f64().unwrap();
    assert!(total_e.is_finite() && total_e > 0.0);

    // Verify U-B component is present and non-zero, and component energies sum to total
    let comps = json["components"].as_object().unwrap();
    let ub_e = comps
        .get("U-B")
        .expect("U-B component must be emitted without panicking")["energy_kj_mol"]
        .as_f64()
        .unwrap();
    assert!(ub_e.is_finite() && ub_e > 0.0, "expected positive U-B energy, got {ub_e}");

    let comp_sum: f64 = comps
        .values()
        .map(|v| v["energy_kj_mol"].as_f64().unwrap())
        .sum();
    assert!(
        (comp_sum - total_e).abs() < 1e-10,
        "component sum ({comp_sum}) != total energy ({total_e})"
    );

    // Verify translational invariance (sum of all forces == 0)
    let forces = json["forces_kj_mol_nm"].as_array().unwrap();
    assert_eq!(forces.len(), 4);
    for axis in 0..3 {
        let net_f: f64 = forces.iter().map(|f| f[axis].as_f64().unwrap()).sum();
        assert!(net_f.abs() < 1e-9, "non-zero net force on axis {axis}: {net_f}");
    }

    // Fail-closed on missing/unknown/duplicate flags
    for bad_args in [
        vec!["bonded-point".to_string()],
        vec!["bonded-point".to_string(), "--gro".to_string(), gro_path.to_string_lossy().into_owned()],
        vec![
            "bonded-point".to_string(),
            "--gro".to_string(),
            gro_path.to_string_lossy().into_owned(),
            "--top".to_string(),
            top_path.to_string_lossy().into_owned(),
            "--unknown".to_string(),
        ],
    ] {
        let res = Command::new(dynamol_bin()).args(&bad_args).output().unwrap();
        assert!(!res.status.success(), "expected failure for {bad_args:?}");
        assert!(res.stdout.is_empty());
    }

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn nve_cpu_conserves_energy_and_momentum_and_fails_closed_without_partial_dir() {
    let dir = unique_temp_dir("nve");
    let lj_path = dir.join("dimer.lj");
    let vel_path = dir.join("vel.txt");
    let out_dir = dir.join("nve_out");
    write_lj_dimer(&lj_path);

    // Equal & opposite velocities -> zero net linear momentum
    fs::write(&vel_path, "39.948 0.10 0.0 0.0\n39.948 -0.10 0.0 0.0\n").unwrap();

    let help = Command::new(dynamol_bin())
        .args(["nve", "--help"])
        .output()
        .unwrap();
    assert!(help.status.success());
    assert!(String::from_utf8_lossy(&help.stdout).contains("usage: dynamol nve"));

    let run = Command::new(dynamol_bin())
        .args(["nve", "--thermo-every", "2", "--frames-every", "5"])
        .arg(&lj_path)
        .arg(&vel_path)
        .args(["0.001", "10"])
        .arg(&out_dir)
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "nve cpu failed: {}",
        String::from_utf8_lossy(&run.stderr)
    );

    assert!(out_dir.join("complete.txt").exists());
    let thermo = fs::read_to_string(out_dir.join("thermo.tsv")).unwrap();
    let rows: Vec<Vec<f64>> = thermo
        .lines()
        .skip(1)
        .map(|line| {
            line.split('\t')
                .map(|tok| tok.parse::<f64>().unwrap())
                .collect()
        })
        .collect();
    // steps 0, 2, 4, 6, 8, 10 => 6 rows
    assert_eq!(rows.len(), 6);
    let e0 = rows[0][4];
    for row in &rows {
        let e = row[4];
        let (px, py, pz) = (row[5], row[6], row[7]);
        assert!((e - e0).abs() < 1e-4, "NVE energy drift too large: {e0} -> {e}");
        assert!(px.abs() < 1e-12 && py.abs() < 1e-12 && pz.abs() < 1e-12);
    }

    let frames = fs::read_to_string(out_dir.join("frames.tsv")).unwrap();
    // steps 0, 5, 10 * 2 atoms = 6 frame rows + 1 header
    assert_eq!(frames.lines().count(), 7);

    // Fail-closed checks must not create a new output directory
    let bad_vel = dir.join("bad_vel.txt");
    fs::write(&bad_vel, "39.948 0.1 0.0 0.0\n").unwrap(); // count mismatch (1 vs 2 atoms)

    for (idx, bad_args) in [
        vec!["nve".into(), lj_path.to_string_lossy().into(), vel_path.to_string_lossy().into(), "0".into(), "5".into()],
        vec!["nve".into(), lj_path.to_string_lossy().into(), vel_path.to_string_lossy().into(), "NaN".into(), "5".into()],
        vec!["nve".into(), "--frames-every".into(), "0".into(), lj_path.to_string_lossy().into(), vel_path.to_string_lossy().into(), "0.001".into(), "5".into()],
        vec!["nve".into(), "--clusters".into(), "4x4".into(), lj_path.to_string_lossy().into(), vel_path.to_string_lossy().into(), "0.001".into(), "5".into()],
        vec!["nve".into(), "--rebuild-every".into(), "2".into(), lj_path.to_string_lossy().into(), vel_path.to_string_lossy().into(), "0.001".into(), "5".into()],
        vec!["nve".into(), lj_path.to_string_lossy().into(), bad_vel.to_string_lossy().into(), "0.001".into(), "5".into()],
    ]
    .into_iter()
    .enumerate()
    {
        let unused_out = dir.join(format!("should_not_exist_{idx}"));
        let mut full_args = bad_args;
        full_args.push(unused_out.to_string_lossy().into_owned());
        let res = Command::new(dynamol_bin()).args(&full_args).output().unwrap();
        assert!(!res.status.success(), "expected failure for {full_args:?}");
        assert!(
            !unused_out.exists(),
            "output dir should not be created on fail-closed error for {full_args:?}"
        );
    }

    // Re-running into an already-existing output directory must also fail closed
    let existing = Command::new(dynamol_bin())
        .args(["nve"])
        .arg(&lj_path)
        .arg(&vel_path)
        .args(["0.001", "2"])
        .arg(&out_dir)
        .output()
        .unwrap();
    assert!(!existing.status.success());

    fs::remove_dir_all(&dir).unwrap();
}
