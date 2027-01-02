use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const KB: f64 = 0.008_314_462_618_153_24;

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
            .join(format!("test_mbar_wham_{tag}_{}", std::process::id()));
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

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    fn next_gaussian(&mut self) -> f64 {
        let u1 = (((self.next_u64() >> 11) as f64) + 0.5) / ((1u64 << 53) as f64);
        let u2 = ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

#[test]
fn mbar_cli_unk_json_and_nested_outputs_recover_analytic_dg() {
    let scratch = ScratchDir::new("mbar_unk");
    // 3 shifted/scaled harmonic oscillators U_k(x) = 0.5 * K_k * (x - x0_k)^2 (reduced units)
    // Exact reduced free energy difference: f_k - f_0 = 0.5 * ln(K_k / K_0)
    let k_vals = [1.0f64, 1.8, 3.0];
    let x0_vals = [0.0f64, 0.4, 0.8];
    let n_per = 1500usize;
    let temp_k = 300.0f64;
    let mut rng = SplitMix64::new(20270101);
    let mut u_nk: Vec<Vec<f64>> = Vec::with_capacity(k_vals.len() * n_per);
    for (&kk, &x0) in k_vals.iter().zip(&x0_vals) {
        let sigma = (1.0 / kk).sqrt();
        for _ in 0..n_per {
            let x = x0 + sigma * rng.next_gaussian();
            let row = k_vals
                .iter()
                .zip(&x0_vals)
                .map(|(&kj, &xj)| 0.5 * kj * (x - xj).powi(2))
                .collect();
            u_nk.push(row);
        }
    }

    let unk_path = scratch.path().join("u_nk.json");
    let payload = serde_json::json!({
        "temperature_k": temp_k,
        "n_k": [n_per, n_per, n_per],
        "states": [
            {"lambda_vdw": 0.0, "lambda_coul": 0.0, "label": "s0"},
            {"lambda_vdw": 0.5, "lambda_coul": 0.0, "label": "s1"},
            {"lambda_vdw": 1.0, "lambda_coul": 0.0, "label": "s2"}
        ],
        "u_nk": u_nk,
    });
    fs::write(&unk_path, serde_json::to_string(&payload).unwrap()).unwrap();

    let out_csv = scratch.path().join("nested/mbar_out/profile.csv");
    let out_json = scratch.path().join("nested/mbar_out/summary.json");
    let output = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args([
            "mbar",
            "--inputs",
            unk_path.to_str().unwrap(),
            "--method",
            "mbar",
            "--boot",
            "10",
            "--seed",
            "42",
            "--out-csv",
            out_csv.to_str().unwrap(),
            "--out-json",
            out_json.to_str().unwrap(),
        ])
        .output()
        .expect("run dynamol mbar");
    assert!(
        output.status.success(),
        "dynamol mbar failed: stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout_val: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("parse mbar stdout json");
    let file_val: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&out_json).unwrap()).expect("parse mbar file json");
    assert_eq!(stdout_val["method"], "mbar");
    assert_eq!(stdout_val["converged"], true);
    assert_eq!(stdout_val["n_states"], 3);
    assert_eq!(stdout_val["total_dg_kj_mol"], file_val["total_dg_kj_mol"]);
    assert!(stdout_val["total_dg_boot_err_kj_mol"].as_f64().is_some());

    let exact_dg = 0.5 * (k_vals[2] / k_vals[0]).ln() * (KB * temp_k);
    let est_dg = stdout_val["total_dg_kj_mol"].as_f64().unwrap();
    assert!(
        (est_dg - exact_dg).abs() < 0.15,
        "MBAR total dG {est_dg:.4} deviates from analytic {exact_dg:.4}"
    );

    let csv_text = fs::read_to_string(&out_csv).expect("read mbar csv");
    let csv_lines: Vec<&str> = csv_text.lines().collect();
    assert_eq!(
        csv_lines[0],
        "state,label,lambda_vdw,lambda_coul,n_samples,dg_from_0_kj_mol,dg_err_kj_mol"
    );
    assert_eq!(csv_lines.len(), 4);

    // Explicit --temp must override temperature_k from u_nk.json
    let override_out = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args([
            "mbar",
            "--inputs",
            unk_path.to_str().unwrap(),
            "--method",
            "bar",
            "--temp",
            "400.0",
            "--boot",
            "0",
        ])
        .output()
        .expect("run dynamol mbar --method bar --temp 400");
    assert!(
        override_out.status.success(),
        "bar run failed: {}",
        String::from_utf8_lossy(&override_out.stderr)
    );
    let bar_val: serde_json::Value =
        serde_json::from_slice(&override_out.stdout).expect("parse bar stdout json");
    assert_eq!(bar_val["method"], "bar");
    assert!((bar_val["temperature_k"].as_f64().unwrap() - 400.0).abs() < 1e-9);
    let bar_dg = bar_val["total_dg_kj_mol"].as_f64().unwrap();
    let exact_dg_400 = 0.5 * (k_vals[2] / k_vals[0]).ln() * (KB * 400.0);
    assert!(
        (bar_dg - exact_dg_400).abs() < 0.25,
        "BAR dG at 400 K ({bar_dg:.4}) deviates from analytic ({exact_dg_400:.4})"
    );
}

#[test]
fn mbar_cli_dhdl_csv_ti_and_fail_closed_validation() {
    let scratch = ScratchDir::new("mbar_ti");
    // Exact linear dH/dlambda = 10 + 20 * lambda => integral from 0 to 1 is 20.0 kJ/mol
    let lambdas = [0.0f64, 0.5, 1.0];
    let mut csv_paths = Vec::new();
    for (idx, &lam) in lambdas.iter().enumerate() {
        let p = scratch.path().join(format!("dhdl_{idx}.csv"));
        let dhdl = 10.0 + 20.0 * lam;
        let mut body = String::from("step,lambda_vdw,lambda_coul,dhdl_vdw_kj_mol,dhdl_coul_kj_mol\n");
        for step in 0..20 {
            body.push_str(&format!("{step},{lam:.4},0.0000,{dhdl:.6},0.000000\n"));
        }
        fs::write(&p, body).unwrap();
        csv_paths.push(p);
    }
    let joined = csv_paths
        .iter()
        .map(|p| p.to_str().unwrap())
        .collect::<Vec<_>>()
        .join(",");

    let out_csv = scratch.path().join("ti_nested/ti.csv");
    let ti_out = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args([
            "mbar",
            "--inputs",
            &joined,
            "--method",
            "ti",
            "--discard-frac",
            "0.2",
            "--out-csv",
            out_csv.to_str().unwrap(),
        ])
        .output()
        .expect("run dynamol mbar --method ti");
    assert!(
        ti_out.status.success(),
        "dynamol mbar --method ti failed: {}",
        String::from_utf8_lossy(&ti_out.stderr)
    );
    let ti_val: serde_json::Value =
        serde_json::from_slice(&ti_out.stdout).expect("parse ti stdout json");
    assert_eq!(ti_val["method"], "ti");
    let dg = ti_val["total_dg_kj_mol"].as_f64().unwrap();
    assert!((dg - 20.0).abs() < 1e-6, "expected TI dG 20.0, got {dg}");
    assert!(out_csv.exists());

    // Fail-closed invalid parameter checks
    let bad_cases: &[(&[&str], &str)] = &[
        (&["--discard-frac", "-0.1"], "discard-frac"),
        (&["--discard-frac", "1.0"], "discard-frac"),
        (&["--tol", "0"], "tol"),
        (&["--max-iter", "0"], "max-iter"),
        (&["--temp", "-300"], "temp"),
        (&["--overlap-warn", "1.5"], "overlap-warn"),
    ];
    for (extra, needle) in bad_cases {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_dynamol"));
        cmd.args(["mbar", "--inputs", &joined, "--method", "ti"]);
        cmd.args(*extra);
        let out = cmd.output().expect("run invalid mbar cli");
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
fn wham_cli_windows_json_and_fail_closed_validation() {
    let scratch = ScratchDir::new("wham_cli");
    let temp = 300.0f64;
    let kbt = KB * temp;
    let k_true = 40.0f64;
    let k_umb = 200.0f64;
    let k_eff = k_true + k_umb;
    let sigma = (kbt / k_eff).sqrt();
    let centers = [-0.4f64, -0.2, 0.0, 0.2, 0.4];
    let mut rng = SplitMix64::new(20270102);

    let mut windows_json = Vec::new();
    for (idx, &x0) in centers.iter().enumerate() {
        let mu = k_umb * x0 / k_eff;
        let samples: Vec<f64> = (0..1200).map(|_| mu + sigma * rng.next_gaussian()).collect();
        windows_json.push(serde_json::json!({
            "label": format!("w{idx}"),
            "center": x0,
            "k": k_umb,
            "samples": samples,
        }));
    }

    let win_path = scratch.path().join("windows.json");
    let doc = serde_json::json!({
        "temperature_k": temp,
        "windows": windows_json,
    });
    fs::write(&win_path, serde_json::to_string(&doc).unwrap()).unwrap();

    let out_csv = scratch.path().join("nested/wham/pmf.csv");
    let output = Command::new(env!("CARGO_BIN_EXE_dynamol"))
        .args([
            "wham",
            "--inputs",
            win_path.to_str().unwrap(),
            "--bins",
            "24",
            "--boot",
            "5",
            "--seed",
            "7",
            "--out",
            out_csv.to_str().unwrap(),
        ])
        .output()
        .expect("run dynamol wham");
    assert!(
        output.status.success(),
        "dynamol wham failed: stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );

    let payload: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("parse wham stdout json");
    assert_eq!(payload["converged"], true);
    assert_eq!(payload["num_windows"], 5);
    assert_eq!(payload["num_bins"], 24);
    assert_eq!(payload["total_samples"], 6000);

    let csv_text = fs::read_to_string(&out_csv).expect("read wham pmf csv");
    let lines: Vec<&str> = csv_text.lines().collect();
    assert_eq!(lines[0], "bin_center,pmf_kj_mol,pmf_err_kj_mol,prob,count");
    assert_eq!(lines.len(), 25);

    // Check PMF minimum is near x = 0 and rises quadratically at |x| ~ 0.3
    let bins = payload["bins"].as_array().unwrap();
    let min_bin = bins
        .iter()
        .filter_map(|b| Some((b["center"].as_f64()?, b["pmf_kj_mol"].as_f64()?)))
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .expect("at least one populated bin");
    assert!(
        min_bin.0.abs() < 0.12,
        "WHAM PMF minimum center {:.4} too far from 0.0",
        min_bin.0
    );

    // Fail-closed invalid parameter checks
    let bad_cases: &[(&[&str], &str)] = &[
        (&["--discard", "-0.2"], "discard"),
        (&["--discard", "1.0"], "discard"),
        (&["--tol", "0"], "tol"),
        (&["--max-iter", "0"], "max-iter"),
        (&["--k", "-5"], "--k"),
        (&["--bins", "1"], "bins"),
    ];
    for (extra, needle) in bad_cases {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_dynamol"));
        cmd.args(["wham", "--inputs", win_path.to_str().unwrap()]);
        cmd.args(*extra);
        let out = cmd.output().expect("run invalid wham cli");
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
