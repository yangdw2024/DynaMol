//! Weighted Histogram Analysis Method (WHAM) solver for Umbrella Sampling PMF reconstruction.
//!
//! Supports periodic and non-periodic reaction coordinates, direct ingestion of `dynamol run --pmf-out`
//! CSV files or `windows.json` manifests, log-space numerically stable fixed-point iteration,
//! and deterministic bootstrap error estimation.

use crate::KB;
use serde_json::{Value, json};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub struct UmbrellaWindow {
    pub center: f64,
    pub k: f64,
    pub samples: Vec<f64>,
    pub label: String,
}

#[derive(Clone, Debug)]
pub struct WhamConfig {
    pub temperature_k: f64,
    pub bins: usize,
    pub min_val: Option<f64>,
    pub max_val: Option<f64>,
    pub periodic: Option<f64>,
    pub tol_kj_mol: f64,
    pub max_iter: usize,
    pub boot_samples: usize,
    pub seed: u64,
    pub discard_frac: f64,
}

impl Default for WhamConfig {
    fn default() -> Self {
        Self {
            temperature_k: 300.0,
            bins: 60,
            min_val: None,
            max_val: None,
            periodic: None,
            tol_kj_mol: 1e-8,
            max_iter: 100_000,
            boot_samples: 50,
            seed: 20261110,
            discard_frac: 0.0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct WhamBin {
    pub center: f64,
    pub pmf_kj_mol: Option<f64>,
    pub pmf_err_kj_mol: Option<f64>,
    pub prob: f64,
    pub count: usize,
}

#[derive(Clone, Debug)]
pub struct WhamResult {
    pub bins: Vec<WhamBin>,
    pub window_free_energies_kj_mol: Vec<f64>,
    pub iterations: usize,
    pub converged: bool,
    pub max_delta_kj_mol: f64,
    pub min_val: f64,
    pub max_val: f64,
    pub total_samples: usize,
}

#[inline]
fn min_image_delta(x: f64, x0: f64, periodic: Option<f64>) -> f64 {
    let d = x - x0;
    if let Some(period) = periodic {
        d - period * (d / period).round()
    } else {
        d
    }
}

#[inline]
fn wrap_coord(x: f64, lo: f64, periodic: Option<f64>) -> f64 {
    if let Some(period) = periodic {
        let mut v = (x - lo).rem_euclid(period);
        if v >= period {
            v -= period;
        }
        lo + v
    } else {
        x
    }
}

fn log_sum_exp(vals: &[f64]) -> f64 {
    let mut m = f64::NEG_INFINITY;
    for &v in vals {
        if v > m {
            m = v;
        }
    }
    if !m.is_finite() {
        return f64::NEG_INFINITY;
    }
    let mut s = 0.0;
    for &v in vals {
        if v.is_finite() {
            s += (v - m).exp();
        }
    }
    m + s.ln()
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
    fn next_usize(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }
}

type WhamCoreOutput = (Vec<Option<f64>>, Vec<f64>, Vec<f64>, usize, bool, f64);

/// Core log-space WHAM solver given precomputed bin counts `h_total` (len M),
/// per-window sample counts `n_win` (len S), and dimensionless bias matrix `beta_u[i][j]` (S x M).
fn solve_wham_core(
    h_total: &[usize],
    n_win: &[usize],
    beta_u: &[Vec<f64>],
    beta: f64,
    tol_kj_mol: f64,
    max_iter: usize,
    init_f: Option<&[f64]>,
) -> WhamCoreOutput {
    let s = n_win.len();
    let m = h_total.len();
    let mut f = if let Some(f0) = init_f {
        f0.to_vec()
    } else {
        vec![0.0; s]
    };
    let mut f_new = vec![0.0; s];
    let mut ln_p = vec![f64::NEG_INFINITY; m];
    let mut buf_s = vec![0.0; s];
    let mut buf_m = vec![0.0; m];
    let ln_n: Vec<f64> = n_win
        .iter()
        .map(|&n| if n > 0 { (n as f64).ln() } else { f64::NEG_INFINITY })
        .collect();

    let mut converged = false;
    let mut iters = 0usize;
    let mut max_delta_kj = f64::INFINITY;
    let tol_beta = tol_kj_mol * beta;

    for it in 1..=max_iter {
        iters = it;
        // Step 1: ln P_j = ln H_j - logsumexp_i (ln N_i + f_i - beta U_ij)
        for j in 0..m {
            if h_total[j] == 0 {
                ln_p[j] = f64::NEG_INFINITY;
                continue;
            }
            for i in 0..s {
                buf_s[i] = if n_win[i] > 0 {
                    ln_n[i] + f[i] - beta_u[i][j]
                } else {
                    f64::NEG_INFINITY
                };
            }
            let ln_denom = log_sum_exp(&buf_s);
            ln_p[j] = (h_total[j] as f64).ln() - ln_denom;
        }
        // Normalize P_j so sum_j P_j = 1
        let ln_z = log_sum_exp(&ln_p);
        if ln_z.is_finite() {
            for v in &mut ln_p {
                if v.is_finite() {
                    *v -= ln_z;
                }
            }
        }
        // Step 2: f_i_new = -logsumexp_j (ln P_j - beta U_ij)
        for i in 0..s {
            for j in 0..m {
                buf_m[j] = if ln_p[j].is_finite() {
                    ln_p[j] - beta_u[i][j]
                } else {
                    f64::NEG_INFINITY
                };
            }
            let lse = log_sum_exp(&buf_m);
            f_new[i] = if lse.is_finite() { -lse } else { f[i] };
        }
        // Gauge fix f_0 = 0
        let f0 = f_new[0];
        for v in &mut f_new {
            *v -= f0;
        }
        let mut max_diff = 0.0f64;
        for i in 0..s {
            let d = (f_new[i] - f[i]).abs();
            if d > max_diff {
                max_diff = d;
            }
            f[i] = f_new[i];
        }
        max_delta_kj = max_diff / beta;
        if max_diff <= tol_beta {
            converged = true;
            break;
        }
    }

    let mut prob = vec![0.0; m];
    let mut pmf = vec![None; m];
    let mut min_pmf = f64::INFINITY;
    for j in 0..m {
        if h_total[j] > 0 && ln_p[j].is_finite() {
            prob[j] = ln_p[j].exp();
            let a = -ln_p[j] / beta;
            pmf[j] = Some(a);
            if a < min_pmf {
                min_pmf = a;
            }
        }
    }
    if min_pmf.is_finite() {
        for a in pmf.iter_mut().flatten() {
            *a -= min_pmf;
        }
    }
    let f_kj: Vec<f64> = f.iter().map(|&v| v / beta).collect();
    (pmf, prob, f_kj, iters, converged, max_delta_kj)
}

pub fn solve_wham(windows: &[UmbrellaWindow], cfg: &WhamConfig) -> Result<WhamResult, String> {
    if windows.is_empty() {
        return Err("WHAM requires at least 1 umbrella window".into());
    }
    if !(cfg.temperature_k.is_finite() && cfg.temperature_k > 0.0) {
        return Err("WHAM temperature must be finite and positive".into());
    }
    if cfg.bins < 2 {
        return Err("WHAM --bins must be >= 2".into());
    }
    if !(cfg.tol_kj_mol.is_finite() && cfg.tol_kj_mol > 0.0) {
        return Err("WHAM --tol must be finite and > 0".into());
    }
    if cfg.max_iter == 0 {
        return Err("WHAM --max-iter must be >= 1".into());
    }
    if !(cfg.discard_frac.is_finite() && (0.0..1.0).contains(&cfg.discard_frac)) {
        return Err("WHAM --discard must be finite and in [0.0, 1.0)".into());
    }
    if let Some(p) = cfg.periodic
        && !(p.is_finite() && p > 0.0)
    {
        return Err("WHAM --periodic period must be finite and positive".into());
    }

    let beta = 1.0 / (KB * cfg.temperature_k);
    let mut trimmed_samples: Vec<Vec<f64>> = Vec::with_capacity(windows.len());
    let mut total_samples = 0usize;
    let mut data_min = f64::INFINITY;
    let mut data_max = f64::NEG_INFINITY;

    for w in windows {
        if !(w.center.is_finite() && w.k.is_finite() && w.k >= 0.0) {
            return Err(format!(
                "invalid window '{}' parameters: center={}, k={}",
                w.label, w.center, w.k
            ));
        }
        let skip = ((w.samples.len() as f64) * cfg.discard_frac.clamp(0.0, 0.95)).floor() as usize;
        let sl = &w.samples[skip.min(w.samples.len())..];
        if sl.is_empty() {
            return Err(format!("window '{}' has 0 samples after discard", w.label));
        }
        for &x in sl {
            if !x.is_finite() {
                return Err(format!("non-finite sample in window '{}'", w.label));
            }
            if x < data_min {
                data_min = x;
            }
            if x > data_max {
                data_max = x;
            }
        }
        total_samples += sl.len();
        trimmed_samples.push(sl.to_vec());
    }

    let (lo, hi) = if let Some(period) = cfg.periodic {
        let lo = cfg.min_val.unwrap_or(0.0);
        let hi = cfg.max_val.unwrap_or(lo + period);
        (lo, hi)
    } else {
        let lo = cfg.min_val.unwrap_or(data_min);
        let hi = cfg.max_val.unwrap_or(data_max);
        if (hi - lo).abs() < 1e-12 {
            (lo - 0.5, hi + 0.5)
        } else {
            (lo, hi)
        }
    };
    if !hi.is_finite() || !lo.is_finite() || hi <= lo {
        return Err(format!("WHAM histogram max ({hi}) must be > min ({lo})"));
    }

    let m = cfg.bins;
    let dx = (hi - lo) / (m as f64);
    let centers: Vec<f64> = (0..m).map(|j| lo + (j as f64 + 0.5) * dx).collect();

    let bin_of = |x: f64| -> Option<usize> {
        let xw = wrap_coord(x, lo, cfg.periodic);
        if xw < lo || xw > hi {
            return None;
        }
        let idx = ((xw - lo) / dx).floor() as isize;
        let idx = if idx >= m as isize {
            if cfg.periodic.is_some() {
                0
            } else {
                m - 1
            }
        } else if idx < 0 {
            return None;
        } else {
            idx as usize
        };
        Some(idx)
    };

    let mut h_total = vec![0usize; m];
    let mut n_win = Vec::with_capacity(windows.len());
    let mut window_bins: Vec<Vec<usize>> = Vec::with_capacity(windows.len());
    for samples in &trimmed_samples {
        let mut wb = Vec::with_capacity(samples.len());
        for &x in samples {
            if let Some(b) = bin_of(x) {
                h_total[b] += 1;
                wb.push(b);
            }
        }
        n_win.push(wb.len());
        window_bins.push(wb);
    }
    let binned_samples: usize = n_win.iter().sum();
    if binned_samples == 0 {
        return Err("WHAM histogram has 0 samples within [min, max] bounds".into());
    }

    let mut beta_u = vec![vec![0.0; m]; windows.len()];
    for (i, w) in windows.iter().enumerate() {
        for j in 0..m {
            let d = min_image_delta(centers[j], w.center, cfg.periodic);
            beta_u[i][j] = beta * 0.5 * w.k * d * d;
        }
    }

    let (pmf, prob, f_kj, iterations, converged, max_delta_kj) = solve_wham_core(
        &h_total,
        &n_win,
        &beta_u,
        beta,
        cfg.tol_kj_mol,
        cfg.max_iter,
        None,
    );

    let f_init_beta: Vec<f64> = f_kj.iter().map(|&v| v * beta).collect();
    let mut pmf_err = vec![None; m];

    if cfg.boot_samples >= 2 {
        let mut rng = SplitMix64::new(cfg.seed);
        let mut boot_vals: Vec<Vec<f64>> = vec![Vec::with_capacity(cfg.boot_samples); m];
        let mut h_boot = vec![0usize; m];
        for _ in 0..cfg.boot_samples {
            h_boot.fill(0);
            for wb in &window_bins {
                let n = wb.len();
                for _ in 0..n {
                    let b = wb[rng.next_usize(n)];
                    h_boot[b] += 1;
                }
            }
            let (b_pmf, _, _, _, _, _) = solve_wham_core(
                &h_boot,
                &n_win,
                &beta_u,
                beta,
                cfg.tol_kj_mol.max(1e-7),
                cfg.max_iter.min(20_000),
                Some(&f_init_beta),
            );
            // Align additive offset to main PMF over mutually populated bins
            let mut sum_diff = 0.0;
            let mut cnt = 0usize;
            for j in 0..m {
                if let (Some(a_ref), Some(a_b)) = (pmf[j], b_pmf[j]) {
                    sum_diff += a_ref - a_b;
                    cnt += 1;
                }
            }
            let shift = if cnt > 0 { sum_diff / (cnt as f64) } else { 0.0 };
            for j in 0..m {
                if let Some(a_b) = b_pmf[j] {
                    boot_vals[j].push(a_b + shift);
                }
            }
        }
        for j in 0..m {
            let vals = &boot_vals[j];
            if vals.len() >= 2 {
                let mean = vals.iter().sum::<f64>() / (vals.len() as f64);
                let var = vals.iter().map(|&v| (v - mean).powi(2)).sum::<f64>()
                    / ((vals.len() - 1) as f64);
                pmf_err[j] = Some(var.sqrt());
            } else if pmf[j].is_some() {
                pmf_err[j] = Some(0.0);
            }
        }
    }

    let bins: Vec<WhamBin> = (0..m)
        .map(|j| WhamBin {
            center: centers[j],
            pmf_kj_mol: pmf[j],
            pmf_err_kj_mol: pmf_err[j],
            prob: prob[j],
            count: h_total[j],
        })
        .collect();

    Ok(WhamResult {
        bins,
        window_free_energies_kj_mol: f_kj,
        iterations,
        converged,
        max_delta_kj_mol: max_delta_kj,
        min_val: lo,
        max_val: hi,
        total_samples,
    })
}

fn simple_glob_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star_p, mut star_t) = (None, 0usize);
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_p = Some(pi);
            pi += 1;
            star_t = ti;
        } else if let Some(sp) = star_p {
            pi = sp + 1;
            star_t += 1;
            ti = star_t;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

fn expand_input_spec(spec: &str) -> Result<Vec<PathBuf>, String> {
    let mut out = Vec::new();
    for token in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        if token.contains('*') || token.contains('?') {
            let p = Path::new(token);
            let dir = p
                .parent()
                .filter(|d| !d.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            let pat = p
                .file_name()
                .and_then(|s| s.to_str())
                .ok_or_else(|| format!("invalid glob pattern '{token}'"))?;
            let entries = fs::read_dir(dir)
                .map_err(|e| format!("failed to read directory {}: {e}", dir.display()))?;
            let mut matched = Vec::new();
            for entry in entries.flatten() {
                if let Some(name) = entry.file_name().to_str()
                    && simple_glob_match(pat, name)
                {
                    matched.push(entry.path());
                }
            }
            matched.sort();
            if matched.is_empty() {
                return Err(format!("glob '{token}' matched 0 files"));
            }
            out.extend(matched);
        } else {
            out.push(PathBuf::from(token));
        }
    }
    Ok(out)
}

fn load_pmf_csv(path: &Path, default_k: Option<f64>) -> Result<UmbrellaWindow, String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    let mut samples = Vec::new();
    let mut z0_opt: Option<f64> = None;
    let mut k_sum = 0.0f64;
    let mut k_cnt = 0usize;
    let mut header_k: Option<f64> = None;

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('#') || line.starts_with('@') {
            for tok in line.split_whitespace() {
                if let Some(v) = tok.strip_prefix("z0=").or_else(|| tok.strip_prefix("x0="))
                    && let Ok(parsed) = v.parse::<f64>()
                {
                    z0_opt = Some(parsed);
                } else if let Some(v) = tok.strip_prefix("k=")
                    && let Ok(parsed) = v.parse::<f64>()
                {
                    header_k = Some(parsed);
                }
            }
            continue;
        }
        if line.starts_with("step,") || line.starts_with("time") {
            continue;
        }
        let cols: Vec<&str> = if line.contains(',') {
            line.split(',').map(str::trim).collect()
        } else {
            line.split_whitespace().collect()
        };
        if cols.len() >= 6 {
            // DynaMol --pmf-out format: step,time_ps,z_com_nm,z0_nm,u_umbrella_kj,force_z_kj_mol_nm
            let z: f64 = cols[2]
                .parse()
                .map_err(|_| format!("bad z_com_nm in {}: '{line}'", path.display()))?;
            let z0: f64 = cols[3]
                .parse()
                .map_err(|_| format!("bad z0_nm in {}: '{line}'", path.display()))?;
            let u: f64 = cols[4]
                .parse()
                .map_err(|_| format!("bad u_umbrella_kj in {}: '{line}'", path.display()))?;
            samples.push(z);
            z0_opt = Some(z0);
            let dz = z - z0;
            if dz.abs() > 1e-7 && u >= 0.0 {
                k_sum += 2.0 * u / (dz * dz);
                k_cnt += 1;
            }
        } else if cols.len() == 2 {
            // Generic 2-column: time, coord
            let x: f64 = cols[1]
                .parse()
                .map_err(|_| format!("bad coord in {}: '{line}'", path.display()))?;
            samples.push(x);
        } else if cols.len() == 1 {
            let x: f64 = cols[0]
                .parse()
                .map_err(|_| format!("bad coord in {}: '{line}'", path.display()))?;
            samples.push(x);
        }
    }

    let center = z0_opt.ok_or_else(|| {
        format!(
            "could not infer umbrella center z0 from {} (use windows.json or # z0=... header)",
            path.display()
        )
    })?;
    let k = if let Some(hk) = header_k {
        hk
    } else if k_cnt > 0 {
        k_sum / (k_cnt as f64)
    } else if let Some(dk) = default_k {
        dk
    } else {
        return Err(format!(
            "could not infer force constant k from {} (pass --k or use windows.json)",
            path.display()
        ));
    };

    Ok(UmbrellaWindow {
        center,
        k,
        samples,
        label: path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("window")
            .to_string(),
    })
}

fn load_windows_json(
    path: &Path,
    periodic_override: &mut Option<f64>,
    temp_override: Option<&mut f64>,
) -> Result<Vec<UmbrellaWindow>, String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    let val: Value = serde_json::from_str(&text)
        .map_err(|e| format!("invalid JSON in {}: {e}", path.display()))?;
    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));

    let arr = if let Some(a) = val.as_array() {
        a
    } else if let Some(obj) = val.as_object() {
        if periodic_override.is_none()
            && let Some(p) = obj.get("periodic").and_then(Value::as_f64)
        {
            *periodic_override = Some(p);
        }
        if let Some(t_out) = temp_override
            && let Some(tk) = obj.get("temperature_k").and_then(Value::as_f64)
            && tk.is_finite()
            && tk > 0.0
        {
            *t_out = tk;
        }
        obj.get("windows")
            .and_then(Value::as_array)
            .ok_or_else(|| format!("{} missing 'windows' array", path.display()))?
    } else {
        return Err(format!("{} must be a JSON object or array", path.display()));
    };

    let mut windows = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let obj = item
            .as_object()
            .ok_or_else(|| format!("window[{idx}] must be a JSON object"))?;
        let center = obj
            .get("z0")
            .or_else(|| obj.get("x0"))
            .or_else(|| obj.get("center"))
            .and_then(Value::as_f64);
        let k = obj
            .get("k")
            .or_else(|| obj.get("force_constant"))
            .and_then(Value::as_f64);
        let label = obj
            .get("label")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| format!("win_{idx}"));

        if let Some(samples_arr) = obj.get("samples").and_then(Value::as_array) {
            let mut samples = Vec::with_capacity(samples_arr.len());
            for v in samples_arr {
                samples.push(
                    v.as_f64()
                        .ok_or_else(|| format!("non-numeric sample in window[{idx}]"))?,
                );
            }
            windows.push(UmbrellaWindow {
                center: center.ok_or_else(|| format!("window[{idx}] missing z0/x0/center"))?,
                k: k.ok_or_else(|| format!("window[{idx}] missing k"))?,
                samples,
                label,
            });
        } else if let Some(csv_rel) = obj
            .get("csv")
            .or_else(|| obj.get("file"))
            .or_else(|| obj.get("path"))
            .and_then(Value::as_str)
        {
            let csv_path = {
                let p = PathBuf::from(csv_rel);
                if p.is_absolute() { p } else { base_dir.join(p) }
            };
            let mut w = load_pmf_csv(&csv_path, k)?;
            if let Some(c) = center {
                w.center = c;
            }
            if let Some(kv) = k {
                w.k = kv;
            }
            w.label = label;
            windows.push(w);
        } else {
            return Err(format!(
                "window[{idx}] must specify either 'samples' array or 'csv'/'file'/'path'"
            ));
        }
    }
    Ok(windows)
}

pub fn run(args: &[String]) -> Result<(), String> {
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        println!(
            "usage: dynamol wham --inputs <windows.json|pmf_*.csv> [--temp 300] [--bins 60] [--boot 50] [--periodic <period>] [--min <val>] [--max <val>] [--tol 1e-8] [--max-iter 100000] [--discard 0.0] [--k <default_k>] [--seed 20261110] [--out <pmf.csv>]"
        );
        return Ok(());
    }

    let mut input_specs: Vec<String> = Vec::new();
    let mut cfg = WhamConfig::default();
    let mut out_csv: Option<PathBuf> = None;
    let mut default_k: Option<f64> = None;
    let mut temp_explicit = false;

    let next = |i: usize| -> Result<&str, String> {
        args.get(i + 1)
            .map(String::as_str)
            .ok_or_else(|| format!("missing value for {}", args[i]))
    };

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--inputs" | "-i" => {
                input_specs.push(next(i)?.to_string());
                i += 2;
            }
            "--temp" | "-T" => {
                cfg.temperature_k = next(i)?.parse().map_err(|_| "bad --temp")?;
                temp_explicit = true;
                i += 2;
            }
            "--bins" => {
                cfg.bins = next(i)?.parse().map_err(|_| "bad --bins")?;
                i += 2;
            }
            "--boot" => {
                cfg.boot_samples = next(i)?.parse().map_err(|_| "bad --boot")?;
                i += 2;
            }
            "--periodic" => {
                cfg.periodic = Some(next(i)?.parse().map_err(|_| "bad --periodic")?);
                i += 2;
            }
            "--min" => {
                cfg.min_val = Some(next(i)?.parse().map_err(|_| "bad --min")?);
                i += 2;
            }
            "--max" => {
                cfg.max_val = Some(next(i)?.parse().map_err(|_| "bad --max")?);
                i += 2;
            }
            "--tol" => {
                cfg.tol_kj_mol = next(i)?.parse().map_err(|_| "bad --tol")?;
                i += 2;
            }
            "--max-iter" => {
                cfg.max_iter = next(i)?.parse().map_err(|_| "bad --max-iter")?;
                i += 2;
            }
            "--discard" => {
                cfg.discard_frac = next(i)?.parse().map_err(|_| "bad --discard")?;
                i += 2;
            }
            "--seed" => {
                cfg.seed = next(i)?.parse().map_err(|_| "bad --seed")?;
                i += 2;
            }
            "--k" => {
                default_k = Some(next(i)?.parse().map_err(|_| "bad --k")?);
                i += 2;
            }
            "--out" | "-o" => {
                out_csv = Some(PathBuf::from(next(i)?));
                i += 2;
            }
            other if !other.starts_with('-') => {
                input_specs.push(other.to_string());
                i += 1;
            }
            other => return Err(format!("unknown flag for `dynamol wham`: {other}")),
        }
    }

    if input_specs.is_empty() {
        return Err("missing --inputs <windows.json|pmf_*.csv>".into());
    }
    if let Some(k) = default_k
        && !(k.is_finite() && k >= 0.0)
    {
        return Err("WHAM --k must be finite and >= 0".into());
    }

    let mut windows = Vec::new();
    for spec in &input_specs {
        let paths = expand_input_spec(spec)?;
        for path in paths {
            let is_json = path
                .extension()
                .and_then(|s| s.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("json"));
            if is_json {
                let t_mut = if temp_explicit { None } else { Some(&mut cfg.temperature_k) };
                let mut w = load_windows_json(&path, &mut cfg.periodic, t_mut)?;
                windows.append(&mut w);
            } else {
                windows.push(load_pmf_csv(&path, default_k)?);
            }
        }
    }

    let res = solve_wham(&windows, &cfg)?;

    if let Some(ref csv_path) = out_csv {
        if let Some(parent) = csv_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create dir {}: {e}", parent.display()))?;
        }
        let f = File::create(csv_path)
            .map_err(|e| format!("failed to create {}: {e}", csv_path.display()))?;
        let mut w = BufWriter::new(f);
        writeln!(w, "bin_center,pmf_kj_mol,pmf_err_kj_mol,prob,count")
            .map_err(|e| format!("write error: {e}"))?;
        for b in &res.bins {
            let pmf_str = b
                .pmf_kj_mol
                .map(|v| format!("{v:.8}"))
                .unwrap_or_else(|| "NaN".to_string());
            let err_str = b
                .pmf_err_kj_mol
                .map(|v| format!("{v:.8}"))
                .unwrap_or_else(|| "0.0".to_string());
            writeln!(w, "{:.8},{},{},{:.10e},{}", b.center, pmf_str, err_str, b.prob, b.count)
                .map_err(|e| format!("write error: {e}"))?;
        }
        w.flush().map_err(|e| format!("write error: {e}"))?;
    }

    let bins_json: Vec<Value> = res
        .bins
        .iter()
        .map(|b| {
            json!({
                "center": b.center,
                "pmf_kj_mol": b.pmf_kj_mol,
                "pmf_err_kj_mol": b.pmf_err_kj_mol,
                "prob": b.prob,
                "count": b.count,
            })
        })
        .collect();

    let payload = json!({
        "temperature_k": cfg.temperature_k,
        "periodic": cfg.periodic,
        "num_windows": windows.len(),
        "total_samples": res.total_samples,
        "num_bins": res.bins.len(),
        "min_val": res.min_val,
        "max_val": res.max_val,
        "iterations": res.iterations,
        "converged": res.converged,
        "max_delta_kj_mol": res.max_delta_kj_mol,
        "boot_samples": cfg.boot_samples,
        "window_free_energies_kj_mol": res.window_free_energies_kj_mol,
        "pmf_csv": out_csv.as_ref().map(|p| p.display().to_string()),
        "bins": bins_json,
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn box_muller(rng: &mut SplitMix64) -> f64 {
        let u1 = ((rng.next_u64() >> 11) as f64 + 0.5) / ((1u64 << 53) as f64);
        let u2 = ((rng.next_u64() >> 11) as f64 + 0.5) / ((1u64 << 53) as f64);
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    #[test]
    fn wham_recovers_exact_harmonic_pmf_and_window_free_energies() {
        // Underlying true potential: V(x) = 0.5 * k_true * x^2
        // Window i has bias 0.5 * k_umb * (x - x0_i)^2
        // Total potential is harmonic with k_eff = k_true + k_umb,
        // mean mu_i = k_umb * x0_i / k_eff, variance = kBT / k_eff.
        let temp = 300.0;
        let kbt = KB * temp;
        let k_true = 40.0; // kJ / (mol nm^2)
        let k_umb = 200.0;
        let k_eff = k_true + k_umb;
        let sigma = (kbt / k_eff).sqrt();

        let mut rng = SplitMix64::new(1234567);
        let centers: Vec<f64> = (-6..=6).map(|i| i as f64 * 0.1).collect();
        let mut windows = Vec::new();
        for (idx, &x0) in centers.iter().enumerate() {
            let mu = k_umb * x0 / k_eff;
            let mut samples = Vec::with_capacity(20_000);
            for _ in 0..20_000 {
                samples.push(mu + sigma * box_muller(&mut rng));
            }
            windows.push(UmbrellaWindow {
                center: x0,
                k: k_umb,
                samples,
                label: format!("w{idx}"),
            });
        }

        let cfg = WhamConfig {
            temperature_k: temp,
            bins: 60,
            min_val: Some(-1.0),
            max_val: Some(1.0),
            periodic: None,
            tol_kj_mol: 1e-9,
            max_iter: 100_000,
            boot_samples: 20,
            seed: 42,
            discard_frac: 0.0,
        };
        let res = solve_wham(&windows, &cfg).expect("wham solve");
        assert!(res.converged, "WHAM did not converge");

        // Compare reconstructed PMF (aligned by additive constant) against exact 0.5 * k_true * x^2
        let mut diffs = Vec::new();
        for b in &res.bins {
            if b.center.abs() <= 0.45
                && let Some(a) = b.pmf_kj_mol
            {
                let a_exact = 0.5 * k_true * b.center * b.center;
                diffs.push(a - a_exact);
                assert!(b.pmf_err_kj_mol.is_some());
            }
        }
        let mean_shift = diffs.iter().sum::<f64>() / (diffs.len() as f64);
        let max_err = diffs
            .iter()
            .map(|&d| (d - mean_shift).abs())
            .fold(0.0f64, f64::max);
        let rmse = (diffs.iter().map(|&d| (d - mean_shift).powi(2)).sum::<f64>()
            / (diffs.len() as f64))
            .sqrt();
        assert!(
            max_err < 0.15 && rmse < 0.06,
            "harmonic PMF max_err={max_err:.4}, rmse={rmse:.4} kJ/mol exceeds tolerance"
        );
        // Also verify exact analytical window free energy differences:
        // F_i - F_0 = 0.5 * (k_true * k_umb / (k_true + k_umb)) * (x0_i^2 - x0_0^2)
        let k_red = k_true * k_umb / k_eff;
        let x0_0 = centers[0];
        for (i, &f_i) in res.window_free_energies_kj_mol.iter().enumerate() {
            let f_exact = 0.5 * k_red * (centers[i].powi(2) - x0_0.powi(2));
            assert!(
                (f_i - f_exact).abs() < 0.15,
                "window {i} free energy {f_i:.4} vs exact {f_exact:.4} kJ/mol"
            );
        }
    }

    #[test]
    fn wham_handles_periodic_dihedral_coordinate() {
        // Periodic potential V(phi) = 4.0 * (1 - cos(phi)) on [0, 2*pi)
        let temp = 300.0;
        let kbt = KB * temp;
        let period = 2.0 * std::f64::consts::PI;
        let k_umb = 30.0;
        let mut rng = SplitMix64::new(98765);
        let n_win = 16;
        let mut windows = Vec::new();
        for wi in 0..n_win {
            let x0 = (wi as f64) * period / (n_win as f64);
            // Metropolis-Hastings sampling of V(x) + 0.5 * k_umb * d_min(x, x0)^2
            let mut x = x0;
            let energy = |val: f64| {
                let d = min_image_delta(val, x0, Some(period));
                4.0 * (1.0 - val.cos()) + 0.5 * k_umb * d * d
            };
            let mut e_cur = energy(x);
            let mut samples = Vec::with_capacity(3000);
            for step in 0..4000 {
                let x_prop = (x + 0.25 * box_muller(&mut rng)).rem_euclid(period);
                let e_prop = energy(x_prop);
                let u = ((rng.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
                if e_prop <= e_cur || u < (-(e_prop - e_cur) / kbt).exp() {
                    x = x_prop;
                    e_cur = e_prop;
                }
                if step >= 1000 {
                    samples.push(x);
                }
            }
            windows.push(UmbrellaWindow {
                center: x0,
                k: k_umb,
                samples,
                label: format!("p{wi}"),
            });
        }
        let cfg = WhamConfig {
            temperature_k: temp,
            bins: 36,
            min_val: Some(0.0),
            max_val: Some(period),
            periodic: Some(period),
            tol_kj_mol: 1e-8,
            max_iter: 100_000,
            boot_samples: 10,
            seed: 7,
            discard_frac: 0.0,
        };
        let res = solve_wham(&windows, &cfg).expect("periodic wham");
        assert!(res.converged);
        // Check barrier height around phi = pi is ~8.0 kJ/mol
        let barrier = res
            .bins
            .iter()
            .filter_map(|b| b.pmf_kj_mol)
            .fold(0.0f64, f64::max);
        assert!(
            (barrier - 8.0).abs() < 0.6,
            "periodic barrier {barrier:.3} kJ/mol deviates from exact 8.0 kJ/mol"
        );
    }
}
