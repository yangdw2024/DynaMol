//! Weighted Histogram Analysis Method (WHAM) solver for Umbrella Sampling PMF reconstruction.
//!
//! Supports periodic and non-periodic reaction coordinates, direct ingestion of `dynamol run --pmf-out`
//! CSV files or `windows.json` manifests, log-space numerically stable fixed-point iteration,
//! and deterministic bootstrap error estimation.

mod cli;
mod io;
mod solver;

pub use cli::run;

use crate::KB;
use solver::{SplitMix64, min_image_delta, solve_wham_core, wrap_coord};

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
