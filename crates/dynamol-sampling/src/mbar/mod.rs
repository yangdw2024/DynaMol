//! Multi-state Bennett Acceptance Ratio (MBAR), Bennett Acceptance Ratio (BAR), and
//! Thermodynamic Integration (TI) free energy estimators in pure f64.
//!
//! Features:
//! - Log-space overflow-free self-consistent MBAR solver (Shirts & Chodera 2008)
//! - Exact pairwise BAR solver (Bennett 1976) with analytical asymptotic variance
//! - Trapezoidal TI estimator from `dhdl_*.csv` files
//! - Analytical MBAR asymptotic covariance matrix via Jacobi eigendecomposition of the
//!   symmetric overlap operator `S = N^{1/2} W^T W N^{1/2}`
//! - Klimovich-Shirts-Mobley phase-space overlap matrix `O_{ij}` with low-overlap diagnostics
//! - Deterministic bootstrap uncertainty estimation
//! - Direct ingestion of `dynamol run --dhdl-out --fep-eval-lambdas` CSV files and `u_nk.json`


mod cli;
mod io;
mod solver;

pub use cli::run;
pub use io::{load_dhdl_csvs, load_unk_json};
pub use solver::solve_bar_pair;

use crate::KB;
use solver::{SplitMix64, compute_mbar_overlap_and_cov, solve_mbar_core};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FreeEnergyMethod {
    Mbar,
    Bar,
    Ti,
}

impl FreeEnergyMethod {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Mbar => "mbar",
            Self::Bar => "bar",
            Self::Ti => "ti",
        }
    }
}

#[derive(Clone, Debug)]
pub struct StateMetadata {
    #[allow(dead_code)]
    pub index: usize,
    pub lambda_vdw: f64,
    pub lambda_coul: f64,
    pub label: String,
}

/// Complete multi-state dataset for MBAR / BAR / TI.
#[derive(Clone, Debug)]
pub struct MultiStateDataset {
    pub temperature_k: f64,
    pub states: Vec<StateMetadata>,
    /// Number of samples drawn from each state `k in 0..K`.
    pub n_k: Vec<usize>,
    /// Reduced potential energy matrix `u_nk[n][k] = beta * U_k(x_n)` (length `N_total`, each row len `K`).
    /// Samples are ordered contiguously by originating state `0..K`.
    pub u_nk: Vec<Vec<f64>>,
    /// Optional per-state `dH/dlambda_vdw` and `dH/dlambda_coul` samples (kJ/mol) for exact 2D path TI.
    pub dhdl_vdw_per_state: Vec<Vec<f64>>,
    pub dhdl_coul_per_state: Vec<Vec<f64>>,
}

#[derive(Clone, Debug)]
pub struct MbarConfig {
    pub method: FreeEnergyMethod,
    pub temperature_k: f64,
    pub tol: f64,
    pub max_iter: usize,
    pub boot_samples: usize,
    pub seed: u64,
    pub discard_frac: f64,
    pub overlap_warn_threshold: f64,
}

impl Default for MbarConfig {
    fn default() -> Self {
        Self {
            method: FreeEnergyMethod::Mbar,
            temperature_k: 300.0,
            tol: 1e-10,
            max_iter: 100_000,
            boot_samples: 50,
            seed: 20261111,
            discard_frac: 0.0,
            overlap_warn_threshold: 0.03,
        }
    }
}

#[derive(Clone, Debug)]
pub struct MbarResult {
    pub method: FreeEnergyMethod,
    pub temperature_k: f64,
    pub n_states: usize,
    pub n_k: Vec<usize>,
    /// Dimensionless free energies `f_k` with `f_0 = 0`.
    pub f_k: Vec<f64>,
    /// Free energies in kJ/mol relative to state 0.
    pub dg_from_0_kj_mol: Vec<f64>,
    /// Analytical asymptotic uncertainty of `dg_from_0_kj_mol` (kJ/mol).
    pub dg_from_0_err_kj_mol: Vec<f64>,
    /// Full pairwise `dG[i][j] = G_j - G_i` (kJ/mol).
    pub dg_matrix_kj_mol: Vec<Vec<f64>>,
    /// Full pairwise asymptotic error `sigma(G_j - G_i)` (kJ/mol).
    pub dg_err_matrix_kj_mol: Vec<Vec<f64>>,
    /// Optional bootstrap error `sigma_boot(G_j - G_i)` (kJ/mol).
    pub dg_boot_err_total_kj_mol: Option<f64>,
    /// Adjacent pairwise `dG_{k -> k+1}` (kJ/mol).
    pub adjacent_dg_kj_mol: Vec<f64>,
    /// Adjacent pairwise error (kJ/mol).
    pub adjacent_err_kj_mol: Vec<f64>,
    /// Total free energy difference `G_{K-1} - G_0` (kJ/mol).
    pub total_dg_kj_mol: f64,
    /// Analytical uncertainty on total `dG` (kJ/mol).
    pub total_dg_err_kj_mol: f64,
    /// Phase-space overlap matrix `O[i][j]` (`K x K`), empty for TI-only.
    pub overlap_matrix: Vec<Vec<f64>>,
    /// Diagnostic warnings for adjacent pairs with `O[k][k+1] < overlap_warn_threshold`.
    pub overlap_warnings: Vec<String>,
    pub iterations: usize,
    pub converged: bool,
    pub max_delta: f64,
}

/// Solve MBAR, BAR, or TI on a `MultiStateDataset`.
pub fn solve_free_energy(ds: &MultiStateDataset, cfg: &MbarConfig) -> Result<MbarResult, String> {
    let k_states = ds.states.len();
    if k_states < 2 {
        return Err("free energy estimation requires at least 2 states".into());
    }
    if !(cfg.temperature_k.is_finite() && cfg.temperature_k > 0.0) {
        return Err("temperature_k must be finite and > 0".into());
    }
    if !(cfg.tol.is_finite() && cfg.tol > 0.0) {
        return Err("tol must be finite and > 0".into());
    }
    if cfg.max_iter == 0 {
        return Err("max_iter must be >= 1".into());
    }
    if !(cfg.overlap_warn_threshold.is_finite()
        && (0.0..=1.0).contains(&cfg.overlap_warn_threshold))
    {
        return Err("overlap_warn_threshold must be finite and in [0.0, 1.0]".into());
    }
    let beta = 1.0 / (KB * cfg.temperature_k);
    let inv_beta = KB * cfg.temperature_k;

    match cfg.method {
        FreeEnergyMethod::Ti => {
            if ds.dhdl_vdw_per_state.len() != k_states || ds.dhdl_coul_per_state.len() != k_states {
                return Err("TI requires dhdl_vdw_per_state and dhdl_coul_per_state for every state".into());
            }
            let mean_sem = |vals: &[f64]| -> (f64, f64) {
                if vals.is_empty() {
                    return (0.0, 0.0);
                }
                let n = vals.len() as f64;
                let mean = vals.iter().sum::<f64>() / n;
                let var = if vals.len() > 1 {
                    vals.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / ((vals.len() - 1) as f64)
                } else {
                    0.0
                };
                (mean, (var / n).sqrt())
            };
            let mut means_v = Vec::with_capacity(k_states);
            let mut sems_v = Vec::with_capacity(k_states);
            let mut means_c = Vec::with_capacity(k_states);
            let mut sems_c = Vec::with_capacity(k_states);
            for k in 0..k_states {
                if ds.dhdl_vdw_per_state[k].is_empty() && ds.dhdl_coul_per_state[k].is_empty() {
                    return Err(format!("TI state {k} has 0 dhdl samples"));
                }
                let (mv, sv) = mean_sem(&ds.dhdl_vdw_per_state[k]);
                let (mc, sc) = mean_sem(&ds.dhdl_coul_per_state[k]);
                means_v.push(mv);
                sems_v.push(sv);
                means_c.push(mc);
                sems_c.push(sc);
            }
            // Exact 2D line integral along the (lambda_vdw, lambda_coul) path:
            // dG_k = 0.5*(<dH/dlv>_k + <dH/dlv>_{k+1})*dlv + 0.5*(<dH/dlc>_k + <dH/dlc>_{k+1})*dlc
            let mut dg_from_0 = vec![0.0; k_states];
            let mut dg_err_from_0 = vec![0.0; k_states];
            let mut adj_dg = Vec::with_capacity(k_states - 1);
            let mut adj_err = Vec::with_capacity(k_states - 1);
            let mut var_cum = 0.0;
            for k in 0..(k_states - 1) {
                let dlv = ds.states[k + 1].lambda_vdw - ds.states[k].lambda_vdw;
                let dlc = ds.states[k + 1].lambda_coul - ds.states[k].lambda_coul;
                let dg = 0.5 * dlv * (means_v[k] + means_v[k + 1])
                    + 0.5 * dlc * (means_c[k] + means_c[k + 1]);
                let v = (0.5 * dlv).powi(2) * (sems_v[k].powi(2) + sems_v[k + 1].powi(2))
                    + (0.5 * dlc).powi(2) * (sems_c[k].powi(2) + sems_c[k + 1].powi(2));
                adj_dg.push(dg);
                adj_err.push(v.sqrt());
                dg_from_0[k + 1] = dg_from_0[k] + dg;
                var_cum += v;
                dg_err_from_0[k + 1] = var_cum.sqrt();
            }
            let mut dg_mat = vec![vec![0.0; k_states]; k_states];
            let mut err_mat = vec![vec![0.0; k_states]; k_states];
            for i in 0..k_states {
                for j in 0..k_states {
                    dg_mat[i][j] = dg_from_0[j] - dg_from_0[i];
                    let lo = i.min(j);
                    let hi = i.max(j);
                    let v_ij: f64 = (lo..hi).map(|m| adj_err[m].powi(2)).sum();
                    err_mat[i][j] = v_ij.sqrt();
                }
            }
            let f_k: Vec<f64> = dg_from_0.iter().map(|&g| g * beta).collect();
            let total_dg = dg_from_0[k_states - 1];
            let total_err = dg_err_from_0[k_states - 1];
            Ok(MbarResult {
                method: FreeEnergyMethod::Ti,
                temperature_k: cfg.temperature_k,
                n_states: k_states,
                n_k: ds.n_k.clone(),
                f_k,
                dg_from_0_kj_mol: dg_from_0,
                dg_from_0_err_kj_mol: dg_err_from_0,
                dg_matrix_kj_mol: dg_mat,
                dg_err_matrix_kj_mol: err_mat,
                dg_boot_err_total_kj_mol: None,
                adjacent_dg_kj_mol: adj_dg,
                adjacent_err_kj_mol: adj_err,
                total_dg_kj_mol: total_dg,
                total_dg_err_kj_mol: total_err,
                overlap_matrix: Vec::new(),
                overlap_warnings: Vec::new(),
                iterations: 1,
                converged: true,
                max_delta: 0.0,
            })
        }
        FreeEnergyMethod::Bar => {
            let mut f_k = vec![0.0; k_states];
            let mut adj_dg = Vec::with_capacity(k_states - 1);
            let mut adj_err = Vec::with_capacity(k_states - 1);
            let mut dg_err_from_0 = vec![0.0; k_states];
            let mut var_cum = 0.0;
            let mut offset = 0usize;
            let mut total_iters = 0usize;
            let mut all_conv = true;
            let mut max_delta = 0.0f64;
            let expected_n: usize = ds.n_k.iter().sum();
            if ds.n_k.len() != k_states || ds.u_nk.len() != expected_n {
                return Err("BAR dataset n_k / u_nk dimension mismatch".into());
            }
            for k in 0..(k_states - 1) {
                let nk0 = ds.n_k[k];
                let nk1 = ds.n_k[k + 1];
                let du_0: Vec<f64> = (offset..(offset + nk0))
                    .map(|n| ds.u_nk[n][k + 1] - ds.u_nk[n][k])
                    .collect();
                let du_1: Vec<f64> = ((offset + nk0)..(offset + nk0 + nk1))
                    .map(|n| ds.u_nk[n][k + 1] - ds.u_nk[n][k])
                    .collect();
                let (df, se, it, conv, delta) = solve_bar_pair(&du_0, &du_1, cfg.tol, cfg.max_iter)?;
                total_iters += it;
                all_conv &= conv;
                max_delta = max_delta.max(delta);
                f_k[k + 1] = f_k[k] + df;
                let dg_kj = df * inv_beta;
                let err_kj = se * inv_beta;
                adj_dg.push(dg_kj);
                adj_err.push(err_kj);
                var_cum += err_kj * err_kj;
                dg_err_from_0[k + 1] = var_cum.sqrt();
                offset += nk0;
            }
            let dg_from_0: Vec<f64> = f_k.iter().map(|&f| f * inv_beta).collect();
            let mut dg_mat = vec![vec![0.0; k_states]; k_states];
            let mut err_mat = vec![vec![0.0; k_states]; k_states];
            for i in 0..k_states {
                for j in 0..k_states {
                    dg_mat[i][j] = dg_from_0[j] - dg_from_0[i];
                    let lo = i.min(j);
                    let hi = i.max(j);
                    let v_ij: f64 = (lo..hi).map(|m| adj_err[m].powi(2)).sum();
                    err_mat[i][j] = v_ij.sqrt();
                }
            }
            let (overlap, _) = compute_mbar_overlap_and_cov(&ds.u_nk, &ds.n_k, &f_k);
            let mut warnings = Vec::new();
            for k in 0..(k_states - 1) {
                let ov = overlap[k][k + 1].min(overlap[k + 1][k]);
                if ov < cfg.overlap_warn_threshold {
                    warnings.push(format!(
                        "Low phase-space overlap between states {k} and {}: min(O[{k}][{}], O[{}][{k}]) = {ov:.4} < {:.3}",
                        k + 1,
                        k + 1,
                        k + 1,
                        cfg.overlap_warn_threshold
                    ));
                }
            }
            Ok(MbarResult {
                method: FreeEnergyMethod::Bar,
                temperature_k: cfg.temperature_k,
                n_states: k_states,
                n_k: ds.n_k.clone(),
                f_k,
                dg_from_0_kj_mol: dg_from_0.clone(),
                dg_from_0_err_kj_mol: dg_err_from_0.clone(),
                dg_matrix_kj_mol: dg_mat,
                dg_err_matrix_kj_mol: err_mat,
                dg_boot_err_total_kj_mol: None,
                adjacent_dg_kj_mol: adj_dg,
                adjacent_err_kj_mol: adj_err,
                total_dg_kj_mol: dg_from_0[k_states - 1],
                total_dg_err_kj_mol: dg_err_from_0[k_states - 1],
                overlap_matrix: overlap,
                overlap_warnings: warnings,
                iterations: total_iters,
                converged: all_conv,
                max_delta,
            })
        }
        FreeEnergyMethod::Mbar => {
            let (f_k, iters, converged, max_delta) =
                solve_mbar_core(&ds.u_nk, &ds.n_k, cfg.tol, cfg.max_iter, None)?;
            let (overlap, theta) = compute_mbar_overlap_and_cov(&ds.u_nk, &ds.n_k, &f_k);

            let dg_from_0: Vec<f64> = f_k.iter().map(|&f| f * inv_beta).collect();
            let mut dg_mat = vec![vec![0.0; k_states]; k_states];
            let mut err_mat = vec![vec![0.0; k_states]; k_states];
            for i in 0..k_states {
                for j in 0..k_states {
                    dg_mat[i][j] = (f_k[j] - f_k[i]) * inv_beta;
                    let var_ij = (theta[i][i] + theta[j][j] - 2.0 * theta[i][j]).max(0.0);
                    err_mat[i][j] = var_ij.sqrt() * inv_beta;
                }
            }
            let dg_err_from_0: Vec<f64> = (0..k_states).map(|k| err_mat[0][k]).collect();
            let adj_dg: Vec<f64> = (0..(k_states - 1)).map(|k| dg_mat[k][k + 1]).collect();
            let adj_err: Vec<f64> = (0..(k_states - 1)).map(|k| err_mat[k][k + 1]).collect();

            let mut warnings = Vec::new();
            for k in 0..(k_states - 1) {
                let ov = overlap[k][k + 1].min(overlap[k + 1][k]);
                if ov < cfg.overlap_warn_threshold {
                    warnings.push(format!(
                        "Low phase-space overlap between states {k} and {}: min(O[{k}][{}], O[{}][{k}]) = {ov:.4} < {:.3}",
                        k + 1,
                        k + 1,
                        k + 1,
                        cfg.overlap_warn_threshold
                    ));
                }
            }

            // Optional deterministic bootstrap error on total dG
            let boot_err = if cfg.boot_samples > 1 {
                let mut rng = SplitMix64::new(cfg.seed);
                let mut offsets = Vec::with_capacity(k_states);
                let mut off = 0usize;
                for &nk in &ds.n_k {
                    offsets.push(off);
                    off += nk;
                }
                let mut boot_dgs = Vec::with_capacity(cfg.boot_samples);
                let mut boot_u = Vec::with_capacity(ds.u_nk.len());
                for _ in 0..cfg.boot_samples {
                    boot_u.clear();
                    for (&nk, &base) in ds.n_k.iter().zip(&offsets) {
                        if nk == 0 {
                            continue;
                        }
                        for _ in 0..nk {
                            let idx = base + rng.next_usize(nk);
                            boot_u.push(ds.u_nk[idx].clone());
                        }
                    }
                    if let Ok((fb, _, conv_b, _)) =
                        solve_mbar_core(&boot_u, &ds.n_k, cfg.tol.max(1e-8), 2000, Some(&f_k))
                        && conv_b
                    {
                        boot_dgs.push((fb[k_states - 1] - fb[0]) * inv_beta);
                    }
                }
                if boot_dgs.len() > 1 {
                    let mean = boot_dgs.iter().sum::<f64>() / (boot_dgs.len() as f64);
                    let var = boot_dgs.iter().map(|&x| (x - mean).powi(2)).sum::<f64>()
                        / ((boot_dgs.len() - 1) as f64);
                    Some(var.sqrt())
                } else {
                    None
                }
            } else {
                None
            };

            Ok(MbarResult {
                method: FreeEnergyMethod::Mbar,
                temperature_k: cfg.temperature_k,
                n_states: k_states,
                n_k: ds.n_k.clone(),
                f_k,
                dg_from_0_kj_mol: dg_from_0.clone(),
                dg_from_0_err_kj_mol: dg_err_from_0.clone(),
                dg_matrix_kj_mol: dg_mat,
                dg_err_matrix_kj_mol: err_mat,
                dg_boot_err_total_kj_mol: boot_err,
                adjacent_dg_kj_mol: adj_dg,
                adjacent_err_kj_mol: adj_err,
                total_dg_kj_mol: dg_from_0[k_states - 1],
                total_dg_err_kj_mol: dg_err_from_0[k_states - 1],
                overlap_matrix: overlap,
                overlap_warnings: warnings,
                iterations: iters,
                converged,
                max_delta,
            })
        }
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    fn box_muller(rng: &mut SplitMix64) -> f64 {
        let u1 = (((rng.next_u64() >> 11) as f64) + 0.5) / ((1u64 << 53) as f64);
        let u2 = ((rng.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    #[test]
    fn mbar_and_bar_recover_analytic_gaussian_free_energies_and_overlap() {
        // 4 harmonic oscillators U_k(x) = 0.5 * K_k * (x - x0_k)^2 (in units of kT, beta = 1)
        // Exact dimensionless free energy: f_k - f_0 = 0.5 * ln(K_k / K_0)
        let k_vals: [f64; 4] = [1.0, 1.5, 2.25, 3.0];
        let x0_vals: [f64; 4] = [0.0, 0.5, 1.0, 1.5];
        let n_per = 8000usize;
        let mut rng = SplitMix64::new(123456789);
        let mut u_nk = Vec::with_capacity(k_vals.len() * n_per);
        for (&kk, &x0) in k_vals.iter().zip(&x0_vals) {
            let sigma = (1.0 / kk).sqrt();
            for _ in 0..n_per {
                let x = x0 + sigma * box_muller(&mut rng);
                let row: Vec<f64> = k_vals
                    .iter()
                    .zip(&x0_vals)
                    .map(|(&kj, &xj)| 0.5 * kj * (x - xj).powi(2))
                    .collect();
                u_nk.push(row);
            }
        }
        let temp_k = 1.0 / KB; // so beta = 1.0 exactly
        let states: Vec<StateMetadata> = (0..k_vals.len())
            .map(|i| StateMetadata {
                index: i,
                lambda_vdw: (i as f64) / 3.0,
                lambda_coul: 0.0,
                label: format!("s{i}"),
            })
            .collect();
        let ds = MultiStateDataset {
            temperature_k: temp_k,
            states,
            n_k: vec![n_per; k_vals.len()],
            u_nk,
            dhdl_vdw_per_state: Vec::new(),
            dhdl_coul_per_state: Vec::new(),
        };
        let cfg_mbar = MbarConfig {
            method: FreeEnergyMethod::Mbar,
            temperature_k: temp_k,
            boot_samples: 0,
            ..Default::default()
        };
        let res_mbar = solve_free_energy(&ds, &cfg_mbar).unwrap();
        assert!(res_mbar.converged);
        let exact_total = 0.5 * (k_vals[3] / k_vals[0]).ln();
        assert!(
            (res_mbar.total_dg_kj_mol - exact_total).abs() < 3.5 * res_mbar.total_dg_err_kj_mol.max(0.01),
            "MBAR total {:.6} vs exact {:.6} (err {:.6})",
            res_mbar.total_dg_kj_mol,
            exact_total,
            res_mbar.total_dg_err_kj_mol
        );
        // Check overlap matrix row sums == 1.0
        for (i, row) in res_mbar.overlap_matrix.iter().enumerate() {
            let s: f64 = row.iter().sum();
            assert!((s - 1.0).abs() < 1e-9, "overlap row {i} sum = {s}");
        }
        // Check BAR agrees closely with MBAR
        let cfg_bar = MbarConfig {
            method: FreeEnergyMethod::Bar,
            temperature_k: temp_k,
            boot_samples: 0,
            ..Default::default()
        };
        let res_bar = solve_free_energy(&ds, &cfg_bar).unwrap();
        assert!(
            (res_bar.total_dg_kj_mol - res_mbar.total_dg_kj_mol).abs() < 0.02,
            "BAR {:.6} vs MBAR {:.6}",
            res_bar.total_dg_kj_mol,
            res_mbar.total_dg_kj_mol
        );

        // Regression test: unequal sample counts (n0 = 200, n1 = 2000) on identical distributions -> dF = 0
        let du_0 = vec![0.0; 200];
        let du_1 = vec![0.0; 2000];
        let (df_eq, _, _, conv_eq, _) = solve_bar_pair(&du_0, &du_1, 1e-12, 500).unwrap();
        assert!(conv_eq && df_eq.abs() < 1e-12, "unequal-N identical BAR dF={df_eq} != 0");
    }
}
