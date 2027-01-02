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

use crate::KB;
use serde_json::{Value, json};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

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

#[inline]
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

/// Jacobi eigendecomposition of a real symmetric `k x k` matrix `a`.
/// Returns `(eigenvalues, eigenvectors_columns)` where `eigenvectors[row][col]`.
fn jacobi_symmetric_eigen(mut a: Vec<Vec<f64>>) -> (Vec<f64>, Vec<Vec<f64>>) {
    let k = a.len();
    let mut v = vec![vec![0.0; k]; k];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    if k <= 1 {
        let evals = if k == 1 { vec![a[0][0]] } else { vec![] };
        return (evals, v);
    }
    let max_sweeps = 100 * k * k;
    for _ in 0..max_sweeps {
        let mut p = 0;
        let mut q = 1;
        let mut max_off = 0.0f64;
        for (i, row) in a.iter().enumerate() {
            for (j, &val) in row.iter().enumerate().skip(i + 1) {
                let av = val.abs();
                if av > max_off {
                    max_off = av;
                    p = i;
                    q = j;
                }
            }
        }
        if max_off < 1e-14 {
            break;
        }
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        let h = s / (1.0 + c);

        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        #[allow(clippy::needless_range_loop)]
        for r in 0..k {
            if r != p && r != q {
                let arp = a[r][p];
                let arq = a[r][q];
                a[r][p] = arp - s * (arq + h * arp);
                a[p][r] = a[r][p];
                a[r][q] = arq + s * (arp - h * arq);
                a[q][r] = a[r][q];
            }
        }
        for row in &mut v {
            let vrp = row[p];
            let vrq = row[q];
            row[p] = vrp - s * (vrq + h * vrp);
            row[q] = vrq + s * (vrp - h * vrq);
        }
    }
    let evals = (0..k).map(|i| a[i][i]).collect();
    (evals, v)
}

/// Solve pairwise Bennett Acceptance Ratio (BAR) for `delta_f = f_1 - f_0` (dimensionless).
/// `du_0`: `u_1(x) - u_0(x)` for samples drawn from state 0.
/// `du_1`: `u_1(x) - u_0(x)` for samples drawn from state 1 (so reverse work is `-du_1`).
/// Returns `(delta_f, asymptotic_std_err, iterations, converged, max_delta)`.
pub fn solve_bar_pair(
    du_0: &[f64],
    du_1: &[f64],
    tol: f64,
    max_iter: usize,
) -> Result<(f64, f64, usize, bool, f64), String> {
    if du_0.is_empty() || du_1.is_empty() {
        return Err("BAR requires non-empty sample sets for both states".into());
    }
    let n0 = du_0.len() as f64;
    let n1 = du_1.len() as f64;
    let ln_ratio = (n1 / n0).ln();

    // Bennett (1976) exact condition:
    //   sum_{i in 0} f(du_0[i] - df - ln(n1/n0)) = sum_{j in 1} f(-du_1[j] + df + ln(n1/n0))
    // where f(x) = 1 / (1 + exp(x)) is the Fermi function.
    // LHS is strictly increasing in df, RHS is strictly decreasing in df,
    // so residual(df) = ln(LHS) - ln(RHS) is strictly monotonically increasing in df.
    let log_fermi = |x: f64| -> f64 {
        if x > 0.0 {
            -x - (1.0 + (-x).exp()).ln()
        } else {
            -(1.0 + x.exp()).ln()
        }
    };
    let mut buf0 = vec![0.0; du_0.len()];
    let mut buf1 = vec![0.0; du_1.len()];
    let residual = |df: f64, b0: &mut [f64], b1: &mut [f64]| -> f64 {
        for (dst, &du) in b0.iter_mut().zip(du_0) {
            *dst = log_fermi(-ln_ratio + du - df);
        }
        for (dst, &du) in b1.iter_mut().zip(du_1) {
            *dst = log_fermi(ln_ratio - du + df);
        }
        log_sum_exp(b0) - log_sum_exp(b1)
    };

    // Initial bracket from mean forward/reverse works
    let mean0 = du_0.iter().sum::<f64>() / n0;
    let mean1 = du_1.iter().sum::<f64>() / n1;
    let mut lo = mean0.min(mean1) - 10.0;
    let mut hi = mean0.max(mean1) + 10.0;
    let mut g_lo = residual(lo, &mut buf0, &mut buf1);
    let mut g_hi = residual(hi, &mut buf0, &mut buf1);
    for _ in 0..60 {
        if g_lo <= 0.0 && g_hi >= 0.0 {
            break;
        }
        let span = (hi - lo).max(10.0);
        if g_lo > 0.0 {
            lo -= span;
            g_lo = residual(lo, &mut buf0, &mut buf1);
        }
        if g_hi < 0.0 {
            hi += span;
            g_hi = residual(hi, &mut buf0, &mut buf1);
        }
    }
    if !(g_lo <= 0.0 && g_hi >= 0.0) {
        return Err("BAR failed to bracket root (check for non-finite energies)".into());
    }

    // Self-consistent + safeguarded bisection hybrid
    let mut df = 0.5 * (lo + hi);
    let mut iters = 0usize;
    let mut converged = false;
    let mut last_g = f64::INFINITY;
    for it in 1..=max_iter {
        iters = it;
        let g = residual(df, &mut buf0, &mut buf1);
        last_g = g.abs();
        if last_g <= tol || (hi - lo).abs() <= tol {
            converged = true;
            break;
        }
        if g < 0.0 {
            lo = df;
        } else {
            hi = df;
        }
        let df_fp = df - g;
        df = if df_fp > lo && df_fp < hi {
            df_fp
        } else {
            0.5 * (lo + hi)
        };
    }

    // Bennett (1976) exact asymptotic variance:
    // var(df) = ( <f_F^2>_0 / <f_F>_0^2 - 1 ) / n0 + ( <f_R^2>_1 / <f_R>_1^2 - 1 ) / n1
    let mut sum_f0 = 0.0;
    let mut sum_f0_sq = 0.0;
    for &du in du_0 {
        let f = log_fermi(-ln_ratio + du - df).exp();
        sum_f0 += f;
        sum_f0_sq += f * f;
    }
    let mut sum_f1 = 0.0;
    let mut sum_f1_sq = 0.0;
    for &du in du_1 {
        let f = log_fermi(ln_ratio - du + df).exp();
        sum_f1 += f;
        sum_f1_sq += f * f;
    }
    let mean_f0 = sum_f0 / n0;
    let mean_f0_sq = sum_f0_sq / n0;
    let mean_f1 = sum_f1 / n1;
    let mean_f1_sq = sum_f1_sq / n1;
    let var0 = if mean_f0 > 0.0 {
        (mean_f0_sq / (mean_f0 * mean_f0) - 1.0).max(0.0) / n0
    } else {
        0.0
    };
    let var1 = if mean_f1 > 0.0 {
        (mean_f1_sq / (mean_f1 * mean_f1) - 1.0).max(0.0) / n1
    } else {
        0.0
    };
    Ok((df, (var0 + var1).sqrt(), iters, converged, last_g))
}

/// Core log-space MBAR self-consistent iteration.
/// Returns `(f_k, iterations, converged, max_delta)`.
fn solve_mbar_core(
    u_nk: &[Vec<f64>],
    n_k: &[usize],
    tol: f64,
    max_iter: usize,
    init_f: Option<&[f64]>,
) -> Result<(Vec<f64>, usize, bool, f64), String> {
    let k_states = n_k.len();
    let n_total = u_nk.len();
    if k_states < 2 {
        return Err("MBAR requires at least 2 thermodynamic states".into());
    }
    if n_total == 0 {
        return Err("MBAR requires at least 1 sample".into());
    }
    let ln_n: Vec<f64> = n_k
        .iter()
        .map(|&n| if n > 0 { (n as f64).ln() } else { f64::NEG_INFINITY })
        .collect();

    // Shift each row by its minimum energy (exact invariance of MBAR, avoids exp underflow)
    let mut u_shifted = vec![vec![0.0; k_states]; n_total];
    for (n, row) in u_nk.iter().enumerate() {
        if row.len() != k_states {
            return Err(format!("u_nk row {n} has length {}, expected {k_states}", row.len()));
        }
        let mut rmin = f64::INFINITY;
        for &val in row {
            if !val.is_finite() {
                return Err(format!("non-finite reduced energy at sample {n}"));
            }
            if val < rmin {
                rmin = val;
            }
        }
        for k in 0..k_states {
            u_shifted[n][k] = row[k] - rmin;
        }
    }

    // Warm-start with pairwise BAR if no init_f is supplied
    let mut f = if let Some(f0) = init_f {
        f0.to_vec()
    } else {
        let mut f_init = vec![0.0; k_states];
        let mut offset = 0usize;
        for k in 0..(k_states - 1) {
            let nk0 = n_k[k];
            let nk1 = n_k[k + 1];
            if nk0 > 0 && nk1 > 0 {
                let du_0: Vec<f64> = (offset..(offset + nk0))
                    .map(|n| u_shifted[n][k + 1] - u_shifted[n][k])
                    .collect();
                let du_1: Vec<f64> = ((offset + nk0)..(offset + nk0 + nk1))
                    .map(|n| u_shifted[n][k + 1] - u_shifted[n][k])
                    .collect();
                if let Ok((df, _, _, _, _)) = solve_bar_pair(&du_0, &du_1, 1e-8, 500) {
                    f_init[k + 1] = f_init[k] + df;
                } else {
                    f_init[k + 1] = f_init[k];
                }
            } else {
                f_init[k + 1] = f_init[k];
            }
            offset += nk0;
        }
        f_init
    };

    let mut f_new = vec![0.0; k_states];
    let mut log_denom = vec![0.0; n_total];
    let mut buf_k = vec![0.0; k_states];
    let mut buf_n = vec![0.0; n_total];
    let mut converged = false;
    let mut iters = 0usize;
    let mut max_delta = f64::INFINITY;

    for it in 1..=max_iter {
        iters = it;
        for n in 0..n_total {
            for k in 0..k_states {
                buf_k[k] = if n_k[k] > 0 {
                    ln_n[k] + f[k] - u_shifted[n][k]
                } else {
                    f64::NEG_INFINITY
                };
            }
            log_denom[n] = log_sum_exp(&buf_k);
        }
        for i in 0..k_states {
            for n in 0..n_total {
                buf_n[n] = -u_shifted[n][i] - log_denom[n];
            }
            f_new[i] = -log_sum_exp(&buf_n);
        }
        let f0 = f_new[0];
        for v in &mut f_new {
            *v -= f0;
        }
        max_delta = 0.0;
        for i in 0..k_states {
            let d = (f_new[i] - f[i]).abs();
            if d > max_delta {
                max_delta = d;
            }
            f[i] = f_new[i];
        }
        if max_delta <= tol {
            converged = true;
            break;
        }
    }

    Ok((f, iters, converged, max_delta))
}

/// Compute MBAR weight matrix `W[n][k]`, phase-space overlap matrix `O[i][j]`,
/// and asymptotic covariance matrix `Theta[i][j]` (Shirts & Chodera 2008).
fn compute_mbar_overlap_and_cov(
    u_nk: &[Vec<f64>],
    n_k: &[usize],
    f_k: &[f64],
) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let k_states = n_k.len();
    let n_total = u_nk.len();
    let ln_n: Vec<f64> = n_k
        .iter()
        .map(|&n| if n > 0 { (n as f64).ln() } else { f64::NEG_INFINITY })
        .collect();

    // Compute W^T W directly without holding huge extra matrices
    let mut wtw = vec![vec![0.0; k_states]; k_states];
    let mut buf_k = vec![0.0; k_states];
    let mut w_row = vec![0.0; k_states];
    for row in u_nk {
        let mut rmin = f64::INFINITY;
        for &v in row {
            if v < rmin {
                rmin = v;
            }
        }
        for k in 0..k_states {
            buf_k[k] = if n_k[k] > 0 {
                ln_n[k] + f_k[k] - (row[k] - rmin)
            } else {
                f64::NEG_INFINITY
            };
        }
        let lden = log_sum_exp(&buf_k);
        for k in 0..k_states {
            w_row[k] = (f_k[k] - (row[k] - rmin) - lden).exp();
        }
        for i in 0..k_states {
            let wi = w_row[i];
            for j in i..k_states {
                wtw[i][j] += wi * w_row[j];
            }
        }
    }
    #[allow(clippy::needless_range_loop)]
    for i in 0..k_states {
        for j in 0..i {
            wtw[i][j] = wtw[j][i];
        }
    }

    // Overlap matrix O[i][j] = N_j * (W^T W)[i][j] (Klimovich-Shirts-Mobley 2015, row-stochastic)
    let mut overlap = vec![vec![0.0; k_states]; k_states];
    for i in 0..k_states {
        for j in 0..k_states {
            overlap[i][j] = (n_k[j] as f64) * wtw[i][j];
        }
    }

    // Full Shirts & Chodera (2008) Eq. (8) asymptotic covariance across ALL K states (including n_k == 0):
    // Theta = (W^T W - (1/N) 1 1^T) + sum_{lam_a in (0,1)} (1 / (1 - lam_a)) y_a y_a^T
    // where y_{a,i} = sum_{p in active} (W^T W)_{i,p} sqrt(N_p) u_{p,a}
    let active: Vec<usize> = (0..k_states).filter(|&k| n_k[k] > 0).collect();
    let ka = active.len();
    let mut theta = vec![vec![0.0; k_states]; k_states];
    if n_total > 0 {
        let inv_n = 1.0 / (n_total as f64);
        for i in 0..k_states {
            for j in 0..k_states {
                theta[i][j] = wtw[i][j] - inv_n;
            }
        }
    }
    if ka >= 2 {
        let sqrt_n: Vec<f64> = active.iter().map(|&k| (n_k[k] as f64).sqrt()).collect();
        let mut s_mat = vec![vec![0.0; ka]; ka];
        for i in 0..ka {
            for j in 0..ka {
                s_mat[i][j] = sqrt_n[i] * wtw[active[i]][active[j]] * sqrt_n[j];
            }
        }
        let (evals, evecs) = jacobi_symmetric_eigen(s_mat);
        let mut y_vec = vec![0.0; k_states];
        for a in 0..ka {
            let lam = evals[a];
            if lam > 1e-12 && lam < 1.0 - 1e-10 {
                for i in 0..k_states {
                    let mut sum = 0.0;
                    for p in 0..ka {
                        sum += wtw[i][active[p]] * sqrt_n[p] * evecs[p][a];
                    }
                    y_vec[i] = sum;
                }
                let coeff = 1.0 / (1.0 - lam);
                for i in 0..k_states {
                    for j in 0..k_states {
                        theta[i][j] += coeff * y_vec[i] * y_vec[j];
                    }
                }
            }
        }
    }
    (overlap, theta)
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

/// Load a `MultiStateDataset` from a `u_nk.json` file.
pub fn load_unk_json(path: &Path, default_temp_k: f64, discard_frac: f64) -> Result<MultiStateDataset, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    let val: Value = serde_json::from_str(&raw)
        .map_err(|e| format!("invalid JSON in {}: {e}", path.display()))?;
    let temp_k = val
        .get("temperature_k")
        .and_then(|v| v.as_f64())
        .unwrap_or(default_temp_k);
    if !(temp_k.is_finite() && temp_k > 0.0) {
        return Err(format!("{}: temperature_k must be finite and > 0", path.display()));
    }
    if !(discard_frac.is_finite() && (0.0..1.0).contains(&discard_frac)) {
        return Err("discard_frac must be finite and in [0.0, 1.0)".into());
    }
    let beta = 1.0 / (KB * temp_k);

    let n_k: Vec<usize> = val
        .get("n_k")
        .and_then(|v| v.as_array())
        .ok_or_else(|| format!("{}: missing integer array `n_k`", path.display()))?
        .iter()
        .map(|v| {
            v.as_u64()
                .map(|u| u as usize)
                .ok_or_else(|| "invalid entry in n_k".to_string())
        })
        .collect::<Result<Vec<_>, _>>()?;
    let k_states = n_k.len();

    let states: Vec<StateMetadata> = if let Some(arr) = val.get("states").and_then(|v| v.as_array()) {
        arr.iter()
            .enumerate()
            .map(|(i, s)| StateMetadata {
                index: i,
                lambda_vdw: s.get("lambda_vdw").and_then(|v| v.as_f64()).unwrap_or(0.0),
                lambda_coul: s.get("lambda_coul").and_then(|v| v.as_f64()).unwrap_or(0.0),
                label: s
                    .get("label")
                    .and_then(|v| v.as_str())
                    .map(String::from)
                    .unwrap_or_else(|| format!("state_{i}")),
            })
            .collect()
    } else {
        (0..k_states)
            .map(|i| StateMetadata {
                index: i,
                lambda_vdw: (i as f64) / ((k_states.saturating_sub(1)).max(1) as f64),
                lambda_coul: 0.0,
                label: format!("state_{i}"),
            })
            .collect()
    };

    let (raw_mat, scale) = if let Some(arr) = val.get("u_nk").and_then(|v| v.as_array()) {
        (arr, 1.0)
    } else if let Some(arr) = val.get("u_kj_mol").and_then(|v| v.as_array()) {
        (arr, beta)
    } else {
        return Err(format!("{}: missing `u_nk` (reduced) or `u_kj_mol` matrix", path.display()));
    };

    let mut all_rows = Vec::with_capacity(raw_mat.len());
    for (r_idx, r) in raw_mat.iter().enumerate() {
        let cols = r
            .as_array()
            .ok_or_else(|| format!("row {r_idx} is not an array"))?;
        if cols.len() != k_states {
            return Err(format!("row {r_idx} len {} != {k_states}", cols.len()));
        }
        let mut row = Vec::with_capacity(k_states);
        for c in cols {
            let v = c
                .as_f64()
                .ok_or_else(|| format!("non-numeric entry in row {r_idx}"))?;
            row.push(v * scale);
        }
        all_rows.push(row);
    }
    let expected_n: usize = n_k.iter().sum();
    if all_rows.len() != expected_n {
        return Err(format!(
            "sum(n_k) = {expected_n} does not match u_nk row count {}",
            all_rows.len()
        ));
    }

    // Apply per-state equilibration discard_frac
    let mut kept_n_k = Vec::with_capacity(k_states);
    let mut kept_u_nk = Vec::new();
    let mut offset = 0usize;
    for &nk in &n_k {
        let drop_n = ((nk as f64) * discard_frac.clamp(0.0, 0.9)).floor() as usize;
        let keep = nk.saturating_sub(drop_n);
        kept_n_k.push(keep);
        for row in &all_rows[(offset + drop_n)..(offset + nk)] {
            kept_u_nk.push(row.clone());
        }
        offset += nk;
    }

    if states.len() != k_states {
        return Err(format!(
            "{}: states length ({}) != n_k length ({k_states})",
            path.display(),
            states.len()
        ));
    }

    Ok(MultiStateDataset {
        temperature_k: temp_k,
        states,
        n_k: kept_n_k,
        u_nk: kept_u_nk,
        dhdl_vdw_per_state: Vec::new(),
        dhdl_coul_per_state: Vec::new(),
    })
}

/// Load a `MultiStateDataset` from per-window `dhdl_*.csv` files produced by `dynamol run`.
pub fn load_dhdl_csvs(
    paths: &[PathBuf],
    temperature_k: f64,
    discard_frac: f64,
) -> Result<MultiStateDataset, String> {
    if paths.len() < 2 {
        return Err("at least 2 window CSV files are required".into());
    }
    if !(temperature_k.is_finite() && temperature_k > 0.0) {
        return Err("temperature_k must be finite and > 0".into());
    }
    if !(discard_frac.is_finite() && (0.0..1.0).contains(&discard_frac)) {
        return Err("discard_frac must be finite and in [0.0, 1.0)".into());
    }
    let beta = 1.0 / (KB * temperature_k);
    let mut states = Vec::with_capacity(paths.len());
    let mut n_k = Vec::with_capacity(paths.len());
    let mut u_nk = Vec::new();
    let mut dhdl_vdw_per_state = Vec::with_capacity(paths.len());
    let mut dhdl_coul_per_state = Vec::with_capacity(paths.len());
    let mut expected_u_cols: Option<usize> = None;

    for (win_idx, path) in paths.iter().enumerate() {
        let text = fs::read_to_string(path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        let mut header_cols: Vec<String> = Vec::new();
        let mut rows: Vec<Vec<f64>> = Vec::new();
        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            if header_cols.is_empty() {
                header_cols = trimmed.split(',').map(|s| s.trim().to_string()).collect();
                continue;
            }
            let vals: Result<Vec<f64>, _> = trimmed
                .split(',')
                .map(|s| s.trim().parse::<f64>())
                .collect();
            if let Ok(v) = vals
                && v.len() == header_cols.len()
            {
                rows.push(v);
            }
        }
        if rows.is_empty() {
            return Err(format!("{}: no numeric data rows found", path.display()));
        }
        let col_lv = header_cols.iter().position(|c| c == "lambda_vdw");
        let col_lc = header_cols.iter().position(|c| c == "lambda_coul");
        let col_dhdl_vdw = header_cols.iter().position(|c| c == "dhdl_vdw_kj_mol");
        let col_dhdl_coul = header_cols.iter().position(|c| c == "dhdl_coul_kj_mol");
        let col_dhdl_tot = header_cols.iter().position(|c| c == "dhdl_total_kj_mol");
        let mut u_cols_indexed: Vec<(usize, usize)> = header_cols
            .iter()
            .enumerate()
            .filter_map(|(i, c)| {
                let mid = c.strip_prefix("u_state_")?.strip_suffix("_kj_mol")?;
                let k = mid.parse::<usize>().ok()?;
                Some((k, i))
            })
            .collect();
        u_cols_indexed.sort_by_key(|&(k, _)| k);
        let u_cols: Vec<usize> = u_cols_indexed.into_iter().map(|(_, i)| i).collect();

        if let Some(prev) = expected_u_cols {
            if prev != u_cols.len() {
                return Err(format!(
                    "{}: inconsistent u_state_* column count ({} vs {prev})",
                    path.display(),
                    u_cols.len()
                ));
            }
        } else {
            expected_u_cols = Some(u_cols.len());
        }

        let lv = col_lv.map_or(0.0, |c| rows[0][c]);
        let lc = col_lc.map_or(0.0, |c| rows[0][c]);
        states.push(StateMetadata {
            index: win_idx,
            lambda_vdw: lv,
            lambda_coul: lc,
            label: path
                .file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| format!("win_{win_idx}")),
        });

        let drop_n = ((rows.len() as f64) * discard_frac.clamp(0.0, 0.9)).floor() as usize;
        let kept = &rows[drop_n..];
        n_k.push(kept.len());

        let mut dhdl_v_vals = Vec::with_capacity(kept.len());
        let mut dhdl_c_vals = Vec::with_capacity(kept.len());
        for r in kept {
            if let Some(cv) = col_dhdl_vdw {
                dhdl_v_vals.push(r[cv]);
            } else if let Some(ct) = col_dhdl_tot {
                dhdl_v_vals.push(r[ct]);
            }
            if let Some(cc) = col_dhdl_coul {
                dhdl_c_vals.push(r[cc]);
            }
            if !u_cols.is_empty() {
                let mut u_row = Vec::with_capacity(u_cols.len());
                for &uc in &u_cols {
                    u_row.push(r[uc] * beta);
                }
                u_nk.push(u_row);
            }
        }
        dhdl_vdw_per_state.push(dhdl_v_vals);
        dhdl_coul_per_state.push(dhdl_c_vals);
    }

    Ok(MultiStateDataset {
        temperature_k,
        states,
        n_k,
        u_nk,
        dhdl_vdw_per_state,
        dhdl_coul_per_state,
    })
}

pub fn run(args: &[String]) -> Result<(), String> {
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        println!(
            "Usage: dynamol mbar --inputs <win0.csv,win1.csv,...|u_nk.json> [OPTIONS]

Multi-state Bennett Acceptance Ratio (MBAR), BAR, and TI free energy estimator.

OPTIONS:
  --inputs <paths>        Comma-separated dhdl/u_nk CSV files or a single u_nk.json file
  --input <path>          Add a single input file (repeatable)
  --method <mbar|bar|ti>  Free energy estimator (default: mbar)
  --temp <K>              Temperature in Kelvin (default: 300.0)
  --tol <float>           Convergence tolerance in dimensionless units (default: 1e-10)
  --max-iter <N>          Maximum self-consistent iterations (default: 100000)
  --boot <N>              Bootstrap resamples for total dG uncertainty (default: 50, 0 disables)
  --seed <u64>            Deterministic PRNG seed for bootstrap (default: 20261111)
  --discard-frac <f>      Fraction of initial samples to discard per window (default: 0.0)
  --overlap-warn <f>      Adjacent overlap warning threshold (default: 0.03)
  --out-csv <path>        Write per-state free energy profile CSV
  --out-json <path>       Write full JSON summary (including dG matrix & overlap matrix)"
        );
        return Ok(());
    }

    let mut inputs: Vec<PathBuf> = Vec::new();
    let mut cfg = MbarConfig::default();
    let mut temp_explicit = false;
    let mut out_csv: Option<PathBuf> = None;
    let mut out_json: Option<PathBuf> = None;

    let mut i = 0usize;
    let next = |idx: usize| -> Result<&str, String> {
        args.get(idx + 1)
            .map(String::as_str)
            .ok_or_else(|| format!("missing value after {}", args[idx]))
    };
    while i < args.len() {
        match args[i].as_str() {
            "--inputs" => {
                for p in next(i)?.split(',') {
                    let s = p.trim();
                    if !s.is_empty() {
                        inputs.push(PathBuf::from(s));
                    }
                }
                i += 2;
            }
            "--input" => {
                inputs.push(PathBuf::from(next(i)?));
                i += 2;
            }
            "--method" => {
                cfg.method = match next(i)?.to_ascii_lowercase().as_str() {
                    "mbar" => FreeEnergyMethod::Mbar,
                    "bar" => FreeEnergyMethod::Bar,
                    "ti" => FreeEnergyMethod::Ti,
                    other => return Err(format!("unknown --method '{other}' (expected mbar|bar|ti)")),
                };
                i += 2;
            }
            "--temp" => {
                cfg.temperature_k = next(i)?.parse().map_err(|_| "bad --temp")?;
                temp_explicit = true;
                i += 2;
            }
            "--tol" => {
                cfg.tol = next(i)?.parse().map_err(|_| "bad --tol")?;
                i += 2;
            }
            "--max-iter" => {
                cfg.max_iter = next(i)?.parse().map_err(|_| "bad --max-iter")?;
                i += 2;
            }
            "--boot" => {
                cfg.boot_samples = next(i)?.parse().map_err(|_| "bad --boot")?;
                i += 2;
            }
            "--seed" => {
                cfg.seed = next(i)?.parse().map_err(|_| "bad --seed")?;
                i += 2;
            }
            "--discard-frac" => {
                cfg.discard_frac = next(i)?.parse().map_err(|_| "bad --discard-frac")?;
                i += 2;
            }
            "--overlap-warn" => {
                cfg.overlap_warn_threshold = next(i)?.parse().map_err(|_| "bad --overlap-warn")?;
                i += 2;
            }
            "--out-csv" => {
                out_csv = Some(PathBuf::from(next(i)?));
                i += 2;
            }
            "--out-json" => {
                out_json = Some(PathBuf::from(next(i)?));
                i += 2;
            }
            other => return Err(format!("unknown option '{other}' for dynamol mbar")),
        }
    }

    if inputs.is_empty() {
        return Err("dynamol mbar requires --inputs <paths> or --input <path>".into());
    }
    if !(cfg.temperature_k.is_finite() && cfg.temperature_k > 0.0) {
        return Err("dynamol mbar: --temp must be finite and > 0".into());
    }
    if !(cfg.tol.is_finite() && cfg.tol > 0.0) {
        return Err("dynamol mbar: --tol must be finite and > 0".into());
    }
    if cfg.max_iter == 0 {
        return Err("dynamol mbar: --max-iter must be >= 1".into());
    }
    if !(cfg.discard_frac.is_finite() && (0.0..1.0).contains(&cfg.discard_frac)) {
        return Err("dynamol mbar: --discard-frac must be finite and in [0.0, 1.0)".into());
    }
    if !(cfg.overlap_warn_threshold.is_finite()
        && (0.0..=1.0).contains(&cfg.overlap_warn_threshold))
    {
        return Err("dynamol mbar: --overlap-warn must be finite and in [0.0, 1.0]".into());
    }

    let ds = if inputs.len() == 1
        && inputs[0]
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("json"))
    {
        load_unk_json(&inputs[0], cfg.temperature_k, cfg.discard_frac)?
    } else {
        load_dhdl_csvs(&inputs, cfg.temperature_k, cfg.discard_frac)?
    };
    if !temp_explicit {
        cfg.temperature_k = ds.temperature_k;
    }

    if matches!(cfg.method, FreeEnergyMethod::Mbar | FreeEnergyMethod::Bar) && ds.u_nk.is_empty() {
        return Err(
            "MBAR/BAR requires cross-state potential energies `u_nk` (run `dynamol run` with `--fep-eval-lambdas`, or use `--method ti`)".into(),
        );
    }

    let res = solve_free_energy(&ds, &cfg)?;

    if let Some(ref csv_path) = out_csv {
        if let Some(parent) = csv_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create dir {} failed: {e}", parent.display()))?;
        }
        let mut w = BufWriter::new(
            File::create(csv_path)
                .map_err(|e| format!("create {} failed: {e}", csv_path.display()))?,
        );
        writeln!(w, "state,label,lambda_vdw,lambda_coul,n_samples,dg_from_0_kj_mol,dg_err_kj_mol")
            .map_err(|e| e.to_string())?;
        for (k, st) in ds.states.iter().enumerate() {
            writeln!(
                w,
                "{},{},{:.6},{:.6},{},{:.10},{:.10}",
                k,
                st.label,
                st.lambda_vdw,
                st.lambda_coul,
                res.n_k[k],
                res.dg_from_0_kj_mol[k],
                res.dg_from_0_err_kj_mol[k],
            )
            .map_err(|e| e.to_string())?;
        }
        w.flush().map_err(|e| e.to_string())?;
    }

    let out_val = json!({
        "method": res.method.as_str(),
        "temperature_k": res.temperature_k,
        "n_states": res.n_states,
        "n_k": res.n_k,
        "f_k_reduced": res.f_k,
        "converged": res.converged,
        "iterations": res.iterations,
        "max_delta": res.max_delta,
        "total_dg_kj_mol": res.total_dg_kj_mol,
        "total_dg_err_kj_mol": res.total_dg_err_kj_mol,
        "total_dg_boot_err_kj_mol": res.dg_boot_err_total_kj_mol,
        "dg_from_0_kj_mol": res.dg_from_0_kj_mol,
        "dg_from_0_err_kj_mol": res.dg_from_0_err_kj_mol,
        "adjacent_dg_kj_mol": res.adjacent_dg_kj_mol,
        "adjacent_err_kj_mol": res.adjacent_err_kj_mol,
        "dg_matrix_kj_mol": res.dg_matrix_kj_mol,
        "dg_err_matrix_kj_mol": res.dg_err_matrix_kj_mol,
        "overlap_matrix": res.overlap_matrix,
        "overlap_warnings": res.overlap_warnings,
    });

    if let Some(ref json_path) = out_json {
        if let Some(parent) = json_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create dir {} failed: {e}", parent.display()))?;
        }
        fs::write(
            json_path,
            serde_json::to_string_pretty(&out_val).map_err(|e| e.to_string())?,
        )
        .map_err(|e| format!("write {} failed: {e}", json_path.display()))?;
    }

    println!(
        "{}",
        serde_json::to_string_pretty(&out_val).map_err(|e| e.to_string())?
    );
    Ok(())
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
