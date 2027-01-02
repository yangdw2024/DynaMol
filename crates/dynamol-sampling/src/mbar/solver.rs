//! Numerical kernels for MBAR/BAR self-consistent solving, Jacobi eigendecomposition,
//! asymptotic covariance, overlap matrix, and deterministic bootstrap PRNG.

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

pub(super) struct SplitMix64(u64);

impl SplitMix64 {
    pub(super) fn new(seed: u64) -> Self {
        Self(seed)
    }
    pub(super) fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    pub(super) fn next_usize(&mut self, upper: usize) -> usize {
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
pub(super) fn solve_mbar_core(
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
pub(super) fn compute_mbar_overlap_and_cov(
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


