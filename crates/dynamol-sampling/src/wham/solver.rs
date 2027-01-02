//! Numerical kernels for WHAM fixed-point iteration, periodic wrapping, and bootstrap PRNG.

#[inline]
pub(super) fn min_image_delta(x: f64, x0: f64, periodic: Option<f64>) -> f64 {
    let d = x - x0;
    if let Some(period) = periodic {
        d - period * (d / period).round()
    } else {
        d
    }
}

#[inline]
pub(super) fn wrap_coord(x: f64, lo: f64, periodic: Option<f64>) -> f64 {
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

pub(super) type WhamCoreOutput = (Vec<Option<f64>>, Vec<f64>, Vec<f64>, usize, bool, f64);

/// Core log-space WHAM solver given precomputed bin counts `h_total` (len M),
/// per-window sample counts `n_win` (len S), and dimensionless bias matrix `beta_u[i][j]` (S x M).
pub(super) fn solve_wham_core(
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
