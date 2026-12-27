//! Linear-scaling Chebyshev Kernel Polynomial Method (`KPM-TLT`) Transient Localization Theory,
//! Kubo-Greenwood Optical Conductivity `sigma_1(hbar * omega)`, and Mode-Specific Quantum
//! Holstein-Peierls Polaron Band-Narrowing Solver.

use crate::morphology::{
    DynamicDisorderFrameResult, DynamicDisorderSpeciesSummary, ExternalCouplingTable, KB_EV_K,
    MorphologyConfig, SiteEnergyStats, SpeciesNetwork, SplitMix64, TbEdge,
    TightBindingFrameSnapshot, TltConductivityPoint, TltTempPoint, TransportSpeciesResult,
    pair_transfer_integral_ev,
};
use crate::topology::TransportTopology;
use rayon::prelude::*;
use serde_json::json;
use std::collections::{BTreeMap, VecDeque};
use std::f64::consts::PI;

pub(crate) const HBAR_EV_PS: f64 = 6.582_119_569e-4;

/// Evaluate the high-frequency quantum electron-phonon coupling `g_hf` and
/// Holstein-Peierls polaron band-narrowing factor `eta_polaron = exp(-g_hf^2)`
/// by integrating `J_Peierls(omega)` above the thermal crossover `hbar * omega_cut = 2 * k_B * T`.
pub fn compute_quantum_polaron_renormalization(
    vib_omega_rad_ps: &[f64],
    vib_j_peierls_ev: &[f64],
    temp_k: f64,
) -> (f64, f64, f64) {
    let kbt_ev = (KB_EV_K * temp_k.max(1.0)).max(1e-6);
    let hbar_omega_cut_ev = 2.0 * kbt_ev;
    if vib_omega_rad_ps.len() < 2 || vib_omega_rad_ps.len() != vib_j_peierls_ev.len() {
        return (0.0, 1.0, 0.0);
    }
    let mut g_hf_sq = 0.0f64;
    let mut var_lf_ev2 = 0.0f64;
    for k in 1..vib_omega_rad_ps.len() {
        let w0 = vib_omega_rad_ps[k - 1];
        let w1 = vib_omega_rad_ps[k];
        let dw = (w1 - w0).max(0.0);
        if dw <= 0.0 {
            continue;
        }
        let w_mid = 0.5 * (w0 + w1);
        let hw_ev = HBAR_EV_PS * w_mid;
        let j_mid = 0.5 * (vib_j_peierls_ev[k - 1].max(0.0) + vib_j_peierls_ev[k].max(0.0));
        let d_hw_ev = HBAR_EV_PS * dw;
        if hw_ev > hbar_omega_cut_ev {
            let x = (0.5 * hw_ev / kbt_ev).clamp(1e-3, 50.0);
            let coth_x = 1.0 / x.tanh();
            g_hf_sq += (j_mid / (hw_ev * hw_ev).max(1e-8)) * coth_x * d_hw_ev;
        } else {
            var_lf_ev2 += 2.0 * kbt_ev * (j_mid / hw_ev.max(1e-5)) * d_hw_ev;
        }
    }
    let g_hf_clamped = g_hf_sq.clamp(0.0, 2.5);
    let eta_polaron = (-g_hf_clamped).exp();
    (g_hf_clamped.sqrt(), eta_polaron, var_lf_ev2.max(0.0).sqrt())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_tb_snapshot(
    step: u64,
    time_ps: f64,
    cell_vol_nm3: f64,
    net: &SpeciesNetwork,
    ft: &TransportTopology,
    site_stats: &SiteEnergyStats,
    transport: &TransportSpeciesResult,
    cfg: &MorphologyConfig,
    ext_coupling: Option<&ExternalCouplingTable>,
) -> TightBindingFrameSnapshot {
    let m = net.centers.len();
    let mut edges = Vec::with_capacity(net.n_undirected_edges);
    for i in 0..m {
        let gi = net.mol_indices[i];
        for e in &net.adj[i] {
            if i < e.to {
                let gj = net.mol_indices[e.to];
                let j_ev = pair_transfer_integral_ev(gi, gj, e, ft, cfg, ext_coupling);
                edges.push(TbEdge {
                    u: i,
                    v: e.to,
                    mol_u: gi,
                    mol_v: gj,
                    j_ev,
                    dr: e.dr,
                });
            }
        }
    }
    let site_energies_ev = if cfg.use_disorder {
        site_stats.site_energies_ev.clone()
    } else {
        vec![0.0; m]
    };
    TightBindingFrameSnapshot {
        step,
        time_ps,
        temp_k: cfg.temp_k,
        cell_vol_nm3,
        mol_indices: net.mol_indices.clone(),
        site_energies_ev,
        edges,
        mu_marcus_iso_cm2_vs: transport.mu_iso_cm2_vs,
        mu_marcus_z_cm2_vs: transport.mu_z_cm2_vs,
    }
}

/// Implicit QL eigensolver on a symmetric tridiagonal matrix `(d, e)` where `e[0..n-1]` are
/// off-diagonals `T_{i, i+1}` and `e[n-1] == 0.0`. Accumulates orthogonal matrix into columns of `z`.
fn tridiag_ql(d: &mut [f64], e: &mut [f64], mut z: Option<&mut [Vec<f64>]>) {
    let n = d.len();
    if n == 0 {
        return;
    }
    for l in 0..n {
        let mut iter = 0usize;
        loop {
            let mut m = l;
            while m + 1 < n {
                let dd = d[m].abs() + d[m + 1].abs();
                if e[m].abs() <= 1e-14 * dd.max(1e-30) {
                    break;
                }
                m += 1;
            }
            if m == l || iter >= 80 {
                break;
            }
            iter += 1;
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let mut r = g.hypot(1.0);
            g = d[m] - d[l] + e[l] / (g + if g >= 0.0 { r } else { -r });
            let mut s = 1.0f64;
            let mut c = 1.0f64;
            let mut p = 0.0f64;
            let mut broke = false;
            for i in (l..m).rev() {
                let f = s * e[i];
                let b = c * e[i];
                r = f.hypot(g);
                e[i + 1] = r;
                if r == 0.0 {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    broke = true;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                if let Some(ref mut zv) = z {
                    for row in zv.iter_mut() {
                        let tmp = row[i + 1];
                        row[i + 1] = s * row[i] + c * tmp;
                        row[i] = c * row[i] - s * tmp;
                    }
                }
            }
            if !broke {
                d[l] -= p;
                e[l] = g;
                e[m] = 0.0;
            }
        }
    }
}

/// Exact dense real-symmetric eigensolver via Householder tridiagonalization + implicit QL.
/// Returns sorted `(evals, evecs)` where `evecs[state_idx][site_idx]`.
#[allow(clippy::needless_range_loop)]
pub fn symmetric_eigen_exact(mut a: Vec<Vec<f64>>) -> (Vec<f64>, Vec<Vec<f64>>) {
    let n = a.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    if n == 1 {
        return (vec![a[0][0]], vec![vec![1.0]]);
    }
    let mut d = vec![0.0f64; n];
    let mut e = vec![0.0f64; n];
    for i in (1..n).rev() {
        let l = i - 1;
        let mut h = 0.0f64;
        let scale: f64 = a[i][..=l].iter().map(|v| v.abs()).sum();
        if l > 0 && scale > 0.0 {
            let inv_s = 1.0 / scale;
            for k in 0..=l {
                a[i][k] *= inv_s;
                h += a[i][k] * a[i][k];
            }
            let f = a[i][l];
            let g = if f >= 0.0 { -h.sqrt() } else { h.sqrt() };
            e[i] = scale * g;
            h -= f * g;
            a[i][l] = f - g;
            let mut ff = 0.0f64;
            for j in 0..=l {
                a[j][i] = a[i][j] / h;
                let mut g = 0.0f64;
                for k in 0..=j {
                    g += a[j][k] * a[i][k];
                }
                for k in (j + 1)..=l {
                    g += a[k][j] * a[i][k];
                }
                e[j] = g / h;
                ff += e[j] * a[i][j];
            }
            let hh = ff / (h + h);
            for j in 0..=l {
                let f = a[i][j];
                let g = e[j] - hh * f;
                e[j] = g;
                for k in 0..=j {
                    a[j][k] -= f * e[k] + g * a[i][k];
                }
            }
        } else {
            e[i] = a[i][l];
        }
        d[i] = h;
    }
    d[0] = 0.0;
    e[0] = 0.0;
    for i in 0..n {
        if d[i] != 0.0 {
            for j in 0..i {
                let mut g = 0.0f64;
                for k in 0..i {
                    g += a[i][k] * a[k][j];
                }
                for k in 0..i {
                    a[k][j] -= g * a[k][i];
                }
            }
        }
        d[i] = a[i][i];
        a[i][i] = 1.0;
        for j in 0..i {
            a[j][i] = 0.0;
            a[i][j] = 0.0;
        }
    }
    for i in 0..(n - 1) {
        e[i] = e[i + 1];
    }
    e[n - 1] = 0.0;
    tridiag_ql(&mut d, &mut e, Some(&mut a));

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&x, &y| d[x].total_cmp(&d[y]));
    let evals = order.iter().map(|&k| d[k]).collect();
    let evecs = order
        .iter()
        .map(|&col| (0..n).map(|row| a[row][col]).collect())
        .collect();
    (evals, evecs)
}

/// Reorthogonalized Lanczos eigensolver for large sparse molecular tight-binding networks (`M > 450`).
#[allow(dead_code)]
fn symmetric_eigen_lanczos(n: usize, diag: &[f64], edges: &[TbEdge], max_vecs: usize) -> (Vec<f64>, Vec<Vec<f64>>) {
    let m = n.min(max_vecs.max(16));
    let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for edge in edges {
        let h_uv = -edge.j_ev;
        adj[edge.u].push((edge.v, h_uv));
        adj[edge.v].push((edge.u, h_uv));
    }

    let mut q_basis: Vec<Vec<f64>> = Vec::with_capacity(m);
    let mut q0 = vec![0.0f64; n];
    // Deterministic smooth broadband initial vector weighted slightly toward low-energy sites
    let mut norm2 = 0.0f64;
    for (i, q_val) in q0.iter_mut().enumerate() {
        let phase = ((i as f64) * 1.272_019_649_514).cos() + 0.37 * ((i as f64) * 0.713).sin();
        *q_val = 1.0 + 0.25 * phase;
        norm2 += *q_val * *q_val;
    }
    let inv_n = 1.0 / norm2.sqrt().max(1e-30);
    for v in &mut q0 {
        *v *= inv_n;
    }
    q_basis.push(q0);

    let mut alpha = vec![0.0f64; m];
    let mut beta = vec![0.0f64; m];
    let mut k_actual = 0usize;

    for j in 0..m {
        let qj = &q_basis[j];
        let mut w = vec![0.0f64; n];
        for i in 0..n {
            let mut sum = diag[i] * qj[i];
            for &(nb, h_ij) in &adj[i] {
                sum += h_ij * qj[nb];
            }
            w[i] = sum;
        }
        let a_j: f64 = w.iter().zip(qj.iter()).map(|(&wi, &qi)| wi * qi).sum();
        alpha[j] = a_j;
        k_actual = j + 1;
        if j + 1 == m {
            break;
        }
        // Full Gram-Schmidt reorthogonalization
        for qi in &q_basis {
            let dot: f64 = w.iter().zip(qi.iter()).map(|(&wi, &qik)| wi * qik).sum();
            for (wi, &qik) in w.iter_mut().zip(qi.iter()) {
                *wi -= dot * qik;
            }
        }
        let b_j = w.iter().map(|v| v * v).sum::<f64>().sqrt();
        if b_j < 1e-12 {
            break;
        }
        beta[j] = b_j;
        let inv_b = 1.0 / b_j;
        for wi in &mut w {
            *wi *= inv_b;
        }
        q_basis.push(w);
    }

    let mut d = alpha[..k_actual].to_vec();
    let mut e = vec![0.0f64; k_actual];
    let n_off = k_actual.saturating_sub(1);
    e[..n_off].copy_from_slice(&beta[..n_off]);
    let mut z = vec![vec![0.0f64; k_actual]; k_actual];
    for (i, row) in z.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    tridiag_ql(&mut d, &mut e, Some(&mut z));

    let mut order: Vec<usize> = (0..k_actual).collect();
    order.sort_by(|&x, &y| d[x].total_cmp(&d[y]));
    let evals: Vec<f64> = order.iter().map(|&k| d[k]).collect();
    let mut evecs = Vec::with_capacity(k_actual);
    for &col in &order {
        let mut psi = vec![0.0f64; n];
        for (j, qj) in q_basis.iter().enumerate() {
            let coef = z[j][col];
            for (p, &qji) in psi.iter_mut().zip(qj.iter()) {
                *p += coef * qji;
            }
        }
        let nrm = psi.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-30);
        for p in &mut psi {
            *p /= nrm;
        }
        evecs.push(psi);
    }
    (evals, evecs)
}

/// Closed-form complex Chebyshev coefficients `c_m` of the Lorentzian kernel
/// `f(y) = 2 / ((a * y + b - e0)^2 + gamma^2)` on `y in [-1, 1]`.
/// Uses the exact Green's function expansion `1/(z - y) = (1/sqrt(z^2 - 1)) [1 + 2 sum_{m>=1} s^m T_m(y)]`
/// with branch selection `|s| < 1`.
fn lorentzian_cheb_moments(a: f64, b: f64, e0: f64, gamma_ev: f64, cheb_order: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; cheb_order];
    if cheb_order == 0 || a <= 0.0 || gamma_ev <= 0.0 {
        return out;
    }
    let x0 = (e0 - b) / a;
    let eta = (gamma_ev / a).max(1e-12);
    let u_re = x0 * x0 - eta * eta - 1.0;
    let u_im = 2.0 * x0 * eta;
    let u_mag = u_re.hypot(u_im);
    let w_re0 = (0.5 * (u_mag + u_re)).max(0.0).sqrt();
    let w_im0 = (0.5 * (u_mag - u_re)).max(0.0).sqrt().copysign(u_im);
    let s1_re = x0 - w_re0;
    let s1_im = eta - w_im0;
    let s2_re = x0 + w_re0;
    let s2_im = eta + w_im0;
    let (w_re, w_im, s_re, s_im) = if s1_re * s1_re + s1_im * s1_im <= s2_re * s2_re + s2_im * s2_im {
        (w_re0, w_im0, s1_re, s1_im)
    } else {
        (-w_re0, -w_im0, s2_re, s2_im)
    };
    let w_n2 = (w_re * w_re + w_im * w_im).max(1e-30);
    let mut cur_re = w_re / w_n2;
    let mut cur_im = -w_im / w_n2;
    let pref = 2.0 / (a * gamma_ev);
    out[0] = pref * (-cur_im);
    for slot in out.iter_mut().skip(1) {
        let next_re = cur_re * s_re - cur_im * s_im;
        let next_im = cur_re * s_im + cur_im * s_re;
        cur_re = next_re;
        cur_im = next_im;
        *slot = 2.0 * pref * (-cur_im);
    }
    out
}

fn default_omega_grid_ev() -> Vec<f64> {
    (0..=20).map(|k| (k as f64) * 0.02).collect()
}

struct KpmCompSpectraOut {
    z_by_t: Vec<f64>,
    num_by_t_axes: Vec<[f64; 3]>,
    num_by_w_axes: Vec<[f64; 3]>,
    e_band_min: f64,
    dos_energies: Vec<f64>,
    dos_vals: Vec<f64>,
}

/// Linear-scaling Kernel Polynomial Method (KPM-TLT) solver evaluating DOS, multi-temperature
/// TLT denominators & current-current numerators, and Kubo-Greenwood frequency conductivity
/// numerators in a single Chebyshev matrix-vector pass.
#[allow(clippy::too_many_arguments)]
fn solve_component_tlt_kpm_spectra(
    mc: usize,
    diag: &[f64],
    edges: &[TbEdge],
    temps_k: &[f64],
    omega_grid_ev: &[f64],
    tau_ps: f64,
    cheb_order: usize,
    n_vecs: usize,
    seed: u64,
) -> KpmCompSpectraOut {
    let cheb_order = cheb_order.clamp(32, 2048);
    let n_vecs = n_vecs.max(4);
    let n_t = temps_k.len().max(1);
    let n_w = omega_grid_ev.len();
    let max_temp = temps_k.iter().copied().fold(300.0, f64::max).max(1.0);
    let kbt_max = KB_EV_K * max_temp;
    let gamma_ev = HBAR_EV_PS / tau_ps.max(1e-4);

    let mut adj: Vec<Vec<(usize, f64, [f64; 3])>> = vec![Vec::new(); mc];
    let mut abs_row_sum = vec![0.0f64; mc];
    for e in edges {
        let h_uv = -e.j_ev;
        adj[e.u].push((e.v, h_uv, e.dr));
        adj[e.v].push((e.u, h_uv, [-e.dr[0], -e.dr[1], -e.dr[2]]));
        abs_row_sum[e.u] += h_uv.abs();
        abs_row_sum[e.v] += h_uv.abs();
    }

    let mut e_lo = f64::INFINITY;
    let mut e_hi = f64::NEG_INFINITY;
    for i in 0..mc {
        e_lo = e_lo.min(diag[i] - abs_row_sum[i]);
        e_hi = e_hi.max(diag[i] + abs_row_sum[i]);
    }
    let span = (e_hi - e_lo).max(0.1);
    let pad = 0.03 * span;
    let e_min = e_lo - pad;
    let e_max = e_hi + pad;
    let a = 0.5 * (e_max - e_min);
    let b = 0.5 * (e_max + e_min);
    if !(a.is_finite() && a > 1e-12) {
        return KpmCompSpectraOut {
            z_by_t: vec![mc as f64; n_t],
            num_by_t_axes: vec![[0.0; 3]; n_t],
            num_by_w_axes: vec![[0.0; 3]; n_w],
            e_band_min: e_lo,
            dos_energies: Vec::new(),
            dos_vals: Vec::new(),
        };
    }
    let inv_a = 1.0 / a;

    let apply_htilde = |x: &[f64], y: &mut [f64]| {
        for i in 0..mc {
            let mut sum = (diag[i] - b) * x[i];
            for &(nb, h_ij, _) in &adj[i] {
                sum += h_ij * x[nb];
            }
            y[i] = sum * inv_a;
        }
    };

    let apply_a_axis = |axis: usize, x: &[f64], y: &mut [f64]| {
        for i in 0..mc {
            let mut sum = 0.0f64;
            for &(nb, h_ij, dr) in &adj[i] {
                sum += dr[axis] * h_ij * x[nb];
            }
            y[i] = sum;
        }
    };

    let np1 = (cheb_order + 1) as f64;
    let theta = PI / np1;
    let cot_theta = theta.cos() / theta.sin();
    let jackson: Vec<f64> = (0..cheb_order)
        .map(|m| {
            let mf = m as f64;
            ((np1 - mf) * (mf * theta).cos() + (mf * theta).sin() * cot_theta) / np1
        })
        .collect();

    // Pass 1: DOS & active band edge
    let mu_sum: Vec<f64> = (0..n_vecs)
        .into_par_iter()
        .map(|rv| {
            let mut rng = SplitMix64(seed ^ ((rv as u64).wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
            let r_vec: Vec<f64> = (0..mc)
                .map(|_| if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 })
                .collect();
            let mut mu_loc = vec![0.0f64; cheb_order];
            let mut t0 = r_vec.clone();
            let mut t1 = vec![0.0f64; mc];
            let mut t2 = vec![0.0f64; mc];
            apply_htilde(&t0, &mut t1);
            mu_loc[0] = r_vec.iter().zip(&t0).map(|(&a, &b)| a * b).sum();
            if cheb_order > 1 {
                mu_loc[1] = r_vec.iter().zip(&t1).map(|(&a, &b)| a * b).sum();
            }
            for slot in mu_loc.iter_mut().take(cheb_order).skip(2) {
                apply_htilde(&t1, &mut t2);
                let mut dot = 0.0f64;
                for i in 0..mc {
                    let v = 2.0 * t2[i] - t0[i];
                    t2[i] = v;
                    dot += r_vec[i] * v;
                }
                *slot = dot;
                std::mem::swap(&mut t0, &mut t1);
                std::mem::swap(&mut t1, &mut t2);
            }
            mu_loc
        })
        .reduce(
            || vec![0.0f64; cheb_order],
            |mut acc, v| {
                for (a, b) in acc.iter_mut().zip(v) {
                    *a += b;
                }
                acc
            },
        );
    let mu_avg: Vec<f64> = mu_sum.into_iter().map(|s| s / (n_vecs as f64)).collect();

    let n_e = cheb_order.max(128);
    let mut dos_energies = Vec::with_capacity(n_e);
    let mut dos_vals = Vec::with_capacity(n_e);
    let mut e_band_min = e_lo;
    let mut found_band = false;
    for k in (0..n_e).rev() {
        let xk = (PI * ((k as f64) + 0.5) / (n_e as f64)).cos();
        let ek = b + a * xk;
        let mut s = jackson[0] * mu_avg[0];
        let mut tm2 = 1.0f64;
        let mut tm1 = xk;
        if cheb_order > 1 {
            s += 2.0 * jackson[1] * mu_avg[1] * tm1;
        }
        for m in 2..cheb_order {
            let tm = 2.0 * xk * tm1 - tm2;
            s += 2.0 * jackson[m] * mu_avg[m] * tm;
            tm2 = tm1;
            tm1 = tm;
        }
        let w_k = (s / (n_e as f64)).max(0.0);
        let g_k = w_k * (n_e as f64) / (PI * a * (1.0 - xk * xk).sqrt().max(1e-12));
        let band_thresh = (1e-4 * (mc as f64) / (n_e as f64)).min(1e-2 / (n_e as f64));
        if !found_band && w_k > band_thresh {
            e_band_min = ek;
            found_band = true;
        }
        dos_energies.push(ek);
        dos_vals.push(g_k);
    }

    let sigma_k = PI * a / (cheb_order as f64);
    let e_win_lo = (e_band_min - 4.0 * sigma_k).max(e_min + 1e-4 * a);
    let mut e_win_hi = (e_band_min + 8.0 * kbt_max).min(e_max - 1e-4 * a);
    if e_win_hi <= e_win_lo {
        e_win_hi = (e_win_lo + 4.0 * kbt_max).min(e_max - 1e-4 * a);
    }
    let n_q = (((e_win_hi - e_win_lo) / (0.5 * sigma_k)).ceil() as usize).clamp(32, 160);
    let de_q = (e_win_hi - e_win_lo) / (n_q as f64);
    let e_q_grid: Vec<f64> = (0..n_q)
        .map(|q| e_win_lo + ((q as f64) + 0.5) * de_q)
        .collect();

    let mut d_qm = vec![vec![0.0f64; cheb_order]; n_q];
    for q in 0..n_q {
        let xq = ((e_q_grid[q] - b) * inv_a).clamp(-0.9999, 0.9999);
        let denom = PI * a * (1.0 - xq * xq).sqrt().max(1e-12);
        let mut tm2 = 1.0f64;
        let mut tm1 = xq;
        d_qm[q][0] = jackson[0] / denom;
        if cheb_order > 1 {
            d_qm[q][1] = 2.0 * jackson[1] * tm1 / denom;
        }
        for m in 2..cheb_order {
            let tm = 2.0 * xq * tm1 - tm2;
            d_qm[q][m] = 2.0 * jackson[m] * tm / denom;
            tm2 = tm1;
            tm1 = tm;
        }
    }

    let apply_jackson_to_lorentz = gamma_ev < 0.5 * sigma_k;
    let c0_qm: Vec<Vec<f64>> = e_q_grid
        .iter()
        .map(|&eq| {
            let mut m = lorentzian_cheb_moments(a, b, eq, gamma_ev, cheb_order);
            if apply_jackson_to_lorentz {
                for (dst, &jk) in m.iter_mut().zip(&jackson) {
                    *dst *= jk;
                }
            }
            m
        })
        .collect();
    let cw_qm: Vec<Vec<Vec<f64>>> = omega_grid_ev
        .iter()
        .map(|&hw| {
            e_q_grid
                .iter()
                .map(|&eq| {
                    let mut m = lorentzian_cheb_moments(a, b, eq + hw, gamma_ev, cheb_order);
                    if apply_jackson_to_lorentz {
                        for (dst, &jk) in m.iter_mut().zip(&jackson) {
                            *dst *= jk;
                        }
                    }
                    m
                })
                .collect()
        })
        .collect();

    let (dos_r_avg, jj_avg) = (0..n_vecs)
        .into_par_iter()
        .map(|rv| {
            let mut rng = SplitMix64(seed ^ ((rv as u64).wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
            let r_vec: Vec<f64> = (0..mc)
                .map(|_| if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 })
                .collect();

            let mut psi_q = vec![vec![0.0f64; mc]; n_q];
            let mut t0 = r_vec.clone();
            let mut t1 = vec![0.0f64; mc];
            let mut t2 = vec![0.0f64; mc];
            for (dq, pq) in d_qm.iter().zip(&mut psi_q) {
                let d0 = dq[0];
                for (dst, &v) in pq.iter_mut().zip(&t0) {
                    *dst += d0 * v;
                }
            }
            if cheb_order > 1 {
                apply_htilde(&t0, &mut t1);
                for (dq, pq) in d_qm.iter().zip(&mut psi_q) {
                    let d1 = dq[1];
                    for (dst, &v) in pq.iter_mut().zip(&t1) {
                        *dst += d1 * v;
                    }
                }
            }
            for m in 2..cheb_order {
                apply_htilde(&t1, &mut t2);
                for i in 0..mc {
                    t2[i] = 2.0 * t2[i] - t0[i];
                }
                for (dq, pq) in d_qm.iter().zip(&mut psi_q) {
                    let dm = dq[m];
                    for (dst, &v) in pq.iter_mut().zip(&t2) {
                        *dst += dm * v;
                    }
                }
                std::mem::swap(&mut t0, &mut t1);
                std::mem::swap(&mut t1, &mut t2);
            }

            let dos_r: Vec<f64> = psi_q
                .iter()
                .map(|pq| r_vec.iter().zip(pq).map(|(&ri, &pi)| ri * pi).sum())
                .collect();

            let mut phi_all_q = vec![vec![0.0f64; mc]; n_q];
            let mut jj_axes = vec![vec![vec![0.0f64; cheb_order]; n_q]; 3];
            for (axis, jj_axis) in jj_axes.iter_mut().enumerate().take(3) {
                for (pq, phq) in psi_q.iter().zip(&mut phi_all_q) {
                    apply_a_axis(axis, pq, phq);
                }
                apply_a_axis(axis, &r_vec, &mut t0);
                for (phq, jj) in phi_all_q.iter().zip(jj_axis.iter_mut()) {
                    jj[0] = phq.iter().zip(&t0).map(|(&p, &v)| p * v).sum();
                }
                if cheb_order > 1 {
                    apply_htilde(&t0, &mut t1);
                    for (phq, jj) in phi_all_q.iter().zip(jj_axis.iter_mut()) {
                        jj[1] = phq.iter().zip(&t1).map(|(&p, &v)| p * v).sum();
                    }
                }
                for m in 2..cheb_order {
                    apply_htilde(&t1, &mut t2);
                    for i in 0..mc {
                        t2[i] = 2.0 * t2[i] - t0[i];
                    }
                    for (phq, jj) in phi_all_q.iter().zip(jj_axis.iter_mut()) {
                        jj[m] = phq.iter().zip(&t2).map(|(&p, &v)| p * v).sum();
                    }
                    std::mem::swap(&mut t0, &mut t1);
                    std::mem::swap(&mut t1, &mut t2);
                }
            }
            (dos_r, jj_axes)
        })
        .reduce(
            || (vec![0.0f64; n_q], vec![vec![vec![0.0f64; cheb_order]; n_q]; 3]),
            |mut acc, item| {
                for (a, b) in acc.0.iter_mut().zip(item.0) {
                    *a += b;
                }
                for ax in 0..3 {
                    for q in 0..n_q {
                        for m in 0..cheb_order {
                            acc.1[ax][q][m] += item.1[ax][q][m];
                        }
                    }
                }
                acc
            },
        );

    let inv_r = 1.0 / (n_vecs as f64);
    let dos_avg: Vec<f64> = dos_r_avg.into_iter().map(|v| v * inv_r).collect();

    let mut z_by_t = vec![0.0f64; n_t];
    let mut num_by_t_axes = vec![[0.0f64; 3]; n_t];
    for (ti, &temp_k) in temps_k.iter().enumerate() {
        let kbt_ev = (KB_EV_K * temp_k.max(1.0)).max(1e-6);
        let mut z_t = 0.0f64;
        let mut n_ax = [0.0f64; 3];
        for q in 0..n_q {
            let wq = de_q * (-(e_q_grid[q] - e_band_min) / kbt_ev).exp();
            z_t += wq * dos_avg[q];
            for ax in 0..3 {
                let s_q: f64 = c0_qm[q]
                    .iter()
                    .zip(&jj_avg[ax][q])
                    .map(|(&c, &m)| c * m * inv_r)
                    .sum();
                n_ax[ax] += wq * s_q;
            }
        }
        z_by_t[ti] = z_t.max(0.0);
        num_by_t_axes[ti] = [n_ax[0].max(0.0), n_ax[1].max(0.0), n_ax[2].max(0.0)];
    }

    let kbt0 = (KB_EV_K * temps_k.first().copied().unwrap_or(300.0).max(1.0)).max(1e-6);
    let boltz0: Vec<f64> = e_q_grid
        .iter()
        .map(|&eq| de_q * (-(eq - e_band_min) / kbt0).exp())
        .collect();
    let mut num_by_w_axes = vec![[0.0f64; 3]; n_w];
    for wi in 0..n_w {
        let mut n_ax = [0.0f64; 3];
        for q in 0..n_q {
            let wq = boltz0[q];
            for ax in 0..3 {
                let s_q: f64 = cw_qm[wi][q]
                    .iter()
                    .zip(&jj_avg[ax][q])
                    .map(|(&c, &m)| c * m * inv_r)
                    .sum();
                n_ax[ax] += wq * s_q;
            }
        }
        num_by_w_axes[wi] = [n_ax[0].max(0.0), n_ax[1].max(0.0), n_ax[2].max(0.0)];
    }

    KpmCompSpectraOut {
        z_by_t,
        num_by_t_axes,
        num_by_w_axes,
        e_band_min,
        dos_energies,
        dos_vals,
    }
}

/// Linear-scaling Kernel Polynomial Method (KPM) Kubo-TLT solver for a single connected component
/// using Jackson-damped Chebyshev expansion and Hutchinson Rademacher random vectors.
#[allow(dead_code)]
#[allow(clippy::too_many_arguments)]
fn solve_component_tlt_kpm(
    mc: usize,
    diag: &[f64],
    edges: &[TbEdge],
    temp_k: f64,
    tau_ps: f64,
    cheb_order: usize,
    n_vecs: usize,
    seed: u64,
) -> (f64, [f64; 3], f64, Vec<f64>, Vec<f64>) {
    let out = solve_component_tlt_kpm_spectra(
        mc,
        diag,
        edges,
        &[temp_k],
        &[],
        tau_ps,
        cheb_order,
        n_vecs,
        seed,
    );
    (
        out.z_by_t[0],
        out.num_by_t_axes[0],
        out.e_band_min,
        out.dos_energies,
        out.dos_vals,
    )
}

pub(crate) struct FrameTltSpectraOut {
    pub(crate) l_loc_nm: f64,
    pub(crate) l_loc_z_nm: f64,
    pub(crate) mu_tlt_iso: f64,
    pub(crate) mu_tlt_z: f64,
    pub(crate) ipr_avg: f64,
    pub(crate) used_kpm: bool,
    pub(crate) max_mc: usize,
    pub(crate) dos_e: Vec<f64>,
    pub(crate) dos_v: Vec<f64>,
    pub(crate) sigma_omega: Vec<TltConductivityPoint>,
    pub(crate) temp_scan: Vec<TltTempPoint>,
}

/// Solves a single-frame tight-binding Hamiltonian via exact connected-component decomposition
/// and KPM-TLT for giant clusters (`M_c > kpm_threshold`), returning base TLT mobility alongside
/// full Kubo-Greenwood frequency-dependent conductivity `sigma(omega)` and multi-temperature `mu_TLT(T)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_frame_tlt_with_spectra(
    snap: &TightBindingFrameSnapshot,
    tau_vib_ps: f64,
    kpm_threshold: usize,
    kpm_order: usize,
    kpm_vecs: usize,
    extra_temps_k: &[f64],
    omega_grid_ev: &[f64],
    seed: u64,
) -> FrameTltSpectraOut {
    let m = snap.mol_indices.len();
    let base_temp = if snap.temp_k > 1.0 { snap.temp_k } else { 300.0 };
    let mut temps_all = vec![base_temp];
    for &t in extra_temps_k {
        if t.is_finite() && t > 1.0 {
            temps_all.push(t);
        }
    }
    let n_t = temps_all.len();
    let n_w = omega_grid_ev.len();
    if m < 2 || snap.edges.is_empty() {
        return FrameTltSpectraOut {
            l_loc_nm: 0.0,
            l_loc_z_nm: 0.0,
            mu_tlt_iso: 0.0,
            mu_tlt_z: 0.0,
            ipr_avg: 1.0,
            used_kpm: false,
            max_mc: m.min(1),
            dos_e: Vec::new(),
            dos_v: Vec::new(),
            sigma_omega: omega_grid_ev
                .iter()
                .map(|&hw| TltConductivityPoint {
                    hbar_omega_ev: hw,
                    omega_rad_ps: hw / HBAR_EV_PS,
                    wavenumber_cm_inv: hw * 8065.54429,
                    mu1_iso_cm2_vs: 0.0,
                    mu1_z_cm2_vs: 0.0,
                    sigma1_iso_s_cm: 0.0,
                    sigma1_z_s_cm: 0.0,
                })
                .collect(),
            temp_scan: extra_temps_k
                .iter()
                .map(|&tk| TltTempPoint {
                    temp_k: tk,
                    l_loc_nm: 0.0,
                    l_loc_z_nm: 0.0,
                    mu_tlt_iso_cm2_vs: 0.0,
                    mu_tlt_z_cm2_vs: 0.0,
                })
                .collect(),
        };
    }

    let mut adj: Vec<Vec<(usize, &TbEdge)>> = vec![Vec::new(); m];
    for e in &snap.edges {
        adj[e.u].push((e.v, e));
        adj[e.v].push((e.u, e));
    }

    let mut visited = vec![false; m];
    let mut comp_id = vec![0usize; m];
    let mut comp_local = vec![0usize; m];
    let mut comps: Vec<Vec<usize>> = Vec::new();
    let mut q = VecDeque::new();
    for start in 0..m {
        if visited[start] {
            continue;
        }
        let cid = comps.len();
        visited[start] = true;
        q.push_back(start);
        let mut nodes = Vec::new();
        while let Some(u) = q.pop_front() {
            comp_id[u] = cid;
            comp_local[u] = nodes.len();
            nodes.push(u);
            for &(v, _) in &adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    q.push_back(v);
                }
            }
        }
        comps.push(nodes);
    }

    let mut comp_edges: Vec<Vec<TbEdge>> = vec![Vec::new(); comps.len()];
    for e in &snap.edges {
        let cid = comp_id[e.u];
        comp_edges[cid].push(TbEdge {
            u: comp_local[e.u],
            v: comp_local[e.v],
            mol_u: e.mol_u,
            mol_v: e.mol_v,
            j_ev: e.j_ev,
            dr: e.dr,
        });
    }

    let tau_ps = tau_vib_ps.max(1e-4);
    let gamma_ev = HBAR_EV_PS / tau_ps;
    let gamma2 = gamma_ev * gamma_ev;

    struct StateTerm {
        e_ev: f64,
        ipr: f64,
        s_axes: [f64; 3],
        s_w_axes: Vec<[f64; 3]>,
    }
    let mut state_terms: Vec<StateTerm> = Vec::with_capacity(m);
    struct KpmCompAccum {
        z_by_t: Vec<f64>,
        num_by_t_axes: Vec<[f64; 3]>,
        num_by_w_axes: Vec<[f64; 3]>,
        e_band_min: f64,
        mc: usize,
    }
    let mut kpm_terms: Vec<KpmCompAccum> = Vec::new();
    let mut used_kpm = false;
    let mut max_mc = 1usize;
    let mut kpm_dos_e: Vec<f64> = Vec::new();
    let mut kpm_dos_v: Vec<f64> = Vec::new();
    let mut e_min = f64::INFINITY;

    for (cid, nodes) in comps.iter().enumerate() {
        let mc = nodes.len();
        max_mc = max_mc.max(mc);
        if mc == 1 {
            let e0 = snap.site_energies_ev[nodes[0]];
            e_min = e_min.min(e0);
            state_terms.push(StateTerm {
                e_ev: e0,
                ipr: 1.0,
                s_axes: [0.0; 3],
                s_w_axes: vec![[0.0; 3]; n_w],
            });
            continue;
        }
        let c_edges = &comp_edges[cid];
        if mc > kpm_threshold {
            used_kpm = true;
            let c_diag: Vec<f64> = nodes.iter().map(|&gi| snap.site_energies_ev[gi]).collect();
            let kout = solve_component_tlt_kpm_spectra(
                mc,
                &c_diag,
                c_edges,
                &temps_all,
                omega_grid_ev,
                tau_ps,
                kpm_order,
                kpm_vecs,
                seed ^ ((cid as u64).wrapping_add(1).wrapping_mul(0x517C_C1B7_2722_0A95)),
            );
            e_min = e_min.min(kout.e_band_min);
            kpm_terms.push(KpmCompAccum {
                z_by_t: kout.z_by_t,
                num_by_t_axes: kout.num_by_t_axes,
                num_by_w_axes: kout.num_by_w_axes,
                e_band_min: kout.e_band_min,
                mc,
            });
            if kpm_dos_v.is_empty() && !kout.dos_energies.is_empty() {
                kpm_dos_e = kout.dos_energies;
                kpm_dos_v = kout.dos_vals;
            }
            continue;
        }
        let mut a = vec![vec![0.0f64; mc]; mc];
        for (li, &gi) in nodes.iter().enumerate() {
            a[li][li] = snap.site_energies_ev[gi];
        }
        for e in c_edges {
            let h_uv = -e.j_ev;
            a[e.u][e.v] = h_uv;
            a[e.v][e.u] = h_uv;
        }
        let (evals, evecs) = symmetric_eigen_exact(a);

        let k_states = evals.len();
        if k_states == 0 {
            continue;
        }
        e_min = e_min.min(evals[0]);

        let mut comp_s = vec![[0.0f64; 3]; k_states];
        let mut comp_sw = vec![vec![[0.0f64; 3]; n_w]; k_states];
        let mut cx = vec![0.0f64; mc];
        let mut cy = vec![0.0f64; mc];
        let mut cz = vec![0.0f64; mc];
        for (m_idx, psi_m) in evecs.iter().enumerate() {
            cx.fill(0.0);
            cy.fill(0.0);
            cz.fill(0.0);
            for edge in c_edges {
                let h_uv = -edge.j_ev;
                let pm_v = psi_m[edge.v];
                let pm_u = psi_m[edge.u];
                cx[edge.u] += edge.dr[0] * h_uv * pm_v;
                cy[edge.u] += edge.dr[1] * h_uv * pm_v;
                cz[edge.u] += edge.dr[2] * h_uv * pm_v;
                cx[edge.v] -= edge.dr[0] * h_uv * pm_u;
                cy[edge.v] -= edge.dr[1] * h_uv * pm_u;
                cz[edge.v] -= edge.dr[2] * h_uv * pm_u;
            }
            let em = evals[m_idx];
            for (n_idx, psi_n) in evecs.iter().enumerate() {
                if n_idx == m_idx {
                    continue;
                }
                let de = em - evals[n_idx];
                let mut dot_x = 0.0f64;
                let mut dot_y = 0.0f64;
                let mut dot_z = 0.0f64;
                for i in 0..mc {
                    let pn = psi_n[i];
                    dot_x += pn * cx[i];
                    dot_y += pn * cy[i];
                    dot_z += pn * cz[i];
                }
                let dx2 = dot_x * dot_x;
                let dy2 = dot_y * dot_y;
                let dz2 = dot_z * dot_z;
                let inv_denom = 2.0 / (de * de + gamma2);
                comp_s[n_idx][0] += inv_denom * dx2;
                comp_s[n_idx][1] += inv_denom * dy2;
                comp_s[n_idx][2] += inv_denom * dz2;
                for (wi, &hw) in omega_grid_ev.iter().enumerate() {
                    let dw = de - hw;
                    let w_den = 2.0 / (dw * dw + gamma2);
                    comp_sw[n_idx][wi][0] += w_den * dx2;
                    comp_sw[n_idx][wi][1] += w_den * dy2;
                    comp_sw[n_idx][wi][2] += w_den * dz2;
                }
            }
        }

        for (n_idx, psi_n) in evecs.iter().enumerate() {
            let p4: f64 = psi_n.iter().map(|&c| { let c2 = c * c; c2 * c2 }).sum();
            let ipr = if p4 > 0.0 { 1.0 / p4 } else { 1.0 };
            state_terms.push(StateTerm {
                e_ev: evals[n_idx],
                ipr,
                s_axes: comp_s[n_idx],
                s_w_axes: std::mem::take(&mut comp_sw[n_idx]),
            });
        }
    }

    let mut l_loc_by_t = Vec::with_capacity(n_t);
    let mut l_loc_z_by_t = Vec::with_capacity(n_t);
    let mut mu_iso_by_t = Vec::with_capacity(n_t);
    let mut mu_z_by_t = Vec::with_capacity(n_t);
    let mut ipr_base = 1.0f64;
    let mut l2_w_base = vec![[0.0f64; 3]; n_w];

    for (ti, &tk) in temps_all.iter().enumerate() {
        let kbt_ev = (KB_EV_K * tk.max(1.0)).max(1e-6);
        let mut z_part = 0.0f64;
        for st in &state_terms {
            z_part += (-(st.e_ev - e_min) / kbt_ev).exp();
        }
        for kt in &kpm_terms {
            let shift = (-(kt.e_band_min - e_min) / kbt_ev).exp();
            z_part += kt.z_by_t[ti] * shift;
        }
        if z_part <= 0.0 || !z_part.is_finite() {
            l_loc_by_t.push(0.0);
            l_loc_z_by_t.push(0.0);
            mu_iso_by_t.push(0.0);
            mu_z_by_t.push(0.0);
            continue;
        }
        let mut l2_axes = [0.0f64; 3];
        let mut ipr_acc = 0.0f64;
        for st in &state_terms {
            let wn = (-(st.e_ev - e_min) / kbt_ev).exp() / z_part;
            if wn > 1e-12 {
                if ti == 0 {
                    ipr_acc += wn * st.ipr;
                    for (l2_w, s_w) in l2_w_base.iter_mut().zip(&st.s_w_axes) {
                        l2_w[0] += wn * s_w[0];
                        l2_w[1] += wn * s_w[1];
                        l2_w[2] += wn * s_w[2];
                    }
                }
                l2_axes[0] += wn * st.s_axes[0];
                l2_axes[1] += wn * st.s_axes[1];
                l2_axes[2] += wn * st.s_axes[2];
            }
        }
        for kt in &kpm_terms {
            let z_kt = kt.z_by_t[ti];
            if z_kt > 0.0 {
                let shift = (-(kt.e_band_min - e_min) / kbt_ev).exp();
                let comp_w = (z_kt * shift) / z_part;
                let l2_x = kt.num_by_t_axes[ti][0] / z_kt;
                let l2_y = kt.num_by_t_axes[ti][1] / z_kt;
                let l2_z = kt.num_by_t_axes[ti][2] / z_kt;
                l2_axes[0] += comp_w * l2_x;
                l2_axes[1] += comp_w * l2_y;
                l2_axes[2] += comp_w * l2_z;
                if ti == 0 {
                    let l2_iso_c = (l2_x + l2_y + l2_z) / 3.0;
                    let ipr_est = (l2_iso_c.sqrt() / 0.38).powi(2).clamp(1.0, kt.mc as f64);
                    ipr_acc += comp_w * ipr_est;
                    for (l2_w, num_w) in l2_w_base.iter_mut().zip(&kt.num_by_w_axes) {
                        l2_w[0] += comp_w * (num_w[0] / z_kt);
                        l2_w[1] += comp_w * (num_w[1] / z_kt);
                        l2_w[2] += comp_w * (num_w[2] / z_kt);
                    }
                }
            }
        }
        if ti == 0 {
            ipr_base = ipr_acc.max(1.0);
        }
        let l2_iso = (l2_axes[0] + l2_axes[1] + l2_axes[2]) / 3.0;
        let l2_z = l2_axes[2];
        let conv = 1.0e-2 / (2.0 * tau_ps * kbt_ev);
        l_loc_by_t.push(l2_iso.sqrt());
        l_loc_z_by_t.push(l2_z.sqrt());
        mu_iso_by_t.push(l2_iso * conv);
        mu_z_by_t.push(l2_z * conv);
    }

    // Optical / frequency-dependent Kubo-Greenwood conductivity sigma(omega) at base temperature
    let kbt0 = (KB_EV_K * base_temp.max(1.0)).max(1e-6);
    // Nominal mobile carrier concentration = 1% of molecular sites / cell_vol (in cm^-3)
    let n_c_cm3 = if snap.cell_vol_nm3 > 1e-6 {
        0.01 * (m as f64) / (snap.cell_vol_nm3 * 1.0e-21)
    } else {
        1.0e19
    };
    const Q_E_COUL: f64 = 1.602_176_634e-19;
    let sigma_omega: Vec<TltConductivityPoint> = omega_grid_ev
        .iter()
        .enumerate()
        .map(|(wi, &hw)| {
            let db_fac = if hw < 1.0e-9 {
                1.0 / kbt0
            } else {
                (1.0 - (-hw / kbt0).exp()) / hw
            };
            let pref = (1.0e-2 / (2.0 * tau_ps)) * db_fac;
            let s_iso = (l2_w_base[wi][0] + l2_w_base[wi][1] + l2_w_base[wi][2]) / 3.0;
            let s_z = l2_w_base[wi][2];
            let mu1_iso = (s_iso * pref).max(0.0);
            let mu1_z = (s_z * pref).max(0.0);
            TltConductivityPoint {
                hbar_omega_ev: hw,
                omega_rad_ps: hw / HBAR_EV_PS,
                wavenumber_cm_inv: hw * 8065.54429,
                mu1_iso_cm2_vs: mu1_iso,
                mu1_z_cm2_vs: mu1_z,
                sigma1_iso_s_cm: n_c_cm3 * Q_E_COUL * mu1_iso,
                sigma1_z_s_cm: n_c_cm3 * Q_E_COUL * mu1_z,
            }
        })
        .collect();

    let temp_scan: Vec<TltTempPoint> = extra_temps_k
        .iter()
        .enumerate()
        .filter_map(|(k, &tk)| {
            let idx = k + 1;
            if idx < n_t && tk.is_finite() && tk > 1.0 {
                Some(TltTempPoint {
                    temp_k: tk,
                    l_loc_nm: l_loc_by_t[idx],
                    l_loc_z_nm: l_loc_z_by_t[idx],
                    mu_tlt_iso_cm2_vs: mu_iso_by_t[idx],
                    mu_tlt_z_cm2_vs: mu_z_by_t[idx],
                })
            } else {
                None
            }
        })
        .collect();

    FrameTltSpectraOut {
        l_loc_nm: l_loc_by_t[0],
        l_loc_z_nm: l_loc_z_by_t[0],
        mu_tlt_iso: mu_iso_by_t[0],
        mu_tlt_z: mu_z_by_t[0],
        ipr_avg: ipr_base,
        used_kpm,
        max_mc,
        dos_e: kpm_dos_e,
        dos_v: kpm_dos_v,
        sigma_omega,
        temp_scan,
    }
}

/// Solves a single-frame tight-binding Hamiltonian via exact connected-component decomposition
/// (block-diagonal exact eigensolve for components `M_c <= kpm_threshold`, linear-scaling KPM-TLT for giant percolating clusters)
/// and evaluates Transient Localization Theory (TLT) localization lengths and mobilities.
pub(crate) fn solve_frame_tlt_with_kpm(
    snap: &TightBindingFrameSnapshot,
    tau_vib_ps: f64,
    kpm_threshold: usize,
    kpm_order: usize,
    kpm_vecs: usize,
    seed: u64,
) -> (f64, f64, f64, f64, f64, bool, usize, Vec<f64>, Vec<f64>) {
    let out = solve_frame_tlt_with_spectra(
        snap,
        tau_vib_ps,
        kpm_threshold,
        kpm_order,
        kpm_vecs,
        &[],
        &[],
        seed,
    );
    (
        out.l_loc_nm,
        out.l_loc_z_nm,
        out.mu_tlt_iso,
        out.mu_tlt_z,
        out.ipr_avg,
        out.used_kpm,
        out.max_mc,
        out.dos_e,
        out.dos_v,
    )
}

#[allow(dead_code)]
pub(crate) fn solve_frame_tlt(
    snap: &TightBindingFrameSnapshot,
    tau_vib_ps: f64,
) -> (f64, f64, f64, f64, f64) {
    let (l, lz, mu, muz, ipr, _, _, _, _) =
        solve_frame_tlt_with_kpm(snap, tau_vib_ps, 1200, 256, 16, 42);
    (l, lz, mu, muz, ipr)
}

/// Computes normalized zero-mean temporal autocorrelation for time-series maps and integrated relaxation time.
fn compute_pair_and_site_autocorr(
    n_frames: usize,
    mean_dt_ps: f64,
    pair_series: &BTreeMap<(usize, usize), Vec<(usize, f64)>>,
    site_series: &BTreeMap<usize, Vec<(usize, f64)>>,
    vib_spectrum: bool,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, f64, f64, bool) {
    let high_freq = vib_spectrum || (mean_dt_ps > 0.0 && mean_dt_ps < 0.05);
    let max_lag = if high_freq {
        (n_frames / 2).min(512)
    } else {
        (n_frames / 2).min(24)
    };
    let mut acf_lags = Vec::with_capacity(max_lag + 1);
    let mut acf_j = vec![0.0f64; max_lag + 1];
    let mut acf_e = vec![0.0f64; max_lag + 1];

    // Precompute zero-mean dense arrays over [0..n_frames] (Option<f64>) for pairs/sites with >= 2 samples.
    let mut pair_flucts: Vec<Vec<Option<f64>>> = Vec::new();
    for entries in pair_series.values() {
        if entries.len() < 2 {
            continue;
        }
        let mean_v = entries.iter().map(|&(_, v)| v).sum::<f64>() / (entries.len() as f64);
        let mut arr = vec![None; n_frames];
        for &(fi, v) in entries {
            arr[fi] = Some(v - mean_v);
        }
        pair_flucts.push(arr);
    }

    let mut site_flucts: Vec<Vec<Option<f64>>> = Vec::new();
    for entries in site_series.values() {
        if entries.len() < 2 {
            continue;
        }
        let mean_v = entries.iter().map(|&(_, v)| v).sum::<f64>() / (entries.len() as f64);
        let mut arr = vec![None; n_frames];
        for &(fi, v) in entries {
            arr[fi] = Some(v - mean_v);
        }
        site_flucts.push(arr);
    }

    for lag in 0..=max_lag {
        acf_lags.push((lag as f64) * mean_dt_ps);
        let (mut num_j, mut den_j) = (0.0f64, 0.0f64);
        for arr in &pair_flucts {
            for t in 0..(n_frames - lag) {
                if let (Some(a), Some(b)) = (arr[t], arr[t + lag]) {
                    num_j += a * b;
                    den_j += 0.5 * (a * a + b * b);
                }
            }
        }
        acf_j[lag] = if den_j > 0.0 {
            (num_j / den_j).clamp(-1.0, 1.0)
        } else if lag == 0 {
            1.0
        } else {
            0.0
        };

        let (mut num_e, mut den_e) = (0.0f64, 0.0f64);
        for arr in &site_flucts {
            for t in 0..(n_frames - lag) {
                if let (Some(a), Some(b)) = (arr[t], arr[t + lag]) {
                    num_e += a * b;
                    den_e += 0.5 * (a * a + b * b);
                }
            }
        }
        acf_e[lag] = if den_e > 0.0 {
            (num_e / den_e).clamp(-1.0, 1.0)
        } else if lag == 0 {
            1.0
        } else {
            0.0
        };
    }

    // Estimate intermolecular vibrational correlation time tau_vib (ps) from C_J(tau).
    let (tau_vib_raw_ps, tau_vib_ps, tau_vib_clamped) =
        if n_frames >= 2 && mean_dt_ps > 0.0 && acf_lags.len() >= 2 {
            let mut integral = 0.0f64;
            let mut crossed_zero = false;
            let mut last_pos_lag = 0usize;
            for lag in 1..acf_lags.len() {
                let c0 = acf_j[lag - 1];
                let c1 = acf_j[lag];
                let dt = acf_lags[lag] - acf_lags[lag - 1];
                if c1 <= 0.0 {
                    if c0 > 0.0 {
                        let frac = c0 / (c0 - c1).max(1e-12);
                        integral += 0.5 * c0 * dt * frac;
                    }
                    crossed_zero = true;
                    break;
                }
                integral += 0.5 * (c0 + c1) * dt;
                last_pos_lag = lag;
            }
            if !crossed_zero && last_pos_lag >= 1 {
                let c_last = acf_j[last_pos_lag];
                let t_last = acf_lags[last_pos_lag];
                if c_last > 0.05 && c_last < 0.995 && t_last > 0.0 {
                    let tau_tail = -t_last / c_last.ln();
                    integral += c_last * tau_tail;
                }
            }
            if high_freq {
                let raw = integral.max(1e-4);
                (raw, raw, false)
            } else if crossed_zero && acf_j[1] < 0.05 && mean_dt_ps >= 0.25 {
                let clamped = integral.clamp(0.08, 0.50);
                (integral, clamped, (clamped - integral).abs() > 1e-12)
            } else {
                let clamped = integral.clamp(0.04, 10.0);
                (integral, clamped, (clamped - integral).abs() > 1e-12)
            }
        } else {
            (0.25, 0.25, true)
        };

    (acf_lags, acf_j, acf_e, tau_vib_raw_ps, tau_vib_ps, tau_vib_clamped)
}

/// Computes Peierls coupling spectral density J_Peierls(omega) from C_J(tau) via Hann-windowed cosine FT.
fn compute_peierls_vib_spectrum(
    acf_lags_ps: &[f64],
    acf_j: &[f64],
    sigma_j_ev: f64,
    mean_dt_ps: f64,
    kbt_ev: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, f64) {
    if acf_lags_ps.len() < 2 || mean_dt_ps <= 0.0 || sigma_j_ev <= 0.0 {
        return (Vec::new(), Vec::new(), Vec::new(), Vec::new(), 0.0);
    }
    let tau_max = *acf_lags_ps.last().unwrap_or(&0.0);
    if tau_max <= 0.0 {
        return (Vec::new(), Vec::new(), Vec::new(), Vec::new(), 0.0);
    }
    let omega_nyq = (PI / mean_dt_ps).min(450.0);
    let n_freq = 128usize;
    let d_omega = omega_nyq / (n_freq as f64);
    let var_j = sigma_j_ev * sigma_j_ev;
    // 1 rad/ps -> cm^-1 = 1 / (2 * pi * c_cm_per_ps), c_cm_per_ps = 0.0299792458
    let rad_ps_to_cm_inv = 1.0 / (2.0 * PI * 0.0299792458);

    let mut omega_vec = Vec::with_capacity(n_freq);
    let mut wn_vec = Vec::with_capacity(n_freq);
    let mut sj_vec = Vec::with_capacity(n_freq);
    let mut j_peierls_vec = Vec::with_capacity(n_freq);

    let mut peak_j = -1.0f64;
    let mut peak_wn = 0.0f64;
    for k in 1..=n_freq {
        let omega = (k as f64) * d_omega;
        let mut integral = 0.0f64;
        for idx in 1..acf_lags_ps.len() {
            let t0 = acf_lags_ps[idx - 1];
            let t1 = acf_lags_ps[idx];
            let w0 = 0.5 * (1.0 + (PI * t0 / tau_max).cos());
            let w1 = 0.5 * (1.0 + (PI * t1 / tau_max).cos());
            let y0 = var_j * acf_j[idx - 1] * w0 * (omega * t0).cos();
            let y1 = var_j * acf_j[idx] * w1 * (omega * t1).cos();
            integral += 0.5 * (y0 + y1) * (t1 - t0);
        }
        let sj = (2.0 * integral).max(0.0);
        let j_p = if kbt_ev > 0.0 {
            (omega / (2.0 * kbt_ev)) * sj
        } else {
            0.0
        };
        let wn = omega * rad_ps_to_cm_inv;
        if j_p > peak_j {
            peak_j = j_p;
            peak_wn = wn;
        }
        omega_vec.push(omega);
        wn_vec.push(wn);
        sj_vec.push(sj);
        j_peierls_vec.push(j_p);
    }
    (omega_vec, wn_vec, sj_vec, j_peierls_vec, peak_wn)
}

/// Analyzes Peierls off-diagonal dynamic disorder and Transient Localization Theory (TLT) across
/// consecutive tight-binding snapshots of a molecular species (`hole` or `electron`).
#[allow(dead_code)]
pub fn analyze_dynamic_disorder_species(
    carrier: &str,
    snaps: &[TightBindingFrameSnapshot],
) -> DynamicDisorderSpeciesSummary {
    analyze_dynamic_disorder_species_ex(carrier, snaps, &MorphologyConfig::default())
}

pub fn analyze_dynamic_disorder_species_ex(
    carrier: &str,
    snaps: &[TightBindingFrameSnapshot],
    cfg: &MorphologyConfig,
) -> DynamicDisorderSpeciesSummary {
    let nf = snaps.len();
    if nf == 0 {
        return DynamicDisorderSpeciesSummary {
            carrier: carrier.to_string(),
            n_frames: 0,
            n_sites: 0,
            n_tracked_pairs: 0,
            mean_abs_j_ev: 0.0,
            sigma_j_ev: 0.0,
            relative_disorder_ratio: 0.0,
            sigma_e_dyn_ev: 0.0,
            peierls_reorg_ev: 0.0,
            g_peierls: 0.0,
            tau_vib_ps: 0.25,
            tau_vib_raw_ps: 0.25,
            tau_vib_clamped: true,
            acf_dt_ps: 0.0,
            acf_lags_ps: vec![0.0],
            acf_j: vec![1.0],
            acf_e: vec![1.0],
            mean_l_loc_nm: 0.0,
            mean_l_loc_z_nm: 0.0,
            mean_mu_tlt_iso_cm2_vs: 0.0,
            mean_mu_tlt_z_cm2_vs: 0.0,
            mean_mu_marcus_iso_cm2_vs: 0.0,
            mean_mu_marcus_z_cm2_vs: 0.0,
            tlt_over_marcus_ratio: 0.0,
            kpm_used_frames: 0,
            kpm_max_component_size: 0,
            dos_energies_ev: Vec::new(),
            dos_values: Vec::new(),
            optical_conductivity: Vec::new(),
            tlt_temperature_scan: Vec::new(),
            vib_omega_rad_ps: Vec::new(),
            vib_wavenumber_cm_inv: Vec::new(),
            vib_s_j_ev2_ps: Vec::new(),
            vib_j_peierls_ev: Vec::new(),
            vib_peak_wavenumber_cm_inv: 0.0,
            mode_specific_tlt: cfg.mode_specific_tlt,
            g_hf_quantum: 0.0,
            polaron_band_narrowing: 1.0,
            sigma_j_lf_ev: 0.0,
            frames: Vec::new(),
        };
    }

    let mut pair_series: BTreeMap<(usize, usize), Vec<(usize, f64)>> = BTreeMap::new();
    let mut site_series: BTreeMap<usize, Vec<(usize, f64)>> = BTreeMap::new();
    let mut abs_j_sum = 0.0f64;
    let mut abs_j_cnt = 0usize;

    for (fi, snap) in snaps.iter().enumerate() {
        for (i, &mol_id) in snap.mol_indices.iter().enumerate() {
            site_series.entry(mol_id).or_default().push((fi, snap.site_energies_ev[i]));
        }
        for edge in &snap.edges {
            let (a, b) = if edge.mol_u <= edge.mol_v {
                (edge.mol_u, edge.mol_v)
            } else {
                (edge.mol_v, edge.mol_u)
            };
            pair_series.entry((a, b)).or_default().push((fi, edge.j_ev));
            abs_j_sum += edge.j_ev.abs();
            abs_j_cnt += 1;
        }
    }

    let mean_abs_j_ev = if abs_j_cnt > 0 { abs_j_sum / (abs_j_cnt as f64) } else { 0.0 };

    // Peierls off-diagonal variance across tracked pairs (requires >= 2 observations per pair)
    let mut var_j_sum = 0.0f64;
    let mut var_j_cnt = 0usize;
    let mut n_tracked_pairs = 0usize;
    for entries in pair_series.values() {
        if entries.len() >= 2 {
            n_tracked_pairs += 1;
            let mean_p = entries.iter().map(|&(_, v)| v).sum::<f64>() / (entries.len() as f64);
            for &(_, v) in entries {
                let d = v - mean_p;
                var_j_sum += d * d;
                var_j_cnt += 1;
            }
        }
    }
    let dof_j = var_j_cnt.saturating_sub(n_tracked_pairs);
    let sigma_j_ev = if dof_j > 0 {
        (var_j_sum / (dof_j as f64)).sqrt()
    } else if var_j_cnt > 0 {
        (var_j_sum / (var_j_cnt as f64)).sqrt()
    } else {
        0.0
    };
    let relative_disorder_ratio = if mean_abs_j_ev > 1e-12 {
        sigma_j_ev / mean_abs_j_ev
    } else {
        0.0
    };

    // Dynamic diagonal site-energy fluctuation sigma_{E,dyn} (Bessel-corrected)
    let mut var_e_sum = 0.0f64;
    let mut var_e_cnt = 0usize;
    let mut n_tracked_sites = 0usize;
    for entries in site_series.values() {
        if entries.len() >= 2 {
            n_tracked_sites += 1;
            let mean_s = entries.iter().map(|&(_, v)| v).sum::<f64>() / (entries.len() as f64);
            for &(_, v) in entries {
                let d = v - mean_s;
                var_e_sum += d * d;
                var_e_cnt += 1;
            }
        }
    }
    let dof_e = var_e_cnt.saturating_sub(n_tracked_sites);
    let sigma_e_dyn_ev = if dof_e > 0 {
        (var_e_sum / (dof_e as f64)).sqrt()
    } else if var_e_cnt > 0 {
        (var_e_sum / (var_e_cnt as f64)).sqrt()
    } else {
        0.0
    };

    let mean_dt_ps = if nf >= 2 {
        let dt_tot = snaps[nf - 1].time_ps - snaps[0].time_ps;
        if dt_tot > 1e-9 {
            dt_tot / ((nf - 1) as f64)
        } else {
            0.25
        }
    } else {
        0.25
    };
    let mean_temp_k = snaps.iter().map(|s| s.temp_k).sum::<f64>() / (nf as f64);
    let kbt_ev = KB_EV_K * mean_temp_k.max(1.0);
    let peierls_reorg_ev = if kbt_ev > 0.0 {
        0.5 * sigma_j_ev * sigma_j_ev / kbt_ev
    } else {
        0.0
    };
    let g_peierls = relative_disorder_ratio;

    let (acf_lags_ps, acf_j, acf_e, tau_vib_raw_ps, tau_vib_ps, tau_vib_clamped) =
        compute_pair_and_site_autocorr(nf, mean_dt_ps, &pair_series, &site_series, cfg.vib_spectrum);

    let (vib_omega_rad_ps, vib_wavenumber_cm_inv, vib_s_j_ev2_ps, vib_j_peierls_ev, vib_peak_wavenumber_cm_inv) =
        if cfg.vib_spectrum || mean_dt_ps < 0.05 {
            compute_peierls_vib_spectrum(&acf_lags_ps, &acf_j, sigma_j_ev, mean_dt_ps, kbt_ev)
        } else {
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), 0.0)
        };

    let (g_hf_quantum, polaron_band_narrowing, sigma_j_lf_raw) = if cfg.mode_specific_tlt {
        compute_quantum_polaron_renormalization(&vib_omega_rad_ps, &vib_j_peierls_ev, mean_temp_k)
    } else {
        (0.0, 1.0, sigma_j_ev)
    };
    let sigma_j_lf_ev = if sigma_j_lf_raw > 0.0 { sigma_j_lf_raw } else { sigma_j_ev };

    let mut frame_results = Vec::with_capacity(nf);
    let mut kpm_used_frames = 0usize;
    let mut kpm_max_component_size = 0usize;
    let mut last_dos_e = Vec::new();
    let mut last_dos_v = Vec::new();
    let omega_grid = default_omega_grid_ev();
    let mut sigma_acc: Vec<TltConductivityPoint> = Vec::new();
    let mut temp_acc: Vec<TltTempPoint> = Vec::new();
    for (fi, snap) in snaps.iter().enumerate() {
        let mut renorm_snap;
        let eval_snap = if cfg.mode_specific_tlt && (1.0 - polaron_band_narrowing).abs() > 1e-9 {
            renorm_snap = snap.clone();
            for edge in &mut renorm_snap.edges {
                edge.j_ev *= polaron_band_narrowing;
            }
            &renorm_snap
        } else {
            snap
        };
        let f_out = solve_frame_tlt_with_spectra(
            eval_snap,
            tau_vib_ps,
            cfg.tlt_kpm_threshold,
            cfg.tlt_kpm_order,
            cfg.tlt_kpm_vectors,
            &cfg.tlt_temps_k,
            &omega_grid,
            cfg.seed ^ ((fi as u64).wrapping_add(1)),
        );
        let (l_loc_nm, l_loc_z_nm, mu_tlt_iso, mu_tlt_z, ipr_avg, used_kpm, max_mc, dos_e, dos_v) = (
            f_out.l_loc_nm,
            f_out.l_loc_z_nm,
            f_out.mu_tlt_iso,
            f_out.mu_tlt_z,
            f_out.ipr_avg,
            f_out.used_kpm,
            f_out.max_mc,
            f_out.dos_e,
            f_out.dos_v,
        );
        if sigma_acc.is_empty() {
            sigma_acc = f_out.sigma_omega;
        } else {
            for (acc, cur) in sigma_acc.iter_mut().zip(&f_out.sigma_omega) {
                acc.mu1_iso_cm2_vs += cur.mu1_iso_cm2_vs;
                acc.mu1_z_cm2_vs += cur.mu1_z_cm2_vs;
                acc.sigma1_iso_s_cm += cur.sigma1_iso_s_cm;
                acc.sigma1_z_s_cm += cur.sigma1_z_s_cm;
            }
        }
        if temp_acc.is_empty() {
            temp_acc = f_out.temp_scan;
        } else {
            for (acc, cur) in temp_acc.iter_mut().zip(&f_out.temp_scan) {
                acc.l_loc_nm += cur.l_loc_nm;
                acc.l_loc_z_nm += cur.l_loc_z_nm;
                acc.mu_tlt_iso_cm2_vs += cur.mu_tlt_iso_cm2_vs;
                acc.mu_tlt_z_cm2_vs += cur.mu_tlt_z_cm2_vs;
            }
        }
        if used_kpm {
            kpm_used_frames += 1;
        }
        kpm_max_component_size = kpm_max_component_size.max(max_mc);
        if !dos_e.is_empty() && last_dos_e.is_empty() {
            last_dos_e = dos_e;
            last_dos_v = dos_v;
        }
        let f_abs_j = if snap.edges.is_empty() {
            0.0
        } else {
            snap.edges.iter().map(|e| e.j_ev.abs()).sum::<f64>() / (snap.edges.len() as f64)
        };
        let ratio = if snap.mu_marcus_iso_cm2_vs > 1e-18 {
            mu_tlt_iso / snap.mu_marcus_iso_cm2_vs
        } else {
            0.0
        };
        frame_results.push(DynamicDisorderFrameResult {
            step: snap.step,
            time_ps: snap.time_ps,
            carrier: carrier.to_string(),
            l_loc_nm,
            l_loc_z_nm,
            mu_tlt_iso_cm2_vs: mu_tlt_iso,
            mu_tlt_z_cm2_vs: mu_tlt_z,
            mu_marcus_iso_cm2_vs: snap.mu_marcus_iso_cm2_vs,
            mu_marcus_z_cm2_vs: snap.mu_marcus_z_cm2_vs,
            tlt_over_marcus_ratio: ratio,
            mean_abs_j_ev: f_abs_j,
            ipr_avg,
        });
    }

    let nf_f = nf as f64;
    for pt in &mut sigma_acc {
        pt.mu1_iso_cm2_vs /= nf_f;
        pt.mu1_z_cm2_vs /= nf_f;
        pt.sigma1_iso_s_cm /= nf_f;
        pt.sigma1_z_s_cm /= nf_f;
    }
    for pt in &mut temp_acc {
        pt.l_loc_nm /= nf_f;
        pt.l_loc_z_nm /= nf_f;
        pt.mu_tlt_iso_cm2_vs /= nf_f;
        pt.mu_tlt_z_cm2_vs /= nf_f;
    }
    let mean_l_loc_nm = frame_results.iter().map(|r| r.l_loc_nm).sum::<f64>() / nf_f;
    let mean_l_loc_z_nm = frame_results.iter().map(|r| r.l_loc_z_nm).sum::<f64>() / nf_f;
    let mean_mu_tlt_iso = frame_results.iter().map(|r| r.mu_tlt_iso_cm2_vs).sum::<f64>() / nf_f;
    let mean_mu_tlt_z = frame_results.iter().map(|r| r.mu_tlt_z_cm2_vs).sum::<f64>() / nf_f;
    let mean_mu_marcus_iso = frame_results.iter().map(|r| r.mu_marcus_iso_cm2_vs).sum::<f64>() / nf_f;
    let mean_mu_marcus_z = frame_results.iter().map(|r| r.mu_marcus_z_cm2_vs).sum::<f64>() / nf_f;
    let overall_ratio = if mean_mu_marcus_iso > 1e-18 {
        mean_mu_tlt_iso / mean_mu_marcus_iso
    } else {
        0.0
    };

    DynamicDisorderSpeciesSummary {
        carrier: carrier.to_string(),
        n_frames: nf,
        n_sites: site_series.len(),
        n_tracked_pairs,
        mean_abs_j_ev,
        sigma_j_ev,
        relative_disorder_ratio,
        sigma_e_dyn_ev,
        peierls_reorg_ev,
        g_peierls,
        tau_vib_ps,
        tau_vib_raw_ps,
        tau_vib_clamped,
        acf_dt_ps: mean_dt_ps,
        acf_lags_ps,
        acf_j,
        acf_e,
        mean_l_loc_nm,
        mean_l_loc_z_nm,
        mean_mu_tlt_iso_cm2_vs: mean_mu_tlt_iso,
        mean_mu_tlt_z_cm2_vs: mean_mu_tlt_z,
        mean_mu_marcus_iso_cm2_vs: mean_mu_marcus_iso,
        mean_mu_marcus_z_cm2_vs: mean_mu_marcus_z,
        tlt_over_marcus_ratio: overall_ratio,
        kpm_used_frames,
        kpm_max_component_size,
        dos_energies_ev: last_dos_e,
        dos_values: last_dos_v,
        optical_conductivity: sigma_acc,
        tlt_temperature_scan: temp_acc,
        vib_omega_rad_ps,
        vib_wavenumber_cm_inv,
        vib_s_j_ev2_ps,
        vib_j_peierls_ev,
        vib_peak_wavenumber_cm_inv,
        mode_specific_tlt: cfg.mode_specific_tlt,
        g_hf_quantum,
        polaron_band_narrowing,
        sigma_j_lf_ev,
        frames: frame_results,
    }
}

pub(crate) fn dynamic_disorder_species_json(dd: &DynamicDisorderSpeciesSummary) -> serde_json::Value {
    json!({
        "carrier": dd.carrier,
        "n_frames": dd.n_frames,
        "n_sites": dd.n_sites,
        "n_tracked_pairs": dd.n_tracked_pairs,
        "mean_abs_j_ev": dd.mean_abs_j_ev,
        "sigma_j_ev": dd.sigma_j_ev,
        "relative_disorder_ratio": dd.relative_disorder_ratio,
        "sigma_e_dyn_ev": dd.sigma_e_dyn_ev,
        "peierls_reorg_ev": dd.peierls_reorg_ev,
        "g_peierls": dd.g_peierls,
        "tau_vib_ps": dd.tau_vib_ps,
        "tau_vib_raw_ps": dd.tau_vib_raw_ps,
        "tau_vib_clamped": dd.tau_vib_clamped,
        "acf_dt_ps": dd.acf_dt_ps,
        "acf_lags_ps": dd.acf_lags_ps,
        "acf_j": dd.acf_j,
        "acf_e": dd.acf_e,
        "mean_l_loc_nm": dd.mean_l_loc_nm,
        "mean_l_loc_z_nm": dd.mean_l_loc_z_nm,
        "mean_mu_tlt_iso_cm2_vs": dd.mean_mu_tlt_iso_cm2_vs,
        "mean_mu_tlt_z_cm2_vs": dd.mean_mu_tlt_z_cm2_vs,
        "mean_mu_marcus_iso_cm2_vs": dd.mean_mu_marcus_iso_cm2_vs,
        "mean_mu_marcus_z_cm2_vs": dd.mean_mu_marcus_z_cm2_vs,
        "tlt_over_marcus_ratio": dd.tlt_over_marcus_ratio,
        "kpm_used_frames": dd.kpm_used_frames,
        "kpm_max_component_size": dd.kpm_max_component_size,
        "dos_energies_ev": dd.dos_energies_ev,
        "dos_values": dd.dos_values,
        "optical_conductivity": dd.optical_conductivity,
        "tlt_temperature_scan": dd.tlt_temperature_scan,
        "mode_specific_tlt": dd.mode_specific_tlt,
        "g_hf_quantum": dd.g_hf_quantum,
        "polaron_band_narrowing": dd.polaron_band_narrowing,
        "sigma_j_lf_ev": dd.sigma_j_lf_ev,
        "vib_spectrum": {
            "omega_rad_ps": dd.vib_omega_rad_ps,
            "wavenumber_cm_inv": dd.vib_wavenumber_cm_inv,
            "s_j_ev2_ps": dd.vib_s_j_ev2_ps,
            "j_peierls_ev": dd.vib_j_peierls_ev,
            "peak_wavenumber_cm_inv": dd.vib_peak_wavenumber_cm_inv,
        },
    })
}



#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_specific_quantum_polaron_renormalization_narrows_high_freq_hopping() {
        let mut omegas = Vec::new();
        let mut j_spec = Vec::new();
        for k in 0..=100 {
            let w = 4.0 * (k as f64);
            let dw = w - 273.0;
            let peak = 0.012 * (-(dw * dw) / (2.0 * 18.0 * 18.0)).exp();
            omegas.push(w);
            j_spec.push(peak);
        }
        let (g_hf, eta, _sig_lf) = compute_quantum_polaron_renormalization(&omegas, &j_spec, 300.0);
        assert!(g_hf > 0.05, "expected non-zero high-freq quantum coupling, got {g_hf}");
        assert!(eta < 0.995 && eta > 0.1, "expected physical polaron narrowing factor, got {eta}");
    }
}
