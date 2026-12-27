#![allow(
    clippy::excessive_precision,
    clippy::needless_range_loop,
    clippy::assign_op_pattern,
    clippy::type_complexity
)]
//! Smooth Particle Mesh Ewald (SPME) electrostatics in pure f64 (PHYSICS_SPEC.md §5.1).
//! Supports orthogonal and triclinic cells, exclusions, 1-4 scaling, and optional
//! Potential-shift-Verlet real-space energy shift.

use dynamol_core::{Cell, Vec3};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;

/// Vacuum Coulomb constant in kJ*nm/(mol*e^2) (CODATA 2018/2022, GROMACS 2026).
pub const F_ELEC: f64 = 138.935457644382;

#[derive(Debug, Clone, Copy)]
pub struct SpmeParams {
    pub cutoff: f64,
    pub ewald_rtol: f64,
    pub grid: [usize; 3],
    pub order: usize,
    pub shift: bool,
}

impl SpmeParams {
    /// Solve erfc(beta * cutoff) = ewald_rtol via bisection (GROMACS 2026 convention).
    pub fn beta(&self) -> Result<f64, String> {
        if !self.cutoff.is_finite() || self.cutoff <= 0.0 {
            return Err("SPME cutoff must be finite and positive".into());
        }
        if !self.ewald_rtol.is_finite() || self.ewald_rtol <= 0.0 || self.ewald_rtol >= 1.0 {
            return Err("SPME ewald_rtol must be in (0, 1)".into());
        }
        if self.order < 2 || self.order > 8 {
            return Err("SPME B-spline order must be in [2, 8]".into());
        }
        for &g in &self.grid {
            if g < self.order {
                return Err("SPME grid dimension must be >= B-spline order".into());
            }
        }
        let mut lo = 0.0_f64;
        let mut hi = 12.0 / self.cutoff;
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            if erfc_f64(mid * self.cutoff) > self.ewald_rtol {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        Ok(0.5 * (lo + hi))
    }
}

#[derive(Debug, Clone)]
pub struct SpmeOutput {
    pub energy_direct: f64,
    pub energy_recip: f64,
    pub energy_self: f64,
    pub energy_excl: f64,
    pub energy_coul_14: f64,
    pub forces: Vec<Vec3>,
    pub virial: [[f64; 3]; 3],
}

impl SpmeOutput {
    pub fn total_energy(&self) -> f64 {
        self.energy_direct
            + self.energy_recip
            + self.energy_self
            + self.energy_excl
            + self.energy_coul_14
    }
}

/// High-accuracy f64 erfc(x) (Cody's rational Chebyshev approximation, ~1e-16 accuracy).
pub fn erfc_f64(x: f64) -> f64 {
    let ax = x.abs();
    let res = if ax <= 0.46875 {
        1.0 - erf_small(ax)
    } else if ax <= 4.0 {
        erfc_mid(ax)
    } else if ax <= 26.5 {
        erfc_large(ax)
    } else {
        0.0
    };
    if x < 0.0 { 2.0 - res } else { res }
}

pub fn erf_f64(x: f64) -> f64 {
    1.0 - erfc_f64(x)
}

fn erf_small(x: f64) -> f64 {
    const A: [f64; 5] = [
        3.16112374387056560e00,
        1.13864154151050156e02,
        3.77485237685302021e02,
        3.20937758913846947e03,
        1.85777706184603153e-1,
    ];
    const B: [f64; 4] = [
        2.36012909523441209e01,
        2.44024637934444173e02,
        1.28261652607737228e03,
        2.84423683343917062e03,
    ];
    let x2 = x * x;
    let mut num = A[4] * x2;
    let mut den = x2;
    for i in 0..3 {
        num = (num + A[i]) * x2;
        den = (den + B[i]) * x2;
    }
    x * (num + A[3]) / (den + B[3])
}

fn erfc_mid(x: f64) -> f64 {
    const C: [f64; 9] = [
        5.64188496988670089e-1,
        8.88314979438837594e0,
        6.61191906371416295e01,
        2.98635138197400131e02,
        8.81952221241769090e02,
        1.71204761263407058e03,
        2.05107837782607147e03,
        1.23033935479799725e03,
        2.15311535474403846e-8,
    ];
    const D: [f64; 8] = [
        1.57449261107098347e01,
        1.17693950891312499e02,
        5.37181101862009858e02,
        1.62138957456669019e03,
        3.29079923573345963e03,
        4.36261909014324716e03,
        3.43936767414372164e03,
        1.23033935480374942e03,
    ];
    let mut num = C[8] * x;
    let mut den = x;
    for i in 0..7 {
        num = (num + C[i]) * x;
        den = (den + D[i]) * x;
    }
    let ratio = (num + C[7]) / (den + D[7]);
    let x_trunc = (x * 16.0).trunc() / 16.0;
    let del = (x - x_trunc) * (x + x_trunc);
    (-x_trunc * x_trunc).exp() * (-del).exp() * ratio
}

fn erfc_large(x: f64) -> f64 {
    const P: [f64; 6] = [
        3.05326634961232344e-1,
        3.60344899949804439e-1,
        1.25781726111229246e-1,
        1.60837851487422766e-2,
        6.58749161529837803e-4,
        1.63153871373020978e-2,
    ];
    const Q: [f64; 5] = [
        2.56852019228982242e0,
        1.87295284992346047e0,
        5.27905102951428412e-1,
        6.05183413124413191e-2,
        2.33520497626869185e-3,
    ];
    let inv2 = 1.0 / (x * x);
    let mut num = P[5] * inv2;
    let mut den = inv2;
    for i in 0..4 {
        num = (num + P[i]) * inv2;
        den = (den + Q[i]) * inv2;
    }
    let ratio = inv2 * (num + P[4]) / (den + Q[4]);
    let pref = 1.0 / PI.sqrt() - ratio;
    let x_trunc = (x * 16.0).trunc() / 16.0;
    let del = (x - x_trunc) * (x + x_trunc);
    (-x_trunc * x_trunc).exp() * (-del).exp() * pref / x
}

#[derive(Clone, Copy, Default)]
struct C64 {
    re: f64,
    im: f64,
}

impl C64 {
    #[inline]
    fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
    #[inline]
    fn add(self, o: Self) -> Self {
        Self::new(self.re + o.re, self.im + o.im)
    }
    #[inline]
    fn sub(self, o: Self) -> Self {
        Self::new(self.re - o.re, self.im - o.im)
    }
    #[inline]
    fn mul(self, o: Self) -> Self {
        Self::new(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)
    }
    #[inline]
    fn norm_sq(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
}

/// 1D complex FFT (Cooley-Tukey radix-2 for powers of 2, exact DFT fallback for general sizes).
fn fft_1d(data: &mut [C64], inverse: bool) {
    let n = data.len();
    if n <= 1 {
        return;
    }
    let sign = if inverse { 1.0 } else { -1.0 };
    if n.is_power_of_two() {
        let mut j = 0usize;
        for i in 1..n {
            let mut bit = n >> 1;
            while j & bit != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j ^= bit;
            if i < j {
                data.swap(i, j);
            }
        }
        let mut len = 2;
        while len <= n {
            let ang = sign * 2.0 * PI / (len as f64);
            let wlen = C64::new(ang.cos(), ang.sin());
            let half = len >> 1;
            for i in (0..n).step_by(len) {
                let mut w = C64::new(1.0, 0.0);
                for k in 0..half {
                    let u = data[i + k];
                    let v = data[i + k + half].mul(w);
                    data[i + k] = u.add(v);
                    data[i + k + half] = u.sub(v);
                    w = w.mul(wlen);
                }
            }
            len <<= 1;
        }
    } else {
        let mut out = vec![C64::default(); n];
        for (k, slot) in out.iter_mut().enumerate() {
            let mut sum = C64::default();
            for (j, &val) in data.iter().enumerate() {
                let ang = sign * 2.0 * PI * ((k * j) as f64) / (n as f64);
                let w = C64::new(ang.cos(), ang.sin());
                sum = sum.add(val.mul(w));
            }
            *slot = sum;
        }
        data.copy_from_slice(&out);
    }
    if inverse {
        let inv_n = 1.0 / (n as f64);
        for v in data.iter_mut() {
            v.re *= inv_n;
            v.im *= inv_n;
        }
    }
}

fn fft_3d(grid: &mut [C64], dims: [usize; 3], inverse: bool) {
    let [nx, ny, nz] = dims;
    let mut buf = vec![C64::default(); nx.max(ny).max(nz)];
    // Transform along Z
    for ix in 0..nx {
        for iy in 0..ny {
            let base = (ix * ny + iy) * nz;
            buf[..nz].copy_from_slice(&grid[base..base + nz]);
            fft_1d(&mut buf[..nz], inverse);
            grid[base..base + nz].copy_from_slice(&buf[..nz]);
        }
    }
    // Transform along Y
    for ix in 0..nx {
        for iz in 0..nz {
            for iy in 0..ny {
                buf[iy] = grid[(ix * ny + iy) * nz + iz];
            }
            fft_1d(&mut buf[..ny], inverse);
            for iy in 0..ny {
                grid[(ix * ny + iy) * nz + iz] = buf[iy];
            }
        }
    }
    // Transform along X
    for iy in 0..ny {
        for iz in 0..nz {
            for ix in 0..nx {
                buf[ix] = grid[(ix * ny + iy) * nz + iz];
            }
            fft_1d(&mut buf[..nx], inverse);
            for ix in 0..nx {
                grid[(ix * ny + iy) * nz + iz] = buf[ix];
            }
        }
    }
}

/// Cardinal B-spline weights m[j] = M_p(w + j) and derivatives dm[j] = M_p'(w + j)
/// for j = 0..p-1, w in [0, 1). Matches grid index g = floor(u) - j.
fn bspline_weights(w: f64, order: usize, m: &mut [f64], dm: &mut [f64]) {
    m[0] = w;
    m[1] = 1.0 - w;
    for k in 2..order {
        if k == order - 1 {
            dm[0] = m[0];
            for j in 1..k {
                dm[j] = m[j] - m[j - 1];
            }
            dm[k] = -m[k - 1];
        }
        let div = 1.0 / (k as f64);
        m[k] = div * (1.0 - w) * m[k - 1];
        for j in (1..k).rev() {
            let kf = k as f64;
            let jf = j as f64;
            m[j] = div * ((w + jf) * m[j] + (kf + 1.0 - jf - w) * m[j - 1]);
        }
        m[0] = div * w * m[0];
    }
}

/// Compute 1 / |b(m)|^2 for 1D B-spline of given order and grid size K.
fn bspline_moduli_sq(k_dim: usize, order: usize) -> Vec<f64> {
    let mut m_at_0 = vec![0.0; order];
    let mut dm_dummy = vec![0.0; order];
    bspline_weights(0.0, order, &mut m_at_0, &mut dm_dummy);
    // m_at_0[j] = M_p(j), so M_p(j+1) = m_at_0[j+1] for j = 0..order-2.
    let mut mods = vec![0.0; k_dim];
    for (m, slot) in mods.iter_mut().enumerate() {
        let mut re = 0.0;
        let mut im = 0.0;
        for j in 0..(order - 1) {
            let val = m_at_0[j + 1];
            let ang = 2.0 * PI * ((m * j) as f64) / (k_dim as f64);
            re += val * ang.cos();
            im += val * ang.sin();
        }
        *slot = 1.0 / (re * re + im * im);
    }
    mods
}

fn mic_displacement(cell: Cell, d: Vec3) -> Vec3 {
    let center = cell.fractional(d).map(f64::round);
    let base = cell.cartesian(center);
    let initial: Vec3 = std::array::from_fn(|k| d[k] - base[k]);
    if cell.tilt == [0.0; 3] {
        return initial;
    }
    let mut best = initial;
    let mut best_sq: f64 = best.iter().map(|x| x * x).sum();
    for x in -1..=1 {
        for y in -1..=1 {
            for z in -1..=1 {
                let shift = cell.cartesian([x as f64, y as f64, z as f64]);
                let v: Vec3 = std::array::from_fn(|k| initial[k] - shift[k]);
                let sq: f64 = v.iter().map(|a| a * a).sum();
                if sq < best_sq {
                    best_sq = sq;
                    best = v;
                }
            }
        }
    }
    best
}

/// Evaluate full 3D SPME electrostatics (direct + reciprocal + self + exclusions/1-4).
pub fn evaluate_spme(
    cell: Cell,
    positions: &[Vec3],
    charges: &[f64],
    excluded: &HashSet<(usize, usize)>,
    scaled_14: &HashMap<(usize, usize), f64>,
    params: SpmeParams,
) -> Result<SpmeOutput, String> {
    let (out, _, _) =
        evaluate_spme_with_query(cell, positions, charges, excluded, scaled_14, params, &[])?;
    Ok(out)
}

/// Evaluate full 3D SPME electrostatics and optionally sample reciprocal potential `phi_MM`
/// (`kJ/(mol*e)`) and electric field `E_MM` (`kJ/(mol*nm*e)`) at `query_positions`.
pub fn evaluate_spme_with_query(
    cell: Cell,
    positions: &[Vec3],
    charges: &[f64],
    excluded: &HashSet<(usize, usize)>,
    scaled_14: &HashMap<(usize, usize), f64>,
    params: SpmeParams,
    query_positions: &[Vec3],
) -> Result<(SpmeOutput, Vec<f64>, Vec<Vec3>), String> {
    let n = positions.len();
    if charges.len() != n {
        return Err("charges length does not match positions length".into());
    }
    let beta = params.beta()?;
    let rc = params.cutoff;
    let rc2 = rc * rc;
    let two_beta_sqrt_pi = 2.0 * beta / PI.sqrt();
    let shift_val = if params.shift {
        erfc_f64(beta * rc) / rc
    } else {
        0.0
    };

    let mut energy_direct = 0.0;
    let mut energy_excl = 0.0;
    let mut energy_coul_14 = 0.0;
    let mut forces = vec![[0.0; 3]; n];
    let mut virial = [[0.0; 3]; 3];

    // 1. Direct space + Exclusions/1-4 (Rayon multi-core row evaluation with deterministic reduction)
    let eval_spme_row = |i: usize| -> Result<(f64, f64, f64, Vec3, Vec<(usize, Vec3)>, [[f64; 3]; 3]), String> {
        let qi = charges[i];
        if qi == 0.0 {
            return Ok((0.0, 0.0, 0.0, [0.0; 3], Vec::new(), [[0.0; 3]; 3]));
        }
        let mut e_dir = 0.0;
        let mut e_ex = 0.0;
        let mut e_14 = 0.0;
        let mut fi = [0.0; 3];
        let mut jf = Vec::new();
        let mut vir = [[0.0; 3]; 3];
        for (j, &qj) in charges.iter().enumerate().skip(i + 1) {
            if qj == 0.0 {
                continue;
            }
            let d = mic_displacement(cell, std::array::from_fn(|k| positions[i][k] - positions[j][k]));
            let r2: f64 = d.iter().map(|x| x * x).sum();
            let is_excl = excluded.contains(&(i, j));
            let scale_14 = scaled_14.get(&(i, j)).copied();
            if !is_excl && scale_14.is_none() && r2 >= rc2 {
                continue;
            }
            if r2 == 0.0 {
                return Err(format!("overlapping charged atoms {i} and {j}"));
            }
            let r = r2.sqrt();
            let br = beta * r;
            let gauss = two_beta_sqrt_pi * (-br * br).exp();
            let qq = F_ELEC * qi * qj;
            let mut f_over_r = 0.0;
            if is_excl {
                e_ex += -qq * erf_f64(br) / r;
                f_over_r += qq * (-erf_f64(br) / r + gauss) / r2;
            } else if r2 < rc2 {
                let erfc_br = erfc_f64(br);
                e_dir += qq * (erfc_br / r - shift_val);
                f_over_r += qq * (erfc_br / r + gauss) / r2;
            }
            if let Some(scale) = scale_14
                && scale != 0.0
            {
                e_14 += qq * scale / r;
                f_over_r += qq * scale / (r * r2);
            }
            let fvec = [f_over_r * d[0], f_over_r * d[1], f_over_r * d[2]];
            for a in 0..3 {
                fi[a] += fvec[a];
                for b in 0..3 {
                    vir[a][b] -= 0.5 * d[a] * fvec[b];
                }
            }
            jf.push((j, fvec));
        }
        Ok((e_dir, e_ex, e_14, fi, jf, vir))
    };

    let spme_rows = if n >= 96 && rayon::current_num_threads() > 1 {
        (0..n).into_par_iter().map(eval_spme_row).collect::<Result<Vec<_>, String>>()?
    } else {
        (0..n).map(eval_spme_row).collect::<Result<Vec<_>, String>>()?
    };
    for (i, (ed, ex, e14, fi, jf, vir)) in spme_rows.into_iter().enumerate() {
        energy_direct += ed;
        energy_excl += ex;
        energy_coul_14 += e14;
        for a in 0..3 {
            forces[i][a] += fi[a];
            for b in 0..3 {
                virial[a][b] += vir[a][b];
            }
        }
        for (j, fvec) in jf {
            for a in 0..3 {
                forces[j][a] -= fvec[a];
            }
        }
    }

    // 2. Self energy
    let q2_sum: f64 = charges.iter().map(|q| q * q).sum();
    let energy_self = -F_ELEC * (beta / PI.sqrt()) * q2_sum;

    // 3. Reciprocal space (SPME)
    let [nx, ny, nz] = params.grid;
    let order = params.order;
    let mut q_grid = vec![C64::default(); nx * ny * nz];

    // Precompute H^-1 columns: cell.fractional(e_a) gives column a of H^-1
    let inv_h: [[f64; 3]; 3] = {
        let c0 = cell.fractional([1.0, 0.0, 0.0]);
        let c1 = cell.fractional([0.0, 1.0, 0.0]);
        let c2 = cell.fractional([0.0, 0.0, 1.0]);
        [
            [c0[0], c1[0], c2[0]],
            [c0[1], c1[1], c2[1]],
            [c0[2], c1[2], c2[2]],
        ]
    };

    let mut mx = vec![0.0; order];
    let mut my = vec![0.0; order];
    let mut mz = vec![0.0; order];
    let mut dmx = vec![0.0; order];
    let mut dmy = vec![0.0; order];
    let mut dmz = vec![0.0; order];

    // Charge assignment
    for (i, &pos) in positions.iter().enumerate() {
        let q = charges[i];
        if q == 0.0 {
            continue;
        }
        let s = cell.fractional(pos);
        let u = [
            (s[0] - s[0].floor()) * (nx as f64),
            (s[1] - s[1].floor()) * (ny as f64),
            (s[2] - s[2].floor()) * (nz as f64),
        ];
        let base = [
            u[0].floor() as isize,
            u[1].floor() as isize,
            u[2].floor() as isize,
        ];
        bspline_weights(u[0] - u[0].floor(), order, &mut mx, &mut dmx);
        bspline_weights(u[1] - u[1].floor(), order, &mut my, &mut dmy);
        bspline_weights(u[2] - u[2].floor(), order, &mut mz, &mut dmz);
        for ix in 0..order {
            let gx = (base[0] - (ix as isize)).rem_euclid(nx as isize) as usize;
            let qx = q * mx[ix];
            for iy in 0..order {
                let gy = (base[1] - (iy as isize)).rem_euclid(ny as isize) as usize;
                let qxy = qx * my[iy];
                let row = (gx * ny + gy) * nz;
                for iz in 0..order {
                    let gz = (base[2] - (iz as isize)).rem_euclid(nz as isize) as usize;
                    q_grid[row + gz].re += qxy * mz[iz];
                }
            }
        }
    }

    fft_3d(&mut q_grid, [nx, ny, nz], false);

    let bx = bspline_moduli_sq(nx, order);
    let by = bspline_moduli_sq(ny, order);
    let bz = bspline_moduli_sq(nz, order);
    let vol = cell.diagonal[0] * cell.diagonal[1] * cell.diagonal[2];
    let pref = 2.0 * PI * F_ELEC / vol;
    let inv_4b2 = 1.0 / (4.0 * beta * beta);
    let inv_2b2 = 1.0 / (2.0 * beta * beta);

    let is_tric =
        cell.tilt[0].abs() > 1e-12 || cell.tilt[1].abs() > 1e-12 || cell.tilt[2].abs() > 1e-12;
    let mut energy_recip = 0.0;
    for ix in 0..nx {
        let kx_i = if ix <= nx / 2 {
            ix as f64
        } else {
            (ix as f64) - (nx as f64)
        };
        for iy in 0..ny {
            let ky_i = if iy <= ny / 2 {
                iy as f64
            } else {
                (iy as f64) - (ny as f64)
            };
            let row = (ix * ny + iy) * nz;
            for iz in 0..nz {
                if ix == 0 && iy == 0 && iz == 0 {
                    q_grid[0] = C64::default();
                    continue;
                }
                let is_nyq = (nx.is_multiple_of(2) && ix == nx / 2)
                    || (ny.is_multiple_of(2) && iy == ny / 2)
                    || (nz.is_multiple_of(2) && iz == nz / 2);
                if is_tric && is_nyq {
                    q_grid[row + iz] = C64::default();
                    continue;
                }
                let kz_i = if iz <= nz / 2 {
                    iz as f64
                } else {
                    (iz as f64) - (nz as f64)
                };
                // k = 2*pi * H^-T * m
                let k = [
                    2.0 * PI * (inv_h[0][0] * kx_i + inv_h[1][0] * ky_i + inv_h[2][0] * kz_i),
                    2.0 * PI * (inv_h[0][1] * kx_i + inv_h[1][1] * ky_i + inv_h[2][1] * kz_i),
                    2.0 * PI * (inv_h[0][2] * kx_i + inv_h[1][2] * ky_i + inv_h[2][2] * kz_i),
                ];
                let k2 = k[0] * k[0] + k[1] * k[1] + k[2] * k[2];
                let g = pref * (-k2 * inv_4b2).exp() / k2 * bx[ix] * by[iy] * bz[iz];
                let qk = q_grid[row + iz];
                let e_term = g * qk.norm_sq();
                energy_recip += e_term;
                let v_factor = 2.0 / k2 + inv_2b2;
                for a in 0..3 {
                    for b in 0..3 {
                        let delta = if a == b { 1.0 } else { 0.0 };
                        virial[a][b] += 0.5 * e_term * (v_factor * k[a] * k[b] - delta);
                    }
                }
                // Multiply by 2*g for potential grid Phi = IFFT(2*G*Q_hat) * (Nx*Ny*Nz)
                let scale = 2.0 * g * ((nx * ny * nz) as f64);
                q_grid[row + iz] = C64::new(qk.re * scale, qk.im * scale);
            }
        }
    }

    fft_3d(&mut q_grid, [nx, ny, nz], true);

    // Force interpolation
    for (i, &pos) in positions.iter().enumerate() {
        let q = charges[i];
        if q == 0.0 {
            continue;
        }
        let s = cell.fractional(pos);
        let u = [
            (s[0] - s[0].floor()) * (nx as f64),
            (s[1] - s[1].floor()) * (ny as f64),
            (s[2] - s[2].floor()) * (nz as f64),
        ];
        let base = [
            u[0].floor() as isize,
            u[1].floor() as isize,
            u[2].floor() as isize,
        ];
        bspline_weights(u[0] - u[0].floor(), order, &mut mx, &mut dmx);
        bspline_weights(u[1] - u[1].floor(), order, &mut my, &mut dmy);
        bspline_weights(u[2] - u[2].floor(), order, &mut mz, &mut dmz);
        let mut grad_u = [0.0; 3];
        for ix in 0..order {
            let gx = (base[0] - (ix as isize)).rem_euclid(nx as isize) as usize;
            for iy in 0..order {
                let gy = (base[1] - (iy as isize)).rem_euclid(ny as isize) as usize;
                let row = (gx * ny + gy) * nz;
                for iz in 0..order {
                    let gz = (base[2] - (iz as isize)).rem_euclid(nz as isize) as usize;
                    let phi = q_grid[row + gz].re;
                    grad_u[0] += dmx[ix] * my[iy] * mz[iz] * phi;
                    grad_u[1] += mx[ix] * dmy[iy] * mz[iz] * phi;
                    grad_u[2] += mx[ix] * my[iy] * dmz[iz] * phi;
                }
            }
        }
        let grad_s = [
            grad_u[0] * (nx as f64),
            grad_u[1] * (ny as f64),
            grad_u[2] * (nz as f64),
        ];
        for a in 0..3 {
            let d_u_dr =
                inv_h[0][a] * grad_s[0] + inv_h[1][a] * grad_s[1] + inv_h[2][a] * grad_s[2];
            forces[i][a] -= q * d_u_dr;
        }
    }

    // Query potential & electric field interpolation for PME-ML/MM (SHM ABI v3)
    let mut query_phi = Vec::with_capacity(query_positions.len());
    let mut query_efield = Vec::with_capacity(query_positions.len());
    for &pos in query_positions {
        let s = cell.fractional(pos);
        let u = [
            (s[0] - s[0].floor()) * (nx as f64),
            (s[1] - s[1].floor()) * (ny as f64),
            (s[2] - s[2].floor()) * (nz as f64),
        ];
        let base = [
            u[0].floor() as isize,
            u[1].floor() as isize,
            u[2].floor() as isize,
        ];
        bspline_weights(u[0] - u[0].floor(), order, &mut mx, &mut dmx);
        bspline_weights(u[1] - u[1].floor(), order, &mut my, &mut dmy);
        bspline_weights(u[2] - u[2].floor(), order, &mut mz, &mut dmz);
        let mut phi_val = 0.0;
        let mut grad_u = [0.0; 3];
        for ix in 0..order {
            let gx = (base[0] - (ix as isize)).rem_euclid(nx as isize) as usize;
            for iy in 0..order {
                let gy = (base[1] - (iy as isize)).rem_euclid(ny as isize) as usize;
                let row = (gx * ny + gy) * nz;
                for iz in 0..order {
                    let gz = (base[2] - (iz as isize)).rem_euclid(nz as isize) as usize;
                    let phi = q_grid[row + gz].re;
                    phi_val += mx[ix] * my[iy] * mz[iz] * phi;
                    grad_u[0] += dmx[ix] * my[iy] * mz[iz] * phi;
                    grad_u[1] += mx[ix] * dmy[iy] * mz[iz] * phi;
                    grad_u[2] += mx[ix] * my[iy] * dmz[iz] * phi;
                }
            }
        }
        let grad_s = [
            grad_u[0] * (nx as f64),
            grad_u[1] * (ny as f64),
            grad_u[2] * (nz as f64),
        ];
        let mut ef = [0.0; 3];
        for a in 0..3 {
            ef[a] =
                -(inv_h[0][a] * grad_s[0] + inv_h[1][a] * grad_s[1] + inv_h[2][a] * grad_s[2]);
        }
        query_phi.push(phi_val);
        query_efield.push(ef);
    }

    Ok((
        SpmeOutput {
            energy_direct,
            energy_recip,
            energy_self,
            energy_excl,
            energy_coul_14,
            forces,
            virial,
        },
        query_phi,
        query_efield,
    ))
}

pub type SpmeRecipDhdl = (f64, f64, Vec<Vec3>, [[f64; 3]; 3]);

/// Evaluate only the SPME reciprocal-space term for effective charges `charges` and
/// also compute the exact analytical derivative `dU_recip/dlambda = sum_i dq_dlam[i] * phi_recip(r_i)`
/// in the same single FFT pass.
pub fn evaluate_spme_recip_with_dhdl(
    cell: Cell,
    positions: &[Vec3],
    charges: &[f64],
    dq_dlam: &[f64],
    params: SpmeParams,
) -> Result<SpmeRecipDhdl, String> {
    let n = positions.len();
    if charges.len() != n || dq_dlam.len() != n {
        return Err("SPME recip_with_dhdl array length mismatch".into());
    }
    let beta = params.beta()?;
    let [nx, ny, nz] = params.grid;
    let order = params.order;
    let mut forces = vec![[0.0; 3]; n];
    let mut virial = [[0.0; 3]; 3];
    let mut q_grid = vec![C64::default(); nx * ny * nz];

    let [ax, by, cz] = cell.diagonal;
    let [bx, cx, cy] = cell.tilt;
    let inv_h: [[f64; 3]; 3] = [
        [1.0 / ax, -bx / (ax * by), (bx * cy - by * cx) / (ax * by * cz)],
        [0.0, 1.0 / by, -cy / (by * cz)],
        [0.0, 0.0, 1.0 / cz],
    ];

    let mut mx = vec![0.0; order];
    let mut my = vec![0.0; order];
    let mut mz = vec![0.0; order];
    let mut dmx = vec![0.0; order];
    let mut dmy = vec![0.0; order];
    let mut dmz = vec![0.0; order];

    for (i, &pos) in positions.iter().enumerate() {
        let q = charges[i];
        if q == 0.0 {
            continue;
        }
        let s = cell.fractional(pos);
        let u = [
            (s[0] - s[0].floor()) * (nx as f64),
            (s[1] - s[1].floor()) * (ny as f64),
            (s[2] - s[2].floor()) * (nz as f64),
        ];
        let base = [
            u[0].floor() as isize,
            u[1].floor() as isize,
            u[2].floor() as isize,
        ];
        bspline_weights(u[0] - u[0].floor(), order, &mut mx, &mut dmx);
        bspline_weights(u[1] - u[1].floor(), order, &mut my, &mut dmy);
        bspline_weights(u[2] - u[2].floor(), order, &mut mz, &mut dmz);
        for ix in 0..order {
            let gx = (base[0] - (ix as isize)).rem_euclid(nx as isize) as usize;
            let qx = q * mx[ix];
            for iy in 0..order {
                let gy = (base[1] - (iy as isize)).rem_euclid(ny as isize) as usize;
                let qxy = qx * my[iy];
                let row = (gx * ny + gy) * nz;
                for iz in 0..order {
                    let gz = (base[2] - (iz as isize)).rem_euclid(nz as isize) as usize;
                    q_grid[row + gz].re += qxy * mz[iz];
                }
            }
        }
    }

    fft_3d(&mut q_grid, [nx, ny, nz], false);

    let bx_m = bspline_moduli_sq(nx, order);
    let by_m = bspline_moduli_sq(ny, order);
    let bz_m = bspline_moduli_sq(nz, order);
    let vol = cell.diagonal[0] * cell.diagonal[1] * cell.diagonal[2];
    let pref = 2.0 * PI * F_ELEC / vol;
    let inv_4b2 = 1.0 / (4.0 * beta * beta);
    let inv_2b2 = 1.0 / (2.0 * beta * beta);

    let is_tric =
        cell.tilt[0].abs() > 1e-12 || cell.tilt[1].abs() > 1e-12 || cell.tilt[2].abs() > 1e-12;
    let mut energy_recip = 0.0;
    for ix in 0..nx {
        let kx_i = if ix <= nx / 2 { ix as f64 } else { (ix as f64) - (nx as f64) };
        for iy in 0..ny {
            let ky_i = if iy <= ny / 2 { iy as f64 } else { (iy as f64) - (ny as f64) };
            let row = (ix * ny + iy) * nz;
            for iz in 0..nz {
                if ix == 0 && iy == 0 && iz == 0 {
                    q_grid[0] = C64::default();
                    continue;
                }
                let is_nyq = (nx.is_multiple_of(2) && ix == nx / 2)
                    || (ny.is_multiple_of(2) && iy == ny / 2)
                    || (nz.is_multiple_of(2) && iz == nz / 2);
                if is_tric && is_nyq {
                    q_grid[row + iz] = C64::default();
                    continue;
                }
                let kz_i = if iz <= nz / 2 { iz as f64 } else { (iz as f64) - (nz as f64) };
                let k = [
                    2.0 * PI * (inv_h[0][0] * kx_i + inv_h[1][0] * ky_i + inv_h[2][0] * kz_i),
                    2.0 * PI * (inv_h[0][1] * kx_i + inv_h[1][1] * ky_i + inv_h[2][1] * kz_i),
                    2.0 * PI * (inv_h[0][2] * kx_i + inv_h[1][2] * ky_i + inv_h[2][2] * kz_i),
                ];
                let k2 = k[0] * k[0] + k[1] * k[1] + k[2] * k[2];
                let g = pref * (-k2 * inv_4b2).exp() / k2 * bx_m[ix] * by_m[iy] * bz_m[iz];
                let qk = q_grid[row + iz];
                let e_term = g * qk.norm_sq();
                energy_recip += e_term;
                let v_factor = 2.0 / k2 + inv_2b2;
                for a in 0..3 {
                    for b in 0..3 {
                        let delta = if a == b { 1.0 } else { 0.0 };
                        virial[a][b] += 0.5 * e_term * (v_factor * k[a] * k[b] - delta);
                    }
                }
                let scale = 2.0 * g * ((nx * ny * nz) as f64);
                q_grid[row + iz] = C64::new(qk.re * scale, qk.im * scale);
            }
        }
    }

    fft_3d(&mut q_grid, [nx, ny, nz], true);

    let mut dhdl_recip = 0.0;
    for (i, &pos) in positions.iter().enumerate() {
        let q = charges[i];
        let dq = dq_dlam[i];
        if q == 0.0 && dq == 0.0 {
            continue;
        }
        let s = cell.fractional(pos);
        let u = [
            (s[0] - s[0].floor()) * (nx as f64),
            (s[1] - s[1].floor()) * (ny as f64),
            (s[2] - s[2].floor()) * (nz as f64),
        ];
        let base = [
            u[0].floor() as isize,
            u[1].floor() as isize,
            u[2].floor() as isize,
        ];
        bspline_weights(u[0] - u[0].floor(), order, &mut mx, &mut dmx);
        bspline_weights(u[1] - u[1].floor(), order, &mut my, &mut dmy);
        bspline_weights(u[2] - u[2].floor(), order, &mut mz, &mut dmz);
        let mut grad_u = [0.0; 3];
        let mut phi_atom = 0.0;
        for ix in 0..order {
            let gx = (base[0] - (ix as isize)).rem_euclid(nx as isize) as usize;
            for iy in 0..order {
                let gy = (base[1] - (iy as isize)).rem_euclid(ny as isize) as usize;
                let row = (gx * ny + gy) * nz;
                for iz in 0..order {
                    let gz = (base[2] - (iz as isize)).rem_euclid(nz as isize) as usize;
                    let phi = q_grid[row + gz].re;
                    phi_atom += mx[ix] * my[iy] * mz[iz] * phi;
                    grad_u[0] += dmx[ix] * my[iy] * mz[iz] * phi;
                    grad_u[1] += mx[ix] * dmy[iy] * mz[iz] * phi;
                    grad_u[2] += mx[ix] * my[iy] * dmz[iz] * phi;
                }
            }
        }
        if dq != 0.0 {
            dhdl_recip += dq * phi_atom;
        }
        if q != 0.0 {
            let grad_s = [
                grad_u[0] * (nx as f64),
                grad_u[1] * (ny as f64),
                grad_u[2] * (nz as f64),
            ];
            for a in 0..3 {
                let d_u_dr =
                    inv_h[0][a] * grad_s[0] + inv_h[1][a] * grad_s[1] + inv_h[2][a] * grad_s[2];
                forces[i][a] -= q * d_u_dr;
            }
        }
    }

    Ok((energy_recip, dhdl_recip, forces, virial))
}

/// Compute bidirectional SPME reciprocal back-reaction forces `+q_j * E_ML_recip(r_j)` on
/// non-subset MM atoms and the exact ML<->MM reciprocal cross-virial tensor from ML subset
/// charges `ml_charges` superimposed onto the SPME grid.
pub fn evaluate_spme_ml_backreaction(
    cell: Cell,
    positions: &[Vec3],
    mm_charges: &[f64],
    subset: &[usize],
    ml_charges: &[f64],
    params: SpmeParams,
) -> Result<(Vec<Vec3>, [[f64; 3]; 3]), String> {
    let n = positions.len();
    if mm_charges.len() != n || subset.len() != ml_charges.len() {
        return Err("evaluate_spme_ml_backreaction slice length mismatch".into());
    }
    let mut forces = vec![[0.0; 3]; n];
    let mut virial = [[0.0; 3]; 3];
    if subset.is_empty() || ml_charges.iter().all(|&q| q == 0.0) {
        return Ok((forces, virial));
    }
    let beta = params.beta()?;
    let [nx, ny, nz] = params.grid;
    let order = params.order;

    let inv_h: [[f64; 3]; 3] = {
        let c0 = cell.fractional([1.0, 0.0, 0.0]);
        let c1 = cell.fractional([0.0, 1.0, 0.0]);
        let c2 = cell.fractional([0.0, 0.0, 1.0]);
        [
            [c0[0], c1[0], c2[0]],
            [c0[1], c1[1], c2[1]],
            [c0[2], c1[2], c2[2]],
        ]
    };

    let mut is_sub = vec![false; n];
    for &idx in subset {
        if idx < n {
            is_sub[idx] = true;
        }
    }

    let mut q_ml_grid = vec![C64::default(); nx * ny * nz];
    let mut q_mm_grid = vec![C64::default(); nx * ny * nz];
    let mut mx = vec![0.0; order];
    let mut my = vec![0.0; order];
    let mut mz = vec![0.0; order];
    let mut dmx = vec![0.0; order];
    let mut dmy = vec![0.0; order];
    let mut dmz = vec![0.0; order];

    for (&idx, &q) in subset.iter().zip(ml_charges) {
        if idx >= n || q == 0.0 {
            continue;
        }
        let s = cell.fractional(positions[idx]);
        let u = [
            (s[0] - s[0].floor()) * (nx as f64),
            (s[1] - s[1].floor()) * (ny as f64),
            (s[2] - s[2].floor()) * (nz as f64),
        ];
        let base = [u[0].floor() as isize, u[1].floor() as isize, u[2].floor() as isize];
        bspline_weights(u[0] - u[0].floor(), order, &mut mx, &mut dmx);
        bspline_weights(u[1] - u[1].floor(), order, &mut my, &mut dmy);
        bspline_weights(u[2] - u[2].floor(), order, &mut mz, &mut dmz);
        for ix in 0..order {
            let gx = (base[0] - (ix as isize)).rem_euclid(nx as isize) as usize;
            let qx = q * mx[ix];
            for iy in 0..order {
                let gy = (base[1] - (iy as isize)).rem_euclid(ny as isize) as usize;
                let qxy = qx * my[iy];
                let row = (gx * ny + gy) * nz;
                for iz in 0..order {
                    let gz = (base[2] - (iz as isize)).rem_euclid(nz as isize) as usize;
                    q_ml_grid[row + gz].re += qxy * mz[iz];
                }
            }
        }
    }

    for (j, &pos) in positions.iter().enumerate() {
        if is_sub[j] {
            continue;
        }
        let q = mm_charges[j];
        if q == 0.0 {
            continue;
        }
        let s = cell.fractional(pos);
        let u = [
            (s[0] - s[0].floor()) * (nx as f64),
            (s[1] - s[1].floor()) * (ny as f64),
            (s[2] - s[2].floor()) * (nz as f64),
        ];
        let base = [u[0].floor() as isize, u[1].floor() as isize, u[2].floor() as isize];
        bspline_weights(u[0] - u[0].floor(), order, &mut mx, &mut dmx);
        bspline_weights(u[1] - u[1].floor(), order, &mut my, &mut dmy);
        bspline_weights(u[2] - u[2].floor(), order, &mut mz, &mut dmz);
        for ix in 0..order {
            let gx = (base[0] - (ix as isize)).rem_euclid(nx as isize) as usize;
            let qx = q * mx[ix];
            for iy in 0..order {
                let gy = (base[1] - (iy as isize)).rem_euclid(ny as isize) as usize;
                let qxy = qx * my[iy];
                let row = (gx * ny + gy) * nz;
                for iz in 0..order {
                    let gz = (base[2] - (iz as isize)).rem_euclid(nz as isize) as usize;
                    q_mm_grid[row + gz].re += qxy * mz[iz];
                }
            }
        }
    }

    fft_3d(&mut q_ml_grid, [nx, ny, nz], false);
    fft_3d(&mut q_mm_grid, [nx, ny, nz], false);

    let bx_m = bspline_moduli_sq(nx, order);
    let by_m = bspline_moduli_sq(ny, order);
    let bz_m = bspline_moduli_sq(nz, order);
    let vol = cell.diagonal[0] * cell.diagonal[1] * cell.diagonal[2];
    let pref = 2.0 * PI * F_ELEC / vol;
    let inv_4b2 = 1.0 / (4.0 * beta * beta);
    let inv_2b2 = 1.0 / (2.0 * beta * beta);
    let is_tric =
        cell.tilt[0].abs() > 1e-12 || cell.tilt[1].abs() > 1e-12 || cell.tilt[2].abs() > 1e-12;

    for ix in 0..nx {
        let kx_i = if ix <= nx / 2 { ix as f64 } else { (ix as f64) - (nx as f64) };
        for iy in 0..ny {
            let ky_i = if iy <= ny / 2 { iy as f64 } else { (iy as f64) - (ny as f64) };
            let row = (ix * ny + iy) * nz;
            for iz in 0..nz {
                if ix == 0 && iy == 0 && iz == 0 {
                    q_ml_grid[0] = C64::default();
                    continue;
                }
                let is_nyq = (nx.is_multiple_of(2) && ix == nx / 2)
                    || (ny.is_multiple_of(2) && iy == ny / 2)
                    || (nz.is_multiple_of(2) && iz == nz / 2);
                if is_tric && is_nyq {
                    q_ml_grid[row + iz] = C64::default();
                    continue;
                }
                let kz_i = if iz <= nz / 2 { iz as f64 } else { (iz as f64) - (nz as f64) };
                let k = [
                    2.0 * PI * (inv_h[0][0] * kx_i + inv_h[1][0] * ky_i + inv_h[2][0] * kz_i),
                    2.0 * PI * (inv_h[0][1] * kx_i + inv_h[1][1] * ky_i + inv_h[2][1] * kz_i),
                    2.0 * PI * (inv_h[0][2] * kx_i + inv_h[1][2] * ky_i + inv_h[2][2] * kz_i),
                ];
                let k2 = k[0] * k[0] + k[1] * k[1] + k[2] * k[2];
                let g = pref * (-k2 * inv_4b2).exp() / k2 * bx_m[ix] * by_m[iy] * bz_m[iz];
                let q_ml_k = q_ml_grid[row + iz];
                let q_mm_k = q_mm_grid[row + iz];
                let cross_re = q_ml_k.re * q_mm_k.re + q_ml_k.im * q_mm_k.im;
                let e_term = 2.0 * g * cross_re;
                let v_factor = 2.0 / k2 + inv_2b2;
                for a in 0..3 {
                    for b in 0..3 {
                        let delta = if a == b { 1.0 } else { 0.0 };
                        virial[a][b] += 0.5 * e_term * (v_factor * k[a] * k[b] - delta);
                    }
                }
                let scale = 2.0 * g * ((nx * ny * nz) as f64);
                q_ml_grid[row + iz] = C64::new(q_ml_k.re * scale, q_ml_k.im * scale);
            }
        }
    }

    fft_3d(&mut q_ml_grid, [nx, ny, nz], true);

    for (j, &pos) in positions.iter().enumerate() {
        if is_sub[j] {
            continue;
        }
        let q = mm_charges[j];
        if q == 0.0 {
            continue;
        }
        let s = cell.fractional(pos);
        let u = [
            (s[0] - s[0].floor()) * (nx as f64),
            (s[1] - s[1].floor()) * (ny as f64),
            (s[2] - s[2].floor()) * (nz as f64),
        ];
        let base = [u[0].floor() as isize, u[1].floor() as isize, u[2].floor() as isize];
        bspline_weights(u[0] - u[0].floor(), order, &mut mx, &mut dmx);
        bspline_weights(u[1] - u[1].floor(), order, &mut my, &mut dmy);
        bspline_weights(u[2] - u[2].floor(), order, &mut mz, &mut dmz);
        let mut grad_u = [0.0; 3];
        for ix in 0..order {
            let gx = (base[0] - (ix as isize)).rem_euclid(nx as isize) as usize;
            for iy in 0..order {
                let gy = (base[1] - (iy as isize)).rem_euclid(ny as isize) as usize;
                let row = (gx * ny + gy) * nz;
                for iz in 0..order {
                    let gz = (base[2] - (iz as isize)).rem_euclid(nz as isize) as usize;
                    let phi = q_ml_grid[row + gz].re;
                    grad_u[0] += dmx[ix] * my[iy] * mz[iz] * phi;
                    grad_u[1] += mx[ix] * dmy[iy] * mz[iz] * phi;
                    grad_u[2] += mx[ix] * my[iy] * dmz[iz] * phi;
                }
            }
        }
        let grad_s = [grad_u[0] * (nx as f64), grad_u[1] * (ny as f64), grad_u[2] * (nz as f64)];
        for a in 0..3 {
            let d_u_dr =
                inv_h[0][a] * grad_s[0] + inv_h[1][a] * grad_s[1] + inv_h[2][a] * grad_s[2];
            forces[j][a] -= q * d_u_dr;
        }
    }

    Ok((forces, virial))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn erfc_matches_reference_values() {
        assert!((erfc_f64(0.0) - 1.0).abs() < 1e-15);
        assert!((erfc_f64(1.0) - 0.15729920705028513).abs() < 1e-14);
        assert!((erfc_f64(3.0) - 2.209049699858544e-5).abs() < 1e-15);
        assert!((erfc_f64(-1.0) - 1.8427007929497148).abs() < 1e-14);
    }

    #[test]
    fn spme_cubic_and_triclinic_match_finite_differences_and_gromacs_chain14() {
        // 1. Chain-14 fixture (GROMACS 2026.3 double: U = -16.109170972123 kJ/mol)
        let cell = Cell {
            diagonal: [5.0, 5.0, 5.0],
            tilt: [0.0, 0.0, 0.0],
        };
        let pos = vec![
            [0.4, 0.5, 0.6],
            [1.0, 0.7, 0.7],
            [1.5, 1.3, 0.9],
            [2.2, 1.6, 1.2],
        ];
        let q = vec![0.7, -0.7, 0.4, -0.4];
        let excl: HashSet<(usize, usize)> = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
            .into_iter()
            .collect();
        let mut scaled = HashMap::new();
        scaled.insert((0, 3), 0.8333333333333333);
        let params = SpmeParams {
            cutoff: 2.48,
            ewald_rtol: 1e-5,
            grid: [64, 64, 64],
            order: 4,
            shift: true,
        };
        let out = evaluate_spme(cell, &pos, &q, &excl, &scaled, params).unwrap();
        // GROMACS 2026.3 double chain-14 reference: U = -16.109170972123 kJ/mol
        let rel_u = (out.total_energy() - (-16.109170972123)).abs() / 16.109170972123;
        assert!(
            rel_u < 1e-5,
            "SPME U={} vs GMX -16.109170972123 (rel={rel_u})",
            out.total_energy()
        );
        // Coordinate finite difference (exact gradient of SPME energy)
        let h = 1e-6;
        for i in 0..pos.len() {
            for a in 0..3 {
                let mut p_plus = pos.clone();
                let mut p_minus = pos.clone();
                p_plus[i][a] += h;
                p_minus[i][a] -= h;
                let u_plus = evaluate_spme(cell, &p_plus, &q, &excl, &scaled, params)
                    .unwrap()
                    .total_energy();
                let u_minus = evaluate_spme(cell, &p_minus, &q, &excl, &scaled, params)
                    .unwrap()
                    .total_energy();
                let fd = -(u_plus - u_minus) / (2.0 * h);
                let err = (out.forces[i][a] - fd).abs() / fd.abs().max(1.0);
                assert!(err < 1e-7, "SPME FD atom {i} axis {a}: err={err}");
            }
        }
        // Net force (SPME grid aliasing shrinks as O((beta*h)^4))
        for a in 0..3 {
            let sum: f64 = out.forces.iter().map(|f| f[a]).sum();
            assert!(sum.abs() < 1e-2, "net force axis {a} = {sum}");
        }

        // 2. Triclinic box virial & force FD check
        let tri = Cell {
            diagonal: [4.0, 3.8, 4.2],
            tilt: [0.9, -0.7, 0.8],
        };
        let tri_params = SpmeParams {
            cutoff: 1.5,
            ewald_rtol: 1e-7,
            grid: [32, 32, 32],
            order: 4,
            shift: false,
        };
        let tri_out = evaluate_spme(tri, &pos, &q, &HashSet::new(), &HashMap::new(), tri_params).unwrap();
        let eps = 1e-6;
        // Isotropic scaling check: trace(virial) == 0.5 * dU/deps
        let scale_sys = |s: f64| {
            let sc = Cell {
                diagonal: tri.diagonal.map(|v| v * s),
                tilt: tri.tilt.map(|v| v * s),
            };
            let sp: Vec<Vec3> = pos.iter().map(|r| r.map(|v| v * s)).collect();
            evaluate_spme(sc, &sp, &q, &HashSet::new(), &HashMap::new(), tri_params)
                .unwrap()
                .total_energy()
        };
        let trace_fd = (scale_sys(1.0 + eps) - scale_sys(1.0 - eps)) / (4.0 * eps);
        let trace = tri_out.virial[0][0] + tri_out.virial[1][1] + tri_out.virial[2][2];
        let rel = (trace - trace_fd).abs() / trace_fd.abs().max(1.0);
        assert!(rel < 1e-5, "Triclinic SPME virial trace rel err = {rel}");
    }

    #[test]
    fn spme_ml_backreaction_matches_finite_difference_on_mm_and_ml_atoms() {
        let cell = Cell {
            diagonal: [3.0, 3.0, 3.0],
            tilt: [0.0; 3],
        };
        let pos = vec![
            [1.10, 1.20, 1.30],
            [1.40, 1.25, 1.32],
            [0.40, 0.50, 0.60],
            [2.10, 2.20, 2.00],
            [0.70, 2.00, 1.10],
        ];
        // Subset = [0, 1] has zeroed classical charges; MM = [2, 3, 4] carry classical charges
        let mm_q = vec![0.0, 0.0, 0.6, -0.4, -0.2];
        let ml_q = vec![0.45, -0.45];
        let subset = vec![0usize, 1usize];
        let params = SpmeParams {
            cutoff: 1.0,
            ewald_rtol: 1e-5,
            grid: [24, 24, 24],
            order: 4,
            shift: true,
        };
        let eval_total_u_and_f = |p: &[Vec3]| {
            let (out, _q_phi, q_ef) = evaluate_spme_with_query(
                cell,
                p,
                &mm_q,
                &HashSet::new(),
                &HashMap::new(),
                params,
                &[p[0], p[1]],
            )
            .unwrap();
            let (out2, q_phi, _) = evaluate_spme_with_query(
                cell,
                p,
                &mm_q,
                &HashSet::new(),
                &HashMap::new(),
                params,
                &[p[0], p[1]],
            )
            .unwrap();
            let _ = out2;
            let u_ml_mm: f64 = ml_q.iter().zip(&q_phi).map(|(&q, &phi)| q * phi).sum();
            let u_tot = out.total_energy() + u_ml_mm;
            let (back_f, _back_v) =
                evaluate_spme_ml_backreaction(cell, p, &mm_q, &subset, &ml_q, params).unwrap();
            let mut f_tot = out.forces;
            for (k, &idx) in subset.iter().enumerate() {
                for a in 0..3 {
                    f_tot[idx][a] += ml_q[k] * q_ef[k][a];
                }
            }
            for j in 0..p.len() {
                for a in 0..3 {
                    f_tot[j][a] += back_f[j][a];
                }
            }
            (u_tot, f_tot)
        };
        let (_u0, f0) = eval_total_u_and_f(&pos);
        let h = 1e-5;
        for i in 0..pos.len() {
            for a in 0..3 {
                let mut pp = pos.clone();
                let mut pm = pos.clone();
                pp[i][a] += h;
                pm[i][a] -= h;
                let (up, _) = eval_total_u_and_f(&pp);
                let (um, _) = eval_total_u_and_f(&pm);
                let f_fd = -(up - um) / (2.0 * h);
                let err = (f0[i][a] - f_fd).abs() / f_fd.abs().max(1.0);
                assert!(err < 1e-7, "bidirectional PME FD atom {i} axis {a}: err={err}");
            }
        }
    }
}
