#![allow(clippy::excessive_precision)]
//! Exact 2D XY-Periodic Parry/Ewald Electrostatics (Real-Space + Reciprocal-Space Slab Fourier Sum)
//! with Parallel-Plate Conducting-Electrode Method-of-Images (`z = 0`, `z = L_z`) for Bipolar OPV kMC.
//!
//! Eliminates the naive real-space `1 / (eps_r * r)` cutoff bias documented in OPV kinetic Monte Carlo
//! benchmarks by evaluating the full 2D-periodic Ewald Green's function (Parry 1975; Yeh & Berkowitz 1999):
//! 1. 2D XY periodic real-space lattice sum `(nx, ny)` with `erfc(alpha * r) / r` damping;
//! 2. 2D XY reciprocal-space Fourier slab sum `(kx, ky) != (0, 0)` plus the exact `k_parallel = 0` sheet term,
//!    rendering the pairwise potential invariant to the Ewald splitting parameter `alpha`;
//! 3. Alternating Helmholtz conducting-electrode mirror reflections at `z = 0` (anode) and `z = L_z` (cathode)
//!    enforcing Dirichlet equipotential boundary conditions `Phi(x, y, 0) = Phi(x, y, L_z) = 0`;
//! 4. Single-carrier self-image barrier lowering near collecting electrodes.

use dynamol_core::Cell;
use rayon::prelude::*;
use std::f64::consts::PI;

/// e^2 / (4 * pi * eps_0) in eV * nm.
const F_ELEC_EV_NM: f64 = 1.439_964_547_842_567;

/// High-accuracy f64 `erfc(x)` (Cody rational Chebyshev approximation, ~1e-16 accuracy).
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

#[inline]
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

#[inline]
fn xy_min_image(cell: Cell, dx_raw: f64, dy_raw: f64) -> (f64, f64) {
    let [ax, by, _] = cell.diagonal;
    let bx = cell.tilt[0];
    let ny = (dy_raw / by).round();
    let mut tx = dx_raw - bx * ny;
    let ty = dy_raw - by * ny;
    let nx = (tx / ax).round();
    tx -= ax * nx;
    (tx, ty)
}

/// Evaluate the exact 2D XY-periodic Parry/Ewald Green's function `G_2D(dx, dy, dz)` (`1/nm`)
/// for a single unit point-charge sheet lattice with splitting parameter `alpha_2d` (`1/nm`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn parry_2d_ewald_greens_fn(
    ax: f64,
    by: f64,
    bx: f64,
    dx0: f64,
    dy0: f64,
    dz: f64,
    alpha_2d: f64,
    n_real: i32,
    k_max: i32,
) -> f64 {
    let area = (ax * by).max(1e-6);
    let mut g_real = 0.0f64;
    for nx in -n_real..=n_real {
        for ny in -n_real..=n_real {
            let lx = dx0 + (nx as f64) * ax + (ny as f64) * bx;
            let ly = dy0 + (ny as f64) * by;
            let r = (lx * lx + ly * ly + dz * dz).sqrt().max(0.28);
            g_real += erfc_f64(alpha_2d * r) / r;
        }
    }

    // 2D reciprocal-space lattice vectors for upper-triangular 2D basis a=(ax, 0), b=(bx, by):
    // k(mx, my) = 2*pi * (mx / ax, (my - mx * bx / ax) / by)
    let mut g_recip = 0.0f64;
    let inv_2alpha = 0.5 / alpha_2d;
    let adz = dz.abs();
    let alpha_dz = alpha_2d * adz;
    for mx in -k_max..=k_max {
        for my in -k_max..=k_max {
            if mx == 0 && my == 0 {
                continue;
            }
            let kx = 2.0 * PI * (mx as f64) / ax;
            let ky = 2.0 * PI * ((my as f64) - (mx as f64) * bx / ax) / by;
            let k = (kx * kx + ky * ky).sqrt();
            let k_ov_2a = k * inv_2alpha;
            if k_ov_2a > 6.5 {
                continue;
            }
            let phase = (kx * dx0 + ky * dy0).cos();
            // Numerically overflow-free evaluation of exp(k*|dz|)*erfc(k/(2a) + a*|dz|) + exp(-k*|dz|)*erfc(k/(2a) - a*|dz|)
            let arg_plus = k_ov_2a + alpha_dz;
            let term_plus = if arg_plus < 25.0 {
                // exp(k*|dz| - arg_plus^2) * (erfc(arg_plus) * exp(arg_plus^2))
                (k * adz).exp() * erfc_f64(arg_plus)
            } else {
                0.0
            };
            let term_minus = (-k * adz).exp() * erfc_f64(k_ov_2a - alpha_dz);
            g_recip += (PI / (area * k)) * phase * (term_plus + term_minus);
        }
    }

    // Exact k_parallel = 0 neutralization sheet term (Parry 1975):
    let g_zero = -(2.0 * PI / area)
        * (adz * erf_f64(alpha_dz) + (-alpha_dz * alpha_dz).exp() / (alpha_2d * PI.sqrt()));

    g_real + g_recip + g_zero
}

/// Pairwise 2D XY-periodic Ewald + parallel-plate conducting-electrode image potential (in eV)
/// on test charge `q_self` at `pos` due to source charge `q_other` at `other_pos` (`z in [0, L_z]`).
pub fn planar_2d_electrode_pair_potential_ev(
    cell: Cell,
    pos: [f64; 3],
    q_self: f64,
    other_pos: [f64; 3],
    q_other: f64,
    eps_r: f64,
    use_electrode_images: bool,
) -> f64 {
    let [ax_raw, by_raw, cz] = cell.diagonal;
    let ax = ax_raw.max(1.5);
    let by = by_raw.max(1.5);
    let bx = cell.tilt[0];
    let lz = cz.max(2.0);
    let alpha_2d = 2.2 / ax.min(by);
    planar_2d_electrode_pair_potential_with_alpha_ev(
        ax,
        by,
        bx,
        lz,
        pos,
        q_self,
        other_pos,
        q_other,
        eps_r,
        use_electrode_images,
        alpha_2d,
        2,
        4,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn planar_2d_electrode_pair_potential_with_alpha_ev(
    ax: f64,
    by: f64,
    bx: f64,
    lz: f64,
    pos: [f64; 3],
    q_self: f64,
    other_pos: [f64; 3],
    q_other: f64,
    eps_r: f64,
    use_electrode_images: bool,
    alpha_2d: f64,
    n_real: i32,
    k_max: i32,
) -> f64 {
    let cell = Cell {
        diagonal: [ax, by, lz],
        tilt: [bx, 0.0, 0.0],
    };
    let pref = (F_ELEC_EV_NM / eps_r.max(1.0)) * q_self * q_other;
    let (dx0, dy0) = xy_min_image(cell, pos[0] - other_pos[0], pos[1] - other_pos[1]);
    let z = pos[2].clamp(0.05, lz - 0.05);
    let zp = other_pos[2].clamp(0.05, lz - 0.05);

    let mut sum = 0.0f64;
    let m_max: i32 = if use_electrode_images { 2 } else { 0 };
    for m in -m_max..=m_max {
        let dz_even = z - (zp + 2.0 * (m as f64) * lz);
        sum += parry_2d_ewald_greens_fn(ax, by, bx, dx0, dy0, dz_even, alpha_2d, n_real, k_max);
        if use_electrode_images {
            let dz_odd = z - (-zp + 2.0 * (m as f64) * lz);
            sum -= parry_2d_ewald_greens_fn(ax, by, bx, dx0, dy0, dz_odd, alpha_2d, n_real, k_max);
        }
    }
    pref * sum
}

/// Single-carrier self-image electrostatic potential (in eV, referenced to midplane `z = L_z / 2`)
/// inside a parallel-plate dielectric slab `z in (0, L_z)` between conducting electrodes.
pub fn planar_electrode_self_image_ev(z_raw: f64, lz_raw: f64, eps_r: f64) -> f64 {
    let lz = lz_raw.max(2.0);
    let z_min = 0.30;
    let z = z_raw.clamp(z_min, (lz - z_min).max(z_min));
    let z_mid = (0.5 * lz).max(z_min);
    let pref = 0.25 * F_ELEC_EV_NM / eps_r.max(1.0);
    let u_z = -(1.0 / z + 1.0 / (lz - z).max(z_min));
    let u_mid = -(2.0 / z_mid);
    pref * (u_z - u_mid)
}

/// Precomputed 3D singularity-subtracted lookup table for the 2D XY-periodic
/// Parry/Ewald Green's function `G_2D(dx, dy, |dz|)` and parallel-plate conducting
/// electrode mirror-image series.
///
/// Decomposes `G_2D(u, v, |dz|) = 1 / max(r_0, 0.28) + G_smooth(u, v, |dz|)` on
/// fractional 2D lattice coordinates `(u, v) in [0, 1)^2` and quadratically stretched
/// `s = sqrt(|dz| / z_max) in [0, 1]`. Beyond `z_max = 2.0 * max(ax + |bx|, by)`,
/// evaluates the exact neutral-sheet asymptotic `-(2*pi / A) * |dz|` (`< 1e-5 nm^-1`).
#[derive(Clone, Debug)]
pub struct Parry2dLut {
    ax: f64,
    by: f64,
    bx: f64,
    lz: f64,
    area: f64,
    z_max: f64,
    nu: usize,
    nv: usize,
    nz: usize,
    /// Flattened `[iz * (nv * nu) + iv * nu + iu]` smooth residual `G_2D - 1 / max(r_0, 0.28)`.
    table: Vec<f64>,
}

impl Parry2dLut {
    /// Build a reusable 3D Parry/Ewald LUT for a fixed MD frame cell in parallel via `rayon`.
    /// Adapts `(nu, nv)` to cell aspect ratio (`<= 0.12 nm` nominal XY spacing) so even tall
    /// rectangular or skewed monoclinic slabs remain `< 1e-4 eV` vs exact 2D Parry/Ewald.
    pub fn build(cell: Cell) -> Self {
        let ax = cell.diagonal[0].max(1.5);
        let by = cell.diagonal[1].max(1.5);
        let even_clamp = |n: usize, lo: usize, hi: usize| -> usize {
            let e = n + (n & 1);
            e.clamp(lo, hi)
        };
        let nu = even_clamp((ax / 0.09).ceil() as usize, 64, 96);
        let nv = even_clamp((by / 0.075).ceil() as usize, 64, 96);
        let l_max = (ax + cell.tilt[0].abs()).max(by);
        let nz = ((2.0 * l_max / 0.05).ceil() as usize).clamp(180, 360);
        Self::build_with_grid(cell, nu, nv, nz)
    }

    pub fn build_with_grid(cell: Cell, nu: usize, nv: usize, nz: usize) -> Self {
        let ax = cell.diagonal[0].max(1.5);
        let by = cell.diagonal[1].max(1.5);
        let bx = cell.tilt[0];
        let lz = cell.diagonal[2].max(2.0);
        let area = (ax * by).max(1e-6);
        let alpha_2d = 2.2 / ax.min(by);
        let inv_2alpha = 0.5 / alpha_2d;
        let l_max = (ax + bx.abs()).max(by);
        let z_max = (2.0 * l_max).max(4.0);
        let nu = nu.max(8);
        let nv = nv.max(8);
        let nz = nz.max(16);
        let n_real: i32 = 2;
        let k_max: i32 = 4;

        let reduced_cell = Cell {
            diagonal: [ax, by, lz],
            tilt: [bx, 0.0, 0.0],
        };

        // Precompute non-zero 2D reciprocal modes once for all (iz, iv, iu).
        let mut k_modes: Vec<(f64, f64, f64, f64, f64)> = Vec::new();
        for mx in -k_max..=k_max {
            for my in -k_max..=k_max {
                if mx == 0 && my == 0 {
                    continue;
                }
                let kx = 2.0 * PI * (mx as f64) / ax;
                let ky = 2.0 * PI * ((my as f64) - (mx as f64) * bx / ax) / by;
                let k = (kx * kx + ky * ky).sqrt();
                let k_ov_2a = k * inv_2alpha;
                if k_ov_2a > 6.5 {
                    continue;
                }
                k_modes.push((kx, ky, k, k_ov_2a, PI / (area * k)));
            }
        }

        // Precompute minimum-image (dx0, dy0) for every (iv, iu) grid node.
        let mut xy_nodes = Vec::with_capacity(nu * nv);
        for iv in 0..nv {
            let v = (iv as f64) / (nv as f64);
            for iu in 0..nu {
                let u = (iu as f64) / (nu as f64);
                xy_nodes.push(xy_min_image(reduced_cell, u * ax + v * bx, v * by));
            }
        }

        let slice_len = nu * nv;
        let slices: Vec<Vec<f64>> = (0..nz)
            .into_par_iter()
            .map(|iz| {
                let adz = z_max * (iz as f64) / ((nz - 1) as f64);
                let alpha_dz = alpha_2d * adz;
                let g_zero = -(2.0 * PI / area)
                    * (adz * erf_f64(alpha_dz)
                        + (-alpha_dz * alpha_dz).exp() / (alpha_2d * PI.sqrt()));

                let z_k_weights: Vec<(f64, f64, f64)> = k_modes
                    .iter()
                    .map(|&(kx, ky, k, k_ov_2a, pref_k)| {
                        let arg_plus = k_ov_2a + alpha_dz;
                        let term_plus = if arg_plus < 25.0 {
                            (k * adz).exp() * erfc_f64(arg_plus)
                        } else {
                            0.0
                        };
                        let term_minus = (-k * adz).exp() * erfc_f64(k_ov_2a - alpha_dz);
                        (kx, ky, pref_k * (term_plus + term_minus))
                    })
                    .collect();

                let mut plane = vec![0.0f64; slice_len];
                for (idx, &(dx0, dy0)) in xy_nodes.iter().enumerate() {
                    // Store only the smooth, strictly periodic band-limited part:
                    // `g_recip + g_zero + g_real_outer(|nx|==2 || |ny|==2)`.
                    // The 3x3 nearest real-space shell (`-1..=1`) is evaluated analytically
                    // on lookup so skewed triclinic cells have zero Wigner-Seitz jump error.
                    let mut g_outer = 0.0f64;
                    for nx in -n_real..=n_real {
                        for ny in -n_real..=n_real {
                            if nx.abs() <= 1 && ny.abs() <= 1 {
                                continue;
                            }
                            let lx = dx0 + (nx as f64) * ax + (ny as f64) * bx;
                            let ly = dy0 + (ny as f64) * by;
                            let r = (lx * lx + ly * ly + adz * adz).sqrt().max(0.28);
                            g_outer += erfc_f64(alpha_2d * r) / r;
                        }
                    }
                    let mut g_recip = 0.0f64;
                    for &(kx, ky, w) in &z_k_weights {
                        g_recip += w * (kx * dx0 + ky * dy0).cos();
                    }
                    plane[idx] = g_outer + g_recip + g_zero;
                }
                plane
            })
            .collect();

        let mut table = Vec::with_capacity(nz * slice_len);
        for plane in slices {
            table.extend_from_slice(&plane);
        }

        Self {
            ax,
            by,
            bx,
            lz,
            area,
            z_max,
            nu,
            nv,
            nz,
            table,
        }
    }

    #[inline]
    pub fn greens_fn(&self, dx0: f64, dy0: f64, u: f64, v: f64, dz: f64) -> f64 {
        let adz = dz.abs();
        if adz >= self.z_max {
            return -(2.0 * PI / self.area) * adz;
        }
        let su = u * (self.nu as f64);
        let sv = v * (self.nv as f64);
        let iu0 = (su.floor() as usize) % self.nu;
        let iv0 = (sv.floor() as usize) % self.nv;
        let iu1 = (iu0 + 1) % self.nu;
        let iv1 = (iv0 + 1) % self.nv;
        let fu = su - su.floor();
        let fv = sv - sv.floor();

        let sz = (adz / self.z_max) * ((self.nz - 1) as f64);
        let iz0 = (sz.floor() as usize).min(self.nz - 2);
        let iz1 = iz0 + 1;
        let fz = (sz - (iz0 as f64)).clamp(0.0, 1.0);

        let stride_z = self.nu * self.nv;
        let b0 = iz0 * stride_z;
        let b1 = iz1 * stride_z;

        let c000 = self.table[b0 + iv0 * self.nu + iu0];
        let c100 = self.table[b0 + iv0 * self.nu + iu1];
        let c010 = self.table[b0 + iv1 * self.nu + iu0];
        let c110 = self.table[b0 + iv1 * self.nu + iu1];

        let c001 = self.table[b1 + iv0 * self.nu + iu0];
        let c101 = self.table[b1 + iv0 * self.nu + iu1];
        let c011 = self.table[b1 + iv1 * self.nu + iu0];
        let c111 = self.table[b1 + iv1 * self.nu + iu1];

        let c00 = c000 + (c100 - c000) * fu;
        let c10 = c010 + (c110 - c010) * fu;
        let c01 = c001 + (c101 - c001) * fu;
        let c11 = c011 + (c111 - c011) * fu;

        let c0 = c00 + (c10 - c00) * fv;
        let c1 = c01 + (c11 - c01) * fv;
        let g_smooth = c0 + (c1 - c0) * fz;

        let alpha_2d = 2.2 / self.ax.min(self.by);
        let mut g_inner = 0.0f64;
        if alpha_2d * adz < 4.8 {
            let dz2 = adz * adz;
            for nx in -1..=1 {
                for ny in -1..=1 {
                    let lx = dx0 + (nx as f64) * self.ax + (ny as f64) * self.bx;
                    let ly = dy0 + (ny as f64) * self.by;
                    let r = (lx * lx + ly * ly + dz2).sqrt().max(0.28);
                    let ar = alpha_2d * r;
                    if ar < 4.8 {
                        g_inner += erfc_f64(ar) / r;
                    }
                }
            }
        }
        g_smooth + g_inner
    }

    /// Evaluate the pairwise 2D XY-periodic Ewald + conducting-electrode image potential (eV).
    #[inline]
    pub fn pair_potential_ev(
        &self,
        pos: [f64; 3],
        q_self: f64,
        other_pos: [f64; 3],
        q_other: f64,
        eps_r: f64,
        use_electrode_images: bool,
    ) -> f64 {
        let cell = Cell {
            diagonal: [self.ax, self.by, self.lz],
            tilt: [self.bx, 0.0, 0.0],
        };
        let pref = (F_ELEC_EV_NM / eps_r.max(1.0)) * q_self * q_other;
        let (dx0, dy0) = xy_min_image(cell, pos[0] - other_pos[0], pos[1] - other_pos[1]);
        let v_raw = dy0 / self.by;
        let u_raw = (dx0 - self.bx * v_raw) / self.ax;
        let u = u_raw.rem_euclid(1.0);
        let v = v_raw.rem_euclid(1.0);
        let z = pos[2].clamp(0.05, self.lz - 0.05);
        let zp = other_pos[2].clamp(0.05, self.lz - 0.05);

        let mut sum = 0.0f64;
        let m_max: i32 = if use_electrode_images { 2 } else { 0 };
        for m in -m_max..=m_max {
            let dz_even = z - (zp + 2.0 * (m as f64) * self.lz);
            sum += self.greens_fn(dx0, dy0, u, v, dz_even);
            if use_electrode_images {
                let dz_odd = z - (-zp + 2.0 * (m as f64) * self.lz);
                sum -= self.greens_fn(dx0, dy0, u, v, dz_odd);
            }
        }
        pref * sum
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conducting_electrode_image_potential_vanishes_at_boundaries_and_is_alpha_invariant() {
        let cell = Cell {
            diagonal: [6.0, 6.0, 10.0],
            tilt: [0.0; 3],
        };
        let src = [3.0, 3.0, 4.0];
        let u_with_img = planar_2d_electrode_pair_potential_ev(
            cell,
            [3.5, 3.0, 0.06],
            1.0,
            src,
            1.0,
            3.5,
            true,
        );
        let u_no_img = planar_2d_electrode_pair_potential_ev(
            cell,
            [3.5, 3.0, 0.06],
            1.0,
            src,
            1.0,
            3.5,
            false,
        );
        assert!(
            u_with_img.abs() < 0.08 * u_no_img.abs(),
            "image charges must enforce near-zero Dirichlet potential at z->0 electrode: img={u_with_img} vs raw={u_no_img}"
        );

        // Ewald alpha-splitting invariance check across [0.45, 0.75] nm^-1:
        let u_a1 = planar_2d_electrode_pair_potential_with_alpha_ev(
            6.0, 6.0, 0.6, 10.0, [4.1, 2.4, 2.8], 1.0, [2.7, 3.3, 5.1], -1.0, 3.5, true, 0.45, 3, 6,
        );
        let u_a2 = planar_2d_electrode_pair_potential_with_alpha_ev(
            6.0, 6.0, 0.6, 10.0, [4.1, 2.4, 2.8], 1.0, [2.7, 3.3, 5.1], -1.0, 3.5, true, 0.75, 3, 6,
        );
        assert!(
            (u_a1 - u_a2).abs() < 2e-4,
            "2D Parry/Ewald + electrode image sum must be invariant to alpha splitting: u_a1={u_a1} vs u_a2={u_a2}"
        );

        let self_mid = planar_electrode_self_image_ev(5.0, 10.0, 3.5);
        let self_edge = planar_electrode_self_image_ev(0.45, 10.0, 3.5);
        assert!(self_mid.abs() < 1e-12);
        assert!(self_edge < -0.05, "expected attractive image lowering near electrode, got {self_edge}");
    }

    #[test]
    fn parry_2d_lut_matches_exact_ewald_within_sub_tenth_mev_on_ortho_rect_and_triclinic() {
        let cells = [
            Cell { diagonal: [6.0, 6.0, 10.0], tilt: [0.0; 3] },
            Cell { diagonal: [8.4, 3.6, 9.2], tilt: [0.0; 3] },
            Cell { diagonal: [6.5, 5.2, 9.0], tilt: [1.1, 0.0, 0.0] },
        ];
        let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next_f = || -> f64 {
            seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            (z >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
        };
        for cell in cells {
            let lut = Parry2dLut::build(cell);
            let mut max_err_img = 0.0f64;
            let mut max_err_raw = 0.0f64;
            let mut worst_dbg = String::new();
            for _ in 0..80 {
                let p1 = [
                    next_f() * cell.diagonal[0],
                    next_f() * cell.diagonal[1],
                    0.2 + next_f() * (cell.diagonal[2] - 0.4),
                ];
                let p2 = [
                    next_f() * cell.diagonal[0],
                    next_f() * cell.diagonal[1],
                    0.2 + next_f() * (cell.diagonal[2] - 0.4),
                ];
                let exact_img = planar_2d_electrode_pair_potential_ev(cell, p1, 1.0, p2, -1.0, 3.5, true);
                let lut_img = lut.pair_potential_ev(p1, 1.0, p2, -1.0, 3.5, true);
                let e_img = (exact_img - lut_img).abs();
                if e_img > max_err_img {
                    max_err_img = e_img;
                    worst_dbg = format!("p1={p1:?} p2={p2:?} exact={exact_img:.6} lut={lut_img:.6}");
                }

                let exact_raw = planar_2d_electrode_pair_potential_ev(cell, p1, 1.0, p2, -1.0, 3.5, false);
                let lut_raw = lut.pair_potential_ev(p1, 1.0, p2, -1.0, 3.5, false);
                max_err_raw = max_err_raw.max((exact_raw - lut_raw).abs());
            }
            assert!(
                max_err_img < 1.0e-4,
                "Parry2dLut image-charge error too large on {:?}: max_err={max_err_img:.3e} eV ({worst_dbg})",
                cell.diagonal
            );
            assert!(
                max_err_raw < 1.0e-4,
                "Parry2dLut raw-2D error too large on {:?}: max_err={max_err_raw:.3e} eV",
                cell.diagonal
            );
        }
    }
}
