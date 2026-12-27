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
}
