#![allow(clippy::needless_range_loop)]
//! `[ virtual_sites3 ]` position reconstruction, chain-rule force redistribution, and virial transfer
//! in pure `f64` with full triclinic MIC.

use dynamol_core::{Cell, Vec3};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VSite3Kind {
    /// GROMACS `funct = 1` (3): `r_v = r_i + a * r_ij + b * r_ik` (TIP4P / planar).
    Linear { a: f64, b: f64 },
    /// GROMACS `funct = 2` (3fd): `r_v = r_i + d * unit((1 - a) * r_ij + a * r_ik)`.
    FixedDist { a: f64, d: f64 },
    /// GROMACS `funct = 4` (3out): `r_v = r_i + a * r_ij + b * r_ik + c * (r_ij x r_ik)`.
    OutOfPlane { a: f64, b: f64, c: f64 },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VirtualSite3 {
    pub vsite: usize,
    pub i: usize,
    pub j: usize,
    pub k: usize,
    pub kind: VSite3Kind,
}

#[derive(Debug, Clone, Default)]
pub struct VSiteSystem {
    pub sites: Vec<VirtualSite3>,
}

impl VSiteSystem {
    pub fn new(sites: Vec<VirtualSite3>, masses: &[f64]) -> Result<Self, String> {
        let n = masses.len();
        let mut is_target = vec![false; n];
        for (idx, s) in sites.iter().enumerate() {
            if s.vsite >= n || s.i >= n || s.j >= n || s.k >= n {
                return Err(format!(
                    "virtual_sites3 entry {idx} atom index out of bounds ({}, {}, {}, {})",
                    s.vsite, s.i, s.j, s.k
                ));
            }
            if s.vsite == s.i
                || s.vsite == s.j
                || s.vsite == s.k
                || s.i == s.j
                || s.i == s.k
                || s.j == s.k
            {
                return Err(format!(
                    "virtual_sites3 entry {idx} has duplicate atom indices"
                ));
            }
            if is_target[s.vsite] {
                return Err(format!(
                    "virtual_sites3 entry {idx} targets atom {} more than once",
                    s.vsite
                ));
            }
            if masses[s.vsite] != 0.0 {
                return Err(format!(
                    "virtual_sites3 entry {idx} target atom {} must have zero mass (got {})",
                    s.vsite, masses[s.vsite]
                ));
            }
            is_target[s.vsite] = true;
            match s.kind {
                VSite3Kind::Linear { a, b } => {
                    if !a.is_finite() || !b.is_finite() {
                        return Err(format!("virtual_sites3/1 entry {idx} non-finite params"));
                    }
                }
                VSite3Kind::FixedDist { a, d } => {
                    if !a.is_finite() || !d.is_finite() || d <= 0.0 {
                        return Err(format!("virtual_sites3/2 entry {idx} invalid params"));
                    }
                }
                VSite3Kind::OutOfPlane { a, b, c } => {
                    if !a.is_finite() || !b.is_finite() || !c.is_finite() {
                        return Err(format!("virtual_sites3/4 entry {idx} non-finite params"));
                    }
                }
            }
        }
        for (idx, s) in sites.iter().enumerate() {
            if is_target[s.i] || is_target[s.j] || is_target[s.k] {
                return Err(format!(
                    "virtual_sites3 entry {idx} constructing atoms cannot themselves be virtual sites"
                ));
            }
            if !masses[s.i].is_finite()
                || masses[s.i] <= 0.0
                || !masses[s.j].is_finite()
                || masses[s.j] <= 0.0
                || !masses[s.k].is_finite()
                || masses[s.k] <= 0.0
            {
                return Err(format!(
                    "virtual_sites3 entry {idx} constructing atoms must have positive mass"
                ));
            }
        }
        Ok(Self { sites })
    }

    pub fn is_empty(&self) -> bool {
        self.sites.is_empty()
    }

    /// Reconstruct all virtual site positions `pos[vsite]` from constructing atoms `(i, j, k)`.
    pub fn construct_positions(&self, cell: Cell, pos: &mut [Vec3]) -> Result<(), String> {
        for (idx, s) in self.sites.iter().enumerate() {
            let ri = pos[s.i];
            let rij = mic_vec(cell, pos[s.j], ri);
            let rik = mic_vec(cell, pos[s.k], ri);
            let dv = match s.kind {
                VSite3Kind::Linear { a, b } => [
                    a * rij[0] + b * rik[0],
                    a * rij[1] + b * rik[1],
                    a * rij[2] + b * rik[2],
                ],
                VSite3Kind::FixedDist { a, d } => {
                    let u = [
                        (1.0 - a) * rij[0] + a * rik[0],
                        (1.0 - a) * rij[1] + a * rik[1],
                        (1.0 - a) * rij[2] + a * rik[2],
                    ];
                    let norm_u = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
                    if !(norm_u > 1e-12 && norm_u.is_finite()) {
                        return Err(format!(
                            "virtual_sites3/2 entry {idx} degenerate constructing geometry"
                        ));
                    }
                    let sc = d / norm_u;
                    [sc * u[0], sc * u[1], sc * u[2]]
                }
                VSite3Kind::OutOfPlane { a, b, c } => {
                    let w = cross(rij, rik);
                    [
                        a * rij[0] + b * rik[0] + c * w[0],
                        a * rij[1] + b * rik[1] + c * w[1],
                        a * rij[2] + b * rik[2] + c * w[2],
                    ]
                }
            };
            pos[s.vsite] = [ri[0] + dv[0], ri[1] + dv[1], ri[2] + dv[2]];
        }
        Ok(())
    }

    /// Redistribute forces from virtual sites onto constructing atoms `(i, j, k)` via the exact
    /// chain-rule Jacobian, zero `forces[vsite]`, and apply exact thermodynamic virial transfer.
    pub fn redistribute_forces(
        &self,
        cell: Cell,
        pos: &[Vec3],
        forces: &mut [Vec3],
        virial: &mut [[f64; 3]; 3],
    ) -> Result<(), String> {
        for (idx, s) in self.sites.iter().enumerate() {
            let fv = forces[s.vsite];
            forces[s.vsite] = [0.0, 0.0, 0.0];
            let ri = pos[s.i];
            let rij = mic_vec(cell, pos[s.j], ri);
            let rik = mic_vec(cell, pos[s.k], ri);
            let (dfj, dfk, dv_opt) = match s.kind {
                VSite3Kind::Linear { a, b } => (
                    [a * fv[0], a * fv[1], a * fv[2]],
                    [b * fv[0], b * fv[1], b * fv[2]],
                    None,
                ),
                VSite3Kind::FixedDist { a, d } => {
                    let u = [
                        (1.0 - a) * rij[0] + a * rik[0],
                        (1.0 - a) * rij[1] + a * rik[1],
                        (1.0 - a) * rij[2] + a * rik[2],
                    ];
                    let norm_u = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
                    if !(norm_u > 1e-12 && norm_u.is_finite()) {
                        return Err(format!(
                            "virtual_sites3/2 entry {idx} degenerate constructing geometry"
                        ));
                    }
                    let inv_l = 1.0 / norm_u;
                    let uhat = [u[0] * inv_l, u[1] * inv_l, u[2] * inv_l];
                    let u_dot_f = uhat[0] * fv[0] + uhat[1] * fv[1] + uhat[2] * fv[2];
                    let sc = d * inv_l;
                    let fu = [
                        sc * (fv[0] - u_dot_f * uhat[0]),
                        sc * (fv[1] - u_dot_f * uhat[1]),
                        sc * (fv[2] - u_dot_f * uhat[2]),
                    ];
                    let dv = [d * uhat[0], d * uhat[1], d * uhat[2]];
                    (
                        [(1.0 - a) * fu[0], (1.0 - a) * fu[1], (1.0 - a) * fu[2]],
                        [a * fu[0], a * fu[1], a * fu[2]],
                        Some(dv),
                    )
                }
                VSite3Kind::OutOfPlane { a, b, c } => {
                    let w = cross(rij, rik);
                    let dv = [
                        a * rij[0] + b * rik[0] + c * w[0],
                        a * rij[1] + b * rik[1] + c * w[1],
                        a * rij[2] + b * rik[2] + c * w[2],
                    ];
                    let rik_x_f = cross(rik, fv);
                    let rij_x_f = cross(rij, fv);
                    (
                        [
                            a * fv[0] + c * rik_x_f[0],
                            a * fv[1] + c * rik_x_f[1],
                            a * fv[2] + c * rik_x_f[2],
                        ],
                        [
                            b * fv[0] - c * rij_x_f[0],
                            b * fv[1] - c * rij_x_f[1],
                            b * fv[2] - c * rij_x_f[2],
                        ],
                        Some(dv),
                    )
                }
            };
            let dfi = [
                fv[0] - dfj[0] - dfk[0],
                fv[1] - dfj[1] - dfk[1],
                fv[2] - dfj[2] - dfk[2],
            ];
            for axis in 0..3 {
                forces[s.i][axis] += dfi[axis];
                forces[s.j][axis] += dfj[axis];
                forces[s.k][axis] += dfk[axis];
            }
            if let Some(dv) = dv_opt {
                for alpha in 0..3 {
                    for beta in 0..3 {
                        let t_ab = -dv[alpha] * fv[beta]
                            + rij[alpha] * dfj[beta]
                            + rik[alpha] * dfk[beta];
                        let t_ba = -dv[beta] * fv[alpha]
                            + rij[beta] * dfj[alpha]
                            + rik[beta] * dfk[alpha];
                        virial[alpha][beta] -= 0.25 * (t_ab + t_ba);
                    }
                }
            }
        }
        Ok(())
    }
}

#[inline]
fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn mic_vec(cell: Cell, ri: Vec3, rj: Vec3) -> Vec3 {
    let d: Vec3 = std::array::from_fn(|k| ri[k] - rj[k]);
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

#[cfg(test)]
mod tests {
    use super::*;

    fn test_energy_and_raw_forces(
        cell: Cell,
        pos: &[Vec3],
        vsite_idx: usize,
        probe_idx: usize,
    ) -> (f64, Vec<Vec3>, [[f64; 3]; 3]) {
        // Anisotropic harmonic + Coulomb-like potential between vsite and probe across triclinic MIC
        let d = mic_vec(cell, pos[vsite_idx], pos[probe_idx]);
        let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        let r = r2.sqrt();
        let u = 120.0 / r + 5.0 * (d[0] * d[0] + 0.7 * d[1] * d[1] + 1.3 * d[2] * d[2]);
        let f_v = [
            120.0 * d[0] / (r * r2) - 10.0 * d[0],
            120.0 * d[1] / (r * r2) - 7.0 * d[1],
            120.0 * d[2] / (r * r2) - 13.0 * d[2],
        ];
        let mut forces = vec![[0.0; 3]; pos.len()];
        let mut vir = [[0.0; 3]; 3];
        for a in 0..3 {
            forces[vsite_idx][a] = f_v[a];
            forces[probe_idx][a] = -f_v[a];
            for b in 0..3 {
                vir[a][b] -= 0.5 * d[a] * f_v[b];
            }
        }
        (u, forces, vir)
    }

    #[test]
    fn virtual_sites3_forces_and_virial_match_finite_differences_in_triclinic_cell() {
        let cell = Cell {
            diagonal: [3.2, 3.0, 3.4],
            tilt: [0.35, -0.25, 0.3],
        };
        let masses = [16.0, 1.0, 1.0, 0.0, 12.0];
        let base_real = [
            [0.4, 0.5, 0.6],
            [0.4 + 0.095, 0.5 + 0.02, 0.6 - 0.01],
            [0.4 - 0.03, 0.5 + 0.09, 0.6 + 0.04],
            [0.0, 0.0, 0.0],
            [1.1, 0.9, 1.2],
        ];

        for kind in [
            VSite3Kind::Linear { a: 0.13, b: 0.17 },
            VSite3Kind::FixedDist { a: 0.45, d: 0.08 },
            VSite3Kind::OutOfPlane {
                a: 0.12,
                b: 0.15,
                c: 0.65,
            },
        ] {
            let sys = VSiteSystem::new(
                vec![VirtualSite3 {
                    vsite: 3,
                    i: 0,
                    j: 1,
                    k: 2,
                    kind,
                }],
                &masses,
            )
            .unwrap();
            let mut pos = base_real.to_vec();
            sys.construct_positions(cell, &mut pos).unwrap();
            let (_, mut forces, mut vir) = test_energy_and_raw_forces(cell, &pos, 3, 4);
            sys.redistribute_forces(cell, &pos, &mut forces, &mut vir)
                .unwrap();
            assert_eq!(forces[3], [0.0, 0.0, 0.0]);
            // Newton 3rd law: sum of all forces == 0
            for a in 0..3 {
                let s: f64 = forces.iter().map(|f| f[a]).sum();
                assert!(s.abs() < 1e-12, "force sum != 0 for {kind:?}");
            }

            // Finite-difference check on real atoms i=0, j=1, k=2 and probe=4
            let h = 1e-6;
            for atom in [0usize, 1, 2, 4] {
                for axis in 0..3 {
                    let mut p_p = base_real.to_vec();
                    let mut p_m = base_real.to_vec();
                    p_p[atom][axis] += h;
                    p_m[atom][axis] -= h;
                    sys.construct_positions(cell, &mut p_p).unwrap();
                    sys.construct_positions(cell, &mut p_m).unwrap();
                    let (u_p, _, _) = test_energy_and_raw_forces(cell, &p_p, 3, 4);
                    let (u_m, _, _) = test_energy_and_raw_forces(cell, &p_m, 3, 4);
                    let f_fd = -(u_p - u_m) / (2.0 * h);
                    assert!(
                        (forces[atom][axis] - f_fd).abs() < 1e-6,
                        "force FD mismatch for {kind:?} atom={atom} axis={axis}: ana={} fd={f_fd}",
                        forces[atom][axis]
                    );
                }
            }

            // Affine box strain virial check: Xi_ab = 0.5 * dU/deps_ab
            let eps = 1e-6;
            for a in 0..3 {
                for b in a..3 {
                    let strain_eval = |sgn: f64| -> f64 {
                        let mut c_s = cell;
                        let mut p_s = base_real.to_vec();
                        let mut e_mat = [[0.0; 3]; 3];
                        if a == b {
                            e_mat[a][a] = sgn * eps;
                        } else {
                            e_mat[a][b] = 0.5 * sgn * eps;
                            e_mat[b][a] = 0.5 * sgn * eps;
                        }
                        // Strain cell matrix H' = (I + E) H and real positions r' = (I + E) r
                        let mut h_cols = [
                            [cell.diagonal[0], 0.0, 0.0],
                            [cell.tilt[0], cell.diagonal[1], 0.0],
                            [cell.tilt[1], cell.tilt[2], cell.diagonal[2]],
                        ];
                        for col in &mut h_cols {
                            let v = *col;
                            for r in 0..3 {
                                col[r] = v[r] + (0..3).map(|k| e_mat[r][k] * v[k]).sum::<f64>();
                            }
                        }
                        // Convert strained basis to lower-triangular? Wait: test with symmetric/axis-aligned or full 3x3
                        let _ = &mut c_s;
                        // Directly compute strained MIC between real atoms via strained basis, reconstruct vsite!
                        for idx in [0usize, 1, 2, 4] {
                            let v = p_s[idx];
                            for r in 0..3 {
                                p_s[idx][r] = v[r] + (0..3).map(|k| e_mat[r][k] * v[k]).sum::<f64>();
                            }
                        }
                        // Map cell (for upper/lower triangular diagonal or off-diag, keep unstrained MIC integer shift)
                        let s01 = mic_vec(cell, base_real[1], base_real[0]);
                        let s02 = mic_vec(cell, base_real[2], base_real[0]);
                        let mut rij = [0.0; 3];
                        let mut rik = [0.0; 3];
                        for r in 0..3 {
                            rij[r] = s01[r] + (0..3).map(|k| e_mat[r][k] * s01[k]).sum::<f64>();
                            rik[r] = s02[r] + (0..3).map(|k| e_mat[r][k] * s02[k]).sum::<f64>();
                        }
                        let dv = match kind {
                            VSite3Kind::Linear { a, b } => [
                                a * rij[0] + b * rik[0],
                                a * rij[1] + b * rik[1],
                                a * rij[2] + b * rik[2],
                            ],
                            VSite3Kind::FixedDist { a, d } => {
                                let u = [
                                    (1.0 - a) * rij[0] + a * rik[0],
                                    (1.0 - a) * rij[1] + a * rik[1],
                                    (1.0 - a) * rij[2] + a * rik[2],
                                ];
                                let l = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
                                [d * u[0] / l, d * u[1] / l, d * u[2] / l]
                            }
                            VSite3Kind::OutOfPlane { a, b, c } => {
                                let w = cross(rij, rik);
                                [
                                    a * rij[0] + b * rik[0] + c * w[0],
                                    a * rij[1] + b * rik[1] + c * w[1],
                                    a * rij[2] + b * rik[2] + c * w[2],
                                ]
                            }
                        };
                        let rv = [p_s[0][0] + dv[0], p_s[0][1] + dv[1], p_s[0][2] + dv[2]];
                        let d_vp_0 = mic_vec(cell, base_real[0], base_real[4]); // unused; use exact strained pair
                        let _ = d_vp_0;
                        let dp = [rv[0] - p_s[4][0], rv[1] - p_s[4][1], rv[2] - p_s[4][2]];
                        let r2 = dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2];
                        120.0 / r2.sqrt() + 5.0 * (dp[0] * dp[0] + 0.7 * dp[1] * dp[1] + 1.3 * dp[2] * dp[2])
                    };
                    let vir_fd = (strain_eval(1.0) - strain_eval(-1.0)) / (4.0 * eps);
                    let vir_ana = 0.5 * (vir[a][b] + vir[b][a]);
                    assert!(
                        (vir_ana - vir_fd).abs() < 1e-5,
                        "virial FD mismatch for {kind:?} ({a},{b}): ana={vir_ana} fd={vir_fd}"
                    );
                }
            }
        }
    }
}
