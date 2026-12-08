#![allow(clippy::needless_range_loop)]
//! Analytical SETTLE rigid 3-body constraint solver (Miyamoto & Kollman 1992, J. Comput. Chem. 13, 952)
//! in pure `f64` with full triclinic MIC, exact constraint virial, and exact 3x3 velocity projection.

use dynamol_core::{Cell, Vec3};

#[derive(Debug, Clone, Copy)]
pub struct SettleConstraint {
    pub ow: usize,
    pub hw1: usize,
    pub hw2: usize,
    pub d_oh: f64,
    pub d_hh: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct SettleUnit {
    pub ow: usize,
    pub hw1: usize,
    pub hw2: usize,
    pub m_o: f64,
    pub m_h: f64,
    pub inv_m_tot: f64,
    pub ra: f64,
    pub rb: f64,
    pub rc: f64,
    pub d_oh: f64,
    pub d_hh: f64,
}

#[derive(Debug, Clone, Default)]
pub struct SettleSystem {
    pub units: Vec<SettleUnit>,
}

impl SettleSystem {
    pub fn new(constraints: Vec<SettleConstraint>, masses: &[f64]) -> Result<Self, String> {
        let mut units = Vec::with_capacity(constraints.len());
        let mut seen = vec![false; masses.len()];
        for (idx, c) in constraints.into_iter().enumerate() {
            if c.ow >= masses.len() || c.hw1 >= masses.len() || c.hw2 >= masses.len() {
                return Err(format!(
                    "SETTLE unit {idx} atom index out of bounds ({}, {}, {})",
                    c.ow, c.hw1, c.hw2
                ));
            }
            if c.ow == c.hw1 || c.ow == c.hw2 || c.hw1 == c.hw2 {
                return Err(format!("SETTLE unit {idx} has duplicate atom indices"));
            }
            if seen[c.ow] || seen[c.hw1] || seen[c.hw2] {
                return Err(format!(
                    "SETTLE unit {idx} shares an atom with another SETTLE unit"
                ));
            }
            seen[c.ow] = true;
            seen[c.hw1] = true;
            seen[c.hw2] = true;
            if !c.d_oh.is_finite()
                || !c.d_hh.is_finite()
                || c.d_oh <= 0.0
                || c.d_hh <= 0.0
                || c.d_hh >= 2.0 * c.d_oh
            {
                return Err(format!(
                    "SETTLE unit {idx} violates 0 < dHH < 2*dOH (dOH={}, dHH={})",
                    c.d_oh, c.d_hh
                ));
            }
            let m_o = masses[c.ow];
            let m_h1 = masses[c.hw1];
            let m_h2 = masses[c.hw2];
            if !m_o.is_finite() || m_o <= 0.0 || !m_h1.is_finite() || m_h1 <= 0.0 || !m_h2.is_finite() || m_h2 <= 0.0 {
                return Err(format!("SETTLE unit {idx} has non-positive mass"));
            }
            if (m_h1 - m_h2).abs() > 1e-5 * m_h1.max(m_h2) {
                return Err(format!(
                    "SETTLE unit {idx} requires equal H masses (got {m_h1} vs {m_h2})"
                ));
            }
            let m_h = 0.5 * (m_h1 + m_h2);
            let m_tot = m_o + 2.0 * m_h;
            let rc = 0.5 * c.d_hh;
            let h = (c.d_oh * c.d_oh - rc * rc).sqrt();
            let ra = h * (2.0 * m_h) / m_tot;
            let rb = h - ra;
            units.push(SettleUnit {
                ow: c.ow,
                hw1: c.hw1,
                hw2: c.hw2,
                m_o,
                m_h,
                inv_m_tot: 1.0 / m_tot,
                ra,
                rb,
                rc,
                d_oh: c.d_oh,
                d_hh: c.d_hh,
            });
        }
        Ok(Self { units })
    }

    pub fn dof_removed(&self) -> usize {
        3 * self.units.len()
    }

    pub fn is_empty(&self) -> bool {
        self.units.is_empty()
    }

    /// Analytically constrain `new_pos` relative to `old_pos` over timestep `dt`.
    /// Returns the symmetric constraint virial tensor `Xi_constr` (kJ/mol).
    pub fn constrain_positions(
        &self,
        cell: Cell,
        old_pos: &[Vec3],
        new_pos: &mut [Vec3],
        dt: f64,
    ) -> Result<[[f64; 3]; 3], String> {
        let mut virial = [[0.0; 3]; 3];
        if self.units.is_empty() {
            return Ok(virial);
        }
        let inv_dt2 = 1.0 / (dt * dt);

        for (uid, u) in self.units.iter().enumerate() {
            let r_a0 = old_pos[u.ow];
            let d_ab0 = mic_vec(cell, old_pos[u.hw1], r_a0);
            let d_ac0 = mic_vec(cell, old_pos[u.hw2], r_a0);
            let d_bc0 = sub(d_ac0, d_ab0);

            // Orthonormal basis (e1, e2, e3) attached to the old molecular plane
            let bc0_len = norm(d_bc0);
            let n0_raw = cross(d_ab0, d_ac0);
            let n0_len = norm(n0_raw);
            if !(bc0_len > 1e-12 && n0_len > 1e-14) {
                return Err(format!("SETTLE unit {uid} degenerate old triangle"));
            }
            let e1 = scale(d_bc0, 1.0 / bc0_len);
            let e3 = scale(n0_raw, 1.0 / n0_len);
            let e2 = cross(e3, e1);

            // Old COM-relative vectors in (e1, e2) plane
            let cm0_rel = scale(add(scale(d_ab0, u.m_h), scale(d_ac0, u.m_h)), u.inv_m_tot);
            let a0_rel = scale(cm0_rel, -1.0);
            let b0_rel = sub(d_ab0, cm0_rel);
            let c0_rel = sub(d_ac0, cm0_rel);
            let x0 = [dot(a0_rel, e1), dot(b0_rel, e1), dot(c0_rel, e1)];
            let y0 = [dot(a0_rel, e2), dot(b0_rel, e2), dot(c0_rel, e2)];

            // Unconstrained new positions relative to new COM (PBC-safe via MIC)
            let r_ap = new_pos[u.ow];
            let d_abp = mic_vec(cell, new_pos[u.hw1], r_ap);
            let d_acp = mic_vec(cell, new_pos[u.hw2], r_ap);
            let cmp_rel = scale(add(scale(d_abp, u.m_h), scale(d_acp, u.m_h)), u.inv_m_tot);
            let a1_w = scale(cmp_rel, -1.0);
            let b1_w = sub(d_abp, cmp_rel);
            let c1_w = sub(d_acp, cmp_rel);

            // Project unconstrained COM-relative coordinates into (e1, e2, e3)
            let a1 = [dot(a1_w, e1), dot(a1_w, e2), dot(a1_w, e3)];
            let b1 = [dot(b1_w, e1), dot(b1_w, e2), dot(b1_w, e3)];
            let c1 = [dot(c1_w, e1), dot(c1_w, e2), dot(c1_w, e3)];

            // Out-of-plane tilt angles (psi, phi) preserving z-coordinates identically
            let sin_psi = (b1[2] - c1[2]) / (2.0 * u.rc);
            if !sin_psi.is_finite() || sin_psi.abs() >= 1.0 {
                return Err(format!("SETTLE unit {uid} out-of-plane tilt |sin_psi|={sin_psi} >= 1"));
            }
            let cos_psi = (1.0 - sin_psi * sin_psi).sqrt();
            let sin_phi = a1[2] / (u.ra * cos_psi);
            if !sin_phi.is_finite() || sin_phi.abs() >= 1.0 {
                return Err(format!("SETTLE unit {uid} out-of-plane tilt |sin_phi|={sin_phi} >= 1"));
            }
            let cos_phi = (1.0 - sin_phi * sin_phi).sqrt();

            // Intermediate tilted coordinates before in-plane rotation theta
            let sp_sp = sin_phi * sin_psi;
            let xpp = [
                u.ra * sp_sp,
                -u.rc * cos_psi - u.rb * sp_sp,
                u.rc * cos_psi - u.rb * sp_sp,
            ];
            let ypp = [u.ra * cos_phi, -u.rb * cos_phi, -u.rb * cos_phi];
            let x1 = [a1[0], b1[0], c1[0]];
            let y1 = [a1[1], b1[1], c1[1]];
            let m_arr = [u.m_o, u.m_h, u.m_h];

            // Zero-torque in-plane rotation: alpha * cos(theta) + beta * sin(theta) = gamma
            let mut alpha = 0.0;
            let mut beta = 0.0;
            let mut gamma = 0.0;
            for k in 0..3 {
                alpha += m_arr[k] * (x0[k] * ypp[k] - y0[k] * xpp[k]);
                beta += m_arr[k] * (x0[k] * xpp[k] + y0[k] * ypp[k]);
                gamma += m_arr[k] * (x0[k] * y1[k] - y0[k] * x1[k]);
            }
            let ab2 = alpha * alpha + beta * beta;
            let disc = ab2 - gamma * gamma;
            if !(ab2 > 1e-30 && disc >= 0.0) {
                return Err(format!(
                    "SETTLE unit {uid} in-plane rotation failed (ab2={ab2}, disc={disc})"
                ));
            }
            let root = disc.sqrt();
            let sin_th = (gamma * beta - alpha * root) / ab2;
            let cos_th = (beta * root + alpha * gamma) / ab2;

            // Final constrained coordinates in (e1, e2, e3)
            let mut dr_world = [[0.0; 3]; 3];
            let z1 = [a1[2], b1[2], c1[2]];
            for k in 0..3 {
                let x3 = xpp[k] * cos_th - ypp[k] * sin_th;
                let y3 = xpp[k] * sin_th + ypp[k] * cos_th;
                let dx_l = x3 - x1[k];
                let dy_l = y3 - y1[k];
                // dz_l == 0 identically (constraint forces lie in old molecular plane)
                let _ = z1[k];
                for axis in 0..3 {
                    dr_world[k][axis] = dx_l * e1[axis] + dy_l * e2[axis];
                }
            }

            // Apply displacement corrections in-place (zero origin-cancellation)
            for axis in 0..3 {
                new_pos[u.ow][axis] += dr_world[0][axis];
                new_pos[u.hw1][axis] += dr_world[1][axis];
                new_pos[u.hw2][axis] += dr_world[2][axis];
            }

            // Exact symmetric constraint virial: Xi = -0.5 * sum_{i=H1,H2} (r_i0 - r_O0) (x) (m_i * dr_i / dt^2)
            let pref = -0.25 * u.m_h * inv_dt2;
            for a in 0..3 {
                for b in 0..3 {
                    virial[a][b] += pref
                        * (d_ab0[a] * dr_world[1][b]
                            + d_ab0[b] * dr_world[1][a]
                            + d_ac0[a] * dr_world[2][b]
                            + d_ac0[b] * dr_world[2][a]);
                }
            }
        }
        Ok(virial)
    }

    /// Project velocities onto the 3-bond rigid tangent manifold via exact 3x3 SPD RATTLE solve.
    pub fn constrain_velocities(
        &self,
        cell: Cell,
        pos: &[Vec3],
        vel: &mut [Vec3],
    ) -> Result<(), String> {
        for (uid, u) in self.units.iter().enumerate() {
            let d_ab = mic_vec(cell, pos[u.hw1], pos[u.ow]);
            let d_ac = mic_vec(cell, pos[u.hw2], pos[u.ow]);
            let d_bc = mic_vec(cell, pos[u.hw2], pos[u.hw1]);
            let l_ab = norm(d_ab);
            let l_ac = norm(d_ac);
            let l_bc = norm(d_bc);
            if l_ab <= 1e-12 || l_ac <= 1e-12 || l_bc <= 1e-12 {
                return Err(format!("SETTLE velocity projection degenerate unit {uid}"));
            }
            let b0 = scale(d_ab, 1.0 / l_ab); // O -> H1
            let b1 = scale(d_ac, 1.0 / l_ac); // O -> H2
            let b2 = scale(d_bc, 1.0 / l_bc); // H1 -> H2

            let imo = 1.0 / u.m_o;
            let imh = 1.0 / u.m_h;

            // g_k = (v_j - v_i) . b_k for bonds (O,H1), (O,H2), (H1,H2)
            let g0 = dot(sub(vel[u.hw1], vel[u.ow]), b0);
            let g1 = dot(sub(vel[u.hw2], vel[u.ow]), b1);
            let g2 = dot(sub(vel[u.hw2], vel[u.hw1]), b2);

            // Coupling matrix M_kl for velocity update:
            // v_O  += imo * (lam0 * b0 + lam1 * b1)
            // v_H1 += imh * (-lam0 * b0 + lam2 * b2)
            // v_H2 += imh * (-lam1 * b1 - lam2 * b2)
            // Requirement: (v'_j - v'_i) . b_k = 0  =>  M * lam = g
            let c01 = dot(b0, b1);
            let c02 = dot(b0, b2);
            let c12 = dot(b1, b2);
            let m = [
                [imo + imh, imo * c01, -imh * c02],
                [imo * c01, imo + imh, imh * c12],
                [-imh * c02, imh * c12, 2.0 * imh],
            ];
            let lam = solve_3x3(m, [g0, g1, g2])
                .ok_or_else(|| format!("SETTLE velocity projection singular 3x3 for unit {uid}"))?;

            for a in 0..3 {
                vel[u.ow][a] += imo * (lam[0] * b0[a] + lam[1] * b1[a]);
                vel[u.hw1][a] += imh * (-lam[0] * b0[a] + lam[2] * b2[a]);
                vel[u.hw2][a] += imh * (-lam[1] * b1[a] - lam[2] * b2[a]);
            }
        }
        Ok(())
    }
}

fn solve_3x3(a: [[f64; 3]; 3], b: [f64; 3]) -> Option<[f64; 3]> {
    let det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    if !det.is_finite() || det.abs() < 1e-30 {
        return None;
    }
    let inv = 1.0 / det;
    let d0 = b[0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (b[1] * a[2][2] - a[1][2] * b[2])
        + a[0][2] * (b[1] * a[2][1] - a[1][1] * b[2]);
    let d1 = a[0][0] * (b[1] * a[2][2] - a[1][2] * b[2])
        - b[0] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * b[2] - b[1] * a[2][0]);
    let d2 = a[0][0] * (a[1][1] * b[2] - b[1] * a[2][1])
        - a[0][1] * (a[1][0] * b[2] - b[1] * a[2][0])
        + b[0] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    Some([d0 * inv, d1 * inv, d2 * inv])
}

#[inline]
fn dot(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn norm(a: Vec3) -> f64 {
    dot(a, a).sqrt()
}

#[inline]
fn add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn scale(a: Vec3, s: f64) -> Vec3 {
    [a[0] * s, a[1] * s, a[2] * s]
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
    let d: Vec3 = [ri[0] - rj[0], ri[1] - rj[1], ri[2] - rj[2]];
    let center = cell.fractional(d).map(f64::round);
    let base = cell.cartesian(center);
    [d[0] - base[0], d[1] - base[1], d[2] - base[2]]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lincs::{BondConstraint, LincsSystem};

    #[test]
    fn settle_exact_geometry_momentum_velocity_and_virial_vs_3bond_lincs() {
        let cell = Cell {
            diagonal: [3.0, 3.0, 3.0],
            tilt: [0.4, -0.2, 0.3],
        };
        let masses = [15.9994, 1.008, 1.008];
        let d_oh: f64 = 0.09572;
        let d_hh: f64 = 0.15139;
        let rc = 0.5 * d_hh;
        let h = (d_oh * d_oh - rc * rc).sqrt();
        // Place water straddling periodic boundary
        let old_pos = vec![
            [0.02, 2.98, 1.50],
            [0.02 - rc, 2.98 - h, 1.50 + 0.0],
            [0.02 + rc, 2.98 - h, 1.50 + 0.0],
        ];
        // Perturb in 3D (both in-plane and out-of-plane)
        let mut pos_settle = old_pos.clone();
        pos_settle[0][0] += 0.0008;
        pos_settle[0][2] += 0.0012;
        pos_settle[1][0] -= 0.0025;
        pos_settle[1][1] -= 0.0018;
        pos_settle[1][2] += 0.0021;
        pos_settle[2][0] += 0.0019;
        pos_settle[2][1] += 0.0014;
        pos_settle[2][2] -= 0.0017;

        let mut pos_lincs = pos_settle.clone();
        let com_before: Vec3 = std::array::from_fn(|a| {
            (0..3).map(|i| masses[i] * pos_settle[i][a]).sum::<f64>()
        });

        let settle = SettleSystem::new(
            vec![SettleConstraint {
                ow: 0,
                hw1: 1,
                hw2: 2,
                d_oh,
                d_hh,
            }],
            &masses,
        )
        .unwrap();
        let lincs = LincsSystem::new(
            vec![
                BondConstraint { i: 0, j: 1, length: d_oh },
                BondConstraint { i: 0, j: 2, length: d_oh },
                BondConstraint { i: 1, j: 2, length: d_hh },
            ],
            &masses,
            12,
            6,
        )
        .unwrap();

        let dt = 0.002;
        let vir_s = settle.constrain_positions(cell, &old_pos, &mut pos_settle, dt).unwrap();
        let vir_l = lincs.constrain_positions(cell, &old_pos, &mut pos_lincs, dt).unwrap();

        // 1. Exact bond lengths (< 1e-14 nm)
        let r_oh1 = norm(mic_vec(cell, pos_settle[1], pos_settle[0]));
        let r_oh2 = norm(mic_vec(cell, pos_settle[2], pos_settle[0]));
        let r_hh = norm(mic_vec(cell, pos_settle[2], pos_settle[1]));
        assert!((r_oh1 - d_oh).abs() < 1e-14, "r_oh1={r_oh1}");
        assert!((r_oh2 - d_oh).abs() < 1e-14, "r_oh2={r_oh2}");
        assert!((r_hh - d_hh).abs() < 1e-14, "r_hh={r_hh}");

        // 2. Exact COM preservation (< 1e-14)
        let com_after: Vec3 = std::array::from_fn(|a| {
            (0..3).map(|i| masses[i] * pos_settle[i][a]).sum::<f64>()
        });
        for a in 0..3 {
            assert!((com_after[a] - com_before[a]).abs() < 1e-14);
        }

        // 3. Exact agreement with high-order 3-bond LINCS positions & virial
        for i in 0..3 {
            for a in 0..3 {
                assert!(
                    (pos_settle[i][a] - pos_lincs[i][a]).abs() < 1e-10,
                    "pos diff at ({i},{a}): {} vs {}",
                    pos_settle[i][a],
                    pos_lincs[i][a]
                );
            }
        }
        for a in 0..3 {
            for b in 0..3 {
                let dv = (vir_s[a][b] - vir_l[a][b]).abs();
                assert!(dv < 1e-4, "virial diff at ({a},{b}): {} vs {} (diff={dv})", vir_s[a][b], vir_l[a][b]);
            }
        }

        // 4. Exact velocity projection
        let mut vel = vec![[0.2, -0.3, 0.1], [-0.5, 0.4, 0.7], [0.8, 0.1, -0.4]];
        settle.constrain_velocities(cell, &pos_settle, &mut vel).unwrap();
        for (i, j) in [(0, 1), (0, 2), (1, 2)] {
            let d = mic_vec(cell, pos_settle[j], pos_settle[i]);
            let dv = sub(vel[j], vel[i]);
            assert!(dot(d, dv).abs() < 1e-14, "vel tangency violated for ({i},{j})");
        }
    }
}
