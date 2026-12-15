#![allow(clippy::needless_range_loop)]
//! LINCS holonomic bond constraints (Hess et al. 1997) and Leap-frog integrator in pure f64.

use dynamol_core::{Cell, Vec3};

#[derive(Debug, Clone, Copy)]
pub struct BondConstraint {
    pub i: usize,
    pub j: usize,
    pub length: f64,
}

#[derive(Debug, Clone)]
pub struct LincsSystem {
    pub constraints: Vec<BondConstraint>,
    pub inv_masses: Vec<f64>,
    pub order: usize,
    pub iterations: usize,
    /// S_k = 1 / sqrt(1/m_i + 1/m_j)
    s_diag: Vec<f64>,
    /// Adjacency: for each constraint k, list of (neighbor_l, coeff = sign * inv_m_shared * S_k * S_l)
    couplings: Vec<Vec<(usize, f64)>>,
}

impl LincsSystem {
    pub fn new(
        constraints: Vec<BondConstraint>,
        masses: &[f64],
        order: usize,
        iterations: usize,
    ) -> Result<Self, String> {
        if order == 0 || order > 12 {
            return Err("LINCS order must be in 1..=12".into());
        }
        if iterations == 0 {
            return Err("LINCS iterations must be >= 1".into());
        }
        let mut inv_masses = Vec::with_capacity(masses.len());
        for (idx, &m) in masses.iter().enumerate() {
            if !m.is_finite() || m < 0.0 {
                return Err(format!("invalid mass for atom {idx}: {m}"));
            }
            inv_masses.push(if m > 0.0 { 1.0 / m } else { 0.0 });
        }
        let mut s_diag = Vec::with_capacity(constraints.len());
        for (k, c) in constraints.iter().enumerate() {
            if c.i >= masses.len() || c.j >= masses.len() || c.i == c.j {
                return Err(format!("invalid constraint {k}: ({}, {})", c.i, c.j));
            }
            if inv_masses[c.i] <= 0.0 || inv_masses[c.j] <= 0.0 {
                return Err(format!("constraint {k} cannot act on massless atom ({}, {})", c.i, c.j));
            }
            if !c.length.is_finite() || c.length <= 0.0 {
                return Err(format!("invalid constraint {k} length: {}", c.length));
            }
            s_diag.push(1.0 / (inv_masses[c.i] + inv_masses[c.j]).sqrt());
        }
        let mut couplings = vec![Vec::new(); constraints.len()];
        for k in 0..constraints.len() {
            let ck = constraints[k];
            for l in 0..constraints.len() {
                if k == l {
                    continue;
                }
                let cl = constraints[l];
                let (shared, sign) = if ck.i == cl.i {
                    (ck.i, -1.0)
                } else if ck.i == cl.j {
                    (ck.i, 1.0)
                } else if ck.j == cl.i {
                    (ck.j, 1.0)
                } else if ck.j == cl.j {
                    (ck.j, -1.0)
                } else {
                    continue;
                };
                // A_kl = - sign_pair * inv_m_shared * S_k * S_l * (b_k . b_l)
                // With b_k = (r_i - r_j)/|r_i - r_j|:
                // M_kl = (B M^-1 B^T)_kl = (+inv_m if same endpoint, -inv_m if opposite) * (b_k . b_l)
                // A = I - S M S => A_kl = - S_k M_kl S_l = sign * inv_m_shared * S_k * S_l * (b_k . b_l)
                couplings[k].push((l, sign * inv_masses[shared] * s_diag[k] * s_diag[l]));
            }
        }
        Ok(Self {
            constraints,
            inv_masses,
            order,
            iterations,
            s_diag,
            couplings,
        })
    }

    pub fn dof_removed(&self) -> usize {
        self.constraints.len()
    }

    /// Solve (I - A)^-1 rhs via Neumann series sum_{n=0}^{order} A^n rhs.
    fn solve_equations(&self, a_mat: &[Vec<(usize, f64)>], rhs: &mut [f64], sol: &mut [f64]) {
        sol.copy_from_slice(rhs);
        let mut tmp = vec![0.0; rhs.len()];
        for _ in 0..self.order {
            for (k, row) in a_mat.iter().enumerate() {
                let mut sum = 0.0;
                for &(l, a_kl) in row {
                    sum += a_kl * rhs[l];
                }
                tmp[k] = sum;
                sol[k] += sum;
            }
            rhs.copy_from_slice(&tmp);
        }
    }

    /// Constrain `new_pos` relative to `old_pos` over timestep `dt`.
    /// Returns the constraint virial tensor Xi_constr (kJ/mol).
    pub fn constrain_positions(
        &self,
        cell: Cell,
        old_pos: &[Vec3],
        new_pos: &mut [Vec3],
        dt: f64,
    ) -> Result<[[f64; 3]; 3], String> {
        let nc = self.constraints.len();
        if nc == 0 {
            return Ok([[0.0; 3]; 3]);
        }
        let mut b_vec = vec![[0.0; 3]; nc];
        for (k, c) in self.constraints.iter().enumerate() {
            let d = mic_vec(cell, old_pos[c.i], old_pos[c.j]);
            let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            if r <= 1e-12 {
                return Err(format!("LINCS degenerate bond {k}"));
            }
            b_vec[k] = [d[0] / r, d[1] / r, d[2] / r];
        }

        let mut a_mat: Vec<Vec<(usize, f64)>> = Vec::with_capacity(nc);
        for (k, row) in self.couplings.iter().enumerate() {
            let mut a_row = Vec::with_capacity(row.len());
            for &(l, pref) in row {
                let dot = b_vec[k][0] * b_vec[l][0]
                    + b_vec[k][1] * b_vec[l][1]
                    + b_vec[k][2] * b_vec[l][2];
                a_row.push((l, pref * dot));
            }
            a_mat.push(a_row);
        }

        let mut rhs = vec![0.0; nc];
        let mut sol = vec![0.0; nc];
        let mut total_lagrange = vec![0.0; nc];

        // 1. Initial projection
        for (k, c) in self.constraints.iter().enumerate() {
            let d_new = mic_vec(cell, new_pos[c.i], new_pos[c.j]);
            let proj = d_new[0] * b_vec[k][0] + d_new[1] * b_vec[k][1] + d_new[2] * b_vec[k][2];
            rhs[k] = self.s_diag[k] * (proj - c.length);
        }
        self.solve_equations(&a_mat, &mut rhs, &mut sol);
        for (k, c) in self.constraints.iter().enumerate() {
            let lam = self.s_diag[k] * sol[k];
            total_lagrange[k] += lam;
            let mi = self.inv_masses[c.i];
            let mj = self.inv_masses[c.j];
            for a in 0..3 {
                new_pos[c.i][a] -= mi * lam * b_vec[k][a];
                new_pos[c.j][a] += mj * lam * b_vec[k][a];
            }
        }

        // 2. Rotational lengthening correction iterations + adaptive coupled-ring convergence guard
        let mut iter_done = 0usize;
        let max_total_iters = self.iterations + 8;
        loop {
            if iter_done < self.iterations {
                for (k, c) in self.constraints.iter().enumerate() {
                    let d_new = mic_vec(cell, new_pos[c.i], new_pos[c.j]);
                    let p2 = d_new[0] * d_new[0] + d_new[1] * d_new[1] + d_new[2] * d_new[2];
                    let d2 = c.length * c.length;
                    let arg = 2.0 * d2 - p2;
                    if !arg.is_finite() || arg <= 0.0 {
                        return Err(format!("LINCS bond {k} rotated > 90 deg (p2={p2}, d2={d2})"));
                    }
                    rhs[k] = self.s_diag[k] * (c.length - arg.sqrt());
                }
                self.solve_equations(&a_mat, &mut rhs, &mut sol);
                for (k, c) in self.constraints.iter().enumerate() {
                    let lam = self.s_diag[k] * sol[k];
                    total_lagrange[k] += lam;
                    let mi = self.inv_masses[c.i];
                    let mj = self.inv_masses[c.j];
                    for a in 0..3 {
                        new_pos[c.i][a] -= mi * lam * b_vec[k][a];
                        new_pos[c.j][a] += mj * lam * b_vec[k][a];
                    }
                }
                iter_done += 1;
                continue;
            }
            let mut max_rel = 0.0_f64;
            let mut worst_k = 0usize;
            for (k, c) in self.constraints.iter().enumerate() {
                let d_new = mic_vec(cell, new_pos[c.i], new_pos[c.j]);
                let r = (d_new[0] * d_new[0] + d_new[1] * d_new[1] + d_new[2] * d_new[2]).sqrt();
                let rel = (r - c.length).abs() / c.length;
                if !rel.is_finite() {
                    return Err(format!("LINCS non-finite bond residual on bond {k}"));
                }
                if rel > max_rel {
                    max_rel = rel;
                    worst_k = k;
                }
            }
            if max_rel <= 1e-6 {
                break;
            }
            if iter_done >= max_total_iters {
                if max_rel > 1e-3 {
                    return Err(format!(
                        "LINCS failed to converge on coupled bond {worst_k} (rel_err={max_rel:.3e})"
                    ));
                }
                break;
            }
            for (k, c) in self.constraints.iter().enumerate() {
                let d_new = mic_vec(cell, new_pos[c.i], new_pos[c.j]);
                let p2 = d_new[0] * d_new[0] + d_new[1] * d_new[1] + d_new[2] * d_new[2];
                let d2 = c.length * c.length;
                let arg = 2.0 * d2 - p2;
                if !arg.is_finite() || arg <= 0.0 {
                    return Err(format!("LINCS bond {k} rotated > 90 deg during guard (p2={p2}, d2={d2})"));
                }
                rhs[k] = self.s_diag[k] * (c.length - arg.sqrt());
            }
            self.solve_equations(&a_mat, &mut rhs, &mut sol);
            for (k, c) in self.constraints.iter().enumerate() {
                let lam = self.s_diag[k] * sol[k];
                total_lagrange[k] += lam;
                let mi = self.inv_masses[c.i];
                let mj = self.inv_masses[c.j];
                for a in 0..3 {
                    new_pos[c.i][a] -= mi * lam * b_vec[k][a];
                    new_pos[c.j][a] += mj * lam * b_vec[k][a];
                }
            }
            iter_done += 1;
        }

        // Constraint virial: F_k = -(lam_k / dt^2) * b_k on atom i, + on atom j
        // Xi_ab = -0.5 * sum_k r_old_a * F_k_b = +0.5 * sum_k (lam_k / dt^2) * d_k * b_k_a * b_k_b
        let inv_dt2 = 1.0 / (dt * dt);
        let mut virial = [[0.0; 3]; 3];
        for (k, c) in self.constraints.iter().enumerate() {
            let pref = 0.5 * total_lagrange[k] * inv_dt2 * c.length;
            for a in 0..3 {
                for b in 0..3 {
                    virial[a][b] += pref * b_vec[k][a] * b_vec[k][b];
                }
            }
        }
        Ok(virial)
    }

    /// Project velocities onto the constraint tangent manifold: b_k . (v_i - v_j) = 0.
    pub fn constrain_velocities(
        &self,
        cell: Cell,
        pos: &[Vec3],
        vel: &mut [Vec3],
    ) -> Result<(), String> {
        let nc = self.constraints.len();
        if nc == 0 {
            return Ok(());
        }
        let mut b_vec = vec![[0.0; 3]; nc];
        for (k, c) in self.constraints.iter().enumerate() {
            let d = mic_vec(cell, pos[c.i], pos[c.j]);
            let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            if r <= 1e-12 {
                return Err(format!("LINCS degenerate bond {k}"));
            }
            b_vec[k] = [d[0] / r, d[1] / r, d[2] / r];
        }
        let mut a_mat: Vec<Vec<(usize, f64)>> = Vec::with_capacity(nc);
        for (k, row) in self.couplings.iter().enumerate() {
            let mut a_row = Vec::with_capacity(row.len());
            for &(l, pref) in row {
                let dot = b_vec[k][0] * b_vec[l][0]
                    + b_vec[k][1] * b_vec[l][1]
                    + b_vec[k][2] * b_vec[l][2];
                a_row.push((l, pref * dot));
            }
            a_mat.push(a_row);
        }
        let mut rhs = vec![0.0; nc];
        let mut sol = vec![0.0; nc];
        for (k, c) in self.constraints.iter().enumerate() {
            let dv = [
                vel[c.i][0] - vel[c.j][0],
                vel[c.i][1] - vel[c.j][1],
                vel[c.i][2] - vel[c.j][2],
            ];
            let proj = dv[0] * b_vec[k][0] + dv[1] * b_vec[k][1] + dv[2] * b_vec[k][2];
            rhs[k] = self.s_diag[k] * proj;
        }
        self.solve_equations(&a_mat, &mut rhs, &mut sol);
        for (k, c) in self.constraints.iter().enumerate() {
            let lam = self.s_diag[k] * sol[k];
            let mi = self.inv_masses[c.i];
            let mj = self.inv_masses[c.j];
            for a in 0..3 {
                vel[c.i][a] -= mi * lam * b_vec[k][a];
                vel[c.j][a] += mj * lam * b_vec[k][a];
            }
        }
        Ok(())
    }
}

/// One Leap-frog step: advances v(t - dt/2) -> v(t + dt/2) and r(t) -> r(t + dt) with LINCS.
/// Returns (full_step_kinetic_energy, constraint_virial).
pub fn leapfrog_step(
    cell: Cell,
    positions: &mut [Vec3],
    vel_half: &mut [Vec3],
    forces: &[Vec3],
    masses: &[f64],
    lincs: &LincsSystem,
    dt: f64,
) -> Result<(f64, [[f64; 3]; 3]), String> {
    let empty_settle = crate::settle::SettleSystem::default();
    leapfrog_step_with_settle(cell, positions, vel_half, forces, masses, lincs, &empty_settle, dt)
}

/// One Leap-frog step with both LINCS bond constraints and SETTLE 3-body rigid constraints.
#[allow(clippy::too_many_arguments)]
pub fn leapfrog_step_with_settle(
    cell: Cell,
    positions: &mut [Vec3],
    vel_half: &mut [Vec3],
    forces: &[Vec3],
    masses: &[f64],
    lincs: &LincsSystem,
    settle: &crate::settle::SettleSystem,
    dt: f64,
) -> Result<(f64, [[f64; 3]; 3]), String> {
    let n = positions.len();
    let old_pos = positions.to_vec();
    let old_vel = vel_half.to_vec();
    for i in 0..n {
        if masses[i] <= 0.0 {
            vel_half[i] = [0.0; 3];
            positions[i] = old_pos[i];
            continue;
        }
        let inv_m = 1.0 / masses[i];
        for a in 0..3 {
            vel_half[i][a] += (dt * inv_m) * forces[i][a];
            positions[i][a] = old_pos[i][a] + dt * vel_half[i][a];
        }
    }
    let mut virial_constr = lincs.constrain_positions(cell, &old_pos, positions, dt)?;
    if !settle.is_empty() {
        let vir_settle = settle.constrain_positions(cell, &old_pos, positions, dt)?;
        for a in 0..3 {
            for b in 0..3 {
                virial_constr[a][b] += vir_settle[a][b];
            }
        }
    }
    let has_constraints = !lincs.constraints.is_empty() || !settle.is_empty();
    let inv_dt = 1.0 / dt;
    let mut e_kin = 0.0;
    for i in 0..n {
        if masses[i] <= 0.0 {
            vel_half[i] = [0.0; 3];
            continue;
        }
        for a in 0..3 {
            if has_constraints {
                vel_half[i][a] = (positions[i][a] - old_pos[i][a]) * inv_dt;
            }
            let v_full = 0.5 * (old_vel[i][a] + vel_half[i][a]);
            e_kin += 0.5 * masses[i] * v_full * v_full;
        }
    }
    Ok((e_kin, virial_constr))
}

fn mic_vec(cell: Cell, ri: Vec3, rj: Vec3) -> Vec3 {
    let d: Vec3 = std::array::from_fn(|k| ri[k] - rj[k]);
    let center = cell.fractional(d).map(f64::round);
    let base = cell.cartesian(center);
    std::array::from_fn(|k| d[k] - base[k])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lincs_coupled_water_like_constraints_and_momentum_conservation() {
        let cell = Cell {
            diagonal: [5.0, 5.0, 5.0],
            tilt: [0.0; 3],
        };
        let masses = [15.9994, 1.008, 1.008];
        let d0 = 0.1;
        let angle = 104.5_f64.to_radians();
        let old_pos = vec![
            [1.0, 1.0, 1.0],
            [1.0 + d0, 1.0, 1.0],
            [1.0 + d0 * angle.cos(), 1.0 + d0 * angle.sin(), 1.0],
        ];
        // Perturb positions
        let mut new_pos = old_pos.clone();
        new_pos[1][0] += 0.004;
        new_pos[1][1] -= 0.002;
        new_pos[2][0] -= 0.003;
        new_pos[2][1] += 0.005;

        let lincs = LincsSystem::new(
            vec![
                BondConstraint { i: 0, j: 1, length: d0 },
                BondConstraint { i: 0, j: 2, length: d0 },
            ],
            &masses,
            6,
            2,
        )
        .unwrap();
        let com_before: Vec3 = std::array::from_fn(|a| {
            (0..3).map(|i| masses[i] * new_pos[i][a]).sum::<f64>()
        });
        let _vir = lincs.constrain_positions(cell, &old_pos, &mut new_pos, 0.001).unwrap();
        let com_after: Vec3 = std::array::from_fn(|a| {
            (0..3).map(|i| masses[i] * new_pos[i][a]).sum::<f64>()
        });
        for a in 0..3 {
            assert!((com_before[a] - com_after[a]).abs() < 1e-13);
        }
        for c in &lincs.constraints {
            let d = mic_vec(cell, new_pos[c.i], new_pos[c.j]);
            let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            assert!((r - c.length).abs() < 1e-10, "r={r} vs {}", c.length);
        }

        // Velocity projection
        let mut vel = vec![[0.2, -0.1, 0.05], [0.8, 0.3, -0.1], [-0.4, 0.6, 0.2]];
        lincs.constrain_velocities(cell, &new_pos, &mut vel).unwrap();
        for c in &lincs.constraints {
            let d = mic_vec(cell, new_pos[c.i], new_pos[c.j]);
            let dv = [
                vel[c.i][0] - vel[c.j][0],
                vel[c.i][1] - vel[c.j][1],
                vel[c.i][2] - vel[c.j][2],
            ];
            let proj = d[0] * dv[0] + d[1] * dv[1] + d[2] * dv[2];
            assert!(proj.abs() < 1e-12, "vel proj={proj}");
        }
    }

    #[test]
    fn leapfrog_with_lincs_conserves_energy_on_rigid_rotor() {
        let cell = Cell {
            diagonal: [5.0, 5.0, 5.0],
            tilt: [0.0; 3],
        };
        let masses = [12.0, 1.008];
        let d0 = 0.109;
        let mut pos = vec![[1.0, 1.0, 1.0], [1.0 + d0, 1.0, 1.0]];
        let mut vel = vec![[0.0, -0.05, 0.0], [0.0, 0.05 * 12.0 / 1.008, 0.0]];
        let lincs = LincsSystem::new(
            vec![BondConstraint { i: 0, j: 1, length: d0 }],
            &masses,
            6,
            2,
        )
        .unwrap();
        let forces = vec![[0.0; 3]; 2];
        let dt = 0.001;
        let (ek0, _) = leapfrog_step(cell, &mut pos, &mut vel, &forces, &masses, &lincs, dt).unwrap();
        let mut ek_last = ek0;
        for _ in 0..500 {
            let (ek, _) = leapfrog_step(cell, &mut pos, &mut vel, &forces, &masses, &lincs, dt).unwrap();
            ek_last = ek;
        }
        let drift = (ek_last - ek0).abs() / ek0;
        assert!(drift < 1e-5, "rigid rotor kinetic energy drift = {drift}");
    }

    #[test]
    fn coupled_bicyclic_ring_all_bonds_converges_and_guards_large_rotation() {
        let cell = Cell {
            diagonal: [6.0, 6.0, 6.0],
            tilt: [0.0; 3],
        };
        // Fused 6+6 naphthalene-like bicyclic ring (10 carbons + 2 outer hydrogens) with HMR-like masses
        let a = 0.14_f64;
        let sq3 = 3.0_f64.sqrt();
        let old_pos = vec![
            [2.0, 2.0, 2.0],
            [2.0 + a, 2.0, 2.0],
            [2.0 + 1.5 * a, 2.0 + 0.5 * sq3 * a, 2.0],
            [2.0 + a, 2.0 + sq3 * a, 2.0],
            [2.0, 2.0 + sq3 * a, 2.0],
            [2.0 - 0.5 * a, 2.0 + 0.5 * sq3 * a, 2.0],
            [2.0 + 2.5 * a, 2.0 + 0.5 * sq3 * a, 2.0],
            [2.0 + 3.0 * a, 2.0, 2.0],
            [2.0 + 2.5 * a, 2.0 - 0.5 * sq3 * a, 2.0],
            [2.0 + 1.5 * a, 2.0 - 0.5 * sq3 * a, 2.0],
            [2.0 - 1.59, 2.0 + 0.5 * sq3 * a, 2.0], // wait: let's put H at 0.109 nm from atom 5
            [2.0 + 3.0 * a + 0.109, 2.0, 2.0],
        ];
        let mut old_pos = old_pos;
        old_pos[10] = [2.0 - 0.5 * a - 0.109, 2.0 + 0.5 * sq3 * a, 2.0];
        let masses = [
            12.011, 12.011, 12.011, 12.011, 12.011, 9.995, 12.011, 9.995, 12.011, 12.011, 3.024,
            3.024,
        ];
        let edges = [
            (0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0),
            (2, 6), (6, 7), (7, 8), (8, 9), (9, 1),
            (5, 10), (7, 11),
        ];
        let constraints: Vec<_> = edges
            .iter()
            .map(|&(i, j)| {
                let d = mic_vec(cell, old_pos[i], old_pos[j]);
                BondConstraint {
                    i,
                    j,
                    length: (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt(),
                }
            })
            .collect();
        let lincs = LincsSystem::new(constraints.clone(), &masses, 6, 1).unwrap();
        let mut new_pos = old_pos.clone();
        for (idx, p) in new_pos.iter_mut().enumerate() {
            p[0] += 0.002 * ((idx % 3) as f64 - 1.0);
            p[1] += 0.0015 * ((idx % 2) as f64 - 0.5);
            p[2] += 0.001 * ((idx % 5) as f64 - 2.0);
        }
        lincs.constrain_positions(cell, &old_pos, &mut new_pos, 0.004).unwrap();
        for c in &constraints {
            let d = mic_vec(cell, new_pos[c.i], new_pos[c.j]);
            let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            assert!((r - c.length).abs() < 1e-6 * c.length, "ring residual too large");
        }
        // Fail-closed guard: >90 deg rotation must return Err
        let mut bad_pos = old_pos.clone();
        bad_pos[11] = [old_pos[7][0], old_pos[7][1] + 0.5, old_pos[7][2]];
        assert!(lincs.constrain_positions(cell, &old_pos, &mut bad_pos, 0.004).is_err());
    }
}
