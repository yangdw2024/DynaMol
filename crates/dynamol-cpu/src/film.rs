//! M3B 2D organic photovoltaic thin-film physics (PHYSICS_SPEC.md §5.2 & §5.3):
//! - Yeh-Berkowitz (1999) `3dc` slab dipole correction with extended electrostatic box
//! - Dual 9-3 Z-walls with optional `wall-r-linpot` linearization and 0.05 nm hard safety guard

use crate::spme::F_ELEC;
use dynamol_core::{Cell, Vec3};
use std::f64::consts::PI;

/// Hard minimum wall clearance in nm (PHYSICS_SPEC.md §5.3).
pub const WALL_HARD_GUARD_NM: f64 = 0.05;

#[derive(Debug, Clone)]
pub struct FilmOutput {
    pub energy: f64,
    pub forces: Vec<Vec3>,
    pub virial: [[f64; 3]; 3],
}

/// Yeh-Berkowitz `3dc` dipole correction for a net-neutral slab (PHYSICS_SPEC.md §5.2).
/// `ewald_zfac` is the Z-extension factor of the electrostatic box (e.g. 3.0 for OPV films).
pub fn evaluate_3dc(
    cell: Cell,
    positions: &[Vec3],
    charges: &[f64],
    ewald_zfac: f64,
) -> Result<FilmOutput, String> {
    if positions.len() != charges.len() {
        return Err("3dc: positions and charges length mismatch".into());
    }
    if !ewald_zfac.is_finite() || ewald_zfac < 1.0 {
        return Err(format!("3dc: ewald_zfac must be >= 1.0, got {ewald_zfac}"));
    }
    let lz = cell.diagonal[2];
    let mut q_tot = 0.0;
    let mut mz = 0.0;
    for (i, (r, &q)) in positions.iter().zip(charges).enumerate() {
        if !q.is_finite() || !r[2].is_finite() {
            return Err(format!("3dc: non-finite charge or z coordinate at atom {i}"));
        }
        if r[2] <= 0.0 || r[2] >= lz {
            return Err(format!(
                "3dc: atom {i} z={} crossed slab boundary (0, {lz})",
                r[2]
            ));
        }
        q_tot += q;
        mz += q * r[2];
    }
    if q_tot.abs() > 1e-4 {
        return Err(format!(
            "3dc: net charge {q_tot:.3e} e exceeds neutrality tolerance 1e-4 e (Mz would be origin-dependent)"
        ));
    }
    let vol_ext = cell.diagonal[0] * cell.diagonal[1] * lz * ewald_zfac;
    let pref = (2.0 * PI / vol_ext) * F_ELEC;
    let energy = pref * mz * mz;
    let f_coeff = -2.0 * pref * mz;
    let mut forces = vec![[0.0; 3]; positions.len()];
    for (f, &q) in forces.iter_mut().zip(charges) {
        f[2] = f_coeff * q;
    }
    let mut virial = [[0.0; 3]; 3];
    virial[0][0] = -0.5 * energy;
    virial[1][1] = -0.5 * energy;
    virial[2][2] = 0.5 * energy;
    Ok(FilmOutput {
        energy,
        forces,
        virial,
    })
}

/// Alchemical dual-state linear interpolation of Yeh-Berkowitz `3dc` dipole correction:
/// `U(lc) = (1 - lc) * U_A + lc * U_B`, `dH/dlambda_coul = U_B - U_A`.
/// Enforces slab bounds and net-charge neutrality (`|sum q| <= 1e-4 e`) on BOTH State A and State B.
pub fn evaluate_3dc_alchemical(
    cell: Cell,
    positions: &[Vec3],
    q_a: &[f64],
    q_b: &[f64],
    lambda_coul: f64,
    ewald_zfac: f64,
) -> Result<(FilmOutput, f64), String> {
    let dc_a = evaluate_3dc(cell, positions, q_a, ewald_zfac)
        .map_err(|e| format!("3dc alchemical State A: {e}"))?;
    let dc_b = evaluate_3dc(cell, positions, q_b, ewald_zfac)
        .map_err(|e| format!("3dc alchemical State B: {e}"))?;
    let wa = 1.0 - lambda_coul;
    let wb = lambda_coul;
    let energy = wa * dc_a.energy + wb * dc_b.energy;
    let dhdl_coul = dc_b.energy - dc_a.energy;
    let forces: Vec<Vec3> = dc_a
        .forces
        .iter()
        .zip(&dc_b.forces)
        .map(|(fa, fb)| [0.0, 0.0, wa * fa[2] + wb * fb[2]])
        .collect();
    let mut virial = [[0.0; 3]; 3];
    for (a, row) in virial.iter_mut().enumerate() {
        for (b, slot) in row.iter_mut().enumerate() {
            *slot = wa * dc_a.virial[a][b] + wb * dc_b.virial[a][b];
        }
    }
    Ok((
        FilmOutput {
            energy,
            forces,
            virial,
        },
        dhdl_coul,
    ))
}

#[derive(Debug, Clone, Copy)]
pub struct WallAtomParams {
    pub sigma: f64,
    pub epsilon: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct ZWallConfig {
    pub enable_bottom: bool,
    pub enable_top: bool,
    pub density_nm3: f64,
    pub cutoff_nm: f64,
    /// Optional linearization radius (nm); 0.0 disables linearization.
    pub r_linpot_nm: f64,
}

fn wall_93_raw(d: f64, sigma: f64, epsilon: f64, density: f64) -> (f64, f64) {
    // Exact half-space integral of 12-6 LJ (GROMACS 9-3 wall):
    // 2*pi*rho*(C12/(90*d^9) - C6/(12*d^3)) = (2/3)*pi*rho*eps*sigma^3 * (2/15*(sigma/d)^9 - (sigma/d)^3)
    let pref = (2.0 / 3.0) * PI * density * epsilon * sigma.powi(3);
    let sr = sigma / d;
    let sr3 = sr * sr * sr;
    let sr9 = sr3 * sr3 * sr3;
    let u = pref * ((2.0 / 15.0) * sr9 - sr3);
    // -dU/dd = pref * (6/5 * sr9 / d - 3 * sr3 / d)
    let f_d = pref * (1.2 * sr9 - 3.0 * sr3) / d;
    (u, f_d)
}

/// Evaluate dual 9-3 Z-walls at z = 0 and z = Lz (PHYSICS_SPEC.md §5.3).
pub fn evaluate_z_walls_93(
    cell: Cell,
    positions: &[Vec3],
    atom_params: &[WallAtomParams],
    cfg: ZWallConfig,
) -> Result<FilmOutput, String> {
    if positions.len() != atom_params.len() {
        return Err("z-walls: positions and atom_params length mismatch".into());
    }
    let lz = cell.diagonal[2];
    let mut energy = 0.0;
    let mut forces = vec![[0.0; 3]; positions.len()];
    let mut virial = [[0.0; 3]; 3];

    for (i, (r, p)) in positions.iter().zip(atom_params).enumerate() {
        let u_cut = if cfg.cutoff_nm.is_finite() {
            wall_93_raw(cfg.cutoff_nm, p.sigma, p.epsilon, cfg.density_nm3).0
        } else {
            0.0
        };
        for (enabled, dist, sign) in [
            (cfg.enable_bottom, r[2], 1.0_f64),
            (cfg.enable_top, lz - r[2], -1.0_f64),
        ] {
            if !enabled {
                continue;
            }
            if dist < WALL_HARD_GUARD_NM {
                return Err(format!(
                    "z-wall safety abort: atom {i} distance {dist:.6} nm < {WALL_HARD_GUARD_NM} nm"
                ));
            }
            if cfg.cutoff_nm.is_finite() && dist >= cfg.cutoff_nm {
                continue;
            }
            let (u, f_d) = if cfg.r_linpot_nm > 0.0 && dist < cfg.r_linpot_nm {
                let (u_lin, f_lin) =
                    wall_93_raw(cfg.r_linpot_nm, p.sigma, p.epsilon, cfg.density_nm3);
                // V(d) = V(r_lin) - f_lin * (d - r_lin)
                ((u_lin - u_cut) - f_lin * (dist - cfg.r_linpot_nm), f_lin)
            } else {
                let (u_raw, f_raw) = wall_93_raw(dist, p.sigma, p.epsilon, cfg.density_nm3);
                (u_raw - u_cut, f_raw)
            };
            energy += u;
            forces[i][2] += sign * f_d;
            // Under affine z -> (1+eps)*z and Lz -> (1+eps)*Lz, both d_bot and d_top scale by (1+eps).
            // Xi_zz = 0.5 * dU/deps_zz = 0.5 * d * (dU/dd) = -0.5 * d * f_d.
            virial[2][2] -= 0.5 * dist * f_d;
        }
    }

    Ok(FilmOutput {
        energy,
        forces,
        virial,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slab_3dc_alchemical_matches_fd_and_rejects_charged_state_b() {
        let cell = Cell {
            diagonal: [4.0, 4.5, 6.0],
            tilt: [0.0; 3],
        };
        let pos = vec![
            [1.0, 1.0, 1.2],
            [2.0, 2.5, 2.4],
            [3.0, 1.5, 3.8],
            [1.5, 3.0, 4.9],
        ];
        // Neutral State A (sum=0) and neutral State B (atoms 0,1 perturbed: +0.5/-0.5 -> 0/0)
        let q_a = vec![0.5, -0.5, 0.3, -0.3];
        let q_b = vec![0.0, 0.0, 0.3, -0.3];
        let lc = 0.35;
        let (out, dhdl) = evaluate_3dc_alchemical(cell, &pos, &q_a, &q_b, lc, 3.0).unwrap();
        let h = 1e-5;
        // FD dH/dlambda_coul
        let (ep, _) = evaluate_3dc_alchemical(cell, &pos, &q_a, &q_b, lc + h, 3.0).unwrap();
        let (em, _) = evaluate_3dc_alchemical(cell, &pos, &q_a, &q_b, lc - h, 3.0).unwrap();
        let dhdl_fd = (ep.energy - em.energy) / (2.0 * h);
        assert!(
            (dhdl - dhdl_fd).abs() < 1e-10,
            "3dc alchemical dhdl mismatch: {dhdl} vs {dhdl_fd}"
        );
        // FD coordinate forces
        for i in 0..pos.len() {
            let mut pp = pos.clone();
            let mut pm = pos.clone();
            pp[i][2] += h;
            pm[i][2] -= h;
            let fd = -(evaluate_3dc_alchemical(cell, &pp, &q_a, &q_b, lc, 3.0).unwrap().0.energy
                - evaluate_3dc_alchemical(cell, &pm, &q_a, &q_b, lc, 3.0).unwrap().0.energy)
                / (2.0 * h);
            assert!(
                (out.forces[i][2] - fd).abs() < 1e-8,
                "3dc alchemical FD force atom {i}: {} vs {fd}",
                out.forces[i][2]
            );
        }
        // Non-neutral State B must be rejected
        let q_b_bad = vec![0.0, -0.5, 0.3, -0.3];
        assert!(evaluate_3dc_alchemical(cell, &pos, &q_a, &q_b_bad, lc, 3.0).is_err());
    }

    #[test]
    fn slab_3dc_matches_coordinate_and_affine_box_finite_differences() {
        let cell = Cell {
            diagonal: [4.0, 4.5, 6.0],
            tilt: [0.0; 3],
        };
        let pos = vec![
            [1.0, 1.0, 1.2],
            [2.0, 2.5, 2.4],
            [3.0, 1.5, 3.8],
            [1.5, 3.0, 4.9],
        ];
        let q = vec![0.6, -0.4, 0.3, -0.5];
        let out = evaluate_3dc(cell, &pos, &q, 3.0).unwrap();
        let h = 1e-6;
        // Coordinate FD
        for i in 0..pos.len() {
            for a in 0..3 {
                let mut pp = pos.clone();
                let mut pm = pos.clone();
                pp[i][a] += h;
                pm[i][a] -= h;
                let fd = -(evaluate_3dc(cell, &pp, &q, 3.0).unwrap().energy
                    - evaluate_3dc(cell, &pm, &q, 3.0).unwrap().energy)
                    / (2.0 * h);
                let rel = (out.forces[i][a] - fd).abs() / fd.abs().max(1.0);
                assert!(
                    rel < 1e-8,
                    "3dc FD atom {i} axis {a}: {} vs {fd} (rel={rel})",
                    out.forces[i][a]
                );
            }
        }
        // Affine box perturbation for xx, yy, zz
        for axis in 0..3 {
            let eval_eps = |eps: f64| {
                let mut c = cell;
                c.diagonal[axis] *= 1.0 + eps;
                let mut p = pos.clone();
                for r in &mut p {
                    r[axis] *= 1.0 + eps;
                }
                evaluate_3dc(c, &p, &q, 3.0).unwrap().energy
            };
            let v_fd = (eval_eps(h) - eval_eps(-h)) / (4.0 * h);
            assert!(
                (out.virial[axis][axis] - v_fd).abs() < 1e-9,
                "3dc virial[{axis}][{axis}]: {} vs {v_fd}",
                out.virial[axis][axis]
            );
        }
    }

    #[test]
    fn z_walls_93_matches_fd_virial_and_enforces_safety_guard() {
        let cell = Cell {
            diagonal: [4.0, 4.0, 5.0],
            tilt: [0.0; 3],
        };
        let pos = vec![[1.0, 1.0, 0.35], [2.0, 2.0, 4.65], [1.5, 1.5, 0.15]];
        let params = vec![WallAtomParams {
            sigma: 0.34,
            epsilon: 0.5,
        }; 3];
        let cfg = ZWallConfig {
            enable_bottom: true,
            enable_top: true,
            density_nm3: 5.0,
            cutoff_nm: 1.0,
            r_linpot_nm: 0.2,
        };
        let out = evaluate_z_walls_93(cell, &pos, &params, cfg).unwrap();
        let h = 1e-6;
        for i in 0..pos.len() {
            let mut pp = pos.clone();
            let mut pm = pos.clone();
            pp[i][2] += h;
            pm[i][2] -= h;
            let fd = -(evaluate_z_walls_93(cell, &pp, &params, cfg).unwrap().energy
                - evaluate_z_walls_93(cell, &pm, &params, cfg).unwrap().energy)
                / (2.0 * h);
            assert!(
                (out.forces[i][2] - fd).abs() < 1e-7,
                "wall FD atom {i}: {} vs {fd}",
                out.forces[i][2]
            );
        }
        // Affine Z-scaling virial
        let eval_z = |eps: f64| {
            let mut c = cell;
            c.diagonal[2] *= 1.0 + eps;
            let mut p = pos.clone();
            for r in &mut p {
                r[2] *= 1.0 + eps;
            }
            evaluate_z_walls_93(c, &p, &params, cfg).unwrap().energy
        };
        let v_fd = (eval_z(h) - eval_z(-h)) / (4.0 * h);
        assert!(
            (out.virial[2][2] - v_fd).abs() < 1e-7,
            "wall virial zz: {} vs {v_fd}",
            out.virial[2][2]
        );
        // Hard guard abort at d < 0.05 nm
        let bad_pos = vec![[1.0, 1.0, 0.04], [2.0, 2.0, 2.5], [1.5, 1.5, 2.0]];
        assert!(evaluate_z_walls_93(cell, &bad_pos, &params, cfg).is_err());
    }
}
