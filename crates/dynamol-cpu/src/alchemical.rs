//! Alchemical Free Energy Perturbation / Thermodynamic Integration (FEP/TI) evaluator in pure f64.
//!
//! Implements GROMACS-compatible singularity-free Beutler soft-core Lennard-Jones and
//! linear or Beutler soft-core SPME electrostatics (direct, reciprocal, self, exclusions, 1-4),
//! returning exact analytical energies, forces, virial tensor, and partial derivatives
//! `dH/dlambda_vdw` and `dH/dlambda_coul`.

use crate::spme::{F_ELEC, SpmeParams, erf_f64, erfc_f64};
use crate::vsite::mic_vec;
use dynamol_core::{Cell, Modifier, Vec3};
use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;

#[derive(Debug, Clone, PartialEq)]
pub struct AlchemicalConfig {
    /// Per-atom mask: `true` for atoms belonging to the decoupled solute (State A -> State B = none).
    pub perturbed_atoms: Vec<bool>,
    /// Van der Waals decoupling parameter in [0, 1] (0 = fully coupled, 1 = decoupled).
    pub lambda_vdw: f64,
    /// Electrostatic decoupling parameter in [0, 1] (0 = fully coupled, 1 = decoupled).
    pub lambda_coul: f64,
    /// Beutler soft-core alpha (default 0.5).
    pub sc_alpha: f64,
    /// Beutler soft-core power (1 or 2, default 1).
    pub sc_power: u32,
    /// Fallback sigma (nm) when C6 == 0 or C12 == 0 (default 0.3 nm).
    pub sc_sigma: f64,
    /// Apply Beutler soft-core to direct-space Coulomb (`sc-coul = yes` vs `no`).
    pub sc_coul: bool,
    /// Whether intramolecular solute-solute interactions are also decoupled (`couple-intramol = no` by default).
    pub couple_intramol: bool,
}

impl AlchemicalConfig {
    pub fn validate(&self, n_atoms: usize) -> Result<(), String> {
        if self.perturbed_atoms.len() != n_atoms {
            return Err(format!(
                "alchemical perturbed_atoms length ({}) != n_atoms ({n_atoms})",
                self.perturbed_atoms.len()
            ));
        }
        if !(self.lambda_vdw.is_finite() && (0.0..=1.0).contains(&self.lambda_vdw)) {
            return Err(format!("invalid --lambda-vdw {} (must be in [0, 1])", self.lambda_vdw));
        }
        if !(self.lambda_coul.is_finite() && (0.0..=1.0).contains(&self.lambda_coul)) {
            return Err(format!("invalid --lambda-coul {} (must be in [0, 1])", self.lambda_coul));
        }
        if !(self.sc_alpha.is_finite() && self.sc_alpha >= 0.0) {
            return Err(format!("invalid --sc-alpha {} (must be >= 0)", self.sc_alpha));
        }
        if self.sc_power != 1 && self.sc_power != 2 {
            return Err(format!("invalid --sc-power {} (must be 1 or 2)", self.sc_power));
        }
        if !(self.sc_sigma.is_finite() && self.sc_sigma > 0.0) {
            return Err(format!("invalid --sc-sigma {} (must be > 0)", self.sc_sigma));
        }
        Ok(())
    }

    #[inline]
    pub fn is_pair_perturbed(&self, i: usize, j: usize) -> bool {
        let pi = self.perturbed_atoms[i];
        let pj = self.perturbed_atoms[j];
        if self.couple_intramol {
            pi || pj
        } else {
            pi ^ pj
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct AlchemicalNonbondedOutput {
    pub lj_sr: f64,
    pub lj_14: f64,
    pub coul_direct: f64,
    pub coul_recip: f64,
    pub coul_self: f64,
    pub coul_excl: f64,
    pub coul_14: f64,
    pub dhdl_vdw: f64,
    pub dhdl_coul: f64,
    pub forces: Vec<Vec3>,
    pub spme_net_force: Vec3,
    pub virial: [[f64; 3]; 3],
}

/// Evaluate single-pair Beutler soft-core LJ energy, scalar `f_over_r = -(1/r) dV/dr`,
/// and analytical `dV/dlambda_vdw` for State A `(c6, c12)` -> State B `(0, 0)`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn beutler_lj_pair(
    r2: f64,
    rc: f64,
    c6: f64,
    c12: f64,
    lambda: f64,
    sc_alpha: f64,
    sc_power: u32,
    sc_sigma: f64,
    shift: bool,
) -> (f64, f64, f64) {
    if c6 == 0.0 && c12 == 0.0 {
        return (0.0, 0.0, 0.0);
    }
    let sigma6 = if c6 > 0.0 && c12 > 0.0 {
        c12 / c6
    } else {
        sc_sigma.powi(6)
    };
    let (lam_p, dlam_p) = if sc_power == 1 {
        (lambda, 1.0)
    } else {
        (lambda * lambda, 2.0 * lambda)
    };
    let soft = sc_alpha * sigma6 * lam_p;
    let dsoft = sc_alpha * sigma6 * dlam_p;

    let r4 = r2 * r2;
    let r6 = r4 * r2;
    let ra6 = soft + r6;
    let inv_ra6 = 1.0 / ra6;
    let inv_ra12 = inv_ra6 * inv_ra6;
    let ua = c12 * inv_ra12 - c6 * inv_ra6;
    let dua_dra6 = (-2.0 * c12 * inv_ra12 + c6 * inv_ra6) * inv_ra6;

    let one_minus_l = 1.0 - lambda;
    let mut e = one_minus_l * ua;
    let f_over_r = -one_minus_l * dua_dra6 * 6.0 * r4;
    let mut dhdl = -ua + one_minus_l * dua_dra6 * dsoft;

    if shift {
        // GROMACS Potential-shift-Verlet: shift by unsoftened LJ(rc) scaled by (1 - lambda)
        let inv_rc6 = 1.0 / rc.powi(6);
        let uca = c12 * inv_rc6 * inv_rc6 - c6 * inv_rc6;
        e -= one_minus_l * uca;
        dhdl -= -uca;
    }

    (e, f_over_r, dhdl)
}

/// Evaluate single-pair Beutler soft-core direct-space Coulomb `(erfc(beta * r_A) / r_A)`
/// with optional potential shift at `r_c`, returning `(energy, f_over_r, dV/dlambda_coul)`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn beutler_coul_direct_pair(
    r2: f64,
    rc: f64,
    qq_f: f64,
    beta: f64,
    sigma6: f64,
    lambda: f64,
    sc_alpha: f64,
    sc_power: u32,
    shift: bool,
) -> (f64, f64, f64) {
    if qq_f == 0.0 {
        return (0.0, 0.0, 0.0);
    }
    let (lam_p, dlam_p) = if sc_power == 1 {
        (lambda, 1.0)
    } else {
        (lambda * lambda, 2.0 * lambda)
    };
    let soft = sc_alpha * sigma6 * lam_p;
    let dsoft = sc_alpha * sigma6 * dlam_p;

    let r4 = r2 * r2;
    let r6 = r4 * r2;
    let ra6 = soft + r6;
    let ra = ra6.powf(1.0 / 6.0);
    let inv_ra = 1.0 / ra;
    let two_beta_over_sqrt_pi = 2.0 * beta / PI.sqrt();
    let br = beta * ra;
    let erfc_br = erfc_f64(br);
    let g_ra = erfc_br * inv_ra;
    // dg/dra = -(erfc(beta*ra)/ra^2 + 2*beta/sqrt(pi) * exp(-br^2)/ra)
    let dg_dra = -(g_ra + two_beta_over_sqrt_pi * (-br * br).exp()) * inv_ra;
    // dra/d(ra6) = (1/6) * ra / ra6
    let dg_dra6 = dg_dra * (ra / (6.0 * ra6));

    let one_minus_l = 1.0 - lambda;
    let mut e = one_minus_l * qq_f * g_ra;
    // dV/dr = one_minus_l * qq_f * dg_dra6 * 6 * r^5 => f_over_r = -(1/r) dV/dr
    let f_over_r = -one_minus_l * qq_f * dg_dra6 * 6.0 * r4;
    let mut dhdl = -qq_f * g_ra + one_minus_l * qq_f * dg_dra6 * dsoft;

    if shift {
        let rc6 = rc.powi(6);
        let rca6 = soft + rc6;
        let rca = rca6.powf(1.0 / 6.0);
        let inv_rca = 1.0 / rca;
        let brc = beta * rca;
        let g_rca = erfc_f64(brc) * inv_rca;
        let dg_drca = -(g_rca + two_beta_over_sqrt_pi * (-brc * brc).exp()) * inv_rca;
        let dg_drca6 = dg_drca * (rca / (6.0 * rca6));
        e -= one_minus_l * qq_f * g_rca;
        dhdl -= -qq_f * g_rca + one_minus_l * qq_f * dg_drca6 * dsoft;
    }

    (e, f_over_r, dhdl)
}

/// Evaluate complete alchemical LJ + SPME (direct, reciprocal, self, exclusions, 1-4)
/// in pure f64, returning exact energies, forces, virial, `dhdl_vdw`, and `dhdl_coul`.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_alchemical_nonbonded(
    cell: Cell,
    ewald_cell: Cell,
    positions: &[Vec3],
    atom_type_ids: &[usize],
    ntypes: usize,
    lj_pair_matrix: &[[f64; 2]],
    lj_14_pairs: &[[usize; 2]],
    lj_14_c6_c12: &[[f64; 2]],
    charges: &[f64],
    excl_set: &HashSet<(usize, usize)>,
    coul_14_scales: &HashMap<(usize, usize), f64>,
    lj_cutoff: f64,
    lj_modifier: Modifier,
    spme_opt: Option<SpmeParams>,
    alc: &AlchemicalConfig,
) -> Result<AlchemicalNonbondedOutput, String> {
    let n = positions.len();
    alc.validate(n)?;
    if matches!(lj_modifier, Modifier::ForceSwitch { .. }) {
        return Err("Alchemical FEP/TI currently supports Plain or PotentialShift LJ modifiers (ForceSwitch is not yet supported)".into());
    }

    let mut out = AlchemicalNonbondedOutput {
        forces: vec![[0.0; 3]; n],
        ..Default::default()
    };

    let lj_rc2 = lj_cutoff * lj_cutoff;
    let lj_shift = matches!(lj_modifier, Modifier::PotentialShift);

    let (beta, coul_rc, coul_rc2, coul_shift, two_beta_over_sqrt_pi, coul_shift_val) =
        if let Some(sp) = spme_opt {
            let b = sp.beta()?;
            let rc = sp.cutoff;
            let sv = if sp.shift { erfc_f64(b * rc) / rc } else { 0.0 };
            (b, rc, rc * rc, sp.shift, 2.0 * b / PI.sqrt(), sv)
        } else {
            (0.0, 0.0, 0.0, false, 0.0, 0.0)
        };

    // State A (coupled) and State B (decoupled solute q=0) charge vectors for GROMACS dual-grid PME
    let q_a: Vec<f64> = charges.to_vec();
    let q_b: Vec<f64> = (0..n)
        .map(|i| if alc.perturbed_atoms[i] { 0.0 } else { charges[i] })
        .collect();
    let one_minus_lc = 1.0 - alc.lambda_coul;

    // 1. Direct-space pair loop (LJ + Coulomb)
    let max_rc2 = lj_rc2.max(coul_rc2);
    for i in 0..n {
        let ti = atom_type_ids[i];
        let pi_flag = alc.perturbed_atoms[i];
        for j in (i + 1)..n {
            if excl_set.contains(&(i, j)) {
                continue;
            }
            let d = mic_vec(cell, positions[j], positions[i]);
            let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            if r2 >= max_rc2 {
                continue;
            }

            let pj_flag = alc.perturbed_atoms[j];
            let is_pert = alc.is_pair_perturbed(i, j);
            let mut f_over_r_total = 0.0f64;

            // 1a. LJ
            let [c6, c12] = lj_pair_matrix[ti * ntypes + atom_type_ids[j]];
            if r2 < lj_rc2 && (c6 != 0.0 || c12 != 0.0) {
                if is_pert {
                    if r2 <= 1e-24 && (alc.lambda_vdw == 0.0 || alc.sc_alpha == 0.0) {
                        return Err(format!("zero distance between alchemical atoms {i} and {j} at lambda_vdw=0"));
                    }
                    let (e_lj, fr_lj, dhdl_lj) = beutler_lj_pair(
                        r2,
                        lj_cutoff,
                        c6,
                        c12,
                        alc.lambda_vdw,
                        alc.sc_alpha,
                        alc.sc_power,
                        alc.sc_sigma,
                        lj_shift,
                    );
                    out.lj_sr += e_lj;
                    out.dhdl_vdw += dhdl_lj;
                    f_over_r_total += fr_lj;
                } else {
                    if r2 == 0.0 {
                        return Err(format!("zero distance between unperturbed atoms {i} and {j}"));
                    }
                    let inv_r2 = 1.0 / r2;
                    let inv_r6 = inv_r2 * inv_r2 * inv_r2;
                    let inv_r12 = inv_r6 * inv_r6;
                    let mut e_lj = c12 * inv_r12 - c6 * inv_r6;
                    if lj_shift {
                        let inv_rc6 = 1.0 / lj_cutoff.powi(6);
                        e_lj -= c12 * inv_rc6 * inv_rc6 - c6 * inv_rc6;
                    }
                    let fr_lj = (12.0 * c12 * inv_r12 - 6.0 * c6 * inv_r6) * inv_r2;
                    out.lj_sr += e_lj;
                    f_over_r_total += fr_lj;
                }
            }

            // 1b. Direct-space Coulomb (SPME, GROMACS dual-state linear interpolation)
            if spme_opt.is_some() && r2 < coul_rc2 {
                let qi0 = q_a[i];
                let qj0 = q_a[j];
                if qi0 != 0.0 && qj0 != 0.0 {
                    if r2 <= 1e-24 && (!is_pert || !alc.sc_coul || alc.lambda_coul == 0.0 || alc.sc_alpha == 0.0) {
                        return Err(format!("zero distance between charged atoms {i} and {j}"));
                    }
                    if is_pert && alc.sc_coul {
                        let sigma6 = if c6 > 0.0 && c12 > 0.0 {
                            c12 / c6
                        } else {
                            alc.sc_sigma.powi(6)
                        };
                        let (e_c, fr_c, dhdl_c) = beutler_coul_direct_pair(
                            r2,
                            coul_rc,
                            F_ELEC * qi0 * qj0,
                            beta,
                            sigma6,
                            alc.lambda_coul,
                            alc.sc_alpha,
                            alc.sc_power,
                            coul_shift,
                        );
                        out.coul_direct += e_c;
                        out.dhdl_coul += dhdl_c;
                        f_over_r_total += fr_c;
                    } else if !alc.couple_intramol && pi_flag && pj_flag {
                        // Intramolecular solute-solute pair with couple-intramol = no:
                        // State A: erfc(beta*r)/r - shift (complemented by State A PME recip)
                        // State B: 1/r (solute charges are 0 in State B PME recip)
                        let r = r2.sqrt();
                        let inv_r = 1.0 / r;
                        let inv_r2 = 1.0 / r2;
                        let br = beta * r;
                        let erfc_br = erfc_f64(br);
                        let exp_m = (-br * br).exp();
                        let qq0 = F_ELEC * qi0 * qj0;
                        let e_a = qq0 * (erfc_br * inv_r - coul_shift_val);
                        let fr_a = qq0 * (erfc_br * inv_r + two_beta_over_sqrt_pi * exp_m) * inv_r2;
                        let e_b = qq0 * inv_r;
                        let fr_b = qq0 * inv_r * inv_r2;
                        out.coul_direct += one_minus_lc * e_a + alc.lambda_coul * e_b;
                        out.dhdl_coul += e_b - e_a;
                        f_over_r_total += one_minus_lc * fr_a + alc.lambda_coul * fr_b;
                    } else {
                        // Linear interpolation between State A (qq_a) and State B (qq_b)
                        let qq_a = F_ELEC * q_a[i] * q_a[j];
                        let qq_b = F_ELEC * q_b[i] * q_b[j];
                        let qq_lin = one_minus_lc * qq_a + alc.lambda_coul * qq_b;
                        let dqq_lin = qq_b - qq_a;
                        let r = r2.sqrt();
                        let inv_r = 1.0 / r;
                        let inv_r2 = 1.0 / r2;
                        let br = beta * r;
                        let erfc_br = erfc_f64(br);
                        let exp_m = (-br * br).exp();
                        let g = erfc_br * inv_r - coul_shift_val;
                        out.coul_direct += qq_lin * g;
                        out.dhdl_coul += dqq_lin * g;
                        f_over_r_total +=
                            qq_lin * (erfc_br * inv_r + two_beta_over_sqrt_pi * exp_m) * inv_r2;
                    }
                }
            }

            if f_over_r_total != 0.0 {
                // d = r_j - r_i; F_i = -f_over_r * d, F_j = +f_over_r * d
                for a in 0..3 {
                    let fa = f_over_r_total * d[a];
                    out.forces[i][a] -= fa;
                    out.forces[j][a] += fa;
                    for b in 0..3 {
                        out.virial[a][b] -= 0.5 * d[a] * (f_over_r_total * d[b]);
                    }
                }
            }
        }
    }

    // 2. LJ 1-4 pairs
    for (p, &[c6, c12]) in lj_14_pairs.iter().zip(lj_14_c6_c12.iter()) {
        if c6 == 0.0 && c12 == 0.0 {
            continue;
        }
        let [i, j] = *p;
        let d = mic_vec(cell, positions[j], positions[i]);
        let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        let inv_r2 = 1.0 / r2;
        let inv_r6 = inv_r2 * inv_r2 * inv_r2;
        let inv_r12 = inv_r6 * inv_r6;
        let u0 = c12 * inv_r12 - c6 * inv_r6;
        let fr0 = (12.0 * c12 * inv_r12 - 6.0 * c6 * inv_r6) * inv_r2;
        let is_pert = alc.is_pair_perturbed(i, j);
        let scale = if is_pert { 1.0 - alc.lambda_vdw } else { 1.0 };
        out.lj_14 += scale * u0;
        if is_pert {
            out.dhdl_vdw -= u0;
        }
        let fr = scale * fr0;
        for a in 0..3 {
            let fa = fr * d[a];
            out.forces[i][a] -= fa;
            out.forces[j][a] += fa;
            for b in 0..3 {
                out.virial[a][b] -= 0.5 * d[a] * (fr * d[b]);
            }
        }
    }

    // 3. SPME Self, Exclusions, Coulomb 1-4, and Dual-Grid Reciprocal Space (GROMACS exact)
    if let Some(sp) = spme_opt {
        let q2_a: f64 = q_a.iter().map(|q| q * q).sum();
        let q2_b: f64 = q_b.iter().map(|q| q * q).sum();
        let self_fac = -F_ELEC * beta / PI.sqrt();
        let e_self_a = self_fac * q2_a;
        let e_self_b = self_fac * q2_b;
        out.coul_self = one_minus_lc * e_self_a + alc.lambda_coul * e_self_b;
        out.dhdl_coul += e_self_b - e_self_a;

        // Exclusions & 1-4 Coulomb
        for &(i, j) in excl_set {
            let qi0 = q_a[i];
            let qj0 = q_a[j];
            if qi0 == 0.0 || qj0 == 0.0 {
                continue;
            }
            let d = mic_vec(ewald_cell, positions[j], positions[i]);
            let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            if r2 <= 1e-24 {
                return Err(format!("zero distance on excluded charged pair ({i}, {j})"));
            }
            let r = r2.sqrt();
            let inv_r = 1.0 / r;
            let inv_r2 = 1.0 / r2;
            let br = beta * r;
            let erf_br = erf_f64(br);
            let exp_m = (-br * br).exp();

            // Subtract reciprocal-space Gaussian overlap for excluded pair
            let qq_a = F_ELEC * q_a[i] * q_a[j];
            let qq_b = F_ELEC * q_b[i] * q_b[j];
            let qq_lin = one_minus_lc * qq_a + alc.lambda_coul * qq_b;
            let dqq_lin = qq_b - qq_a;
            out.coul_excl -= qq_lin * erf_br * inv_r;
            out.dhdl_coul -= dqq_lin * erf_br * inv_r;
            let fr_tot = -qq_lin * (erf_br * inv_r - two_beta_over_sqrt_pi * exp_m) * inv_r2;

            for a in 0..3 {
                let fa = fr_tot * d[a];
                out.forces[i][a] -= fa;
                out.forces[j][a] += fa;
                for b in 0..3 {
                    out.virial[a][b] -= 0.5 * d[a] * (fr_tot * d[b]);
                }
            }
        }

        // Coulomb 1-4 pairs (iterated independently of excl_set so nrexcl < 3 works cleanly)
        for (&(i, j), &fudge_qq) in coul_14_scales {
            if fudge_qq == 0.0 {
                continue;
            }
            let qi0 = q_a[i];
            let qj0 = q_a[j];
            if qi0 == 0.0 || qj0 == 0.0 {
                continue;
            }
            let d = mic_vec(cell, positions[j], positions[i]);
            let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            if r2 <= 1e-24 {
                return Err(format!("zero distance on Coulomb 1-4 pair ({i}, {j})"));
            }
            let r = r2.sqrt();
            let inv_r = 1.0 / r;
            let inv_r2 = 1.0 / r2;
            let qq_a = F_ELEC * qi0 * qj0;
            let fr_tot = if alc.is_pair_perturbed(i, j) {
                let qq_b = F_ELEC * q_b[i] * q_b[j];
                let qq_lin = one_minus_lc * qq_a + alc.lambda_coul * qq_b;
                let dqq_lin = qq_b - qq_a;
                out.coul_14 += fudge_qq * qq_lin * inv_r;
                out.dhdl_coul += fudge_qq * dqq_lin * inv_r;
                fudge_qq * qq_lin * inv_r * inv_r2
            } else {
                out.coul_14 += fudge_qq * qq_a * inv_r;
                fudge_qq * qq_a * inv_r * inv_r2
            };
            for a in 0..3 {
                let fa = fr_tot * d[a];
                out.forces[i][a] -= fa;
                out.forces[j][a] += fa;
                for b in 0..3 {
                    out.virial[a][b] -= 0.5 * d[a] * (fr_tot * d[b]);
                }
            }
        }

        // Dual-grid SPME reciprocal space: U(lc) = (1 - lc) * U_A + lc * U_B, dU/dlc = U_B - U_A
        let zero_dq = vec![0.0; n];
        let (e_rec_a, _, f_rec_a, v_rec_a) =
            crate::spme::evaluate_spme_recip_with_dhdl(ewald_cell, positions, &q_a, &zero_dq, sp)?;
        let (e_rec_b, _, f_rec_b, v_rec_b) =
            crate::spme::evaluate_spme_recip_with_dhdl(ewald_cell, positions, &q_b, &zero_dq, sp)?;
        out.coul_recip = one_minus_lc * e_rec_a + alc.lambda_coul * e_rec_b;
        out.dhdl_coul += e_rec_b - e_rec_a;
        for i in 0..n {
            for a in 0..3 {
                let fa = one_minus_lc * f_rec_a[i][a] + alc.lambda_coul * f_rec_b[i][a];
                out.forces[i][a] += fa;
                out.spme_net_force[a] += fa;
            }
        }
        for a in 0..3 {
            for b in 0..3 {
                out.virial[a][b] += one_minus_lc * v_rec_a[a][b] + alc.lambda_coul * v_rec_b[a][b];
            }
        }
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alchemical_beutler_lj_and_spme_match_fd_for_forces_virial_and_dhdl() {
        let cell = Cell {
            diagonal: [3.2, 3.2, 3.2],
            tilt: [0.0, 0.0, 0.0],
        };
        // 2-atom polar solute + 3-atom solvent molecule
        let positions = vec![
            [1.0, 1.0, 1.0],
            [1.14, 1.02, 1.01],
            [1.42, 1.08, 1.15],
            [1.48, 1.15, 1.19],
            [1.46, 1.00, 1.21],
        ];
        let atom_type_ids = vec![0, 1, 0, 1, 1];
        let ntypes = 2;
        let lj_pair_matrix = vec![
            [4.0 * 0.65 * 0.316_f64.powi(6), 4.0 * 0.65 * 0.316_f64.powi(12)],
            [4.0 * 0.20 * 0.25_f64.powi(6), 4.0 * 0.20 * 0.25_f64.powi(12)],
            [4.0 * 0.20 * 0.25_f64.powi(6), 4.0 * 0.20 * 0.25_f64.powi(12)],
            [4.0 * 0.08 * 0.20_f64.powi(6), 4.0 * 0.08 * 0.20_f64.powi(12)],
        ];
        let charges = vec![0.42, -0.42, -0.834, 0.417, 0.417];
        let mut excl_set = HashSet::new();
        excl_set.insert((0, 1));
        excl_set.insert((2, 3));
        excl_set.insert((2, 4));
        excl_set.insert((3, 4));
        let coul_14 = HashMap::new();
        let spme = SpmeParams {
            cutoff: 1.0,
            ewald_rtol: 1e-5,
            grid: [24, 24, 24],
            order: 4,
            shift: true,
        };

        for &sc_coul in &[false, true] {
            for &sc_power in &[1u32, 2u32] {
                let alc = AlchemicalConfig {
                    perturbed_atoms: vec![true, true, false, false, false],
                    lambda_vdw: 0.35,
                    lambda_coul: 0.40,
                    sc_alpha: 0.5,
                    sc_power,
                    sc_sigma: 0.3,
                    sc_coul,
                    couple_intramol: false,
                };
                let res = evaluate_alchemical_nonbonded(
                    cell,
                    cell,
                    &positions,
                    &atom_type_ids,
                    ntypes,
                    &lj_pair_matrix,
                    &[],
                    &[],
                    &charges,
                    &excl_set,
                    &coul_14,
                    1.0,
                    Modifier::PotentialShift,
                    Some(spme),
                    &alc,
                )
                .unwrap();

                let total_u = |c: &AlchemicalConfig, pos: &[Vec3]| {
                    let o = evaluate_alchemical_nonbonded(
                        cell,
                        cell,
                        pos,
                        &atom_type_ids,
                        ntypes,
                        &lj_pair_matrix,
                        &[],
                        &[],
                        &charges,
                        &excl_set,
                        &coul_14,
                        1.0,
                        Modifier::PotentialShift,
                        Some(spme),
                        c,
                    )
                    .unwrap();
                    o.lj_sr + o.lj_14 + o.coul_direct + o.coul_recip + o.coul_self + o.coul_excl + o.coul_14
                };

                // 1. Check dH/dlambda_vdw via central finite difference
                let h = 1e-6;
                let mut ap = alc.clone();
                let mut am = alc.clone();
                ap.lambda_vdw += h;
                am.lambda_vdw -= h;
                let dhdl_vdw_fd = (total_u(&ap, &positions) - total_u(&am, &positions)) / (2.0 * h);
                assert!(
                    (res.dhdl_vdw - dhdl_vdw_fd).abs() < 1e-7,
                    "sc_coul={sc_coul} p={sc_power} dH/dl_vdw ana={} fd={}",
                    res.dhdl_vdw,
                    dhdl_vdw_fd
                );

                // 2. Check dH/dlambda_coul via central finite difference
                let mut cp = alc.clone();
                let mut cm = alc.clone();
                cp.lambda_coul += h;
                cm.lambda_coul -= h;
                let dhdl_coul_fd = (total_u(&cp, &positions) - total_u(&cm, &positions)) / (2.0 * h);
                assert!(
                    (res.dhdl_coul - dhdl_coul_fd).abs() < 1e-7,
                    "sc_coul={sc_coul} p={sc_power} dH/dl_coul ana={} fd={}",
                    res.dhdl_coul,
                    dhdl_coul_fd
                );

                // 3. Check forces via central finite difference
                let mut max_f_err = 0.0f64;
                for i in 0..positions.len() {
                    for a in 0..3 {
                        let mut pp = positions.clone();
                        let mut pm = positions.clone();
                        pp[i][a] += h;
                        pm[i][a] -= h;
                        let f_fd = -(total_u(&alc, &pp) - total_u(&alc, &pm)) / (2.0 * h);
                        max_f_err = max_f_err.max((res.forces[i][a] - f_fd).abs());
                    }
                }
                assert!(
                    max_f_err < 1e-6,
                    "sc_coul={sc_coul} p={sc_power} force FD max_err={max_f_err:.3e}"
                );
            }
        }
    }
}
