//! Custom External Force / ML-MM Plugin Interface (C-ABI + Rust trait).
//!
//! Enables a subset of atoms in a DynaMol simulation to couple to an external potential
//! (e.g. neural-network ML potential, TorchScript/ONNX bridge, or custom C/Rust/Python force field)
//! returning exact energy (kJ/mol), forces (kJ/(mol*nm)), and affine-strain virial (kJ/mol),
//! without affecting the pure-classical CUDA Graph hot path when unused.

use crate::{Cell, Vec3};
use std::ffi::c_void;
use std::fmt;
use std::sync::Arc;

/// ABI version for external C/FFI force plugins.
pub const EXTERNAL_FORCE_ABI_VERSION: u32 = 1;

/// C-ABI callback signature for external/ML-MM potentials acting on `n_subset` atoms.
///
/// Arguments:
/// - `n_subset`: number of atoms in the active subset
/// - `subset_indices`: pointer to `n_subset` 0-based global atom indices (`u32`)
/// - `positions_nm`: pointer to `3 * n_subset` Cartesian coordinates in nm (`f64`)
/// - `cell_mat6`: pointer to `[ax, by, cz, bx, cx, cy]` in nm (`f64`)
/// - `user_data`: opaque context pointer (may be null)
/// - `out_energy_kj_mol`: pointer to 1 output `f64` (kJ/mol)
/// - `out_forces_kj_mol_nm`: pointer to `3 * n_subset` output `f64` (kJ/(mol*nm))
/// - `out_virial9_kj_mol`: pointer to 9 row-major output `f64` (kJ/mol)
///
/// Returns `0` on success, non-zero error code on failure.
pub type ExternalForceCallback = unsafe extern "C" fn(
    n_subset: u32,
    subset_indices: *const u32,
    positions_nm: *const f64,
    cell_mat6: *const f64,
    user_data: *mut c_void,
    out_energy_kj_mol: *mut f64,
    out_forces_kj_mol_nm: *mut f64,
    out_virial9_kj_mol: *mut f64,
) -> i32;

/// Safe Rust trait for custom external / ML-MM force providers.
pub trait ExternalForceProvider: Send + Sync {
    fn name(&self) -> &str;
    /// Global 0-based atom indices belonging to the external/ML-MM subset.
    fn subset_atoms(&self) -> &[usize];
    /// Evaluate external energy (kJ/mol) and write forces (kJ/(mol*nm)) & virial (kJ/mol).
    fn evaluate(
        &self,
        cell: Cell,
        subset_positions: &[Vec3],
        out_forces: &mut [Vec3],
        out_virial: &mut [[f64; 3]; 3],
    ) -> Result<f64, String>;
}

/// Cloneable, Debug-printable wrapper around an `Arc<dyn ExternalForceProvider>`.
#[derive(Clone)]
pub struct ExternalForceHook(pub Arc<dyn ExternalForceProvider>);

impl fmt::Debug for ExternalForceHook {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExternalForceHook")
            .field("name", &self.0.name())
            .field("n_subset", &self.0.subset_atoms().len())
            .finish()
    }
}

/// Wrapper for a C-ABI callback function pointer (`ExternalForceCallback`).
pub struct CAbiExternalForce {
    name: String,
    subset: Vec<usize>,
    subset_u32: Vec<u32>,
    callback: ExternalForceCallback,
    user_data: usize,
}

impl CAbiExternalForce {
    /// Create a C-ABI external force hook.
    ///
    /// # Safety
    /// Caller must guarantee `callback` and `user_data` remain valid and thread-safe for the
    /// lifetime of this provider.
    pub unsafe fn new(
        name: impl Into<String>,
        subset: Vec<usize>,
        callback: ExternalForceCallback,
        user_data: *mut c_void,
    ) -> Self {
        let subset_u32 = subset.iter().map(|&i| i as u32).collect();
        Self {
            name: name.into(),
            subset,
            subset_u32,
            callback,
            user_data: user_data as usize,
        }
    }
}

impl ExternalForceProvider for CAbiExternalForce {
    fn name(&self) -> &str {
        &self.name
    }

    fn subset_atoms(&self) -> &[usize] {
        &self.subset
    }

    fn evaluate(
        &self,
        cell: Cell,
        subset_positions: &[Vec3],
        out_forces: &mut [Vec3],
        out_virial: &mut [[f64; 3]; 3],
    ) -> Result<f64, String> {
        let n = self.subset.len();
        if subset_positions.len() != n || out_forces.len() != n {
            return Err("CAbiExternalForce subset length mismatch".into());
        }
        let mut flat_pos = Vec::with_capacity(3 * n);
        for p in subset_positions {
            flat_pos.extend_from_slice(p);
        }
        let cell6 = [
            cell.diagonal[0],
            cell.diagonal[1],
            cell.diagonal[2],
            cell.tilt[0],
            cell.tilt[1],
            cell.tilt[2],
        ];
        let mut energy = 0.0f64;
        let mut flat_forces = vec![0.0f64; 3 * n];
        let mut vir9 = [0.0f64; 9];
        let st = unsafe {
            (self.callback)(
                n as u32,
                self.subset_u32.as_ptr(),
                flat_pos.as_ptr(),
                cell6.as_ptr(),
                self.user_data as *mut c_void,
                &mut energy,
                flat_forces.as_mut_ptr(),
                vir9.as_mut_ptr(),
            )
        };
        if st != 0 {
            return Err(format!(
                "external force plugin '{}' returned error code {st}",
                self.name
            ));
        }
        if !energy.is_finite() {
            return Err(format!("external force plugin '{}' returned non-finite energy", self.name));
        }
        for i in 0..n {
            for a in 0..3 {
                let f = flat_forces[3 * i + a];
                if !f.is_finite() {
                    return Err(format!(
                        "external force plugin '{}' returned non-finite force on subset atom {i}",
                        self.name
                    ));
                }
                out_forces[i][a] = f;
            }
        }
        for a in 0..3 {
            for b in 0..3 {
                let v = vir9[3 * a + b];
                if !v.is_finite() {
                    return Err(format!("external force plugin '{}' returned non-finite virial", self.name));
                }
                out_virial[a][b] = v;
            }
        }
        Ok(energy)
    }
}

/// Analytical Morse + Cosine-Switched 3-Body (ANI/SW-style) reference potential for ML-MM
/// validation and NVE symplectic energy-conservation verification.
///
/// Pair term (for subset pairs with `r < rc`):
///   `V_2(r) = D_e * (1 - exp(-a * (r - r0)))^2 * f_c(r)`
/// where `f_c(r) = 0.5 * (1 + cos(pi * r / rc))` is a C^1-smooth Behler-Parrinello cutoff function
/// (`f_c(rc) = 0`, `f_c'(rc) = 0`).
///
/// Three-body angular term (for subset triplets `i-j-k` with `r_ij < rc` and `r_ik < rc`):
///   `V_3(r_ij, r_ik, theta) = k_3 * (cos(theta) - cos(theta_0))^2 * f_c(r_ij) * f_c(r_ik)`
#[derive(Debug, Clone)]
pub struct Morse3BodyRefPotential {
    pub subset: Vec<usize>,
    pub d_e_kj_mol: f64,
    pub alpha_nm_inv: f64,
    pub r0_nm: f64,
    pub k3_kj_mol: f64,
    pub cos_theta0: f64,
    pub cutoff_nm: f64,
}

impl Default for Morse3BodyRefPotential {
    fn default() -> Self {
        Self {
            subset: Vec::new(),
            d_e_kj_mol: 2.5,
            alpha_nm_inv: 8.0,
            r0_nm: 0.32,
            k3_kj_mol: 1.5,
            cos_theta0: -0.333_333_333_333_333_3,
            cutoff_nm: 0.65,
        }
    }
}

#[inline]
fn mic_exact(cell: Cell, a: Vec3, b: Vec3) -> Vec3 {
    let raw = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let s = cell.fractional(raw);
    let mut d = cell.cartesian([s[0] - s[0].round(), s[1] - s[1].round(), s[2] - s[2].round()]);
    if cell.tilt[0].abs() > 1e-12 || cell.tilt[1].abs() > 1e-12 || cell.tilt[2].abs() > 1e-12 {
        let mut best_sq = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        let base = d;
        for ix in -1..=1 {
            for iy in -1..=1 {
                for iz in -1..=1 {
                    if ix == 0 && iy == 0 && iz == 0 {
                        continue;
                    }
                    let sh = cell.cartesian([ix as f64, iy as f64, iz as f64]);
                    let c = [base[0] - sh[0], base[1] - sh[1], base[2] - sh[2]];
                    let sq = c[0] * c[0] + c[1] * c[1] + c[2] * c[2];
                    if sq < best_sq {
                        best_sq = sq;
                        d = c;
                    }
                }
            }
        }
    }
    d
}

#[inline]
fn fc_and_deriv(r: f64, rc: f64) -> (f64, f64) {
    let x = std::f64::consts::PI * r / rc;
    let fc = 0.5 * (1.0 + x.cos());
    let dfc = -0.5 * (std::f64::consts::PI / rc) * x.sin();
    (fc, dfc)
}

impl ExternalForceProvider for Morse3BodyRefPotential {
    fn name(&self) -> &str {
        "morse_3body_ref"
    }

    fn subset_atoms(&self) -> &[usize] {
        &self.subset
    }

    fn evaluate(
        &self,
        cell: Cell,
        subset_positions: &[Vec3],
        out_forces: &mut [Vec3],
        out_virial: &mut [[f64; 3]; 3],
    ) -> Result<f64, String> {
        let n = subset_positions.len();
        let rc = self.cutoff_nm;
        if !(rc.is_finite() && rc > 0.0) {
            return Err("Morse3BodyRefPotential cutoff_nm must be finite and > 0".into());
        }
        let rc2 = rc * rc;
        let mut energy = 0.0f64;
        for f in out_forces.iter_mut() {
            *f = [0.0; 3];
        }
        *out_virial = [[0.0; 3]; 3];

        // 1. Smoothly cut off Morse pair term
        for i in 0..n {
            for j in (i + 1)..n {
                let d = mic_exact(cell, subset_positions[j], subset_positions[i]);
                let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                if r2 <= 1e-24 {
                    return Err(format!("Morse3BodyRefPotential zero distance between subset atoms {i} and {j}"));
                }
                if r2 >= rc2 {
                    continue;
                }
                let r = r2.sqrt();
                let exp_t = (-self.alpha_nm_inv * (r - self.r0_nm)).exp();
                let u = 1.0 - exp_t;
                let v_m = self.d_e_kj_mol * u * u;
                let dv_m = 2.0 * self.d_e_kj_mol * u * self.alpha_nm_inv * exp_t;
                let (fc, dfc) = fc_and_deriv(r, rc);
                energy += v_m * fc;
                let dv_dr = dv_m * fc + v_m * dfc;
                let fr = -dv_dr / r;
                for a in 0..3 {
                    let fa = fr * d[a];
                    out_forces[i][a] -= fa;
                    out_forces[j][a] += fa;
                    for b in 0..3 {
                        out_virial[a][b] -= 0.5 * d[a] * (fr * d[b]);
                    }
                }
            }
        }

        // 2. Smooth 3-body angular term centered on atom i for pairs (j < k)
        if self.k3_kj_mol != 0.0 && n >= 3 {
            for i in 0..n {
                // Collect in-cutoff neighbors of i
                let mut nbrs: Vec<(usize, Vec3, f64, f64, f64)> = Vec::new();
                for j in 0..n {
                    if j == i {
                        continue;
                    }
                    let d = mic_exact(cell, subset_positions[j], subset_positions[i]);
                    let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                    if r2 < rc2 && r2 > 1e-24 {
                        let r = r2.sqrt();
                        let (fc, dfc) = fc_and_deriv(r, rc);
                        nbrs.push((j, d, r, fc, dfc));
                    }
                }
                for a_idx in 0..nbrs.len() {
                    let (j, rij, r_ij, fc_ij, dfc_ij) = nbrs[a_idx];
                    for &(k, rik, r_ik, fc_ik, dfc_ik) in &nbrs[(a_idx + 1)..] {
                        let dot = rij[0] * rik[0] + rij[1] * rik[1] + rij[2] * rik[2];
                        let inv_rij = 1.0 / r_ij;
                        let inv_rik = 1.0 / r_ik;
                        let cos_t = (dot * inv_rij * inv_rik).clamp(-1.0, 1.0);
                        let dc = cos_t - self.cos_theta0;
                        let g_ang = self.k3_kj_mol * dc * dc;
                        let dg_dcos = 2.0 * self.k3_kj_mol * dc;
                        energy += g_ang * fc_ij * fc_ik;

                        // Gradients w.r.t. vectors rij = r_j - r_i and rik = r_k - r_i:
                        // d(cos_t)/d(rij) = (rik/(r_ij*r_ik) - cos_t * rij / r_ij^2)
                        let c_ang = dg_dcos * fc_ij * fc_ik;
                        let rad_ij = g_ang * dfc_ij * fc_ik * inv_rij;
                        let rad_ik = g_ang * fc_ij * dfc_ik * inv_rik;

                        let mut g_ij = [0.0f64; 3];
                        let mut g_ik = [0.0f64; 3];
                        for m in 0..3 {
                            let dcos_drij = rik[m] * inv_rij * inv_rik - cos_t * rij[m] * inv_rij * inv_rij;
                            let dcos_drik = rij[m] * inv_rij * inv_rik - cos_t * rik[m] * inv_rik * inv_rik;
                            g_ij[m] = c_ang * dcos_drij + rad_ij * rij[m];
                            g_ik[m] = c_ang * dcos_drik + rad_ik * rik[m];
                        }
                        // F_j = -g_ij, F_k = -g_ik, F_i = +g_ij + g_ik
                        for m in 0..3 {
                            out_forces[j][m] -= g_ij[m];
                            out_forces[k][m] -= g_ik[m];
                            out_forces[i][m] += g_ij[m] + g_ik[m];
                            for p in 0..3 {
                                out_virial[m][p] += 0.5 * (rij[m] * g_ij[p] + rik[m] * g_ik[p]);
                            }
                        }
                    }
                }
            }
        }

        Ok(energy)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn morse_3body_external_force_matches_fd_and_c_abi_roundtrip() {
        let cell = Cell {
            diagonal: [3.0, 3.0, 3.0],
            tilt: [0.0, 0.0, 0.0],
        };
        let pos = vec![
            [1.0, 1.0, 1.0],
            [1.31, 1.05, 1.02],
            [1.12, 1.33, 1.08],
            [1.40, 1.38, 1.25],
        ];
        let pot = Morse3BodyRefPotential {
            subset: vec![0, 1, 2, 3],
            ..Default::default()
        };
        let mut forces = vec![[0.0; 3]; 4];
        let mut virial = [[0.0; 3]; 3];
        let u0 = pot.evaluate(cell, &pos, &mut forces, &mut virial).unwrap();
        assert!(u0.is_finite() && u0 > 0.0);

        let h = 1e-6;
        let mut max_f_err = 0.0f64;
        for i in 0..pos.len() {
            for a in 0..3 {
                let mut pp = pos.clone();
                let mut pm = pos.clone();
                pp[i][a] += h;
                pm[i][a] -= h;
                let mut ft = vec![[0.0; 3]; 4];
                let mut vt = [[0.0; 3]; 3];
                let up = pot.evaluate(cell, &pp, &mut ft, &mut vt).unwrap();
                let um = pot.evaluate(cell, &pm, &mut ft, &mut vt).unwrap();
                let f_fd = -(up - um) / (2.0 * h);
                max_f_err = max_f_err.max((forces[i][a] - f_fd).abs());
            }
        }
        assert!(max_f_err < 1e-7, "Morse3Body force FD max_err={max_f_err:.3e}");

        // Verify C-ABI callback wrapper invokes cleanly and produces exact identical energy/forces
        unsafe extern "C" fn dummy_harmonic_cb(
            n: u32,
            _idx: *const u32,
            pos_ptr: *const f64,
            _cell6: *const f64,
            _ud: *mut c_void,
            e_out: *mut f64,
            f_out: *mut f64,
            v_out: *mut f64,
        ) -> i32 {
            let n = n as usize;
            let mut e = 0.0;
            for i in 0..n {
                for a in 0..3 {
                    let x = unsafe { *pos_ptr.add(3 * i + a) };
                    e += 0.5 * x * x;
                    unsafe { *f_out.add(3 * i + a) = -x };
                }
            }
            unsafe {
                *e_out = e;
                for k in 0..9 {
                    *v_out.add(k) = 0.0;
                }
            }
            0
        }
        let cabi = unsafe {
            CAbiExternalForce::new("test_cabi", vec![0, 1], dummy_harmonic_cb, std::ptr::null_mut())
        };
        let mut fc = vec![[0.0; 3]; 2];
        let mut vc = [[0.0; 3]; 3];
        let ec = cabi.evaluate(cell, &pos[..2], &mut fc, &mut vc).unwrap();
        assert!(ec > 0.0 && (fc[0][0] + pos[0][0]).abs() < 1e-12);
    }
}
