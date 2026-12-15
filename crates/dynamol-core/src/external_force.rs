//! Custom External Force / ML-MM Plugin Interface (C-ABI + Rust trait).
//!
//! Enables a subset of atoms in a DynaMol simulation to couple to an external potential
//! (e.g. neural-network ML potential, TorchScript/ONNX bridge, or custom C/Rust/Python force field)
//! returning exact energy (kJ/mol), forces (kJ/(mol*nm)), and affine-strain virial (kJ/mol),
//! without affecting the pure-classical CUDA Graph hot path when unused.

use crate::{Cell, Vec3};
use std::ffi::{CString, c_char, c_void};
use std::fmt;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

/// ABI version for external C/FFI force plugins and SHM v1.
pub const EXTERNAL_FORCE_ABI_VERSION: u32 = 1;
/// SHM ABI version 2: adds dynamic MM environment coordinates, charges, and reaction force writeback.
pub const EXTERNAL_FORCE_SHM_ABI_V2: u32 = 2;
/// SHM ABI version 3: adds long-range SPME potential `phi_MM` and electric field `E_MM` at subset atoms.
pub const EXTERNAL_FORCE_SHM_ABI_V3: u32 = 3;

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

    /// Optional dynamic MM environment cutoff in nm (SHM ABI v2).
    /// When `Some(rc)`, the MD engine gathers non-subset MM atoms within `rc` of any subset atom
    /// (or all non-subset atoms if `rc <= 0.0`), passes their positions and charges to
    /// `evaluate_with_env`, and writes back the returned environment reaction forces.
    fn env_cutoff_nm(&self) -> Option<f64> {
        None
    }

    /// Evaluate external energy, subset forces, dynamic MM environment reaction forces, and virial.
    #[allow(clippy::too_many_arguments)]
    fn evaluate_with_env(
        &self,
        cell: Cell,
        subset_positions: &[Vec3],
        env_indices: &[usize],
        env_positions: &[Vec3],
        env_charges: &[f64],
        out_forces: &mut [Vec3],
        out_env_forces: &mut [Vec3],
        out_virial: &mut [[f64; 3]; 3],
    ) -> Result<f64, String> {
        for f in out_env_forces.iter_mut() {
            *f = [0.0; 3];
        }
        let _ = (env_indices, env_positions, env_charges);
        self.evaluate(cell, subset_positions, out_forces, out_virial)
    }

    /// Whether this provider requests long-range SPME potential & electric field (SHM ABI v3).
    fn pme_enabled(&self) -> bool {
        false
    }

    /// Evaluate external energy/forces/virial with optional MM environment AND long-range SPME
    /// reciprocal potential `pme_phi` (kJ/(mol*e)) and electric field `pme_efield` (kJ/(mol*nm*e))
    /// at each subset atom position.
    #[allow(clippy::too_many_arguments)]
    fn evaluate_with_env_pme(
        &self,
        cell: Cell,
        subset_positions: &[Vec3],
        env_indices: &[usize],
        env_positions: &[Vec3],
        env_charges: &[f64],
        pme_phi: &[f64],
        pme_efield: &[Vec3],
        out_forces: &mut [Vec3],
        out_env_forces: &mut [Vec3],
        out_virial: &mut [[f64; 3]; 3],
    ) -> Result<f64, String> {
        let _ = (pme_phi, pme_efield);
        self.evaluate_with_env(
            cell,
            subset_positions,
            env_indices,
            env_positions,
            env_charges,
            out_forces,
            out_env_forces,
            out_virial,
        )
    }

    /// Optional ML subset point charges `q_ML` (in elementary charges `e`) populated during the
    /// latest evaluation for bidirectional reciprocal SPME back-reaction onto MM atoms.
    /// Returns `true` if `out_ml_charges` was filled with `subset_atoms().len()` finite values.
    fn pme_ml_charges(&self, out_ml_charges: &mut [f64]) -> bool {
        let _ = out_ml_charges;
        false
    }
}

/// Select non-subset MM environment atoms within `cutoff_nm` of any subset atom under exact
/// minimum-image convention (orthogonal or triclinic PBC). If `cutoff_nm <= 0.0`, selects all
/// non-subset atoms.
pub fn select_env_atoms(
    cell: Cell,
    all_positions: &[Vec3],
    subset: &[usize],
    all_charges: &[f64],
    cutoff_nm: f64,
) -> (Vec<usize>, Vec<Vec3>, Vec<f64>) {
    let n = all_positions.len();
    let mut is_sub = vec![false; n];
    let mut sub_pos = Vec::with_capacity(subset.len());
    for &idx in subset {
        if idx < n {
            is_sub[idx] = true;
            sub_pos.push(all_positions[idx]);
        }
    }
    let use_cut = cutoff_nm.is_finite() && cutoff_nm > 0.0;
    let rc2 = cutoff_nm * cutoff_nm;
    let mut env_idx = Vec::new();
    let mut env_pos = Vec::new();
    let mut env_q = Vec::new();
    for j in 0..n {
        if is_sub[j] {
            continue;
        }
        let pj = all_positions[j];
        let include = if !use_cut {
            true
        } else {
            let mut near = false;
            for &pi in &sub_pos {
                let d = mic_exact(cell, pj, pi);
                let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                if r2 < rc2 {
                    near = true;
                    break;
                }
            }
            near
        };
        if include {
            env_idx.push(j);
            env_pos.push(pj);
            env_q.push(all_charges.get(j).copied().unwrap_or(0.0));
        }
    }
    (env_idx, env_pos, env_q)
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

    #[test]
    fn dynamic_lib_c_abi_plugin_compiles_loads_evaluates_and_unloads() {
        let tmp = std::env::temp_dir().join(format!(
            "dynamol_ext_plugin_test_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&tmp);
        let src_path = tmp.join("mini_plugin.rs");
        let ext = if cfg!(windows) {
            "dll"
        } else if cfg!(target_os = "macos") {
            "dylib"
        } else {
            "so"
        };
        let lib_path = tmp.join(format!("mini_plugin.{ext}"));
        let src = r#"
#[unsafe(no_mangle)]
pub extern "C" fn dynamol_external_force_abi_version() -> u32 { 1 }

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dynamol_external_force_eval(
    n_subset: u32,
    _subset_indices: *const u32,
    positions_nm: *const f64,
    _cell_mat6: *const f64,
    _user_data: *mut core::ffi::c_void,
    out_energy_kj_mol: *mut f64,
    out_forces_kj_mol_nm: *mut f64,
    out_virial9_kj_mol: *mut f64,
) -> i32 {
    let n = n_subset as usize;
    let k = 10.0f64;
    let mut e = 0.0;
    for i in 0..n {
        for a in 0..3 {
            let x = unsafe { *positions_nm.add(3 * i + a) };
            e += 0.5 * k * x * x;
            unsafe { *out_forces_kj_mol_nm.add(3 * i + a) = -k * x; }
        }
    }
    unsafe {
        *out_energy_kj_mol = e;
        for m in 0..9 {
            *out_virial9_kj_mol.add(m) = 0.0;
        }
    }
    0
}
"#;
        std::fs::write(&src_path, src).unwrap();
        let status = std::process::Command::new("rustc")
            .args([
                "--edition=2024",
                "--crate-type",
                "cdylib",
                "-O",
                "-o",
                lib_path.to_str().unwrap(),
                src_path.to_str().unwrap(),
            ])
            .status()
            .expect("invoke rustc to build minimal test plugin");
        assert!(status.success(), "rustc failed to compile minimal cdylib plugin");

        {
            let prov = DynamicLibExternalForce::load(&lib_path, vec![0, 1], None)
                .expect("load dynamic C-ABI plugin");
            let cell = Cell {
                diagonal: [3.0, 3.0, 3.0],
                tilt: [0.0; 3],
            };
            let pos = vec![[0.5, -0.2, 0.1], [0.3, 0.4, -0.5]];
            let mut forces = vec![[0.0; 3]; 2];
            let mut virial = [[0.0; 3]; 3];
            let e = prov.evaluate(cell, &pos, &mut forces, &mut virial).unwrap();
            let expected_e: f64 = pos
                .iter()
                .flat_map(|p| p.iter())
                .map(|&x| 5.0 * x * x)
                .sum();
            assert!((e - expected_e).abs() < 1e-12, "e={e} vs {expected_e}");
            assert!((forces[0][0] + 5.0).abs() < 1e-12);
            assert!((forces[1][2] - 5.0).abs() < 1e-12);
        }
        // Library is unloaded on Drop; clean up temporary directory
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn onnx_config_parses_units_and_missing_model_fails_gracefully() {
        let cfg = OnnxForceConfig::from_json_str(
            r#"{"atomic_numbers":[8,1,1],"length_unit":"angstrom","energy_unit":"ev","env_cutoff_nm":1.1,"pme_enabled":true,"intra_op_threads":2}"#,
        )
        .unwrap();
        assert_eq!(cfg.atomic_numbers, vec![8, 1, 1]);
        assert_eq!(cfg.length_unit, "angstrom");
        assert_eq!(cfg.energy_unit, "ev");
        assert_eq!(cfg.env_cutoff_nm, Some(1.1));
        assert!(cfg.pme_enabled);
        assert_eq!(cfg.intra_op_threads, 2);
        let err = OnnxCAbiExternalForce::load(
            std::path::Path::new("nonexistent_mlip_model_v1_16.onnx"),
            vec![0, 1, 2],
            None,
        )
        .err()
        .expect("missing model must return Err");
        assert!(err.contains("does not exist"), "unexpected err: {err}");
    }
}

// ============================================================================
// Zero-dependency Runtime C-ABI Dynamic Library Loader (Windows / Unix)
// ============================================================================

#[cfg(windows)]
mod os_dl {
    use std::ffi::{CStr, OsStr, c_char, c_void};
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;

    unsafe extern "system" {
        fn LoadLibraryW(lpLibFileName: *const u16) -> *mut c_void;
        fn GetProcAddress(hModule: *mut c_void, lpProcName: *const c_char) -> *mut c_void;
        fn FreeLibrary(hLibModule: *mut c_void) -> i32;
        fn GetLastError() -> u32;
    }

    pub unsafe fn open(path: &Path) -> Result<*mut c_void, String> {
        let mut wide: Vec<u16> = OsStr::new(path).encode_wide().collect();
        wide.push(0);
        let h = unsafe { LoadLibraryW(wide.as_ptr()) };
        if h.is_null() {
            let err = unsafe { GetLastError() };
            return Err(format!(
                "LoadLibraryW('{}') failed with Win32 error {err}",
                path.display()
            ));
        }
        Ok(h)
    }

    pub unsafe fn symbol(handle: *mut c_void, name: &CStr) -> *mut c_void {
        unsafe { GetProcAddress(handle, name.as_ptr()) }
    }

    pub unsafe fn close(handle: *mut c_void) {
        if !handle.is_null() {
            unsafe {
                FreeLibrary(handle);
            }
        }
    }
}

#[cfg(unix)]
mod os_dl {
    use std::ffi::{CStr, CString, c_char, c_int, c_void};
    use std::os::unix::ffi::OsStrExt;
    use std::path::Path;

    const RTLD_NOW: c_int = 2;

    #[cfg_attr(target_os = "linux", link(name = "dl"))]
    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
        fn dlerror() -> *const c_char;
    }

    pub unsafe fn open(path: &Path) -> Result<*mut c_void, String> {
        let cpath = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| "dynamic library path contains interior NUL".to_string())?;
        let h = unsafe { dlopen(cpath.as_ptr(), RTLD_NOW) };
        if h.is_null() {
            let msg = unsafe {
                let p = dlerror();
                if p.is_null() {
                    "unknown dlopen error".to_string()
                } else {
                    CStr::from_ptr(p).to_string_lossy().into_owned()
                }
            };
            return Err(format!("dlopen('{}') failed: {msg}", path.display()));
        }
        Ok(h)
    }

    pub unsafe fn symbol(handle: *mut c_void, name: &CStr) -> *mut c_void {
        unsafe { dlsym(handle, name.as_ptr()) }
    }

    pub unsafe fn close(handle: *mut c_void) {
        if !handle.is_null() {
            unsafe {
                dlclose(handle);
            }
        }
    }
}

/// Runtime-loaded C-ABI dynamic library plugin (`.dll` on Windows, `.so`/`.dylib` on Unix).
///
/// Supports ABI v1, v2 (MM environment coupling), and v3 (long-range SPME + bidirectional `q_ML`).
///
/// Required exported C symbols:
/// - `u32 dynamol_external_force_abi_version(void)` (must return `1`, `2`, or `3`)
/// - `i32 dynamol_external_force_eval(u32 n_subset, const u32* idx, const f64* pos, const f64* cell6, void* ud, f64* e, f64* f, f64* v9)`
///
/// Optional exported C symbols:
/// - `void* dynamol_external_force_init(const char* config_utf8)`
/// - `void dynamol_external_force_destroy(void* user_data)`
/// - `i32 dynamol_external_force_env_cutoff_nm(void* ud, f64* out_cutoff_nm)` (returns 1 if env coupling active)
/// - `i32 dynamol_external_force_eval_env(u32 n_sub, const u32* sub_idx, const f64* sub_pos, const f64* cell6, u32 n_env, const u32* env_idx, const f64* env_pos, const f64* env_q, void* ud, f64* e, f64* f_sub, f64* f_env, f64* v9)`
/// - `i32 dynamol_external_force_eval_pme(u32 n_sub, const u32* sub_idx, const f64* sub_pos, const f64* cell6, u32 n_env, const u32* env_idx, const f64* env_pos, const f64* env_q, const f64* pme_phi, const f64* pme_efield, void* ud, f64* e, f64* f_sub, f64* f_env, f64* v9, f64* out_ml_q)`
pub type ExternalForceEnvCutoffFn =
    unsafe extern "C" fn(user_data: *mut c_void, out_cutoff_nm: *mut f64) -> i32;

pub type ExternalForceEvalEnvFn = unsafe extern "C" fn(
    n_subset: u32,
    subset_indices: *const u32,
    positions_nm: *const f64,
    cell_mat6: *const f64,
    n_env: u32,
    env_indices: *const u32,
    env_positions_nm: *const f64,
    env_charges: *const f64,
    user_data: *mut c_void,
    out_energy_kj_mol: *mut f64,
    out_forces_kj_mol_nm: *mut f64,
    out_env_forces_kj_mol_nm: *mut f64,
    out_virial9_kj_mol: *mut f64,
) -> i32;

pub type ExternalForceEvalPmeFn = unsafe extern "C" fn(
    n_subset: u32,
    subset_indices: *const u32,
    positions_nm: *const f64,
    cell_mat6: *const f64,
    n_env: u32,
    env_indices: *const u32,
    env_positions_nm: *const f64,
    env_charges: *const f64,
    pme_phi: *const f64,
    pme_efield: *const f64,
    user_data: *mut c_void,
    out_energy_kj_mol: *mut f64,
    out_forces_kj_mol_nm: *mut f64,
    out_env_forces_kj_mol_nm: *mut f64,
    out_virial9_kj_mol: *mut f64,
    out_ml_charges: *mut f64,
) -> i32;

pub struct DynamicLibExternalForce {
    name: String,
    abi_version: u32,
    subset: Vec<usize>,
    subset_u32: Vec<u32>,
    lib_handle: usize,
    eval_fn: ExternalForceCallback,
    eval_env_fn: Option<ExternalForceEvalEnvFn>,
    eval_pme_fn: Option<ExternalForceEvalPmeFn>,
    env_cutoff: Option<f64>,
    destroy_fn: Option<unsafe extern "C" fn(*mut c_void)>,
    user_data: usize,
    last_ml_charges: Mutex<(bool, Vec<f64>)>,
    call_lock: Mutex<()>,
}

impl DynamicLibExternalForce {
    pub fn abi_version(&self) -> u32 {
        self.abi_version
    }

    pub fn load(path: &Path, subset: Vec<usize>, config_utf8: Option<&str>) -> Result<Self, String> {
        if subset.is_empty() {
            return Err("DynamicLibExternalForce requires non-empty subset".into());
        }
        let handle = unsafe { os_dl::open(path)? };

        let sym_abi = CString::new("dynamol_external_force_abi_version").unwrap();
        let p_abi = unsafe { os_dl::symbol(handle, &sym_abi) };
        if p_abi.is_null() {
            unsafe { os_dl::close(handle) };
            return Err(format!(
                "plugin '{}' missing required symbol `dynamol_external_force_abi_version`",
                path.display()
            ));
        }
        let abi_fn: unsafe extern "C" fn() -> u32 = unsafe { std::mem::transmute(p_abi) };
        let abi_ver = unsafe { abi_fn() };
        if !(EXTERNAL_FORCE_ABI_VERSION..=EXTERNAL_FORCE_SHM_ABI_V3).contains(&abi_ver) {
            unsafe { os_dl::close(handle) };
            return Err(format!(
                "plugin '{}' ABI version mismatch: got {abi_ver}, expected 1..={EXTERNAL_FORCE_SHM_ABI_V3}",
                path.display()
            ));
        }

        let sym_eval = CString::new("dynamol_external_force_eval").unwrap();
        let p_eval = unsafe { os_dl::symbol(handle, &sym_eval) };
        if p_eval.is_null() {
            unsafe { os_dl::close(handle) };
            return Err(format!(
                "plugin '{}' missing required symbol `dynamol_external_force_eval`",
                path.display()
            ));
        }
        let eval_fn: ExternalForceCallback = unsafe { std::mem::transmute(p_eval) };

        let sym_init = CString::new("dynamol_external_force_init").unwrap();
        let p_init = unsafe { os_dl::symbol(handle, &sym_init) };
        let user_data = if !p_init.is_null() {
            let init_fn: unsafe extern "C" fn(*const c_char) -> *mut c_void =
                unsafe { std::mem::transmute(p_init) };
            let c_cfg = match config_utf8 {
                Some(s) => Some(CString::new(s).map_err(|_| {
                    unsafe { os_dl::close(handle) };
                    "external-force-config contains interior NUL byte".to_string()
                })?),
                None => None,
            };
            let ptr = c_cfg.as_ref().map_or(std::ptr::null(), |c| c.as_ptr());
            unsafe { init_fn(ptr) as usize }
        } else {
            0usize
        };

        let sym_destroy = CString::new("dynamol_external_force_destroy").unwrap();
        let p_destroy = unsafe { os_dl::symbol(handle, &sym_destroy) };
        let destroy_fn: Option<unsafe extern "C" fn(*mut c_void)> = if !p_destroy.is_null() {
            Some(unsafe {
                std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut c_void)>(p_destroy)
            })
        } else {
            None
        };

        let eval_env_fn = if abi_ver >= EXTERNAL_FORCE_SHM_ABI_V2 {
            let sym = CString::new("dynamol_external_force_eval_env").unwrap();
            let p = unsafe { os_dl::symbol(handle, &sym) };
            if p.is_null() {
                None
            } else {
                Some(unsafe { std::mem::transmute::<*mut c_void, ExternalForceEvalEnvFn>(p) })
            }
        } else {
            None
        };
        let eval_pme_fn = if abi_ver >= EXTERNAL_FORCE_SHM_ABI_V3 {
            let sym = CString::new("dynamol_external_force_eval_pme").unwrap();
            let p = unsafe { os_dl::symbol(handle, &sym) };
            if p.is_null() {
                None
            } else {
                Some(unsafe { std::mem::transmute::<*mut c_void, ExternalForceEvalPmeFn>(p) })
            }
        } else {
            None
        };
        let env_cutoff = if abi_ver >= EXTERNAL_FORCE_SHM_ABI_V2 {
            let sym = CString::new("dynamol_external_force_env_cutoff_nm").unwrap();
            let p = unsafe { os_dl::symbol(handle, &sym) };
            if !p.is_null() {
                let f: ExternalForceEnvCutoffFn = unsafe { std::mem::transmute(p) };
                let mut rc = 0.0f64;
                if unsafe { f(user_data as *mut c_void, &mut rc) } != 0 {
                    Some(rc)
                } else {
                    None
                }
            } else if eval_env_fn.is_some() || eval_pme_fn.is_some() {
                Some(1.2)
            } else {
                None
            }
        } else {
            None
        };

        let subset_u32 = subset.iter().map(|&i| i as u32).collect();
        let n = subset.len();
        Ok(Self {
            name: path
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "external_lib".into()),
            abi_version: abi_ver,
            subset,
            subset_u32,
            lib_handle: handle as usize,
            eval_fn,
            eval_env_fn,
            eval_pme_fn,
            env_cutoff,
            destroy_fn,
            user_data,
            last_ml_charges: Mutex::new((false, vec![0.0; n])),
            call_lock: Mutex::new(()),
        })
    }

    fn copy_outputs(
        name: &str,
        energy: f64,
        flat_forces: &[f64],
        vir9: &[f64; 9],
        out_forces: &mut [Vec3],
        out_virial: &mut [[f64; 3]; 3],
    ) -> Result<f64, String> {
        if !energy.is_finite() {
            return Err(format!("dynamic plugin '{name}' returned non-finite energy"));
        }
        for (i, dst) in out_forces.iter_mut().enumerate() {
            for a in 0..3 {
                let f = flat_forces[3 * i + a];
                if !f.is_finite() {
                    return Err(format!(
                        "dynamic plugin '{name}' returned non-finite force on subset atom {i}"
                    ));
                }
                dst[a] = f;
            }
        }
        for a in 0..3 {
            for b in 0..3 {
                let v = vir9[3 * a + b];
                if !v.is_finite() {
                    return Err(format!("dynamic plugin '{name}' returned non-finite virial"));
                }
                out_virial[a][b] = v;
            }
        }
        Ok(energy)
    }
}



impl Drop for DynamicLibExternalForce {
    fn drop(&mut self) {
        if let Some(df) = self.destroy_fn
            && self.user_data != 0
        {
            unsafe { df(self.user_data as *mut c_void) };
        }
        unsafe { os_dl::close(self.lib_handle as *mut c_void) };
    }
}

impl ExternalForceProvider for DynamicLibExternalForce {
    fn name(&self) -> &str {
        &self.name
    }

    fn subset_atoms(&self) -> &[usize] {
        &self.subset
    }

    fn env_cutoff_nm(&self) -> Option<f64> {
        self.env_cutoff
    }

    fn pme_enabled(&self) -> bool {
        self.eval_pme_fn.is_some()
    }

    fn pme_ml_charges(&self, out_ml_charges: &mut [f64]) -> bool {
        if let Ok(guard) = self.last_ml_charges.lock()
            && guard.0
            && out_ml_charges.len() == guard.1.len()
        {
            out_ml_charges.copy_from_slice(&guard.1);
            return true;
        }
        false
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
            return Err("DynamicLibExternalForce subset length mismatch".into());
        }
        if let Ok(mut mlq) = self.last_ml_charges.lock() {
            mlq.0 = false;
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
        let _guard = self.call_lock.lock().map_err(|_| "DynamicLibExternalForce mutex poisoned")?;
        let st = unsafe {
            (self.eval_fn)(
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
                "dynamic plugin '{}' returned error code {st}",
                self.name
            ));
        }
        Self::copy_outputs(&self.name, energy, &flat_forces, &vir9, out_forces, out_virial)
    }

    fn evaluate_with_env(
        &self,
        cell: Cell,
        subset_positions: &[Vec3],
        env_indices: &[usize],
        env_positions: &[Vec3],
        env_charges: &[f64],
        out_forces: &mut [Vec3],
        out_env_forces: &mut [Vec3],
        out_virial: &mut [[f64; 3]; 3],
    ) -> Result<f64, String> {
        let Some(eval_env_fn) = self.eval_env_fn else {
            for f in out_env_forces.iter_mut() {
                *f = [0.0; 3];
            }
            return self.evaluate(cell, subset_positions, out_forces, out_virial);
        };
        let n = self.subset.len();
        let n_env = env_indices.len();
        if subset_positions.len() != n || out_forces.len() != n {
            return Err("DynamicLibExternalForce subset length mismatch".into());
        }
        if env_positions.len() != n_env || env_charges.len() != n_env || out_env_forces.len() != n_env {
            return Err("DynamicLibExternalForce env length mismatch".into());
        }
        if let Ok(mut mlq) = self.last_ml_charges.lock() {
            mlq.0 = false;
        }
        let mut flat_pos = Vec::with_capacity(3 * n);
        for p in subset_positions {
            flat_pos.extend_from_slice(p);
        }
        let env_u32: Vec<u32> = env_indices.iter().map(|&i| i as u32).collect();
        let mut flat_env_pos = Vec::with_capacity(3 * n_env);
        for p in env_positions {
            flat_env_pos.extend_from_slice(p);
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
        let mut flat_env_forces = vec![0.0f64; 3 * n_env];
        let mut vir9 = [0.0f64; 9];
        let _guard = self.call_lock.lock().map_err(|_| "DynamicLibExternalForce mutex poisoned")?;
        let st = unsafe {
            eval_env_fn(
                n as u32,
                self.subset_u32.as_ptr(),
                flat_pos.as_ptr(),
                cell6.as_ptr(),
                n_env as u32,
                env_u32.as_ptr(),
                flat_env_pos.as_ptr(),
                env_charges.as_ptr(),
                self.user_data as *mut c_void,
                &mut energy,
                flat_forces.as_mut_ptr(),
                flat_env_forces.as_mut_ptr(),
                vir9.as_mut_ptr(),
            )
        };
        if st != 0 {
            return Err(format!("dynamic plugin '{}' eval_env returned {st}", self.name));
        }
        for (i, dst) in out_env_forces.iter_mut().enumerate() {
            for a in 0..3 {
                let f = flat_env_forces[3 * i + a];
                if !f.is_finite() {
                    return Err(format!("dynamic plugin '{}' non-finite env force {i}", self.name));
                }
                dst[a] = f;
            }
        }
        Self::copy_outputs(&self.name, energy, &flat_forces, &vir9, out_forces, out_virial)
    }

    fn evaluate_with_env_pme(
        &self,
        cell: Cell,
        subset_positions: &[Vec3],
        env_indices: &[usize],
        env_positions: &[Vec3],
        env_charges: &[f64],
        pme_phi: &[f64],
        pme_efield: &[Vec3],
        out_forces: &mut [Vec3],
        out_env_forces: &mut [Vec3],
        out_virial: &mut [[f64; 3]; 3],
    ) -> Result<f64, String> {
        let Some(eval_pme_fn) = self.eval_pme_fn else {
            return self.evaluate_with_env(
                cell,
                subset_positions,
                env_indices,
                env_positions,
                env_charges,
                out_forces,
                out_env_forces,
                out_virial,
            );
        };
        let n = self.subset.len();
        let n_env = env_indices.len();
        if subset_positions.len() != n
            || out_forces.len() != n
            || pme_phi.len() != n
            || pme_efield.len() != n
        {
            return Err("DynamicLibExternalForce PME subset length mismatch".into());
        }
        if env_positions.len() != n_env || env_charges.len() != n_env || out_env_forces.len() != n_env {
            return Err("DynamicLibExternalForce PME env length mismatch".into());
        }
        let mut flat_pos = Vec::with_capacity(3 * n);
        for p in subset_positions {
            flat_pos.extend_from_slice(p);
        }
        let env_u32: Vec<u32> = env_indices.iter().map(|&i| i as u32).collect();
        let mut flat_env_pos = Vec::with_capacity(3 * n_env);
        for p in env_positions {
            flat_env_pos.extend_from_slice(p);
        }
        let mut flat_ef = Vec::with_capacity(3 * n);
        for ef in pme_efield {
            flat_ef.extend_from_slice(ef);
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
        let mut flat_env_forces = vec![0.0f64; 3 * n_env];
        let mut vir9 = [0.0f64; 9];
        let mut ml_q = vec![f64::NAN; n];
        let _guard = self.call_lock.lock().map_err(|_| "DynamicLibExternalForce mutex poisoned")?;
        let st = unsafe {
            eval_pme_fn(
                n as u32,
                self.subset_u32.as_ptr(),
                flat_pos.as_ptr(),
                cell6.as_ptr(),
                n_env as u32,
                env_u32.as_ptr(),
                flat_env_pos.as_ptr(),
                env_charges.as_ptr(),
                pme_phi.as_ptr(),
                flat_ef.as_ptr(),
                self.user_data as *mut c_void,
                &mut energy,
                flat_forces.as_mut_ptr(),
                flat_env_forces.as_mut_ptr(),
                vir9.as_mut_ptr(),
                ml_q.as_mut_ptr(),
            )
        };
        if st != 0 {
            return Err(format!("dynamic plugin '{}' eval_pme returned {st}", self.name));
        }
        if let Ok(mut guard) = self.last_ml_charges.lock() {
            if ml_q.iter().all(|q| q.is_finite()) {
                guard.0 = true;
                guard.1.copy_from_slice(&ml_q);
            } else {
                guard.0 = false;
            }
        }
        for (i, dst) in out_env_forces.iter_mut().enumerate() {
            for a in 0..3 {
                let f = flat_env_forces[3 * i + a];
                if !f.is_finite() {
                    return Err(format!("dynamic plugin '{}' non-finite env force {i}", self.name));
                }
                dst[a] = f;
            }
        }
        Self::copy_outputs(&self.name, energy, &flat_forces, &vir9, out_forces, out_virial)
    }
}

// ============================================================================
// In-Process ONNX Runtime C-API Force Bridge (Zero Hardcoded Paths)
// ============================================================================

#[derive(Clone, Debug)]
pub struct OnnxForceConfig {
    pub atomic_numbers: Vec<i64>,
    pub length_unit: String,
    pub energy_unit: String,
    pub env_cutoff_nm: Option<f64>,
    pub pme_enabled: bool,
    pub ort_lib: Option<String>,
    pub intra_op_threads: i32,
}

impl Default for OnnxForceConfig {
    fn default() -> Self {
        Self {
            atomic_numbers: Vec::new(),
            length_unit: "nm".to_string(),
            energy_unit: "kj_mol".to_string(),
            env_cutoff_nm: None,
            pme_enabled: false,
            ort_lib: None,
            intra_op_threads: 1,
        }
    }
}

impl OnnxForceConfig {
    pub fn from_json_str(raw: &str) -> Result<Self, String> {
        let mut cfg = Self::default();
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Ok(cfg);
        }
        fn extract_str(src: &str, key: &str) -> Option<String> {
            let pat = format!("\"{key}\"");
            let pos = src.find(&pat)?;
            let after_colon = src[pos + pat.len()..].split_once(':')?.1.trim_start();
            let rest = after_colon.strip_prefix('"')?;
            let mut out = String::new();
            let mut chars = rest.chars();
            while let Some(c) = chars.next() {
                if c == '"' {
                    return Some(out);
                } else if c == '\\' {
                    match chars.next()? {
                        '"' => out.push('"'),
                        '\\' => out.push('\\'),
                        '/' => out.push('/'),
                        'b' => out.push('\x08'),
                        'f' => out.push('\x0c'),
                        'n' => out.push('\n'),
                        'r' => out.push('\r'),
                        't' => out.push('\t'),
                        other => {
                            out.push('\\');
                            out.push(other);
                        }
                    }
                } else {
                    out.push(c);
                }
            }
            None
        }
        fn extract_bool(src: &str, key: &str) -> Option<bool> {
            let pat = format!("\"{key}\"");
            let pos = src.find(&pat)?;
            let after_colon = src[pos + pat.len()..].split_once(':')?.1.trim_start();
            if after_colon.starts_with("true") {
                Some(true)
            } else if after_colon.starts_with("false") {
                Some(false)
            } else {
                None
            }
        }
        fn extract_num(src: &str, key: &str) -> Option<f64> {
            let pat = format!("\"{key}\"");
            let pos = src.find(&pat)?;
            let after_colon = src[pos + pat.len()..].split_once(':')?.1.trim_start();
            let end = after_colon
                .find(|c: char| !c.is_ascii_digit() && c != '.' && c != '-' && c != '+' && c != 'e' && c != 'E')
                .unwrap_or(after_colon.len());
            if end == 0 {
                return None;
            }
            after_colon[..end].parse::<f64>().ok()
        }
        if let Some(s) = extract_str(trimmed, "length_unit") {
            cfg.length_unit = s.to_ascii_lowercase();
        }
        if let Some(s) = extract_str(trimmed, "energy_unit") {
            cfg.energy_unit = s.to_ascii_lowercase();
        }
        if let Some(s) = extract_str(trimmed, "ort_lib") {
            cfg.ort_lib = Some(s);
        }
        if let Some(v) = extract_num(trimmed, "env_cutoff_nm") {
            cfg.env_cutoff_nm = Some(v);
        }
        if let Some(b) = extract_bool(trimmed, "pme_enabled") {
            cfg.pme_enabled = b;
        }
        if let Some(t) = extract_num(trimmed, "intra_op_threads") {
            cfg.intra_op_threads = (t.round() as i32).max(1);
        }
        if let Some(pos) = trimmed.find("\"atomic_numbers\"")
            && let Some(lb) = trimmed[pos..].find('[')
            && let Some(rb) = trimmed[pos + lb + 1..].find(']')
        {
            let slice = &trimmed[pos + lb + 1..pos + lb + 1 + rb];
            for tok in slice.split(',') {
                let ts = tok.trim();
                if !ts.is_empty() {
                    let z = ts
                        .parse::<i64>()
                        .map_err(|_| format!("invalid atomic number '{ts}' in ONNX config"))?;
                    cfg.atomic_numbers.push(z);
                }
            }
        }
        Ok(cfg)
    }
}

/// Locate the ONNX Runtime C shared library using explicit override, environment variables
/// (`DYNAMOL_ONNXRUNTIME_LIB`, `ORT_DYLIB_PATH`, `CONDA_PREFIX`, `VIRTUAL_ENV`, `PATH`), or OS
/// loader search order without any hardcoded machine paths.
pub fn find_onnxruntime_library(explicit: Option<&Path>) -> Option<std::path::PathBuf> {
    #[cfg(windows)]
    const LIB_NAME: &str = "onnxruntime.dll";
    #[cfg(target_os = "macos")]
    const LIB_NAME: &str = "libonnxruntime.dylib";
    #[cfg(all(unix, not(target_os = "macos")))]
    const LIB_NAME: &str = "libonnxruntime.so";

    let mut candidates: Vec<std::path::PathBuf> = Vec::new();
    if let Some(p) = explicit {
        if p.is_file() {
            return Some(p.to_path_buf());
        }
        if p.is_dir() {
            candidates.push(p.join(LIB_NAME));
        }
    }
    for var in ["DYNAMOL_ONNXRUNTIME_LIB", "ORT_DYLIB_PATH"] {
        if let Ok(val) = std::env::var(var) {
            let p = std::path::PathBuf::from(val);
            if p.is_file() {
                return Some(p);
            }
            if p.is_dir() {
                candidates.push(p.join(LIB_NAME));
            }
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        candidates.push(dir.join(LIB_NAME));
    }
    for env_prefix in ["VIRTUAL_ENV", "CONDA_PREFIX"] {
        if let Ok(prefix) = std::env::var(env_prefix) {
            let base = std::path::PathBuf::from(prefix);
            candidates.push(base.join("Lib").join("site-packages").join("onnxruntime").join("capi").join(LIB_NAME));
            candidates.push(base.join("Library").join("bin").join(LIB_NAME));
            candidates.push(base.join("lib").join(LIB_NAME));
        }
    }
    if let Ok(path_var) = std::env::var("PATH") {
        for entry in std::env::split_paths(&path_var) {
            candidates.push(entry.join(LIB_NAME));
            candidates.push(entry.join("Lib").join("site-packages").join("onnxruntime").join("capi").join(LIB_NAME));
        }
    }
    for c in candidates {
        if c.is_file() {
            return Some(c);
        }
    }
    let bare = std::path::PathBuf::from(LIB_NAME);
    if unsafe { os_dl::open(&bare) }
        .map(|h| unsafe { os_dl::close(h) })
        .is_ok()
    {
        return Some(bare);
    }
    None
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum OrtElemKind {
    Float32,
    Float64,
    Int32,
    Int64,
}

impl OrtElemKind {
    fn from_ort_code(code: i32) -> Result<Self, String> {
        match code {
            1 => Ok(Self::Float32),
            11 => Ok(Self::Float64),
            6 => Ok(Self::Int32),
            7 => Ok(Self::Int64),
            other => Err(format!("unsupported ONNX tensor element type {other}")),
        }
    }
    fn ort_code(self) -> i32 {
        match self {
            Self::Float32 => 1,
            Self::Float64 => 11,
            Self::Int32 => 6,
            Self::Int64 => 7,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum OnnxInputRole {
    Positions,
    AtomicNumbers,
    Cell,
    EnvPositions,
    EnvCharges,
    PmePhi,
    PmeEfield,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum OnnxOutputRole {
    Energy,
    Forces,
    Virial,
    EnvForces,
    MlCharges,
}

#[derive(Clone, Debug)]
struct OnnxIoSlot<R: Copy> {
    cname: CString,
    role: R,
    elem: OrtElemKind,
    rank: usize,
}

/// In-process ONNX Runtime C-ABI ExternalForceProvider.
///
/// Loads `onnxruntime` dynamically at runtime (via `ORT_DYLIB_PATH`, `DYNAMOL_ONNXRUNTIME_LIB`,
/// `CONDA_PREFIX`/`VIRTUAL_ENV`, `PATH`, or standard dynamic linker search) with zero compile-time
/// or machine-hardcoded dependency, eliminating Python IPC overhead on every MD step.
pub struct OnnxCAbiExternalForce {
    name: String,
    subset: Vec<usize>,
    atomic_numbers: Vec<i64>,
    len_scale_model_per_nm: f64,
    energy_scale_kj_per_model: f64,
    force_scale_kj_nm_per_model: f64,
    env_cutoff: Option<f64>,
    pme_enabled: bool,
    lib_handle: usize,
    api_base: *const *const c_void,
    ort_env: usize,
    ort_session: usize,
    ort_mem_info: usize,
    inputs: Vec<OnnxIoSlot<OnnxInputRole>>,
    outputs: Vec<OnnxIoSlot<OnnxOutputRole>>,
    last_ml_charges: Mutex<(bool, Vec<f64>)>,
    call_lock: Mutex<()>,
}

unsafe impl Send for OnnxCAbiExternalForce {}
unsafe impl Sync for OnnxCAbiExternalForce {}

impl OnnxCAbiExternalForce {
    const ORT_API_VERSION: u32 = 14;

    #[inline]
    unsafe fn fn_ptr<T: Copy>(&self, idx: usize) -> T {
        let ptr = unsafe { *self.api_base.add(idx) };
        unsafe { std::mem::transmute_copy(&ptr) }
    }

    unsafe fn check_status_raw(api: *const *const c_void, status: *mut c_void) -> Result<(), String> {
        if status.is_null() {
            return Ok(());
        }
        let get_msg: unsafe extern "C" fn(*const c_void) -> *const c_char =
            unsafe { std::mem::transmute_copy(&*api.add(2)) };
        let rel_status: unsafe extern "C" fn(*mut c_void) =
            unsafe { std::mem::transmute_copy(&*api.add(93)) };
        let msg_ptr = unsafe { get_msg(status) };
        let msg = if msg_ptr.is_null() {
            "unknown ONNX Runtime error".to_string()
        } else {
            unsafe { std::ffi::CStr::from_ptr(msg_ptr) }
                .to_string_lossy()
                .into_owned()
        };
        unsafe { rel_status(status) };
        Err(msg)
    }

    pub fn load(
        model_path: &Path,
        subset: Vec<usize>,
        config_utf8: Option<&str>,
    ) -> Result<Self, String> {
        if subset.is_empty() {
            return Err("OnnxCAbiExternalForce requires non-empty subset".into());
        }
        if !model_path.is_file() {
            return Err(format!("ONNX model file '{}' does not exist", model_path.display()));
        }
        let cfg = match config_utf8 {
            Some(raw) => {
                let maybe_path = Path::new(raw.trim());
                if maybe_path.is_file() {
                    let file_txt = std::fs::read_to_string(maybe_path)
                        .map_err(|e| format!("failed to read ONNX config '{}': {e}", maybe_path.display()))?;
                    OnnxForceConfig::from_json_str(&file_txt)?
                } else {
                    OnnxForceConfig::from_json_str(raw)?
                }
            }
            None => OnnxForceConfig::default(),
        };
        let explicit_lib = cfg.ort_lib.as_deref().map(Path::new);
        let ort_lib_path = find_onnxruntime_library(explicit_lib).ok_or_else(|| {
            "onnxruntime shared library not found; set ORT_DYLIB_PATH or DYNAMOL_ONNXRUNTIME_LIB, or ensure onnxruntime is on PATH"
                .to_string()
        })?;
        let handle = unsafe { os_dl::open(&ort_lib_path)? };

        let cleanup_lib = || unsafe { os_dl::close(handle) };
        let sym_base = CString::new("OrtGetApiBase").unwrap();
        let p_base = unsafe { os_dl::symbol(handle, &sym_base) };
        if p_base.is_null() {
            cleanup_lib();
            return Err(format!(
                "library '{}' does not export OrtGetApiBase",
                ort_lib_path.display()
            ));
        }

        #[repr(C)]
        struct OrtApiBaseRaw {
            get_api: unsafe extern "C" fn(u32) -> *const *const c_void,
            _get_ver: unsafe extern "C" fn() -> *const c_char,
        }
        let get_base: unsafe extern "C" fn() -> *const OrtApiBaseRaw =
            unsafe { std::mem::transmute(p_base) };
        let base_ptr = unsafe { get_base() };
        if base_ptr.is_null() {
            cleanup_lib();
            return Err("OrtGetApiBase returned NULL".into());
        }
        let api = unsafe { ((*base_ptr).get_api)(Self::ORT_API_VERSION) };
        if api.is_null() {
            cleanup_lib();
            return Err(format!(
                "OrtApi v{} unavailable in '{}'",
                Self::ORT_API_VERSION,
                ort_lib_path.display()
            ));
        }

        let create_env: unsafe extern "C" fn(i32, *const c_char, *mut *mut c_void) -> *mut c_void =
            unsafe { std::mem::transmute_copy(&*api.add(3)) };
        let create_sess: unsafe extern "C" fn(*mut c_void, *const c_void, *const c_void, *mut *mut c_void) -> *mut c_void =
            unsafe { std::mem::transmute_copy(&*api.add(7)) };
        let create_opts: unsafe extern "C" fn(*mut *mut c_void) -> *mut c_void =
            unsafe { std::mem::transmute_copy(&*api.add(10)) };
        let set_opt_level: unsafe extern "C" fn(*mut c_void, i32) -> *mut c_void =
            unsafe { std::mem::transmute_copy(&*api.add(23)) };
        let set_threads: unsafe extern "C" fn(*mut c_void, i32) -> *mut c_void =
            unsafe { std::mem::transmute_copy(&*api.add(24)) };
        let sess_in_cnt: unsafe extern "C" fn(*const c_void, *mut usize) -> *mut c_void =
            unsafe { std::mem::transmute_copy(&*api.add(30)) };
        let sess_out_cnt: unsafe extern "C" fn(*const c_void, *mut usize) -> *mut c_void =
            unsafe { std::mem::transmute_copy(&*api.add(31)) };
        let sess_in_type: unsafe extern "C" fn(*const c_void, usize, *mut *mut c_void) -> *mut c_void =
            unsafe { std::mem::transmute_copy(&*api.add(33)) };
        let sess_out_type: unsafe extern "C" fn(*const c_void, usize, *mut *mut c_void) -> *mut c_void =
            unsafe { std::mem::transmute_copy(&*api.add(34)) };
        let sess_in_name: unsafe extern "C" fn(*const c_void, usize, *mut c_void, *mut *mut c_char) -> *mut c_void =
            unsafe { std::mem::transmute_copy(&*api.add(36)) };
        let sess_out_name: unsafe extern "C" fn(*const c_void, usize, *mut c_void, *mut *mut c_char) -> *mut c_void =
            unsafe { std::mem::transmute_copy(&*api.add(37)) };
        let cast_tensor_info: unsafe extern "C" fn(*const c_void, *mut *const c_void) -> *mut c_void =
            unsafe { std::mem::transmute_copy(&*api.add(55)) };
        let get_elem_type: unsafe extern "C" fn(*const c_void, *mut i32) -> *mut c_void =
            unsafe { std::mem::transmute_copy(&*api.add(60)) };
        let get_dims_count: unsafe extern "C" fn(*const c_void, *mut usize) -> *mut c_void =
            unsafe { std::mem::transmute_copy(&*api.add(61)) };
        let create_cpu_mem: unsafe extern "C" fn(i32, i32, *mut *mut c_void) -> *mut c_void =
            unsafe { std::mem::transmute_copy(&*api.add(69)) };
        let alloc_free: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
            unsafe { std::mem::transmute_copy(&*api.add(76)) };
        let get_alloc: unsafe extern "C" fn(*mut *mut c_void) -> *mut c_void =
            unsafe { std::mem::transmute_copy(&*api.add(78)) };
        let rel_env: unsafe extern "C" fn(*mut c_void) =
            unsafe { std::mem::transmute_copy(&*api.add(92)) };
        let rel_mem: unsafe extern "C" fn(*mut c_void) =
            unsafe { std::mem::transmute_copy(&*api.add(94)) };
        let rel_sess: unsafe extern "C" fn(*mut c_void) =
            unsafe { std::mem::transmute_copy(&*api.add(95)) };
        let rel_type: unsafe extern "C" fn(*mut c_void) =
            unsafe { std::mem::transmute_copy(&*api.add(98)) };
        let rel_opts: unsafe extern "C" fn(*mut c_void) =
            unsafe { std::mem::transmute_copy(&*api.add(100)) };

        let logid = CString::new("DynaMolORT").unwrap();
        let mut ort_env: *mut c_void = std::ptr::null_mut();
        if let Err(e) = unsafe { Self::check_status_raw(api, create_env(3, logid.as_ptr(), &mut ort_env)) } {
            cleanup_lib();
            return Err(format!("ORT CreateEnv failed: {e}"));
        }
        let mut sess_opts: *mut c_void = std::ptr::null_mut();
        if let Err(e) = unsafe { Self::check_status_raw(api, create_opts(&mut sess_opts)) } {
            unsafe { rel_env(ort_env) };
            cleanup_lib();
            return Err(format!("ORT CreateSessionOptions failed: {e}"));
        }
        let _ = unsafe { Self::check_status_raw(api, set_opt_level(sess_opts, 99)) };
        let _ = unsafe { Self::check_status_raw(api, set_threads(sess_opts, cfg.intra_op_threads)) };

        let mut ort_sess: *mut c_void = std::ptr::null_mut();
        #[cfg(windows)]
        let sess_res = {
            use std::os::windows::ffi::OsStrExt;
            let mut wide: Vec<u16> = model_path.as_os_str().encode_wide().collect();
            wide.push(0);
            unsafe { Self::check_status_raw(api, create_sess(ort_env, wide.as_ptr() as *const c_void, sess_opts, &mut ort_sess)) }
        };
        #[cfg(unix)]
        let sess_res = {
            use std::os::unix::ffi::OsStrExt;
            let cpath = CString::new(model_path.as_os_str().as_bytes())
                .map_err(|_| "model path contains interior NUL".to_string())?;
            unsafe { Self::check_status_raw(api, create_sess(ort_env, cpath.as_ptr() as *const c_void, sess_opts, &mut ort_sess)) }
        };
        unsafe { rel_opts(sess_opts) };
        if let Err(e) = sess_res {
            unsafe { rel_env(ort_env) };
            cleanup_lib();
            return Err(format!("ORT CreateSession('{}') failed: {e}", model_path.display()));
        }

        let mut mem_info: *mut c_void = std::ptr::null_mut();
        if let Err(e) = unsafe { Self::check_status_raw(api, create_cpu_mem(1, 0, &mut mem_info)) } {
            unsafe { rel_sess(ort_sess); rel_env(ort_env) };
            cleanup_lib();
            return Err(format!("ORT CreateCpuMemoryInfo failed: {e}"));
        }

        let mut allocator: *mut c_void = std::ptr::null_mut();
        if let Err(e) = unsafe { Self::check_status_raw(api, get_alloc(&mut allocator)) } {
            unsafe { rel_mem(mem_info); rel_sess(ort_sess); rel_env(ort_env) };
            cleanup_lib();
            return Err(format!("ORT GetAllocatorWithDefaultOptions failed: {e}"));
        }

        let mut n_in = 0usize;
        let mut n_out = 0usize;
        let _ = unsafe { Self::check_status_raw(api, sess_in_cnt(ort_sess, &mut n_in)) };
        let _ = unsafe { Self::check_status_raw(api, sess_out_cnt(ort_sess, &mut n_out)) };

        let mut inputs = Vec::with_capacity(n_in);
        let mut has_env_inputs = false;
        let mut has_pme_inputs = false;
        let mut has_atomic_numbers_input = false;
        for idx in 0..n_in {
            let mut raw_name: *mut c_char = std::ptr::null_mut();
            let st_n = unsafe { sess_in_name(ort_sess, idx, allocator, &mut raw_name) };
            let name_str = if st_n.is_null() && !raw_name.is_null() {
                let s = unsafe { std::ffi::CStr::from_ptr(raw_name) }.to_string_lossy().into_owned();
                let _ = unsafe { Self::check_status_raw(api, alloc_free(allocator, raw_name as *mut c_void)) };
                s
            } else {
                unsafe { rel_mem(mem_info); rel_sess(ort_sess); rel_env(ort_env) };
                cleanup_lib();
                return Err(format!("failed to query ORT input {idx} name"));
            };
            let mut type_info: *mut c_void = std::ptr::null_mut();
            let st_t = unsafe { Self::check_status_raw(api, sess_in_type(ort_sess, idx, &mut type_info)) };
            if st_t.is_err() || type_info.is_null() {
                unsafe { rel_mem(mem_info); rel_sess(ort_sess); rel_env(ort_env) };
                cleanup_lib();
                return Err(format!("failed to query ORT input '{name_str}' type info"));
            }
            let mut tinfo: *const c_void = std::ptr::null();
            let _ = unsafe { Self::check_status_raw(api, cast_tensor_info(type_info, &mut tinfo)) };
            let mut etype = 1i32;
            let mut ndims = 2usize;
            if !tinfo.is_null() {
                let _ = unsafe { Self::check_status_raw(api, get_elem_type(tinfo, &mut etype)) };
                let _ = unsafe { Self::check_status_raw(api, get_dims_count(tinfo, &mut ndims)) };
            }
            unsafe { rel_type(type_info) };
            let elem = match OrtElemKind::from_ort_code(etype) {
                Ok(k) => k,
                Err(e) => {
                    unsafe { rel_mem(mem_info); rel_sess(ort_sess); rel_env(ort_env) };
                    cleanup_lib();
                    return Err(format!("input '{name_str}': {e}"));
                }
            };
            let lower = name_str.to_ascii_lowercase();
            let role = if matches!(lower.as_str(), "pos" | "positions" | "coords" | "coordinates") {
                OnnxInputRole::Positions
            } else if matches!(lower.as_str(), "atomic_numbers" | "numbers" | "z" | "species" | "elems") {
                has_atomic_numbers_input = true;
                OnnxInputRole::AtomicNumbers
            } else if matches!(lower.as_str(), "cell" | "box" | "lattice") {
                OnnxInputRole::Cell
            } else if matches!(lower.as_str(), "env_pos" | "mm_pos" | "env_positions") {
                has_env_inputs = true;
                OnnxInputRole::EnvPositions
            } else if matches!(lower.as_str(), "env_charges" | "mm_charges") {
                has_env_inputs = true;
                OnnxInputRole::EnvCharges
            } else if matches!(lower.as_str(), "pme_phi" | "phi_mm") {
                has_pme_inputs = true;
                OnnxInputRole::PmePhi
            } else if matches!(lower.as_str(), "pme_efield" | "e_mm" | "efield_mm") {
                has_pme_inputs = true;
                OnnxInputRole::PmeEfield
            } else {
                unsafe { rel_mem(mem_info); rel_sess(ort_sess); rel_env(ort_env) };
                cleanup_lib();
                return Err(format!("unrecognized ONNX MLIP input '{name_str}'"));
            };
            let cname = match CString::new(name_str) {
                Ok(c) => c,
                Err(_) => {
                    unsafe { rel_mem(mem_info); rel_sess(ort_sess); rel_env(ort_env) };
                    cleanup_lib();
                    return Err("NUL in ORT input name".to_string());
                }
            };
            inputs.push(OnnxIoSlot {
                cname,
                role,
                elem,
                rank: ndims,
            });
        }

        let mut outputs = Vec::with_capacity(n_out);
        for idx in 0..n_out {
            let mut raw_name: *mut c_char = std::ptr::null_mut();
            let st_n = unsafe { sess_out_name(ort_sess, idx, allocator, &mut raw_name) };
            let name_str = if st_n.is_null() && !raw_name.is_null() {
                let s = unsafe { std::ffi::CStr::from_ptr(raw_name) }.to_string_lossy().into_owned();
                let _ = unsafe { Self::check_status_raw(api, alloc_free(allocator, raw_name as *mut c_void)) };
                s
            } else {
                unsafe { rel_mem(mem_info); rel_sess(ort_sess); rel_env(ort_env) };
                cleanup_lib();
                return Err(format!("failed to query ORT output {idx} name"));
            };
            let mut type_info: *mut c_void = std::ptr::null_mut();
            let st_t = unsafe { Self::check_status_raw(api, sess_out_type(ort_sess, idx, &mut type_info)) };
            if st_t.is_err() || type_info.is_null() {
                unsafe { rel_mem(mem_info); rel_sess(ort_sess); rel_env(ort_env) };
                cleanup_lib();
                return Err(format!("failed to query ORT output '{name_str}' type info"));
            }
            let mut tinfo: *const c_void = std::ptr::null();
            let st_c = unsafe { Self::check_status_raw(api, cast_tensor_info(type_info, &mut tinfo)) };
            let mut etype = 1i32;
            let mut ndims = 2usize;
            if st_c.is_ok() && !tinfo.is_null() {
                if let Err(e) = unsafe { Self::check_status_raw(api, get_elem_type(tinfo, &mut etype)) } {
                    unsafe { rel_type(type_info); rel_mem(mem_info); rel_sess(ort_sess); rel_env(ort_env) };
                    cleanup_lib();
                    return Err(format!("failed to query ORT output '{name_str}' elem type: {e}"));
                }
                let _ = unsafe { Self::check_status_raw(api, get_dims_count(tinfo, &mut ndims)) };
            } else {
                unsafe { rel_type(type_info); rel_mem(mem_info); rel_sess(ort_sess); rel_env(ort_env) };
                cleanup_lib();
                return Err(format!("ORT output '{name_str}' is not a tensor"));
            }
            unsafe { rel_type(type_info) };
            let elem = match OrtElemKind::from_ort_code(etype) {
                Ok(k) => k,
                Err(e) => {
                    unsafe { rel_mem(mem_info); rel_sess(ort_sess); rel_env(ort_env) };
                    cleanup_lib();
                    return Err(format!("output '{name_str}': {e}"));
                }
            };
            let lower = name_str.to_ascii_lowercase();
            let role = if matches!(lower.as_str(), "energy" | "potential_energy" | "e") {
                OnnxOutputRole::Energy
            } else if matches!(lower.as_str(), "forces" | "force" | "f") {
                OnnxOutputRole::Forces
            } else if matches!(lower.as_str(), "virial" | "stress") {
                OnnxOutputRole::Virial
            } else if matches!(lower.as_str(), "env_forces" | "mm_forces") {
                OnnxOutputRole::EnvForces
            } else if matches!(lower.as_str(), "ml_charges" | "charges" | "q_ml") {
                OnnxOutputRole::MlCharges
            } else {
                unsafe { rel_mem(mem_info); rel_sess(ort_sess); rel_env(ort_env) };
                cleanup_lib();
                return Err(format!("unrecognized ONNX MLIP output '{name_str}'"));
            };
            let cname = match CString::new(name_str) {
                Ok(c) => c,
                Err(_) => {
                    unsafe { rel_mem(mem_info); rel_sess(ort_sess); rel_env(ort_env) };
                    cleanup_lib();
                    return Err("NUL in ORT output name".to_string());
                }
            };
            outputs.push(OnnxIoSlot {
                cname,
                role,
                elem,
                rank: ndims,
            });
        }

        let len_scale_model_per_nm = match cfg.length_unit.as_str() {
            "nm" | "nanometer" => 1.0,
            "a" | "ang" | "angstrom" | "angstroms" => 10.0,
            other => {
                unsafe { rel_mem(mem_info); rel_sess(ort_sess); rel_env(ort_env) };
                cleanup_lib();
                return Err(format!("unsupported ONNX length_unit '{other}'"));
            }
        };
        let energy_scale_kj_per_model = match cfg.energy_unit.as_str() {
            "kj_mol" | "kj/mol" => 1.0,
            "ev" => 96.48533212331002,
            "kcal_mol" | "kcal/mol" => 4.184,
            "hartree" | "ha" => 2625.4996394798254,
            other => {
                unsafe { rel_mem(mem_info); rel_sess(ort_sess); rel_env(ort_env) };
                cleanup_lib();
                return Err(format!("unsupported ONNX energy_unit '{other}'"));
            }
        };
        let force_scale_kj_nm_per_model = energy_scale_kj_per_model * len_scale_model_per_nm;
        let atomic_numbers = if cfg.atomic_numbers.is_empty() {
            if has_atomic_numbers_input {
                eprintln!(
                    "WARNING: ONNX MLIP '{}' declares an atomic_numbers input, but none were supplied in config or inferred from topology; defaulting all {} subset atoms to Z=1 (H).",
                    model_path.display(),
                    subset.len()
                );
            }
            vec![1i64; subset.len()]
        } else if cfg.atomic_numbers.len() == subset.len() {
            cfg.atomic_numbers
        } else {
            unsafe { rel_mem(mem_info); rel_sess(ort_sess); rel_env(ort_env) };
            cleanup_lib();
            return Err(format!(
                "ONNX atomic_numbers length ({}) != subset length ({})",
                cfg.atomic_numbers.len(),
                subset.len()
            ));
        };
        let env_cutoff = cfg.env_cutoff_nm.or(if has_env_inputs { Some(1.2) } else { None });
        let pme_enabled = cfg.pme_enabled || has_pme_inputs;
        let n = subset.len();

        Ok(Self {
            name: model_path
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "onnx_cabi".into()),
            subset,
            atomic_numbers,
            len_scale_model_per_nm,
            energy_scale_kj_per_model,
            force_scale_kj_nm_per_model,
            env_cutoff,
            pme_enabled,
            lib_handle: handle as usize,
            api_base: api,
            ort_env: ort_env as usize,
            ort_session: ort_sess as usize,
            ort_mem_info: mem_info as usize,
            inputs,
            outputs,
            last_ml_charges: Mutex::new((false, vec![0.0; n])),
            call_lock: Mutex::new(()),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_core(
        &self,
        cell: Cell,
        subset_positions: &[Vec3],
        env_positions: &[Vec3],
        env_charges: &[f64],
        pme_phi: &[f64],
        pme_efield: &[Vec3],
        out_forces: &mut [Vec3],
        mut out_env_forces: Option<&mut [Vec3]>,
        out_virial: &mut [[f64; 3]; 3],
    ) -> Result<f64, String> {
        let n = self.subset.len();
        let n_env = env_positions.len();
        let _guard = self.call_lock.lock().map_err(|_| "OnnxCAbiExternalForce mutex poisoned")?;

        enum Backing {
            F32(Vec<f32>),
            F64(Vec<f64>),
            I32(Vec<i32>),
            I64(Vec<i64>),
        }
        let mut backings: Vec<(Backing, Vec<i64>, OrtElemKind)> = Vec::with_capacity(self.inputs.len());
        let lscale = self.len_scale_model_per_nm;
        let escale = self.energy_scale_kj_per_model;
        let fscale = self.force_scale_kj_nm_per_model;

        for slot in &self.inputs {
            match slot.role {
                OnnxInputRole::Positions => {
                    let shape = if slot.rank == 3 {
                        vec![1, n as i64, 3]
                    } else {
                        vec![n as i64, 3]
                    };
                    let bk = match slot.elem {
                        OrtElemKind::Float32 => {
                            let mut v = Vec::with_capacity(3 * n);
                            for p in subset_positions {
                                v.push((p[0] * lscale) as f32);
                                v.push((p[1] * lscale) as f32);
                                v.push((p[2] * lscale) as f32);
                            }
                            Backing::F32(v)
                        }
                        OrtElemKind::Float64 => {
                            let mut v = Vec::with_capacity(3 * n);
                            for p in subset_positions {
                                v.push(p[0] * lscale);
                                v.push(p[1] * lscale);
                                v.push(p[2] * lscale);
                            }
                            Backing::F64(v)
                        }
                        _ => return Err("ONNX pos input must be float32 or float64".into()),
                    };
                    backings.push((bk, shape, slot.elem));
                }
                OnnxInputRole::AtomicNumbers => {
                    let shape = if slot.rank >= 2 {
                        vec![1, n as i64]
                    } else {
                        vec![n as i64]
                    };
                    let bk = match slot.elem {
                        OrtElemKind::Int32 => Backing::I32(self.atomic_numbers.iter().map(|&z| z as i32).collect()),
                        OrtElemKind::Int64 => Backing::I64(self.atomic_numbers.clone()),
                        _ => return Err("ONNX atomic_numbers input must be int32 or int64".into()),
                    };
                    backings.push((bk, shape, slot.elem));
                }
                OnnxInputRole::Cell => {
                    let (vals, shape): (Vec<f64>, Vec<i64>) = if slot.rank == 1 {
                        (
                            vec![
                                cell.diagonal[0] * lscale,
                                cell.diagonal[1] * lscale,
                                cell.diagonal[2] * lscale,
                                cell.tilt[0] * lscale,
                                cell.tilt[1] * lscale,
                                cell.tilt[2] * lscale,
                            ],
                            vec![6],
                        )
                    } else {
                        let sh = if slot.rank >= 3 { vec![1, 3, 3] } else { vec![3, 3] };
                        (
                            vec![
                                cell.diagonal[0] * lscale, 0.0, 0.0,
                                cell.tilt[0] * lscale, cell.diagonal[1] * lscale, 0.0,
                                cell.tilt[1] * lscale, cell.tilt[2] * lscale, cell.diagonal[2] * lscale,
                            ],
                            sh,
                        )
                    };
                    let bk = match slot.elem {
                        OrtElemKind::Float32 => Backing::F32(vals.into_iter().map(|x| x as f32).collect()),
                        OrtElemKind::Float64 => Backing::F64(vals),
                        _ => return Err("ONNX cell input must be float32 or float64".into()),
                    };
                    backings.push((bk, shape, slot.elem));
                }
                OnnxInputRole::EnvPositions => {
                    let shape = if slot.rank == 3 {
                        vec![1, n_env as i64, 3]
                    } else {
                        vec![n_env as i64, 3]
                    };
                    let bk = match slot.elem {
                        OrtElemKind::Float32 => {
                            let mut v = Vec::with_capacity(3 * n_env);
                            for p in env_positions {
                                v.push((p[0] * lscale) as f32);
                                v.push((p[1] * lscale) as f32);
                                v.push((p[2] * lscale) as f32);
                            }
                            Backing::F32(v)
                        }
                        OrtElemKind::Float64 => {
                            let mut v = Vec::with_capacity(3 * n_env);
                            for p in env_positions {
                                v.push(p[0] * lscale);
                                v.push(p[1] * lscale);
                                v.push(p[2] * lscale);
                            }
                            Backing::F64(v)
                        }
                        _ => return Err("ONNX env_pos input must be float32 or float64".into()),
                    };
                    backings.push((bk, shape, slot.elem));
                }
                OnnxInputRole::EnvCharges => {
                    let shape = if slot.rank >= 2 { vec![1, n_env as i64] } else { vec![n_env as i64] };
                    let bk = match slot.elem {
                        OrtElemKind::Float32 => Backing::F32(env_charges.iter().map(|&q| q as f32).collect()),
                        OrtElemKind::Float64 => Backing::F64(env_charges.to_vec()),
                        _ => return Err("ONNX env_charges input must be float32 or float64".into()),
                    };
                    backings.push((bk, shape, slot.elem));
                }
                OnnxInputRole::PmePhi => {
                    let shape = if slot.rank >= 2 { vec![1, n as i64] } else { vec![n as i64] };
                    let bk = match slot.elem {
                        OrtElemKind::Float32 => Backing::F32(pme_phi.iter().map(|&x| (x / escale) as f32).collect()),
                        OrtElemKind::Float64 => Backing::F64(pme_phi.iter().map(|&x| x / escale).collect()),
                        _ => return Err("ONNX pme_phi input must be float32 or float64".into()),
                    };
                    backings.push((bk, shape, slot.elem));
                }
                OnnxInputRole::PmeEfield => {
                    let shape = if slot.rank == 3 { vec![1, n as i64, 3] } else { vec![n as i64, 3] };
                    let bk = match slot.elem {
                        OrtElemKind::Float32 => {
                            let mut v = Vec::with_capacity(3 * n);
                            for ef in pme_efield {
                                v.push((ef[0] / fscale) as f32);
                                v.push((ef[1] / fscale) as f32);
                                v.push((ef[2] / fscale) as f32);
                            }
                            Backing::F32(v)
                        }
                        OrtElemKind::Float64 => {
                            let mut v = Vec::with_capacity(3 * n);
                            for ef in pme_efield {
                                v.push(ef[0] / fscale);
                                v.push(ef[1] / fscale);
                                v.push(ef[2] / fscale);
                            }
                            Backing::F64(v)
                        }
                        _ => return Err("ONNX pme_efield input must be float32 or float64".into()),
                    };
                    backings.push((bk, shape, slot.elem));
                }
            }
        }

        let create_tensor: unsafe extern "C" fn(*const c_void, *mut c_void, usize, *const i64, usize, i32, *mut *mut c_void) -> *mut c_void =
            unsafe { self.fn_ptr(49) };
        let run_fn: unsafe extern "C" fn(*mut c_void, *const c_void, *const *const c_char, *const *const c_void, usize, *const *const c_char, usize, *mut *mut c_void) -> *mut c_void =
            unsafe { self.fn_ptr(9) };
        let get_mut_data: unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> *mut c_void =
            unsafe { self.fn_ptr(51) };
        let get_type_shape: unsafe extern "C" fn(*const c_void, *mut *mut c_void) -> *mut c_void =
            unsafe { self.fn_ptr(65) };
        let get_elem_type: unsafe extern "C" fn(*const c_void, *mut i32) -> *mut c_void =
            unsafe { self.fn_ptr(60) };
        let get_elem_count: unsafe extern "C" fn(*const c_void, *mut usize) -> *mut c_void =
            unsafe { self.fn_ptr(64) };
        let rel_value: unsafe extern "C" fn(*mut c_void) = unsafe { self.fn_ptr(96) };
        let rel_ts: unsafe extern "C" fn(*mut c_void) = unsafe { self.fn_ptr(99) };

        let mut in_vals: Vec<*mut c_void> = Vec::with_capacity(backings.len());
        let dummy_zero = 0.0f64;
        for (bk, shape, kind) in &mut backings {
            let (ptr, bytes): (*mut c_void, usize) = match bk {
                Backing::F32(v) => (
                    if v.is_empty() { (&raw const dummy_zero) as *mut c_void } else { v.as_mut_ptr().cast() },
                    v.len() * std::mem::size_of::<f32>(),
                ),
                Backing::F64(v) => (
                    if v.is_empty() { (&raw const dummy_zero) as *mut c_void } else { v.as_mut_ptr().cast() },
                    v.len() * std::mem::size_of::<f64>(),
                ),
                Backing::I32(v) => (v.as_mut_ptr().cast(), v.len() * std::mem::size_of::<i32>()),
                Backing::I64(v) => (v.as_mut_ptr().cast(), v.len() * std::mem::size_of::<i64>()),
            };
            let mut val: *mut c_void = std::ptr::null_mut();
            let res = unsafe {
                Self::check_status_raw(
                    self.api_base,
                    create_tensor(
                        self.ort_mem_info as *const c_void,
                        ptr,
                        bytes,
                        shape.as_ptr(),
                        shape.len(),
                        kind.ort_code(),
                        &mut val,
                    ),
                )
            };
            if let Err(e) = res {
                for ov in in_vals {
                    unsafe { rel_value(ov) };
                }
                return Err(format!("ORT CreateTensor failed: {e}"));
            }
            in_vals.push(val);
        }

        let in_names: Vec<*const c_char> = self.inputs.iter().map(|s| s.cname.as_ptr()).collect();
        let in_ptrs: Vec<*const c_void> = in_vals.iter().map(|&p| p as *const c_void).collect();
        let out_names: Vec<*const c_char> = self.outputs.iter().map(|s| s.cname.as_ptr()).collect();
        let mut out_vals: Vec<*mut c_void> = vec![std::ptr::null_mut(); self.outputs.len()];

        let run_res = unsafe {
            Self::check_status_raw(
                self.api_base,
                run_fn(
                    self.ort_session as *mut c_void,
                    std::ptr::null(),
                    in_names.as_ptr(),
                    in_ptrs.as_ptr(),
                    in_ptrs.len(),
                    out_names.as_ptr(),
                    out_names.len(),
                    out_vals.as_mut_ptr(),
                ),
            )
        };
        for v in in_vals {
            unsafe { rel_value(v) };
        }
        if let Err(e) = run_res {
            for v in out_vals {
                if !v.is_null() {
                    unsafe { rel_value(v) };
                }
            }
            return Err(format!("ORT Run failed: {e}"));
        }

        let read_floats = |val: *mut c_void, expected: usize, slot_name: &str| -> Result<Vec<f64>, String> {
            let mut ts: *mut c_void = std::ptr::null_mut();
            unsafe { Self::check_status_raw(self.api_base, get_type_shape(val, &mut ts))? };
            if ts.is_null() {
                return Err(format!("ORT output '{slot_name}' returned NULL tensor type/shape"));
            }
            let mut etype = 1i32;
            let mut actual_count = 0usize;
            let et_res = unsafe { Self::check_status_raw(self.api_base, get_elem_type(ts, &mut etype)) };
            let cnt_res = unsafe { Self::check_status_raw(self.api_base, get_elem_count(ts, &mut actual_count)) };
            unsafe { rel_ts(ts) };
            et_res.map_err(|e| format!("ORT output '{slot_name}' elem type query failed: {e}"))?;
            cnt_res.map_err(|e| format!("ORT output '{slot_name}' elem count query failed: {e}"))?;
            if expected == 0 {
                return Ok(Vec::new());
            }
            if actual_count != expected {
                return Err(format!(
                    "ORT output '{slot_name}' element count mismatch: got {actual_count}, expected {expected}"
                ));
            }
            let mut raw_ptr: *mut c_void = std::ptr::null_mut();
            unsafe { Self::check_status_raw(self.api_base, get_mut_data(val, &mut raw_ptr))? };
            if raw_ptr.is_null() {
                return Err(format!("ORT output '{slot_name}' tensor data pointer is NULL"));
            }
            match OrtElemKind::from_ort_code(etype)? {
                OrtElemKind::Float32 => {
                    let s = unsafe { std::slice::from_raw_parts(raw_ptr as *const f32, expected) };
                    Ok(s.iter().map(|&x| x as f64).collect())
                }
                OrtElemKind::Float64 => {
                    let s = unsafe { std::slice::from_raw_parts(raw_ptr as *const f64, expected) };
                    Ok(s.to_vec())
                }
                _ => Err(format!("ONNX MLIP output '{slot_name}' must be float32 or float64")),
            }
        };

        let mut energy = None;
        *out_virial = [[0.0; 3]; 3];
        if let Ok(mut guard) = self.last_ml_charges.lock() {
            guard.0 = false;
        }
        let mut parse_err = None;
        for (slot, &val) in self.outputs.iter().zip(&out_vals) {
            if val.is_null() {
                continue;
            }
            let slot_name = slot.cname.to_string_lossy();
            match slot.role {
                OnnxOutputRole::Energy => match read_floats(val, 1, &slot_name) {
                    Ok(v) => energy = Some(v[0] * escale),
                    Err(e) => { parse_err = Some(e); break; }
                },
                OnnxOutputRole::Forces => match read_floats(val, 3 * n, &slot_name) {
                    Ok(v) => {
                        for i in 0..n {
                            for a in 0..3 {
                                let f = v[3 * i + a] * fscale;
                                if !f.is_finite() {
                                    parse_err = Some(format!("non-finite ONNX force on atom {i}"));
                                    break;
                                }
                                out_forces[i][a] = f;
                            }
                            if parse_err.is_some() {
                                break;
                            }
                        }
                        if parse_err.is_some() {
                            break;
                        }
                    }
                    Err(e) => { parse_err = Some(e); break; }
                },
                OnnxOutputRole::Virial => match read_floats(val, 9, &slot_name) {
                    Ok(v) => {
                        for a in 0..3 {
                            for b in 0..3 {
                                let w = v[3 * a + b] * escale;
                                if !w.is_finite() {
                                    parse_err = Some(format!("non-finite ONNX virial component [{a},{b}]"));
                                    break;
                                }
                                out_virial[a][b] = w;
                            }
                            if parse_err.is_some() {
                                break;
                            }
                        }
                        if parse_err.is_some() {
                            break;
                        }
                    }
                    Err(e) => { parse_err = Some(e); break; }
                },
                OnnxOutputRole::EnvForces => {
                    if let Some(ref mut env_out) = out_env_forces.as_deref_mut() {
                        match read_floats(val, 3 * n_env, &slot_name) {
                            Ok(v) => {
                                for i in 0..n_env {
                                    for a in 0..3 {
                                        let f = v[3 * i + a] * fscale;
                                        if !f.is_finite() {
                                            parse_err = Some(format!("non-finite ONNX env_force on env atom {i}"));
                                            break;
                                        }
                                        env_out[i][a] = f;
                                    }
                                    if parse_err.is_some() {
                                        break;
                                    }
                                }
                                if parse_err.is_some() {
                                    break;
                                }
                            }
                            Err(e) => { parse_err = Some(e); break; }
                        }
                    }
                }
                OnnxOutputRole::MlCharges => match read_floats(val, n, &slot_name) {
                    Ok(v) => {
                        if let Some((idx, _)) = v.iter().enumerate().find(|(_, q)| !q.is_finite()) {
                            parse_err = Some(format!("non-finite ONNX ml_charge on subset atom {idx}"));
                            break;
                        }
                        if let Ok(mut guard) = self.last_ml_charges.lock() {
                            guard.0 = true;
                            guard.1.copy_from_slice(&v);
                        }
                    }
                    Err(e) => { parse_err = Some(e); break; }
                },
            }
        }
        for v in out_vals {
            if !v.is_null() {
                unsafe { rel_value(v) };
            }
        }
        if let Some(e) = parse_err {
            return Err(e);
        }
        let e = energy.ok_or_else(|| "ONNX model produced no energy output".to_string())?;
        if !e.is_finite() {
            return Err("ONNX model returned non-finite energy".into());
        }
        Ok(e)
    }
}

impl Drop for OnnxCAbiExternalForce {
    fn drop(&mut self) {
        let rel_mem: unsafe extern "C" fn(*mut c_void) = unsafe { self.fn_ptr(94) };
        let rel_sess: unsafe extern "C" fn(*mut c_void) = unsafe { self.fn_ptr(95) };
        let rel_env: unsafe extern "C" fn(*mut c_void) = unsafe { self.fn_ptr(92) };
        if self.ort_mem_info != 0 {
            unsafe { rel_mem(self.ort_mem_info as *mut c_void) };
        }
        if self.ort_session != 0 {
            unsafe { rel_sess(self.ort_session as *mut c_void) };
        }
        if self.ort_env != 0 {
            unsafe { rel_env(self.ort_env as *mut c_void) };
        }
        unsafe { os_dl::close(self.lib_handle as *mut c_void) };
    }
}

impl ExternalForceProvider for OnnxCAbiExternalForce {
    fn name(&self) -> &str {
        &self.name
    }

    fn subset_atoms(&self) -> &[usize] {
        &self.subset
    }

    fn env_cutoff_nm(&self) -> Option<f64> {
        self.env_cutoff
    }

    fn pme_enabled(&self) -> bool {
        self.pme_enabled
    }

    fn pme_ml_charges(&self, out_ml_charges: &mut [f64]) -> bool {
        if let Ok(guard) = self.last_ml_charges.lock()
            && guard.0
            && out_ml_charges.len() == guard.1.len()
        {
            out_ml_charges.copy_from_slice(&guard.1);
            return true;
        }
        false
    }

    fn evaluate(
        &self,
        cell: Cell,
        subset_positions: &[Vec3],
        out_forces: &mut [Vec3],
        out_virial: &mut [[f64; 3]; 3],
    ) -> Result<f64, String> {
        self.eval_core(
            cell,
            subset_positions,
            &[],
            &[],
            &[],
            &[],
            out_forces,
            None,
            out_virial,
        )
    }

    fn evaluate_with_env(
        &self,
        cell: Cell,
        subset_positions: &[Vec3],
        _env_indices: &[usize],
        env_positions: &[Vec3],
        env_charges: &[f64],
        out_forces: &mut [Vec3],
        out_env_forces: &mut [Vec3],
        out_virial: &mut [[f64; 3]; 3],
    ) -> Result<f64, String> {
        for f in out_env_forces.iter_mut() {
            *f = [0.0; 3];
        }
        self.eval_core(
            cell,
            subset_positions,
            env_positions,
            env_charges,
            &[],
            &[],
            out_forces,
            Some(out_env_forces),
            out_virial,
        )
    }

    fn evaluate_with_env_pme(
        &self,
        cell: Cell,
        subset_positions: &[Vec3],
        _env_indices: &[usize],
        env_positions: &[Vec3],
        env_charges: &[f64],
        pme_phi: &[f64],
        pme_efield: &[Vec3],
        out_forces: &mut [Vec3],
        out_env_forces: &mut [Vec3],
        out_virial: &mut [[f64; 3]; 3],
    ) -> Result<f64, String> {
        for f in out_env_forces.iter_mut() {
            *f = [0.0; 3];
        }
        self.eval_core(
            cell,
            subset_positions,
            env_positions,
            env_charges,
            pme_phi,
            pme_efield,
            out_forces,
            Some(out_env_forces),
            out_virial,
        )
    }
}

// ============================================================================
// Zero-Copy File-Backed Shared-Memory MLIP Bridge (Python MLMMForceServer)
// ============================================================================

pub const SHM_MLMM_MAGIC: u64 = 0x4459_4E41_4D4C_4D4D; // "DYNAMLMM"
const SHM_STATE_IDLE: u32 = 0;
const SHM_STATE_REQ_READY: u32 = 1;
const SHM_STATE_RESP_READY: u32 = 2;
const SHM_STATE_ERROR: u32 = 3;
const SHM_STATE_SHUTDOWN: u32 = 4;

#[cfg(windows)]
mod os_mmap {
    use std::ffi::c_void;
    use std::fs::File;
    use std::os::windows::io::AsRawHandle;

    const PAGE_READWRITE: u32 = 0x04;
    const FILE_MAP_ALL_ACCESS: u32 = 0x000F_001F;

    unsafe extern "system" {
        fn CreateFileMappingW(
            hFile: *mut c_void,
            lpAttributes: *mut c_void,
            flProtect: u32,
            dwMaximumSizeHigh: u32,
            dwMaximumSizeLow: u32,
            lpName: *const u16,
        ) -> *mut c_void;
        fn MapViewOfFile(
            hFileMappingObject: *mut c_void,
            dwDesiredAccess: u32,
            dwFileOffsetHigh: u32,
            dwFileOffsetLow: u32,
            dwNumberOfBytesToMap: usize,
        ) -> *mut c_void;
        fn UnmapViewOfFile(lpBaseAddress: *const c_void) -> i32;
        fn CloseHandle(hObject: *mut c_void) -> i32;
    }

    pub struct MmapRegion {
        pub ptr: *mut u8,
        #[allow(dead_code)]
        pub len: usize,
        map_handle: *mut c_void,
        _file: File,
    }

    impl MmapRegion {
        pub fn map_rw(file: File, len: usize) -> Result<Self, String> {
            let raw = file.as_raw_handle();
            let hi = ((len as u64) >> 32) as u32;
            let lo = (len as u64 & 0xFFFF_FFFF) as u32;
            let mh = unsafe {
                CreateFileMappingW(
                    raw,
                    std::ptr::null_mut(),
                    PAGE_READWRITE,
                    hi,
                    lo,
                    std::ptr::null(),
                )
            };
            if mh.is_null() {
                return Err("CreateFileMappingW failed for ML/MM shared memory".into());
            }
            let ptr = unsafe { MapViewOfFile(mh, FILE_MAP_ALL_ACCESS, 0, 0, len) };
            if ptr.is_null() {
                unsafe { CloseHandle(mh) };
                return Err("MapViewOfFile failed for ML/MM shared memory".into());
            }
            Ok(Self {
                ptr: ptr as *mut u8,
                len,
                map_handle: mh,
                _file: file,
            })
        }
    }

    impl Drop for MmapRegion {
        fn drop(&mut self) {
            unsafe {
                UnmapViewOfFile(self.ptr as *const c_void);
                CloseHandle(self.map_handle);
            }
        }
    }
}

#[cfg(unix)]
mod os_mmap {
    use std::ffi::{c_int, c_void};
    use std::fs::File;
    use std::os::unix::io::AsRawFd;

    const PROT_READ: c_int = 1;
    const PROT_WRITE: c_int = 2;
    const MAP_SHARED: c_int = 1;

    unsafe extern "C" {
        fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, length: usize) -> c_int;
    }

    pub struct MmapRegion {
        pub ptr: *mut u8,
        pub len: usize,
        _file: File,
    }

    impl MmapRegion {
        pub fn map_rw(file: File, len: usize) -> Result<Self, String> {
            let ptr = unsafe {
                mmap(
                    std::ptr::null_mut(),
                    len,
                    PROT_READ | PROT_WRITE,
                    MAP_SHARED,
                    file.as_raw_fd(),
                    0,
                )
            };
            if ptr.is_null() || (ptr as isize) == -1 {
                return Err("mmap failed for ML/MM shared memory".into());
            }
            Ok(Self {
                ptr: ptr as *mut u8,
                len,
                _file: file,
            })
        }
    }

    impl Drop for MmapRegion {
        fn drop(&mut self) {
            unsafe {
                munmap(self.ptr as *mut c_void, self.len);
            }
        }
    }
}

/// Zero-copy shared-memory IPC external force provider communicating with `MLMMForceServer`.
/// Supports SHM ABI v1 (mechanical embedding) and v2 (dynamic electrostatic embedding with
/// MM environment coordinates/charges and reaction force writeback).
pub struct ShmExternalForce {
    name: String,
    abi_version: u32,
    subset: Vec<usize>,
    pos_off: usize,
    frc_off: usize,
    v2_off: usize,
    max_env: usize,
    env_cutoff: Option<f64>,
    env_idx_off: usize,
    env_pos_off: usize,
    env_q_off: usize,
    env_frc_off: usize,
    v3_off: usize,
    pme_phi_off: usize,
    pme_efield_off: usize,
    ml_q_off: Option<usize>,
    timeout_ms: u64,
    region: os_mmap::MmapRegion,
    req_seq: AtomicU32,
    last_ml_charges: Mutex<Option<Vec<f64>>>,
    call_lock: Mutex<()>,
}

unsafe impl Send for ShmExternalForce {}
unsafe impl Sync for ShmExternalForce {}

impl ShmExternalForce {
    pub fn layout_offsets(n_subset: usize) -> (usize, usize, usize) {
        let idx_off = 152usize;
        let idx_bytes = (n_subset * 4 + 7) & !7;
        let pos_off = idx_off + idx_bytes;
        let frc_off = pos_off + 24 * n_subset;
        let total = frc_off + 24 * n_subset;
        (pos_off, frc_off, total)
    }

    /// Return SHM ABI v2 byte offsets:
    /// `(pos_off, frc_off, v2_off, env_idx_off, env_pos_off, env_q_off, env_frc_off, total_v2)`.
    #[allow(clippy::type_complexity)]
    pub fn layout_offsets_v2(
        n_subset: usize,
        max_env: usize,
    ) -> (usize, usize, usize, usize, usize, usize, usize, usize) {
        let (pos_off, frc_off, v2_off) = Self::layout_offsets(n_subset);
        // v2 header at v2_off: max_env (u32), n_env (u32), env_cutoff_nm (f64) => 16 bytes
        let env_idx_off = v2_off + 16;
        let env_idx_bytes = (max_env * 4 + 7) & !7;
        let env_pos_off = env_idx_off + env_idx_bytes;
        let env_q_off = env_pos_off + 24 * max_env;
        let env_frc_off = env_q_off + 8 * max_env;
        let total_v2 = env_frc_off + 24 * max_env;
        (
            pos_off,
            frc_off,
            v2_off,
            env_idx_off,
            env_pos_off,
            env_q_off,
            env_frc_off,
            total_v2,
        )
    }

    /// Return SHM ABI v3 byte offsets:
    /// `(pos_off, frc_off, v2_off, env_idx_off, env_pos_off, env_q_off, env_frc_off, v3_off, pme_phi_off, pme_efield_off, total_v3)`.
    #[allow(clippy::type_complexity)]
    pub fn layout_offsets_v3(
        n_subset: usize,
        max_env: usize,
    ) -> (
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
    ) {
        let (pos_off, frc_off, v2_off, env_idx_off, env_pos_off, env_q_off, env_frc_off, total_v2) =
            Self::layout_offsets_v2(n_subset, max_env);
        let v3_off = total_v2;
        // v3 header at v3_off: has_pme (u32), reserved (u32) => 8 bytes
        let pme_phi_off = v3_off + 8;
        let pme_efield_off = pme_phi_off + 8 * n_subset;
        let total_v3 = pme_efield_off + 24 * n_subset;
        (
            pos_off,
            frc_off,
            v2_off,
            env_idx_off,
            env_pos_off,
            env_q_off,
            env_frc_off,
            v3_off,
            pme_phi_off,
            pme_efield_off,
            total_v3,
        )
    }

    pub fn open(shm_path: &Path, subset: Vec<usize>, timeout_ms: u64) -> Result<Self, String> {
        let n = subset.len();
        if n == 0 {
            return Err("ShmExternalForce requires non-empty subset".into());
        }
        let (pos_off, frc_off, total_v1) = Self::layout_offsets(n);
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(shm_path)
            .map_err(|e| format!("open ML/MM shm '{}' failed: {e}", shm_path.display()))?;
        let meta = file.metadata().map_err(|e| e.to_string())?;
        let file_len = meta.len() as usize;
        if file_len < total_v1 {
            return Err(format!(
                "ML/MM shm '{}' too small ({file_len} < {total_v1} bytes for {n} atoms)",
                shm_path.display()
            ));
        }
        let region = os_mmap::MmapRegion::map_rw(file, file_len)?;
        let magic = unsafe { *(region.ptr as *const u64) };
        let abi = unsafe { *(region.ptr.add(8) as *const u32) };
        let shm_n = unsafe { *(region.ptr.add(12) as *const u32) } as usize;
        if magic != SHM_MLMM_MAGIC {
            return Err(format!("ML/MM shm magic mismatch: 0x{magic:016x}"));
        }
        if abi != EXTERNAL_FORCE_ABI_VERSION
            && abi != EXTERNAL_FORCE_SHM_ABI_V2
            && abi != EXTERNAL_FORCE_SHM_ABI_V3
        {
            return Err(format!(
                "ML/MM shm ABI mismatch: got {abi}, expected {EXTERNAL_FORCE_ABI_VERSION}, {EXTERNAL_FORCE_SHM_ABI_V2}, or {EXTERNAL_FORCE_SHM_ABI_V3}"
            ));
        }
        if shm_n != n {
            return Err(format!(
                "ML/MM shm n_subset mismatch: shm has {shm_n}, CLI subset has {n}"
            ));
        }

        let (v2_off, max_env, env_cutoff, env_idx_off, env_pos_off, env_q_off, env_frc_off, v3_off, pme_phi_off, pme_efield_off, ml_q_off) =
            if abi >= EXTERNAL_FORCE_SHM_ABI_V2 {
                if file_len < total_v1 + 16 {
                    return Err(format!(
                        "ML/MM shm v{abi} '{}' truncated before v2 header ({file_len} < {})",
                        shm_path.display(),
                        total_v1 + 16
                    ));
                }
                let max_env = unsafe { *(region.ptr.add(total_v1) as *const u32) } as usize;
                let rc = unsafe { *(region.ptr.add(total_v1 + 8) as *const f64) };
                if !rc.is_finite() || rc < 0.0 {
                    return Err(format!("ML/MM shm v{abi} invalid env_cutoff_nm: {rc}"));
                }
                let (_, _, v2_off, e_idx, e_pos, e_q, e_frc, total_v2) =
                    Self::layout_offsets_v2(n, max_env);
                if file_len < total_v2 {
                    return Err(format!(
                        "ML/MM shm v{abi} '{}' too small ({file_len} < {total_v2} bytes for n_subset={n}, max_env={max_env})",
                        shm_path.display()
                    ));
                }
                if abi == EXTERNAL_FORCE_SHM_ABI_V3 {
                    let (_, _, _, _, _, _, _, v3_off, pme_phi_off, pme_efield_off, total_v3) =
                        Self::layout_offsets_v3(n, max_env);
                    if file_len < total_v3 {
                        return Err(format!(
                            "ML/MM shm v3 '{}' too small ({file_len} < {total_v3} bytes for n_subset={n}, max_env={max_env})",
                            shm_path.display()
                        ));
                    }
                    let ml_q_off = if file_len >= total_v3 + 8 * n {
                        Some(total_v3)
                    } else {
                        None
                    };
                    (v2_off, max_env, Some(rc), e_idx, e_pos, e_q, e_frc, v3_off, pme_phi_off, pme_efield_off, ml_q_off)
                } else {
                    (v2_off, max_env, Some(rc), e_idx, e_pos, e_q, e_frc, 0, 0, 0, None)
                }
            } else {
                (total_v1, 0, None, 0, 0, 0, 0, 0, 0, 0, None)
            };

        // Write global subset indices into the header table once
        let idx_ptr = unsafe { region.ptr.add(152) as *mut u32 };
        for (i, &gidx) in subset.iter().enumerate() {
            unsafe { *idx_ptr.add(i) = gidx as u32 };
        }
        Ok(Self {
            name: format!("shm:{}", shm_path.display()),
            abi_version: abi,
            subset,
            pos_off,
            frc_off,
            v2_off,
            max_env,
            env_cutoff,
            env_idx_off,
            env_pos_off,
            env_q_off,
            env_frc_off,
            v3_off,
            pme_phi_off,
            pme_efield_off,
            ml_q_off,
            timeout_ms: timeout_ms.max(100),
            region,
            req_seq: AtomicU32::new(0),
            last_ml_charges: Mutex::new(None),
            call_lock: Mutex::new(()),
        })
    }

    #[inline]
    fn state_atomic(&self) -> &AtomicU32 {
        unsafe { &*(self.region.ptr.add(16) as *const AtomicU32) }
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate_internal(
        &self,
        cell: Cell,
        subset_positions: &[Vec3],
        env_indices: &[usize],
        env_positions: &[Vec3],
        env_charges: &[f64],
        pme_phi: Option<&[f64]>,
        pme_efield: Option<&[Vec3]>,
        out_forces: &mut [Vec3],
        out_env_forces: Option<&mut [Vec3]>,
        out_virial: &mut [[f64; 3]; 3],
    ) -> Result<f64, String> {
        let _guard = self.call_lock.lock().map_err(|_| "ShmExternalForce mutex poisoned")?;
        let n = self.subset.len();
        if subset_positions.len() != n || out_forces.len() != n {
            return Err("ShmExternalForce subset length mismatch".into());
        }
        let n_env = env_indices.len();
        if self.abi_version >= EXTERNAL_FORCE_SHM_ABI_V2 {
            if n_env > self.max_env {
                return Err(format!(
                    "ML/MM shm v2 environment atom count ({n_env}) exceeds max_env ({}); increase max_env on MLMMForceServer",
                    self.max_env
                ));
            }
            if env_positions.len() != n_env || env_charges.len() != n_env {
                return Err("ShmExternalForce v2 env slice length mismatch".into());
            }
            if let Some(ref ef) = out_env_forces
                && ef.len() != n_env
            {
                return Err("ShmExternalForce v2 out_env_forces length mismatch".into());
            }
        }
        let seq = self.req_seq.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
        let cell6 = [
            cell.diagonal[0],
            cell.diagonal[1],
            cell.diagonal[2],
            cell.tilt[0],
            cell.tilt[1],
            cell.tilt[2],
        ];
        unsafe {
            *(self.region.ptr.add(20) as *mut u32) = seq;
            let c_ptr = self.region.ptr.add(24) as *mut f64;
            for (k, &v) in cell6.iter().enumerate() {
                *c_ptr.add(k) = v;
            }
            let p_ptr = self.region.ptr.add(self.pos_off) as *mut f64;
            for (i, p) in subset_positions.iter().enumerate() {
                *p_ptr.add(3 * i) = p[0];
                *p_ptr.add(3 * i + 1) = p[1];
                *p_ptr.add(3 * i + 2) = p[2];
            }
            if self.abi_version >= EXTERNAL_FORCE_SHM_ABI_V2 {
                *(self.region.ptr.add(self.v2_off + 4) as *mut u32) = n_env as u32;
                let ei_ptr = self.region.ptr.add(self.env_idx_off) as *mut u32;
                let ep_ptr = self.region.ptr.add(self.env_pos_off) as *mut f64;
                let eq_ptr = self.region.ptr.add(self.env_q_off) as *mut f64;
                for j in 0..n_env {
                    *ei_ptr.add(j) = env_indices[j] as u32;
                    let pj = env_positions[j];
                    *ep_ptr.add(3 * j) = pj[0];
                    *ep_ptr.add(3 * j + 1) = pj[1];
                    *ep_ptr.add(3 * j + 2) = pj[2];
                    *eq_ptr.add(j) = env_charges[j];
                }
            }
            if self.abi_version >= EXTERNAL_FORCE_SHM_ABI_V3 {
                if let (Some(phi), Some(ef)) = (pme_phi, pme_efield)
                    && phi.len() == n
                    && ef.len() == n
                {
                    *(self.region.ptr.add(self.v3_off) as *mut u32) = 1;
                    let phi_ptr = self.region.ptr.add(self.pme_phi_off) as *mut f64;
                    let ef_ptr = self.region.ptr.add(self.pme_efield_off) as *mut f64;
                    for i in 0..n {
                        *phi_ptr.add(i) = phi[i];
                        *ef_ptr.add(3 * i) = ef[i][0];
                        *ef_ptr.add(3 * i + 1) = ef[i][1];
                        *ef_ptr.add(3 * i + 2) = ef[i][2];
                    }
                } else {
                    *(self.region.ptr.add(self.v3_off) as *mut u32) = 0;
                }
            }
        }
        let st_atom = self.state_atomic();
        st_atom.store(SHM_STATE_REQ_READY, Ordering::Release);

        let deadline = Instant::now() + Duration::from_millis(self.timeout_ms);
        let mut spins = 0u32;
        loop {
            let st = st_atom.load(Ordering::Acquire);
            if st == SHM_STATE_RESP_READY {
                let resp_seq = unsafe { *(self.region.ptr.add(20) as *const u32) };
                if resp_seq == seq {
                    break;
                }
                // Stale response from a previously timed-out call; ignore and wait
                st_atom.store(SHM_STATE_REQ_READY, Ordering::Release);
            }
            if st == SHM_STATE_ERROR {
                st_atom.store(SHM_STATE_IDLE, Ordering::Release);
                return Err(format!("ML/MM server '{}' reported evaluation error", self.name));
            }
            if st == SHM_STATE_SHUTDOWN {
                return Err(format!("ML/MM server '{}' shut down unexpectedly", self.name));
            }
            if Instant::now() >= deadline {
                return Err(format!(
                    "ML/MM server '{}' timed out after {} ms",
                    self.name, self.timeout_ms
                ));
            }
            spins = spins.wrapping_add(1);
            if spins < 2000 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }

        let energy = unsafe { *(self.region.ptr.add(72) as *const f64) };
        if !energy.is_finite() {
            st_atom.store(SHM_STATE_IDLE, Ordering::Release);
            return Err("ML/MM server returned non-finite energy".into());
        }
        unsafe {
            let v_ptr = self.region.ptr.add(80) as *const f64;
            for (a, row) in out_virial.iter_mut().enumerate() {
                for (b, slot) in row.iter_mut().enumerate() {
                    let v = *v_ptr.add(3 * a + b);
                    if !v.is_finite() {
                        st_atom.store(SHM_STATE_IDLE, Ordering::Release);
                        return Err("ML/MM server returned non-finite virial".into());
                    }
                    *slot = v;
                }
            }
            let f_ptr = self.region.ptr.add(self.frc_off) as *const f64;
            for (i, fvec) in out_forces.iter_mut().enumerate().take(n) {
                for (a, slot) in fvec.iter_mut().enumerate() {
                    let f = *f_ptr.add(3 * i + a);
                    if !f.is_finite() {
                        st_atom.store(SHM_STATE_IDLE, Ordering::Release);
                        return Err(format!(
                            "ML/MM server returned non-finite force on subset atom {i}"
                        ));
                    }
                    *slot = f;
                }
            }
            if self.abi_version >= EXTERNAL_FORCE_SHM_ABI_V2
                && let Some(out_ef) = out_env_forces
            {
                let ef_ptr = self.region.ptr.add(self.env_frc_off) as *const f64;
                for (j, fvec) in out_ef.iter_mut().enumerate().take(n_env) {
                    for (a, slot) in fvec.iter_mut().enumerate() {
                        let f = *ef_ptr.add(3 * j + a);
                        if !f.is_finite() {
                            st_atom.store(SHM_STATE_IDLE, Ordering::Release);
                            return Err(format!(
                                "ML/MM server returned non-finite reaction force on env atom {j}"
                            ));
                        }
                        *slot = f;
                    }
                }
            }
            if self.abi_version >= EXTERNAL_FORCE_SHM_ABI_V3
                && let Some(q_off) = self.ml_q_off
            {
                let has_ml_q = *(self.region.ptr.add(self.v3_off + 4) as *const u32);
                if has_ml_q != 0 {
                    let mq_ptr = self.region.ptr.add(q_off) as *const f64;
                    let mut qs = Vec::with_capacity(n);
                    for i in 0..n {
                        let qi = *mq_ptr.add(i);
                        if !qi.is_finite() {
                            st_atom.store(SHM_STATE_IDLE, Ordering::Release);
                            return Err(format!(
                                "ML/MM server '{}' returned non-finite ML charge on subset atom {i}",
                                self.name
                            ));
                        }
                        qs.push(qi);
                    }
                    if let Ok(mut guard) = self.last_ml_charges.lock() {
                        *guard = Some(qs);
                    }
                } else if let Ok(mut guard) = self.last_ml_charges.lock() {
                    *guard = None;
                }
            }
        }
        st_atom.store(SHM_STATE_IDLE, Ordering::Release);
        Ok(energy)
    }
}

impl Drop for ShmExternalForce {
    fn drop(&mut self) {
        self.state_atomic().store(SHM_STATE_SHUTDOWN, Ordering::Release);
    }
}

impl ExternalForceProvider for ShmExternalForce {
    fn name(&self) -> &str {
        &self.name
    }

    fn subset_atoms(&self) -> &[usize] {
        &self.subset
    }

    fn env_cutoff_nm(&self) -> Option<f64> {
        self.env_cutoff
    }

    fn pme_enabled(&self) -> bool {
        self.abi_version >= EXTERNAL_FORCE_SHM_ABI_V3
    }

    fn pme_ml_charges(&self, out_ml_charges: &mut [f64]) -> bool {
        if let Ok(guard) = self.last_ml_charges.lock()
            && let Some(ref qs) = *guard
            && qs.len() == out_ml_charges.len()
        {
            out_ml_charges.copy_from_slice(qs);
            return true;
        }
        false
    }

    fn evaluate(
        &self,
        cell: Cell,
        subset_positions: &[Vec3],
        out_forces: &mut [Vec3],
        out_virial: &mut [[f64; 3]; 3],
    ) -> Result<f64, String> {
        self.evaluate_internal(
            cell,
            subset_positions,
            &[],
            &[],
            &[],
            None,
            None,
            out_forces,
            None,
            out_virial,
        )
    }

    fn evaluate_with_env(
        &self,
        cell: Cell,
        subset_positions: &[Vec3],
        env_indices: &[usize],
        env_positions: &[Vec3],
        env_charges: &[f64],
        out_forces: &mut [Vec3],
        out_env_forces: &mut [Vec3],
        out_virial: &mut [[f64; 3]; 3],
    ) -> Result<f64, String> {
        if self.abi_version >= EXTERNAL_FORCE_SHM_ABI_V2 {
            self.evaluate_internal(
                cell,
                subset_positions,
                env_indices,
                env_positions,
                env_charges,
                None,
                None,
                out_forces,
                Some(out_env_forces),
                out_virial,
            )
        } else {
            for f in out_env_forces.iter_mut() {
                *f = [0.0; 3];
            }
            self.evaluate(cell, subset_positions, out_forces, out_virial)
        }
    }

    fn evaluate_with_env_pme(
        &self,
        cell: Cell,
        subset_positions: &[Vec3],
        env_indices: &[usize],
        env_positions: &[Vec3],
        env_charges: &[f64],
        pme_phi: &[f64],
        pme_efield: &[Vec3],
        out_forces: &mut [Vec3],
        out_env_forces: &mut [Vec3],
        out_virial: &mut [[f64; 3]; 3],
    ) -> Result<f64, String> {
        if self.abi_version >= EXTERNAL_FORCE_SHM_ABI_V3 {
            self.evaluate_internal(
                cell,
                subset_positions,
                env_indices,
                env_positions,
                env_charges,
                Some(pme_phi),
                Some(pme_efield),
                out_forces,
                Some(out_env_forces),
                out_virial,
            )
        } else {
            self.evaluate_with_env(
                cell,
                subset_positions,
                env_indices,
                env_positions,
                env_charges,
                out_forces,
                out_env_forces,
                out_virial,
            )
        }
    }
}
