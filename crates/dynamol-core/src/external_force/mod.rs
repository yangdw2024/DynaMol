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


include!("onnx.rs");
include!("shm.rs");
