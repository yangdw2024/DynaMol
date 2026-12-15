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
/// Required exported C symbols:
/// - `u32 dynamol_external_force_abi_version(void)` (must return `1`)
/// - `i32 dynamol_external_force_eval(u32 n_subset, const u32* idx, const f64* pos, const f64* cell6, void* ud, f64* e, f64* f, f64* v9)`
///
/// Optional exported C symbols:
/// - `void* dynamol_external_force_init(const char* config_utf8)`
/// - `void dynamol_external_force_destroy(void* user_data)`
pub struct DynamicLibExternalForce {
    name: String,
    subset: Vec<usize>,
    subset_u32: Vec<u32>,
    lib_handle: usize,
    eval_fn: ExternalForceCallback,
    destroy_fn: Option<unsafe extern "C" fn(*mut c_void)>,
    user_data: usize,
    call_lock: Mutex<()>,
}

impl DynamicLibExternalForce {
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
        if abi_ver != EXTERNAL_FORCE_ABI_VERSION {
            unsafe { os_dl::close(handle) };
            return Err(format!(
                "plugin '{}' ABI version mismatch: got {abi_ver}, expected {EXTERNAL_FORCE_ABI_VERSION}",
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

        let subset_u32 = subset.iter().map(|&i| i as u32).collect();
        Ok(Self {
            name: path
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "external_lib".into()),
            subset,
            subset_u32,
            lib_handle: handle as usize,
            eval_fn,
            destroy_fn,
            user_data,
            call_lock: Mutex::new(()),
        })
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
        if !energy.is_finite() {
            return Err(format!("dynamic plugin '{}' returned non-finite energy", self.name));
        }
        for i in 0..n {
            for a in 0..3 {
                let f = flat_forces[3 * i + a];
                if !f.is_finite() {
                    return Err(format!(
                        "dynamic plugin '{}' returned non-finite force on subset atom {i}",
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
                    return Err(format!("dynamic plugin '{}' returned non-finite virial", self.name));
                }
                out_virial[a][b] = v;
            }
        }
        Ok(energy)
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
    timeout_ms: u64,
    region: os_mmap::MmapRegion,
    req_seq: AtomicU32,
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

        let (v2_off, max_env, env_cutoff, env_idx_off, env_pos_off, env_q_off, env_frc_off, v3_off, pme_phi_off, pme_efield_off) =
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
                    (v2_off, max_env, Some(rc), e_idx, e_pos, e_q, e_frc, v3_off, pme_phi_off, pme_efield_off)
                } else {
                    (v2_off, max_env, Some(rc), e_idx, e_pos, e_q, e_frc, 0, 0, 0)
                }
            } else {
                (total_v1, 0, None, 0, 0, 0, 0, 0, 0, 0)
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
            timeout_ms: timeout_ms.max(100),
            region,
            req_seq: AtomicU32::new(0),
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
