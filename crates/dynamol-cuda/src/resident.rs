//! Safe RAII Rust wrapper for the GPU-resident full-force-field MD engine (`resident_m3.cu`).

use crate::m3::{AngleGpu, BondGpu, DihedralGpu};
use dynamol_core::{Cell, Vec3};
use std::ffi::c_void;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Pair14Gpu {
    pub i: i32,
    pub j: i32,
    pub sigma: f64,
    pub epsilon: f64,
    pub fudge_qq: f64,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ResidentEnergies {
    pub bond: f64,
    pub angle: f64,
    pub dihedral: f64,
    pub lj_sr: f64,
    pub lj_14: f64,
    pub coul_sr: f64,
    pub coul_excl_14: f64,
    pub coul_recip: f64,
    pub slab_3dc: f64,
    pub z_walls: f64,
    pub coul_self: f64,
}

impl ResidentEnergies {
    pub fn total_potential(&self) -> f64 {
        self.bond
            + self.angle
            + self.dihedral
            + self.lj_sr
            + self.lj_14
            + self.coul_sr
            + self.coul_excl_14
            + self.coul_recip
            + self.slab_3dc
            + self.z_walls
            + self.coul_self
    }
}

unsafe extern "C" {
    #[allow(clippy::too_many_arguments)]
    fn dynamol_cuda_resident_create(
        n_atoms: i32,
        h_pos: *const f64,
        h_vel: *const f64,
        h_inv_m: *const f64,
        h_q: *const f64,
        h_atype: *const i32,
        n_types: i32,
        h_type_sig: *const f64,
        h_type_eps: *const f64,
        h_wsig: *const f64,
        h_weps: *const f64,
        h_excl_off: *const i32,
        h_excl_idx: *const i32,
        n_excl_idx: i32,
        h_bonds: *const BondGpu,
        n_bonds: i32,
        h_angles: *const AngleGpu,
        n_angles: i32,
        h_dihs: *const DihedralGpu,
        n_dihs: i32,
        h_pairs: *const Pair14Gpu,
        n_pairs: i32,
        cell_params: *const f64,
        rc: f64,
        beta: f64,
        nx: i32,
        ny: i32,
        nz: i32,
        ewald_zfac: f64,
        enable_3dc: i32,
        enable_walls: i32,
        wall_rho: f64,
        wall_r_linpot: f64,
    ) -> *mut c_void;

    fn dynamol_cuda_resident_eval_and_step(
        ptr: *mut c_void,
        do_step: i32,
        dt: f64,
        v_scale: f64,
        h_energies_out: *mut f64,
        h_err_out: *mut u32,
        h_vram_out: *mut u64,
    ) -> i32;

    fn dynamol_cuda_resident_destroy(ptr: *mut c_void);
}

pub struct ResidentGpuEngine {
    ptr: *mut c_void,
}

impl ResidentGpuEngine {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        positions: &[Vec3],
        velocities: &[Vec3],
        masses: &[f64],
        charges: &[f64],
        atom_types: &[i32],
        type_sig: &[f64],
        type_eps: &[f64],
        wall_sig: &[f64],
        wall_eps: &[f64],
        excl_off: &[i32],
        excl_idx: &[i32],
        bonds: &[BondGpu],
        angles: &[AngleGpu],
        dihedrals: &[DihedralGpu],
        pairs_14: &[Pair14Gpu],
        cell: Cell,
        rc: f64,
        beta: f64,
        spme_grid: [usize; 3],
        ewald_zfac: f64,
        enable_3dc: bool,
        enable_walls: bool,
        wall_rho: f64,
        wall_r_linpot: f64,
    ) -> Result<Self, String> {
        let n = positions.len();
        let mut pos_flat = Vec::with_capacity(n * 3);
        let mut vel_flat = Vec::with_capacity(n * 3);
        let mut inv_m = Vec::with_capacity(n);
        for i in 0..n {
            pos_flat.extend_from_slice(&positions[i]);
            vel_flat.extend_from_slice(&velocities[i]);
            inv_m.push(1.0 / masses[i]);
        }
        let c = [
            cell.diagonal[0],
            cell.diagonal[1],
            cell.diagonal[2],
            cell.tilt[0],
            cell.tilt[1],
            cell.tilt[2],
        ];
        let ptr = unsafe {
            dynamol_cuda_resident_create(
                n as i32,
                pos_flat.as_ptr(),
                vel_flat.as_ptr(),
                inv_m.as_ptr(),
                charges.as_ptr(),
                atom_types.as_ptr(),
                type_sig.len() as i32,
                type_sig.as_ptr(),
                type_eps.as_ptr(),
                wall_sig.as_ptr(),
                wall_eps.as_ptr(),
                excl_off.as_ptr(),
                if excl_idx.is_empty() { std::ptr::null() } else { excl_idx.as_ptr() },
                excl_idx.len() as i32,
                if bonds.is_empty() { std::ptr::null() } else { bonds.as_ptr() },
                bonds.len() as i32,
                if angles.is_empty() { std::ptr::null() } else { angles.as_ptr() },
                angles.len() as i32,
                if dihedrals.is_empty() { std::ptr::null() } else { dihedrals.as_ptr() },
                dihedrals.len() as i32,
                if pairs_14.is_empty() { std::ptr::null() } else { pairs_14.as_ptr() },
                pairs_14.len() as i32,
                c.as_ptr(),
                rc,
                beta,
                spme_grid[0] as i32,
                spme_grid[1] as i32,
                spme_grid[2] as i32,
                ewald_zfac,
                i32::from(enable_3dc),
                i32::from(enable_walls),
                wall_rho,
                wall_r_linpot,
            )
        };
        if ptr.is_null() {
            return Err("failed to initialize ResidentGpuEngine".into());
        }
        Ok(Self { ptr })
    }

    /// Evaluate full force field on GPU and optionally advance one resident Leap-frog step.
    /// Returns `(energies, board_vram_used_bytes)`.
    pub fn eval_and_step(
        &mut self,
        do_step: bool,
        dt: f64,
        v_scale: f64,
    ) -> Result<(ResidentEnergies, u64), String> {
        let mut e = [0.0f64; 11];
        let mut err = 0u32;
        let mut vram = 0u64;
        let st = unsafe {
            dynamol_cuda_resident_eval_and_step(
                self.ptr,
                i32::from(do_step),
                dt,
                v_scale,
                e.as_mut_ptr(),
                &mut err,
                &mut vram,
            )
        };
        if st != 0 {
            return Err(format!("ResidentGpuEngine CUDA error status {st}"));
        }
        if err != 0 {
            return Err(format!(
                "ResidentGpuEngine hardware safety guard triggered (flags={err})"
            ));
        }
        Ok((
            ResidentEnergies {
                bond: e[0],
                angle: e[1],
                dihedral: e[2],
                lj_sr: e[3],
                lj_14: e[4],
                coul_sr: e[5],
                coul_excl_14: e[6],
                coul_recip: e[7],
                slab_3dc: e[8],
                z_walls: e[9],
                coul_self: e[10],
            },
            vram,
        ))
    }
}

impl Drop for ResidentGpuEngine {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { dynamol_cuda_resident_destroy(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}
