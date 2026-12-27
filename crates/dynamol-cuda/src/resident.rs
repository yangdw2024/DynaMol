//! Safe RAII Rust wrapper for the GPU-resident full-force-field MD engine (`resident_m3.cu`).
//! Supports both golden `f64` mode (`CUFFT_Z2Z`) and fast mixed `f32`/`f64` mode
//! (cached device-side Verlet neighbor list + `CUFFT_C2C` + GPU LINCS + V-rescale/C-rescale).

pub use crate::m3::{AngleGpu, BondGpu, DihedralGpu};
use dynamol_core::{Cell, Vec3};
use std::ffi::c_void;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct UbAngleGpu {
    pub i: i32,
    pub j: i32,
    pub k: i32,
    pub theta0: f64,
    pub k_theta: f64,
    pub r13_0: f64,
    pub k_ub: f64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RbDihedralGpu {
    pub i: i32,
    pub j: i32,
    pub k: i32,
    pub l: i32,
    pub c: [f64; 6],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct HarmonicImproperGpu {
    pub i: i32,
    pub j: i32,
    pub k: i32,
    pub l: i32,
    pub xi0: f64,
    pub k_xi: f64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Pair14Gpu {
    pub i: i32,
    pub j: i32,
    pub sigma: f64,
    pub epsilon: f64,
    pub fudge_qq: f64,
    pub c6: f64,
    pub c12: f64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LincsGpu {
    pub i: i32,
    pub j: i32,
    pub length: f64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SettleGpu {
    pub ow: i32,
    pub hw1: i32,
    pub hw2: i32,
    pub d_oh: f64,
    pub d_hh: f64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VSiteGpu {
    pub vsite: i32,
    pub i: i32,
    pub j: i32,
    pub k: i32,
    pub l: i32,
    pub kind: i32,
    pub a: f64,
    pub b: f64,
    pub c: f64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PosResGpu {
    pub atom: i32,
    pub _pad: i32,
    pub ref_pos: [f64; 3],
    pub fc: [f64; 3],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CmapGpu {
    pub i: i32,
    pub j: i32,
    pub k: i32,
    pub l: i32,
    pub m: i32,
    pub grid_offset: i32,
    pub n_phi: i32,
    pub n_psi: i32,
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
    pub posres: f64,
    pub umbrella: f64,
    pub metad: f64,
    pub dhdl_vdw: f64,
    pub dhdl_coul: f64,
    pub kinetic_kj: f64,
    pub virial: [[f64; 3]; 3],
    pub ke_diag: [f64; 3],
    pub ke_offdiag: [f64; 3],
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
            + self.posres
            + self.umbrella
            + self.metad
    }
}

unsafe extern "C" {
    fn dynamol_cuda_get_device_count(count_out: *mut i32) -> i32;
    fn dynamol_cuda_set_device(device_id: i32) -> i32;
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
        h_ub_angles: *const UbAngleGpu,
        n_ub_angles: i32,
        h_dihs: *const DihedralGpu,
        n_dihs: i32,
        h_rb_dihs: *const RbDihedralGpu,
        n_rb_dihs: i32,
        h_harm_imps: *const HarmonicImproperGpu,
        n_harm_imps: i32,
        h_pairs: *const Pair14Gpu,
        n_pairs: i32,
        h_lincs: *const LincsGpu,
        n_lincs: i32,
        h_settles: *const SettleGpu,
        n_settles: i32,
        h_vsites: *const VSiteGpu,
        n_vsites: i32,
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
        fast_mode: i32,
        nstlist: i32,
        remove_com_mode: i32,
        lj_shift: i32,
        coul_shift: i32,
        comb_rule: i32,
        lj_rswitch: f64,
    ) -> *mut c_void;

    fn dynamol_cuda_resident_apply_thermo_baro(
        ptr: *mut c_void,
        v_scale: f64,
        mu_xy: f64,
        mu_z: f64,
        scale_vel: i32,
    ) -> i32;

    fn dynamol_cuda_resident_apply_thermo_baro_aniso(
        ptr: *mut c_void,
        v_scale: f64,
        mat6: *const f64,
        scale_vel: i32,
    ) -> i32;

    fn dynamol_cuda_resident_eval_and_step(
        ptr: *mut c_void,
        do_step: i32,
        dt: f64,
        v_scale: f64,
        mu_xy: f64,
        mu_z: f64,
        h_energies_out: *mut f64,
        h_ke_out: *mut f64,
        h_virial6_out: *mut f64,
        h_ke_diag3_out: *mut f64,
        h_err_out: *mut u32,
        h_vram_out: *mut u64,
    ) -> i32;

    fn dynamol_cuda_resident_run_burst(
        ptr: *mut c_void,
        n_steps: i32,
        dt: f64,
        v_scale: f64,
        mu_xy: f64,
        mu_z: f64,
        h_energies_out: *mut f64,
        h_ke_out: *mut f64,
        h_virial6_out: *mut f64,
        h_ke_diag3_out: *mut f64,
        h_err_out: *mut u32,
        h_vram_out: *mut u64,
    ) -> i32;

    fn dynamol_cuda_resident_get_forces(ptr: *mut c_void, h_forces_out: *mut f64) -> i32;

    fn dynamol_cuda_resident_get_state(
        ptr: *mut c_void,
        h_pos_out: *mut f64,
        h_vel_out: *mut f64,
        h_cell_out: *mut f64,
    ) -> i32;

    fn dynamol_cuda_resident_minimize_step(
        ptr: *mut c_void,
        step_nm: f64,
        max_disp_nm: f64,
    ) -> i32;

    fn dynamol_cuda_resident_set_evap_watch(
        ptr: *mut c_void,
        h_mol_ranges_flat: *const i32,
        n_mols: i32,
        z_absorb_nm: f64,
    ) -> i32;

    fn dynamol_cuda_resident_probe_evap(ptr: *mut c_void, h_hit_out: *mut i32) -> i32;

    fn dynamol_cuda_resident_get_nb_stats(
        ptr: *mut c_void,
        total_out: *mut u64,
        disp_out: *mut u64,
    );

    fn dynamol_cuda_resident_set_posres(
        ptr: *mut c_void,
        h_posres: *const PosResGpu,
        n_posres: i32,
    ) -> i32;

    fn dynamol_cuda_resident_set_cmaps(
        ptr: *mut c_void,
        h_cmaps: *const CmapGpu,
        n_cmaps: i32,
        h_coeffs: *const f64,
        n_coeffs_doubles: i32,
    ) -> i32;

    fn dynamol_cuda_resident_set_umbrella(
        ptr: *mut c_void,
        h_a: *const i32,
        h_wa: *const f64,
        n_a: i32,
        h_b: *const i32,
        h_wb: *const f64,
        n_b: i32,
        z0: f64,
        k_umb: f64,
    ) -> i32;

    fn dynamol_cuda_resident_set_umbrella_params(
        ptr: *mut c_void,
        z0: f64,
        k_umb: f64,
    ) -> i32;

    fn dynamol_cuda_resident_get_umbrella_cv(
        ptr: *mut c_void,
        h_cv_out: *mut f64,
    ) -> i32;

    fn dynamol_cuda_resident_set_metad(
        ptr: *mut c_void,
        cv_kind: i32,
        periodic: i32,
        h_atoms4: *const i32,
        h_a: *const i32,
        h_wa: *const f64,
        n_a: i32,
        h_b: *const i32,
        h_wb: *const f64,
        n_b: i32,
        h_hills3: *const f64,
        n_hills: i32,
    ) -> i32;

    fn dynamol_cuda_resident_set_metad_hills(
        ptr: *mut c_void,
        h_hills3: *const f64,
        n_hills: i32,
    ) -> i32;

    fn dynamol_cuda_resident_get_metad_cv(ptr: *mut c_void, h_cv_out: *mut f64) -> i32;
    fn dynamol_cuda_resident_set_metad2d(
        ptr: *mut c_void,
        cv_kind0: i32,
        periodic0: i32,
        h_atoms0_4: *const i32,
        h_a0: *const i32,
        h_wa0: *const f64,
        n_a0: i32,
        h_b0: *const i32,
        h_wb0: *const f64,
        n_b0: i32,
        cv_kind1: i32,
        periodic1: i32,
        h_atoms1_4: *const i32,
        h_a1: *const i32,
        h_wa1: *const f64,
        n_a1: i32,
        h_b1: *const i32,
        h_wb1: *const f64,
        n_b1: i32,
        h_hills5: *const f64,
        n_hills: i32,
    ) -> i32;
    fn dynamol_cuda_resident_set_metad2d_hills(
        ptr: *mut c_void,
        h_hills5: *const f64,
        n_hills: i32,
    ) -> i32;
    fn dynamol_cuda_resident_get_metad2d_cv(ptr: *mut c_void, h_cv2_out: *mut f64) -> i32;
    fn dynamol_cuda_resident_gather_subset_pos(
        ptr: *mut c_void,
        h_subset_idx: *const i32,
        n_subset: i32,
        h_pos_out: *mut f64,
        h_cell6_out: *mut f64,
    ) -> i32;
    fn dynamol_cuda_resident_gather_pme_potential(
        ptr: *mut c_void,
        h_subset_idx: *const i32,
        n_subset: i32,
        h_phi_out: *mut f64,
        h_efield_out: *mut f64,
    ) -> i32;
    fn dynamol_cuda_resident_set_charges(
        ptr: *mut c_void,
        h_q: *const f64,
        n_atoms: i32,
    ) -> i32;
    fn dynamol_cuda_resident_set_spme_zero_net_force(
        ptr: *mut c_void,
        enabled: i32,
    ) -> i32;
    fn dynamol_cuda_resident_zero_net_force(ptr: *mut c_void) -> i32;
    fn dynamol_cuda_resident_apply_pme_ml_backreaction(
        ptr: *mut c_void,
        h_subset_idx: *const i32,
        h_ml_charges: *const f64,
        n_subset: i32,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn dynamol_cuda_resident_gather_env_atoms(
        ptr: *mut c_void,
        h_subset_idx: *const i32,
        n_subset: i32,
        env_cutoff_nm: f64,
        h_sub_pos_out: *mut f64,
        h_cell6_out: *mut f64,
        h_n_env_out: *mut i32,
        h_env_idx_out: *mut i32,
        h_env_pos_out: *mut f64,
        h_env_q_out: *mut f64,
        out_cap: i32,
    ) -> i32;
    fn dynamol_cuda_resident_read_gathered_env(
        ptr: *mut c_void,
        n_env: i32,
        h_env_idx_out: *mut i32,
        h_env_pos_out: *mut f64,
        h_env_q_out: *mut f64,
    ) -> i32;
    fn dynamol_cuda_resident_add_subset_forces(
        ptr: *mut c_void,
        h_subset_idx: *const i32,
        n_subset: i32,
        h_forces_in: *const f64,
        h_vir6_in: *const f64,
    ) -> i32;
    fn dynamol_cuda_resident_integrate_f64(
        ptr: *mut c_void,
        dt: f64,
        v_scale: f64,
        mu_xy: f64,
        mu_z: f64,
        h_ke_out: *mut f64,
        h_virial6_out: *mut f64,
        h_ke_diag3_out: *mut f64,
        h_err_out: *mut u32,
    ) -> i32;

    #[allow(clippy::too_many_arguments)]
    fn dynamol_cuda_resident_set_alchemical(
        ptr: *mut c_void,
        h_mask: *const u8,
        h_q_orig: *const f64,
        n_atoms: i32,
        lambda_vdw: f64,
        lambda_coul: f64,
        sc_alpha: f64,
        sc_power: i32,
        sc_sigma: f64,
        sc_coul: i32,
        couple_intramol: i32,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn dynamol_cuda_resident_set_rest2_params(
        ptr: *mut c_void,
        h_q: *const f64,
        n_atoms: i32,
        h_pair_c6: *const f64,
        h_pair_c12: *const f64,
        h_bonds: *const BondGpu,
        n_bonds: i32,
        h_angles: *const AngleGpu,
        n_angles: i32,
        h_ub_angles: *const UbAngleGpu,
        n_ub_angles: i32,
        h_dihs: *const DihedralGpu,
        n_dihs: i32,
        h_rb_dihs: *const RbDihedralGpu,
        n_rb_dihs: i32,
        h_harm_imps: *const HarmonicImproperGpu,
        n_harm_imps: i32,
        h_pairs: *const Pair14Gpu,
        n_pairs: i32,
    ) -> i32;

    #[allow(clippy::too_many_arguments)]
    fn dynamol_cuda_resident_register_rest2_state(
        ptr: *mut c_void,
        state_id: i32,
        h_q: *const f64,
        n_atoms: i32,
        h_pair_c6: *const f64,
        h_pair_c12: *const f64,
        h_bonds: *const BondGpu,
        n_bonds: i32,
        h_angles: *const AngleGpu,
        n_angles: i32,
        h_ub_angles: *const UbAngleGpu,
        n_ub_angles: i32,
        h_dihs: *const DihedralGpu,
        n_dihs: i32,
        h_rb_dihs: *const RbDihedralGpu,
        n_rb_dihs: i32,
        h_harm_imps: *const HarmonicImproperGpu,
        n_harm_imps: i32,
        h_pairs: *const Pair14Gpu,
        n_pairs: i32,
    ) -> i32;

    fn dynamol_cuda_resident_select_rest2_state(ptr: *mut c_void, state_id: i32) -> i32;

    #[allow(clippy::too_many_arguments)]
    fn dynamol_cuda_resident_register_alchemical_states(
        ptr: *mut c_void,
        h_mask: *const u8,
        h_q_orig: *const f64,
        n_atoms: i32,
        h_lam_vdw: *const f64,
        h_lam_coul: *const f64,
        n_states: i32,
        sc_alpha: f64,
        sc_power: i32,
        sc_sigma: f64,
        sc_coul: i32,
        couple_intramol: i32,
    ) -> i32;

    fn dynamol_cuda_resident_select_alchemical_state(ptr: *mut c_void, state_id: i32) -> i32;

    fn dynamol_cuda_resident_graph_stats(
        ptr: *mut c_void,
        out_captures: *mut u64,
        out_launches: *mut u64,
    ) -> i32;

    fn dynamol_cuda_resident_set_pair_matrix(
        ptr: *mut c_void,
        h_pair_c6: *const f64,
        h_pair_c12: *const f64,
    ) -> i32;

    fn dynamol_cuda_resident_set_lincs_params(
        ptr: *mut c_void,
        order: i32,
        iterations: i32,
    ) -> i32;

    fn dynamol_cuda_resident_set_frame(
        ptr: *mut c_void,
        h_pos: *const f64,
        cell_params: *const f64,
    ) -> i32;

    fn dynamol_cuda_resident_prepare_io(ptr: *mut c_void) -> i32;

    fn dynamol_cuda_resident_queue_pos_copy(ptr: *mut c_void, slot: i32) -> i32;

    fn dynamol_cuda_resident_collect_pos_copy(
        ptr: *mut c_void,
        slot: i32,
        h_pos_out: *mut f64,
        h_cell_out: *mut f64,
    ) -> i32;

    fn dynamol_cuda_resident_destroy(ptr: *mut c_void);
}

pub struct ResidentGpuEngine {
    ptr: *mut c_void,
    n_atoms: usize,
    n_types: usize,
    rc: f64,
    enable_3dc: bool,
    enable_walls: bool,
    init_diag: [f64; 3],
    io_slot_in_flight: [bool; 2],
    env_idx_scratch: Vec<i32>,
    env_pos_scratch: Vec<f64>,
    env_q_scratch: Vec<f64>,
}

// Each ResidentGpuEngine owns exclusive device allocations, non-blocking CUDA streams,
// and cuFFT plans; transferring exclusive ownership across host threads is safe.
unsafe impl Send for ResidentGpuEngine {}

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
        ub_angles: &[UbAngleGpu],
        dihedrals: &[DihedralGpu],
        rb_dihedrals: &[RbDihedralGpu],
        harm_impropers: &[HarmonicImproperGpu],
        pairs_14: &[Pair14Gpu],
        lincs: &[LincsGpu],
        settles: &[SettleGpu],
        vsites: &[VSiteGpu],
        cell: Cell,
        rc: f64,
        beta: f64,
        spme_grid: [usize; 3],
        ewald_zfac: f64,
        enable_3dc: bool,
        enable_walls: bool,
        wall_rho: f64,
        wall_r_linpot: f64,
        fast_mode: bool,
        nstlist: usize,
        remove_com_mode: u8,
        lj_shift: bool,
        coul_shift: bool,
        comb_rule: u8,
        lj_rswitch: f64,
    ) -> Result<Self, String> {
        let n = positions.len();
        if n == 0 {
            return Err("ResidentGpuEngine requires at least 1 atom".into());
        }
        if velocities.len() != n
            || masses.len() != n
            || charges.len() != n
            || atom_types.len() != n
            || wall_sig.len() != n
            || wall_eps.len() != n
            || excl_off.len() != n + 1
        {
            return Err("ResidentGpuEngine per-atom slice length mismatch".into());
        }
        if type_sig.is_empty() || type_sig.len() != type_eps.len() {
            return Err("ResidentGpuEngine atom type parameter length mismatch".into());
        }
        if cell.diagonal.iter().any(|&d| !d.is_finite() || d <= 0.0) {
            return Err("ResidentGpuEngine requires positive finite box lengths".into());
        }
        if cell.tilt.iter().any(|&t| !t.is_finite()) {
            return Err(format!(
                "ResidentGpuEngine requires finite triclinic tilt values, got {:?}",
                cell.tilt
            ));
        }
        let [ax, by, cz] = cell.diagonal;
        let [bx, cx, cy] = cell.tilt;
        if bx.abs() > 0.5 * ax + 1e-9 || cx.abs() > 0.5 * ax + 1e-9 || cy.abs() > 0.5 * by + 1e-9 {
            return Err(format!(
                "ResidentGpuEngine triclinic cell violates reduced skew bounds (|bx|<=0.5ax, |cx|<=0.5ax, |cy|<=0.5by): diag={:?} tilt={:?}",
                cell.diagonal, cell.tilt
            ));
        }
        let h00 = 1.0 / ax;
        let h11 = 1.0 / by;
        let h01 = -bx / (ax * by);
        let h12 = -cy / (by * cz);
        let h02 = (bx * cy - by * cx) / (ax * by * cz);
        let hx = 1.0 / (h00 * h00 + h01 * h01 + h02 * h02).sqrt();
        let hy = 1.0 / (h11 * h11 + h12 * h12).sqrt();
        let min_h = hx.min(hy).min(cz);
        if 2.0 * rc >= min_h {
            return Err(format!(
                "ResidentGpuEngine cutoff {rc} nm exceeds half minimum perpendicular box height {min_h:.4} nm"
            ));
        }
        if (enable_3dc || enable_walls)
            && (cell.tilt[1].abs() > 1e-12 || cell.tilt[2].abs() > 1e-12)
        {
            return Err(format!(
                "ResidentGpuEngine 3dc/Z-walls require c vector perpendicular to XY (cx=cy=0), got {:?}",
                cell.tilt
            ));
        }
        let mut pos_flat = Vec::with_capacity(n * 3);
        let mut vel_flat = Vec::with_capacity(n * 3);
        let mut inv_m = Vec::with_capacity(n);
        for i in 0..n {
            if !masses[i].is_finite() || masses[i] < 0.0 {
                return Err(format!("ResidentGpuEngine invalid mass at atom {i}"));
            }
            pos_flat.extend_from_slice(&positions[i]);
            vel_flat.extend_from_slice(&velocities[i]);
            inv_m.push(if masses[i] > 0.0 { 1.0 / masses[i] } else { 0.0 });
        }
        let mut vsite_seen = vec![false; n];
        for (idx, v) in vsites.iter().enumerate() {
            let arity = match v.kind {
                21 | 22 => 2,
                31 | 32 | 34 => 3,
                42 => 4,
                _ => {
                    return Err(format!("ResidentGpuEngine unsupported VSite kind {}", v.kind));
                }
            };
            let mut active = [v.vsite, v.i, v.j, v.k, v.l];
            let active_slice = &mut active[..(1 + arity)];
            for &a_idx in active_slice.iter() {
                if a_idx < 0 || a_idx as usize >= n {
                    return Err(format!("ResidentGpuEngine invalid VSite index {a_idx} at {idx}"));
                }
            }
            for x in 0..active_slice.len() {
                for y in (x + 1)..active_slice.len() {
                    if active_slice[x] == active_slice[y] {
                        return Err(format!("ResidentGpuEngine duplicate VSite indices at {idx}"));
                    }
                }
            }
            if vsite_seen[v.vsite as usize] {
                return Err(format!("ResidentGpuEngine duplicate VSite target {}", v.vsite));
            }
            if !v.a.is_finite()
                || !v.b.is_finite()
                || !v.c.is_finite()
                || (v.kind == 22 && v.a == 0.0)
                || (v.kind == 32 && v.b <= 0.0)
            {
                return Err(format!("ResidentGpuEngine invalid VSite params at {idx}"));
            }
            if masses[v.vsite as usize] != 0.0 {
                return Err(format!("ResidentGpuEngine VSite target {} must have zero mass", v.vsite));
            }
            vsite_seen[v.vsite as usize] = true;
        }
        for (idx, v) in vsites.iter().enumerate() {
            let arity = match v.kind {
                21 | 22 => 2,
                31 | 32 | 34 => 3,
                42 => 4,
                _ => 0,
            };
            let cats = [v.i, v.j, v.k, v.l];
            for &c_idx in &cats[..arity] {
                if vsite_seen[c_idx as usize] {
                    return Err(format!("ResidentGpuEngine VSite {idx} constructing atom is a virtual site"));
                }
                if masses[c_idx as usize] <= 0.0 {
                    return Err(format!("ResidentGpuEngine VSite {idx} constructing atom has zero mass"));
                }
            }
        }
        for (i, &m) in masses.iter().enumerate() {
            if m == 0.0 && !vsite_seen[i] {
                return Err(format!("ResidentGpuEngine zero mass on non-vsite atom {i}"));
            }
        }
        let mut settle_seen = vec![false; n];
        for (idx, s) in settles.iter().enumerate() {
            if s.ow < 0 || s.hw1 < 0 || s.hw2 < 0
                || s.ow as usize >= n
                || s.hw1 as usize >= n
                || s.hw2 as usize >= n
                || s.ow == s.hw1
                || s.ow == s.hw2
                || s.hw1 == s.hw2
            {
                return Err(format!("ResidentGpuEngine invalid SETTLE indices at {idx}"));
            }
            if vsite_seen[s.ow as usize]
                || vsite_seen[s.hw1 as usize]
                || vsite_seen[s.hw2 as usize]
                || masses[s.ow as usize] <= 0.0
                || masses[s.hw1 as usize] <= 0.0
                || masses[s.hw2 as usize] <= 0.0
            {
                return Err(format!("ResidentGpuEngine SETTLE unit {idx} acts on virtual/zero-mass atom"));
            }
            if settle_seen[s.ow as usize]
                || settle_seen[s.hw1 as usize]
                || settle_seen[s.hw2 as usize]
            {
                return Err(format!(
                    "ResidentGpuEngine SETTLE unit {idx} shares an atom with another SETTLE unit"
                ));
            }
            settle_seen[s.ow as usize] = true;
            settle_seen[s.hw1 as usize] = true;
            settle_seen[s.hw2 as usize] = true;
            if !s.d_oh.is_finite()
                || !s.d_hh.is_finite()
                || s.d_oh <= 0.0
                || s.d_hh <= 0.0
                || s.d_hh >= 2.0 * s.d_oh
            {
                return Err(format!(
                    "ResidentGpuEngine SETTLE unit {idx} violates 0 < dHH < 2*dOH"
                ));
            }
            let mh1 = masses[s.hw1 as usize];
            let mh2 = masses[s.hw2 as usize];
            if (mh1 - mh2).abs() > 1e-5 * mh1.max(mh2) {
                return Err(format!(
                    "ResidentGpuEngine SETTLE unit {idx} requires equal H masses ({mh1} vs {mh2})"
                ));
            }
        }
        for (idx, lc) in lincs.iter().enumerate() {
            if lc.i < 0
                || lc.j < 0
                || lc.i as usize >= n
                || lc.j as usize >= n
                || lc.i == lc.j
            {
                return Err(format!("ResidentGpuEngine invalid LINCS indices at {idx}"));
            }
            if vsite_seen[lc.i as usize]
                || vsite_seen[lc.j as usize]
                || masses[lc.i as usize] <= 0.0
                || masses[lc.j as usize] <= 0.0
            {
                return Err(format!("ResidentGpuEngine LINCS constraint {idx} acts on virtual/zero-mass atom"));
            }
            if settle_seen[lc.i as usize] || settle_seen[lc.j as usize] {
                return Err(format!(
                    "ResidentGpuEngine LINCS constraint {idx} shares an atom with a SETTLE unit"
                ));
            }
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
                if ub_angles.is_empty() { std::ptr::null() } else { ub_angles.as_ptr() },
                ub_angles.len() as i32,
                if dihedrals.is_empty() { std::ptr::null() } else { dihedrals.as_ptr() },
                dihedrals.len() as i32,
                if rb_dihedrals.is_empty() { std::ptr::null() } else { rb_dihedrals.as_ptr() },
                rb_dihedrals.len() as i32,
                if harm_impropers.is_empty() { std::ptr::null() } else { harm_impropers.as_ptr() },
                harm_impropers.len() as i32,
                if pairs_14.is_empty() { std::ptr::null() } else { pairs_14.as_ptr() },
                pairs_14.len() as i32,
                if lincs.is_empty() { std::ptr::null() } else { lincs.as_ptr() },
                lincs.len() as i32,
                if settles.is_empty() { std::ptr::null() } else { settles.as_ptr() },
                settles.len() as i32,
                if vsites.is_empty() { std::ptr::null() } else { vsites.as_ptr() },
                vsites.len() as i32,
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
                i32::from(fast_mode),
                nstlist as i32,
                i32::from(remove_com_mode),
                i32::from(lj_shift),
                i32::from(coul_shift),
                i32::from(comb_rule),
                lj_rswitch,
            )
        };
        if ptr.is_null() {
            return Err("failed to initialize ResidentGpuEngine".into());
        }
        Ok(Self {
            ptr,
            n_atoms: n,
            n_types: type_sig.len(),
            rc,
            enable_3dc,
            enable_walls,
            init_diag: cell.diagonal,
            io_slot_in_flight: [false; 2],
            env_idx_scratch: Vec::new(),
            env_pos_scratch: Vec::new(),
            env_q_scratch: Vec::new(),
        })
    }

    pub fn eval_and_step(
        &mut self,
        do_step: bool,
        dt: f64,
        v_scale: f64,
        mu_xy: f64,
        mu_z: f64,
    ) -> Result<(ResidentEnergies, u64), String> {
        let mut e = [0.0f64; 16];
        let mut ke = 0.0f64;
        let mut v6 = [0.0f64; 6];
        let mut ke6 = [0.0f64; 6];
        let mut err = 0u32;
        let mut vram = 0u64;
        let st = unsafe {
            dynamol_cuda_resident_eval_and_step(
                self.ptr,
                i32::from(do_step),
                dt,
                v_scale,
                mu_xy,
                mu_z,
                e.as_mut_ptr(),
                &mut ke,
                v6.as_mut_ptr(),
                ke6.as_mut_ptr(),
                &mut err,
                &mut vram,
            )
        };
        if st != 0 {
            return Err(format!("ResidentGpuEngine CUDA error status {st}"));
        }
        if err != 0 {
            if (err & 32) != 0 {
                return Err(format!(
                    "ResidentGpuEngine LINCS convergence guard triggered (flags={err})"
                ));
            }
            return Err(format!(
                "ResidentGpuEngine hardware safety guard triggered (flags={err})"
            ));
        }
        let virial = [
            [v6[0], v6[3], v6[4]],
            [v6[3], v6[1], v6[5]],
            [v6[4], v6[5], v6[2]],
        ];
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
                posres: e[11],
                umbrella: e[12],
                metad: e[13],
                dhdl_vdw: e[14],
                dhdl_coul: e[15],
                kinetic_kj: ke,
                virial,
                ke_diag: [ke6[0], ke6[1], ke6[2]],
                ke_offdiag: [ke6[3], ke6[4], ke6[5]],
            },
            vram,
        ))
    }

    pub fn run_burst(
        &mut self,
        n_steps: usize,
        dt: f64,
        v_scale: f64,
        mu_xy: f64,
        mu_z: f64,
    ) -> Result<(ResidentEnergies, u64), String> {
        let mut e = [0.0f64; 16];
        let mut ke = 0.0f64;
        let mut v6 = [0.0f64; 6];
        let mut ke6 = [0.0f64; 6];
        let mut err = 0u32;
        let mut vram = 0u64;
        let st = unsafe {
            dynamol_cuda_resident_run_burst(
                self.ptr,
                n_steps as i32,
                dt,
                v_scale,
                mu_xy,
                mu_z,
                e.as_mut_ptr(),
                &mut ke,
                v6.as_mut_ptr(),
                ke6.as_mut_ptr(),
                &mut err,
                &mut vram,
            )
        };
        if st != 0 {
            return Err(format!("ResidentGpuEngine CUDA burst error status {st}"));
        }
        if err != 0 {
            if (err & 32) != 0 {
                return Err(format!(
                    "ResidentGpuEngine LINCS convergence guard triggered (flags={err})"
                ));
            }
            return Err(format!(
                "ResidentGpuEngine hardware safety guard triggered (flags={err})"
            ));
        }
        let virial = [
            [v6[0], v6[3], v6[4]],
            [v6[3], v6[1], v6[5]],
            [v6[4], v6[5], v6[2]],
        ];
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
                posres: e[11],
                umbrella: e[12],
                metad: e[13],
                dhdl_vdw: e[14],
                dhdl_coul: e[15],
                kinetic_kj: ke,
                virial,
                ke_diag: [ke6[0], ke6[1], ke6[2]],
                ke_offdiag: [ke6[3], ke6[4], ke6[5]],
            },
            vram,
        ))
    }

    pub fn apply_thermo_baro_aniso(
        &mut self,
        v_scale: f64,
        mat6: [f64; 6],
        scale_vel: bool,
    ) -> Result<(), String> {
        let st = unsafe {
            dynamol_cuda_resident_apply_thermo_baro_aniso(
                self.ptr,
                v_scale,
                mat6.as_ptr(),
                i32::from(scale_vel),
            )
        };
        if st != 0 {
            return Err(format!(
                "CUDA anisotropic thermo/baro scaling failed with status {st}"
            ));
        }
        Ok(())
    }

    pub fn get_forces(&self) -> Result<Vec<Vec3>, String> {
        let mut flat = vec![0.0f64; self.n_atoms * 3];
        let st = unsafe { dynamol_cuda_resident_get_forces(self.ptr, flat.as_mut_ptr()) };
        if st != 0 {
            return Err(format!("CUDA force readback failed with status {st}"));
        }
        Ok(flat.as_chunks::<3>().0.to_vec())
    }

    pub fn get_state(&self) -> Result<(Vec<Vec3>, Vec<Vec3>, Cell), String> {
        let mut pos_flat = vec![0.0f64; self.n_atoms * 3];
        let mut vel_flat = vec![0.0f64; self.n_atoms * 3];
        let mut c = [0.0f64; 6];
        let st = unsafe {
            dynamol_cuda_resident_get_state(
                self.ptr,
                pos_flat.as_mut_ptr(),
                vel_flat.as_mut_ptr(),
                c.as_mut_ptr(),
            )
        };
        if st != 0 {
            return Err(format!("CUDA state readback failed with status {st}"));
        }
        let cell = Cell {
            diagonal: [c[0], c[1], c[2]],
            tilt: [c[3], c[4], c[5]],
        };
        Ok((
            pos_flat.as_chunks::<3>().0.to_vec(),
            vel_flat.as_chunks::<3>().0.to_vec(),
            cell,
        ))
    }

    pub fn apply_thermo_baro(
        &mut self,
        v_scale: f64,
        mu_xy: f64,
        mu_z: f64,
        scale_vel: bool,
    ) -> Result<(), String> {
        let st = unsafe {
            dynamol_cuda_resident_apply_thermo_baro(
                self.ptr,
                v_scale,
                mu_xy,
                mu_z,
                i32::from(scale_vel),
            )
        };
        if st != 0 {
            return Err(format!("CUDA apply_thermo_baro failed with status {st}"));
        }
        Ok(())
    }

    pub fn minimize_step(&mut self, step_nm: f64, max_disp_nm: f64) -> Result<(), String> {
        let st = unsafe { dynamol_cuda_resident_minimize_step(self.ptr, step_nm, max_disp_nm) };
        if st != 0 {
            return Err(format!("CUDA minimize_step failed with status {st}"));
        }
        Ok(())
    }

    pub fn set_evap_watch(&mut self, mol_ranges: &[(i32, i32)], z_absorb_nm: f64) -> Result<(), String> {
        let mut flat = Vec::with_capacity(mol_ranges.len() * 2);
        for &(s, e) in mol_ranges {
            if s < 0 || e < s || (e as usize) > self.n_atoms {
                return Err(format!(
                    "ResidentGpuEngine::set_evap_watch out-of-bounds range [{s}, {e}) for n_atoms={}",
                    self.n_atoms
                ));
            }
            flat.push(s);
            flat.push(e);
        }
        let st = unsafe {
            dynamol_cuda_resident_set_evap_watch(
                self.ptr,
                if flat.is_empty() { std::ptr::null() } else { flat.as_ptr() },
                mol_ranges.len() as i32,
                z_absorb_nm,
            )
        };
        if st != 0 {
            return Err(format!("CUDA set_evap_watch failed with status {st}"));
        }
        Ok(())
    }

    pub fn probe_evap(&self) -> Result<bool, String> {
        let mut hit = 0i32;
        let st = unsafe { dynamol_cuda_resident_probe_evap(self.ptr, &mut hit) };
        if st != 0 {
            return Err(format!("CUDA probe_evap failed with status {st}"));
        }
        Ok(hit != 0)
    }

    pub fn nb_stats(&self) -> (u64, u64) {
        let (mut total, mut disp) = (0u64, 0u64);
        unsafe { dynamol_cuda_resident_get_nb_stats(self.ptr, &mut total, &mut disp) };
        (total, disp)
    }

    pub fn set_pair_matrix(&mut self, pair_c6: &[f64], pair_c12: &[f64]) -> Result<(), String> {
        let expected = self.n_types * self.n_types;
        if pair_c6.len() != expected || pair_c12.len() != expected {
            return Err(format!(
                "ResidentGpuEngine::set_pair_matrix expected {expected} entries, got {} / {}",
                pair_c6.len(),
                pair_c12.len()
            ));
        }
        let st = unsafe {
            dynamol_cuda_resident_set_pair_matrix(self.ptr, pair_c6.as_ptr(), pair_c12.as_ptr())
        };
        if st != 0 {
            return Err(format!("CUDA set_pair_matrix failed with status {st}"));
        }
        Ok(())
    }

    pub fn set_lincs_params(&mut self, order: usize, iterations: usize) -> Result<(), String> {
        if !(1..=12).contains(&order) || iterations < 1 {
            return Err(format!(
                "ResidentGpuEngine::set_lincs_params requires order in 1..=12 and iterations >= 1, got ({order}, {iterations})"
            ));
        }
        let st = unsafe {
            dynamol_cuda_resident_set_lincs_params(self.ptr, order as i32, iterations as i32)
        };
        if st != 0 {
            return Err(format!("CUDA set_lincs_params failed with status {st}"));
        }
        Ok(())
    }

    pub fn set_frame(&mut self, positions: &[Vec3], cell: Cell) -> Result<(), String> {
        if positions.len() != self.n_atoms {
            return Err(format!(
                "ResidentGpuEngine::set_frame atom count mismatch: expected {}, got {}",
                self.n_atoms,
                positions.len()
            ));
        }
        let cell = cell.reduced()?;
        let [ax, by, cz] = cell.diagonal;
        if !ax.is_finite() || ax <= 0.0 || !by.is_finite() || by <= 0.0 || !cz.is_finite() || cz <= 0.0 {
            return Err(format!(
                "ResidentGpuEngine::set_frame requires positive finite box lengths, got {:?}",
                cell.diagonal
            ));
        }
        let [bx, cx, cy] = cell.tilt;
        if bx.abs() > 0.5 * ax + 1e-9 || cx.abs() > 0.5 * ax + 1e-9 || cy.abs() > 0.5 * by + 1e-9 {
            return Err(format!(
                "ResidentGpuEngine::set_frame triclinic cell violates skew bounds: diag={:?} tilt={:?}",
                cell.diagonal, cell.tilt
            ));
        }
        let h00 = 1.0 / ax;
        let h11 = 1.0 / by;
        let h01 = -bx / (ax * by);
        let h12 = -cy / (by * cz);
        let h02 = (bx * cy - by * cx) / (ax * by * cz);
        let hx = 1.0 / (h00 * h00 + h01 * h01 + h02 * h02).sqrt();
        let hy = 1.0 / (h11 * h11 + h12 * h12).sqrt();
        let min_h = hx.min(hy).min(cz);
        if 2.0 * self.rc >= min_h {
            return Err(format!(
                "ResidentGpuEngine::set_frame cutoff {} nm exceeds half min box height {min_h:.4} nm",
                self.rc
            ));
        }
        if (self.enable_3dc || self.enable_walls) && (cx.abs() > 1e-12 || cy.abs() > 1e-12) {
            return Err("ResidentGpuEngine::set_frame 3dc/Z-walls require cx=cy=0".into());
        }
        if ax < 0.85 * self.init_diag[0]
            || by < 0.85 * self.init_diag[1]
            || cz < 0.85 * self.init_diag[2]
            || ax > 1.25 * self.init_diag[0]
            || by > 1.25 * self.init_diag[1]
            || cz > 1.25 * self.init_diag[2]
        {
            return Err("ResidentGpuEngine::set_frame box drifted beyond initial grid capacity".into());
        }
        let mut pos_flat = Vec::with_capacity(self.n_atoms * 3);
        for p in positions {
            pos_flat.extend_from_slice(p);
        }
        let c = [ax, by, cz, bx, cx, cy];
        let st = unsafe {
            dynamol_cuda_resident_set_frame(self.ptr, pos_flat.as_ptr(), c.as_ptr())
        };
        if st != 0 {
            return Err(format!("CUDA set_frame failed with status {st}"));
        }
        Ok(())
    }

    pub fn set_position_restraints(&mut self, posres: &[PosResGpu]) -> Result<(), String> {
        for (idx, pr) in posres.iter().enumerate() {
            if pr.atom < 0 || (pr.atom as usize) >= self.n_atoms {
                return Err(format!(
                    "ResidentGpuEngine::set_position_restraints atom {} out of bounds (n={})",
                    pr.atom, self.n_atoms
                ));
            }
            if !pr.ref_pos.iter().all(|x| x.is_finite())
                || !pr.fc.iter().all(|x| x.is_finite() && *x >= 0.0)
            {
                return Err(format!(
                    "ResidentGpuEngine::set_position_restraints invalid entry {idx}"
                ));
            }
        }
        let st = unsafe {
            dynamol_cuda_resident_set_posres(
                self.ptr,
                if posres.is_empty() { std::ptr::null() } else { posres.as_ptr() },
                posres.len() as i32,
            )
        };
        if st != 0 {
            return Err(format!("CUDA set_position_restraints failed with status {st}"));
        }
        Ok(())
    }

    pub fn set_cmaps(&mut self, cmaps: &[CmapGpu], coeffs: &[f64]) -> Result<(), String> {
        if coeffs.iter().any(|x| !x.is_finite()) {
            return Err("ResidentGpuEngine::set_cmaps non-finite spline coefficients".into());
        }
        let n_cells_total = coeffs.len() / 16;
        for (idx, cm) in cmaps.iter().enumerate() {
            for a in [cm.i, cm.j, cm.k, cm.l, cm.m] {
                if a < 0 || (a as usize) >= self.n_atoms {
                    return Err(format!("ResidentGpuEngine::set_cmaps atom {a} out of bounds"));
                }
            }
            if cm.n_phi < 4 || cm.n_psi < 4 || cm.grid_offset < 0 {
                return Err(format!("ResidentGpuEngine::set_cmaps invalid grid in entry {idx}"));
            }
            let end = (cm.grid_offset as usize)
                .checked_add((cm.n_phi as usize) * (cm.n_psi as usize))
                .ok_or_else(|| "CMAP grid offset overflow".to_string())?;
            if end > n_cells_total {
                return Err(format!("ResidentGpuEngine::set_cmaps entry {idx} exceeds coeffs len"));
            }
        }
        let st = unsafe {
            dynamol_cuda_resident_set_cmaps(
                self.ptr,
                if cmaps.is_empty() { std::ptr::null() } else { cmaps.as_ptr() },
                cmaps.len() as i32,
                if coeffs.is_empty() { std::ptr::null() } else { coeffs.as_ptr() },
                coeffs.len() as i32,
            )
        };
        if st != 0 {
            return Err(format!("CUDA set_cmaps failed with status {st}"));
        }
        Ok(())
    }

    pub fn set_umbrella(
        &mut self,
        group_a: &[i32],
        weights_a: &[f64],
        group_b: &[i32],
        weights_b: &[f64],
        z0_nm: f64,
        k_kj_mol_nm2: f64,
    ) -> Result<(), String> {
        if group_a.len() != weights_a.len() || group_b.len() != weights_b.len() {
            return Err("umbrella group/weight length mismatch".into());
        }
        if !z0_nm.is_finite() || !k_kj_mol_nm2.is_finite() || k_kj_mol_nm2 < 0.0 {
            return Err("ResidentGpuEngine::set_umbrella invalid z0 or negative/non-finite k".into());
        }
        for &a in group_a.iter().chain(group_b.iter()) {
            if a < 0 || (a as usize) >= self.n_atoms {
                return Err(format!("ResidentGpuEngine::set_umbrella atom {a} out of bounds"));
            }
        }
        if weights_a.iter().chain(weights_b.iter()).any(|w| !w.is_finite()) {
            return Err("ResidentGpuEngine::set_umbrella non-finite weight".into());
        }
        let st = unsafe {
            dynamol_cuda_resident_set_umbrella(
                self.ptr,
                if group_a.is_empty() { std::ptr::null() } else { group_a.as_ptr() },
                if weights_a.is_empty() { std::ptr::null() } else { weights_a.as_ptr() },
                group_a.len() as i32,
                if group_b.is_empty() { std::ptr::null() } else { group_b.as_ptr() },
                if weights_b.is_empty() { std::ptr::null() } else { weights_b.as_ptr() },
                group_b.len() as i32,
                z0_nm,
                k_kj_mol_nm2,
            )
        };
        if st != 0 {
            return Err(format!("CUDA set_umbrella failed with status {st}"));
        }
        Ok(())
    }

    pub fn set_umbrella_params(&mut self, z0_nm: f64, k_kj_mol_nm2: f64) -> Result<(), String> {
        if !z0_nm.is_finite() || !k_kj_mol_nm2.is_finite() || k_kj_mol_nm2 < 0.0 {
            return Err("ResidentGpuEngine::set_umbrella_params invalid z0 or k".into());
        }
        let st = unsafe {
            dynamol_cuda_resident_set_umbrella_params(self.ptr, z0_nm, k_kj_mol_nm2)
        };
        if st != 0 {
            return Err(format!("CUDA set_umbrella_params failed with status {st}"));
        }
        Ok(())
    }

    pub fn last_umbrella_cv(&self) -> Result<f64, String> {
        let mut cv = 0.0f64;
        let st = unsafe { dynamol_cuda_resident_get_umbrella_cv(self.ptr, &mut cv) };
        if st != 0 {
            return Err(format!("CUDA get_umbrella_cv failed with status {st}"));
        }
        Ok(cv)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn set_metad(
        &mut self,
        cv_kind: i32,
        periodic: bool,
        atoms4: [i32; 4],
        group_a: &[i32],
        weights_a: &[f64],
        group_b: &[i32],
        weights_b: &[f64],
        hills_flat: &[f64],
    ) -> Result<(), String> {
        if !(1..=4).contains(&cv_kind) {
            return Err(format!("ResidentGpuEngine::set_metad invalid cv_kind {cv_kind} (expected 1..=4)"));
        }
        if group_a.len() != weights_a.len() || group_b.len() != weights_b.len() {
            return Err("metad group/weight length mismatch".into());
        }
        if (cv_kind == 1 || cv_kind == 2) && group_a.is_empty() {
            return Err("ResidentGpuEngine::set_metad COM CV requires non-empty group_a".into());
        }
        if cv_kind == 2 && group_b.is_empty() {
            return Err("ResidentGpuEngine::set_metad ComDist requires non-empty group_b".into());
        }
        for &a in group_a.iter().chain(group_b.iter()) {
            if a < 0 || (a as usize) >= self.n_atoms {
                return Err(format!("ResidentGpuEngine::set_metad atom {a} out of bounds"));
            }
        }
        if cv_kind == 3 || cv_kind == 4 {
            let arity = if cv_kind == 3 { 3 } else { 4 };
            for &a in &atoms4[..arity] {
                if a < 0 || (a as usize) >= self.n_atoms {
                    return Err(format!("ResidentGpuEngine::set_metad CV atom {a} out of bounds"));
                }
            }
        }
        if !hills_flat.len().is_multiple_of(3) {
            return Err("metad hills_flat length must be a multiple of 3".into());
        }
        for chunk in hills_flat.as_chunks::<3>().0 {
            if !chunk[0].is_finite() || !chunk[1].is_finite() || !(chunk[2].is_finite() && chunk[2] > 0.0) {
                return Err("ResidentGpuEngine::set_metad invalid hill parameters".into());
            }
        }
        let st = unsafe {
            dynamol_cuda_resident_set_metad(
                self.ptr,
                cv_kind,
                i32::from(periodic),
                atoms4.as_ptr(),
                if group_a.is_empty() { std::ptr::null() } else { group_a.as_ptr() },
                if weights_a.is_empty() { std::ptr::null() } else { weights_a.as_ptr() },
                group_a.len() as i32,
                if group_b.is_empty() { std::ptr::null() } else { group_b.as_ptr() },
                if weights_b.is_empty() { std::ptr::null() } else { weights_b.as_ptr() },
                group_b.len() as i32,
                if hills_flat.is_empty() { std::ptr::null() } else { hills_flat.as_ptr() },
                (hills_flat.len() / 3) as i32,
            )
        };
        if st != 0 {
            return Err(format!("CUDA set_metad failed with status {st}"));
        }
        Ok(())
    }

    pub fn set_metad_hills(&mut self, hills_flat: &[f64]) -> Result<(), String> {
        if !hills_flat.len().is_multiple_of(3) {
            return Err("metad hills_flat length must be a multiple of 3".into());
        }
        let st = unsafe {
            dynamol_cuda_resident_set_metad_hills(
                self.ptr,
                if hills_flat.is_empty() { std::ptr::null() } else { hills_flat.as_ptr() },
                (hills_flat.len() / 3) as i32,
            )
        };
        if st != 0 {
            return Err(format!("CUDA set_metad_hills failed with status {st}"));
        }
        Ok(())
    }

    pub fn last_metad_cv(&self) -> Result<f64, String> {
        let mut cv = 0.0f64;
        let st = unsafe { dynamol_cuda_resident_get_metad_cv(self.ptr, &mut cv) };
        if st != 0 {
            return Err(format!("CUDA get_metad_cv failed with status {st}"));
        }
        Ok(cv)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn set_metad2d(
        &mut self,
        cv_kind0: i32,
        periodic0: bool,
        atoms0: [i32; 4],
        group_a0: &[i32],
        weights_a0: &[f64],
        group_b0: &[i32],
        weights_b0: &[f64],
        cv_kind1: i32,
        periodic1: bool,
        atoms1: [i32; 4],
        group_a1: &[i32],
        weights_a1: &[f64],
        group_b1: &[i32],
        weights_b1: &[f64],
        hills_flat5: &[f64],
    ) -> Result<(), String> {
        let validate_one = |cv_kind: i32,
                            atoms: [i32; 4],
                            ga: &[i32],
                            wa: &[f64],
                            gb: &[i32],
                            wb: &[f64]|
         -> Result<(), String> {
            if !(1..=4).contains(&cv_kind) {
                return Err(format!(
                    "ResidentGpuEngine::set_metad2d invalid cv_kind {cv_kind} (expected 1..=4)"
                ));
            }
            if ga.len() != wa.len() || gb.len() != wb.len() {
                return Err("metad2d group/weight length mismatch".into());
            }
            if (cv_kind == 1 || cv_kind == 2) && ga.is_empty() {
                return Err("ResidentGpuEngine::set_metad2d COM CV requires non-empty group_a".into());
            }
            if cv_kind == 2 && gb.is_empty() {
                return Err("ResidentGpuEngine::set_metad2d ComDist requires non-empty group_b".into());
            }
            for &a in ga.iter().chain(gb.iter()) {
                if a < 0 || (a as usize) >= self.n_atoms {
                    return Err(format!("ResidentGpuEngine::set_metad2d atom {a} out of bounds"));
                }
            }
            if cv_kind == 3 || cv_kind == 4 {
                let count = if cv_kind == 3 { 3 } else { 4 };
                for &a in &atoms[..count] {
                    if a < 0 || (a as usize) >= self.n_atoms {
                        return Err(format!(
                            "ResidentGpuEngine::set_metad2d CV atom {a} out of bounds"
                        ));
                    }
                }
            }
            Ok(())
        };
        validate_one(cv_kind0, atoms0, group_a0, weights_a0, group_b0, weights_b0)?;
        validate_one(cv_kind1, atoms1, group_a1, weights_a1, group_b1, weights_b1)?;
        if !hills_flat5.len().is_multiple_of(5) {
            return Err("metad2d hills_flat5 length must be a multiple of 5".into());
        }
        for h in hills_flat5.as_chunks::<5>().0 {
            if !h[0].is_finite()
                || !h[1].is_finite()
                || !h[2].is_finite()
                || !(h[3].is_finite() && h[3] > 0.0)
                || !(h[4].is_finite() && h[4] > 0.0)
            {
                return Err("ResidentGpuEngine::set_metad2d invalid hill parameters".into());
            }
        }
        let st = unsafe {
            dynamol_cuda_resident_set_metad2d(
                self.ptr,
                cv_kind0,
                i32::from(periodic0),
                atoms0.as_ptr(),
                if group_a0.is_empty() { std::ptr::null() } else { group_a0.as_ptr() },
                if weights_a0.is_empty() { std::ptr::null() } else { weights_a0.as_ptr() },
                group_a0.len() as i32,
                if group_b0.is_empty() { std::ptr::null() } else { group_b0.as_ptr() },
                if weights_b0.is_empty() { std::ptr::null() } else { weights_b0.as_ptr() },
                group_b0.len() as i32,
                cv_kind1,
                i32::from(periodic1),
                atoms1.as_ptr(),
                if group_a1.is_empty() { std::ptr::null() } else { group_a1.as_ptr() },
                if weights_a1.is_empty() { std::ptr::null() } else { weights_a1.as_ptr() },
                group_a1.len() as i32,
                if group_b1.is_empty() { std::ptr::null() } else { group_b1.as_ptr() },
                if weights_b1.is_empty() { std::ptr::null() } else { weights_b1.as_ptr() },
                group_b1.len() as i32,
                if hills_flat5.is_empty() { std::ptr::null() } else { hills_flat5.as_ptr() },
                (hills_flat5.len() / 5) as i32,
            )
        };
        if st != 0 {
            return Err(format!("CUDA set_metad2d failed with status {st}"));
        }
        Ok(())
    }

    pub fn set_metad2d_hills(&mut self, hills_flat5: &[f64]) -> Result<(), String> {
        if !hills_flat5.len().is_multiple_of(5) {
            return Err("metad2d hills_flat5 length must be a multiple of 5".into());
        }
        for h in hills_flat5.as_chunks::<5>().0 {
            if !h[0].is_finite()
                || !h[1].is_finite()
                || !h[2].is_finite()
                || !(h[3].is_finite() && h[3] > 0.0)
                || !(h[4].is_finite() && h[4] > 0.0)
            {
                return Err("ResidentGpuEngine::set_metad2d_hills invalid hill parameters".into());
            }
        }
        let st = unsafe {
            dynamol_cuda_resident_set_metad2d_hills(
                self.ptr,
                if hills_flat5.is_empty() { std::ptr::null() } else { hills_flat5.as_ptr() },
                (hills_flat5.len() / 5) as i32,
            )
        };
        if st != 0 {
            return Err(format!("CUDA set_metad2d_hills failed with status {st}"));
        }
        Ok(())
    }

    pub fn last_metad2d_cv(&self) -> Result<[f64; 2], String> {
        let mut cv2 = [0.0f64; 2];
        let st = unsafe { dynamol_cuda_resident_get_metad2d_cv(self.ptr, cv2.as_mut_ptr()) };
        if st != 0 {
            return Err(format!("CUDA get_metad2d_cv failed with status {st}"));
        }
        Ok(cv2)
    }

    /// Gather only the ML/MM subset atom coordinates D2H (`3 * n_subset` f64) + current cell.
    pub fn gather_subset_pos(&self, subset: &[usize]) -> Result<(Cell, Vec<Vec3>), String> {
        let n = subset.len();
        if n == 0 {
            return Ok((
                Cell {
                    diagonal: [0.0; 3],
                    tilt: [0.0; 3],
                },
                Vec::new(),
            ));
        }
        let mut idx_i32 = Vec::with_capacity(n);
        for &i in subset {
            if i >= self.n_atoms {
                return Err(format!("gather_subset_pos atom index {i} out of 0..{}", self.n_atoms));
            }
            let ii = i32::try_from(i).map_err(|_| "subset index exceeds i32::MAX".to_string())?;
            idx_i32.push(ii);
        }
        let mut flat = vec![0.0f64; 3 * n];
        let mut c6 = [0.0f64; 6];
        let st = unsafe {
            dynamol_cuda_resident_gather_subset_pos(
                self.ptr,
                idx_i32.as_ptr(),
                n as i32,
                flat.as_mut_ptr(),
                c6.as_mut_ptr(),
            )
        };
        if st != 0 {
            return Err(format!("CUDA gather_subset_pos failed with status {st}"));
        }
        let cell = Cell {
            diagonal: [c6[0], c6[1], c6[2]],
            tilt: [c6[3], c6[4], c6[5]],
        };
        let pos: Vec<Vec3> = (0..n)
            .map(|k| [flat[3 * k], flat[3 * k + 1], flat[3 * k + 2]])
            .collect();
        Ok((cell, pos))
    }

    /// Gather long-range SPME reciprocal potential `phi_MM` (kJ/(mol*e)) and electric field
    /// `E_MM` (kJ/(mol*nm*e)) at each ML/MM subset atom position from the resident SPME grid.
    pub fn gather_pme_potential(
        &self,
        subset: &[usize],
    ) -> Result<(Vec<f64>, Vec<Vec3>), String> {
        let n = subset.len();
        if n == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let mut idx_i32 = Vec::with_capacity(n);
        for &i in subset {
            if i >= self.n_atoms {
                return Err(format!(
                    "gather_pme_potential atom index {i} out of 0..{}",
                    self.n_atoms
                ));
            }
            let ii = i32::try_from(i).map_err(|_| "subset index exceeds i32::MAX".to_string())?;
            idx_i32.push(ii);
        }
        let mut phi = vec![0.0f64; n];
        let mut ef_flat = vec![0.0f64; 3 * n];
        let st = unsafe {
            dynamol_cuda_resident_gather_pme_potential(
                self.ptr,
                idx_i32.as_ptr(),
                n as i32,
                phi.as_mut_ptr(),
                ef_flat.as_mut_ptr(),
            )
        };
        if st != 0 {
            return Err(format!("CUDA gather_pme_potential failed with status {st}"));
        }
        let efield: Vec<Vec3> = (0..n)
            .map(|k| [ef_flat[3 * k], ef_flat[3 * k + 1], ef_flat[3 * k + 2]])
            .collect();
        Ok((phi, efield))
    }

    /// Update classical atom charges on GPU (recomputing `e_self` and `d_pos_f32.w` in `--fast` mode).
    pub fn set_charges(&mut self, charges: &[f64]) -> Result<(), String> {
        if charges.len() != self.n_atoms {
            return Err(format!(
                "set_charges length mismatch: expected {}, got {}",
                self.n_atoms,
                charges.len()
            ));
        }
        let st = unsafe {
            dynamol_cuda_resident_set_charges(self.ptr, charges.as_ptr(), self.n_atoms as i32)
        };
        if st == 3 {
            return Err("3dc net charge exceeds neutrality tolerance 1e-4 e".into());
        }
        if st != 0 {
            return Err(format!("CUDA set_charges failed with status {st}"));
        }
        Ok(())
    }

    /// Enable or disable mass-weighted SPME residual net-force removal inside `eval_and_step` / CUDA Graph.
    pub fn set_spme_zero_net_force(&mut self, enabled: bool) -> Result<(), String> {
        let st = unsafe {
            dynamol_cuda_resident_set_spme_zero_net_force(self.ptr, i32::from(enabled))
        };
        if st != 0 {
            return Err(format!("CUDA set_spme_zero_net_force failed with status {st}"));
        }
        Ok(())
    }

    /// Project out mass-weighted net force on device force buffer (for exact SPME NVE momentum conservation).
    pub fn zero_net_force(&mut self) -> Result<(), String> {
        let st = unsafe { dynamol_cuda_resident_zero_net_force(self.ptr) };
        if st != 0 {
            return Err(format!("CUDA zero_net_force failed with status {st}"));
        }
        Ok(())
    }

    /// Apply bidirectional SPME reciprocal back-reaction `+q_j * E_ML_recip(r_j)` onto non-subset MM atoms.
    pub fn apply_pme_ml_backreaction(
        &mut self,
        subset: &[usize],
        ml_charges: &[f64],
    ) -> Result<(), String> {
        if subset.len() != ml_charges.len() {
            return Err("apply_pme_ml_backreaction subset/charges length mismatch".into());
        }
        if subset.is_empty() || ml_charges.iter().all(|&q| q == 0.0) {
            return Ok(());
        }
        let mut idx_i32 = Vec::with_capacity(subset.len());
        for &i in subset {
            if i >= self.n_atoms {
                return Err(format!(
                    "apply_pme_ml_backreaction atom index {i} out of 0..{}",
                    self.n_atoms
                ));
            }
            let ii = i32::try_from(i).map_err(|_| "subset index exceeds i32::MAX".to_string())?;
            idx_i32.push(ii);
        }
        let st = unsafe {
            dynamol_cuda_resident_apply_pme_ml_backreaction(
                self.ptr,
                idx_i32.as_ptr(),
                ml_charges.as_ptr(),
                subset.len() as i32,
            )
        };
        if st != 0 {
            return Err(format!("CUDA apply_pme_ml_backreaction failed with status {st}"));
        }
        Ok(())
    }

    /// Gather ML/MM subset coordinates AND GPU-screened non-subset MM environment atoms within
    /// `env_cutoff_nm` under exact MIC PBC, with ZERO full-box D2H position/velocity copy.
    #[allow(clippy::type_complexity)]
    pub fn gather_env_atoms(
        &mut self,
        subset: &[usize],
        env_cutoff_nm: f64,
    ) -> Result<(Cell, Vec<Vec3>, Vec<usize>, Vec<Vec3>, Vec<f64>), String> {
        let n_sub = subset.len();
        if n_sub == 0 {
            return Ok((
                Cell {
                    diagonal: [0.0; 3],
                    tilt: [0.0; 3],
                },
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            ));
        }
        let mut idx_i32 = Vec::with_capacity(n_sub);
        for &i in subset {
            if i >= self.n_atoms {
                return Err(format!("gather_env_atoms atom index {i} out of 0..{}", self.n_atoms));
            }
            let ii = i32::try_from(i).map_err(|_| "subset index exceeds i32::MAX".to_string())?;
            idx_i32.push(ii);
        }
        let mut sub_flat = vec![0.0f64; 3 * n_sub];
        let mut c6 = [0.0f64; 6];

        if self.env_idx_scratch.is_empty() {
            let init_cap = self.n_atoms.clamp(64, 2048);
            self.env_idx_scratch.resize(init_cap, 0);
            self.env_pos_scratch.resize(3 * init_cap, 0.0);
            self.env_q_scratch.resize(init_cap, 0.0);
        }

        let mut n_env_i32 = 0i32;
        let mut cap = self.env_idx_scratch.len();
        let st = unsafe {
            dynamol_cuda_resident_gather_env_atoms(
                self.ptr,
                idx_i32.as_ptr(),
                n_sub as i32,
                env_cutoff_nm,
                sub_flat.as_mut_ptr(),
                c6.as_mut_ptr(),
                &mut n_env_i32,
                self.env_idx_scratch.as_mut_ptr(),
                self.env_pos_scratch.as_mut_ptr(),
                self.env_q_scratch.as_mut_ptr(),
                cap as i32,
            )
        };
        if st != 0 {
            return Err(format!("CUDA gather_env_atoms failed with status {st}"));
        }
        let n_env = n_env_i32.max(0) as usize;
        if n_env > cap {
            cap = n_env.min(self.n_atoms);
            self.env_idx_scratch.resize(cap, 0);
            self.env_pos_scratch.resize(3 * cap, 0.0);
            self.env_q_scratch.resize(cap, 0.0);
            let st2 = unsafe {
                dynamol_cuda_resident_read_gathered_env(
                    self.ptr,
                    cap as i32,
                    self.env_idx_scratch.as_mut_ptr(),
                    self.env_pos_scratch.as_mut_ptr(),
                    self.env_q_scratch.as_mut_ptr(),
                )
            };
            if st2 != 0 {
                return Err(format!("CUDA read_gathered_env failed with status {st2}"));
            }
        }
        let final_n = (n_env_i32.max(0) as usize).min(cap);
        let cell = Cell {
            diagonal: [c6[0], c6[1], c6[2]],
            tilt: [c6[3], c6[4], c6[5]],
        };
        let sub_pos: Vec<Vec3> = (0..n_sub)
            .map(|k| [sub_flat[3 * k], sub_flat[3 * k + 1], sub_flat[3 * k + 2]])
            .collect();

        // Sort by global atom index so order matches CPU select_env_atoms deterministically
        let mut order: Vec<usize> = (0..final_n).collect();
        order.sort_unstable_by_key(|&k| self.env_idx_scratch[k]);
        let mut env_idx = Vec::with_capacity(final_n);
        let mut env_pos = Vec::with_capacity(final_n);
        let mut env_q = Vec::with_capacity(final_n);
        for k in order {
            env_idx.push(self.env_idx_scratch[k] as usize);
            env_pos.push([
                self.env_pos_scratch[3 * k],
                self.env_pos_scratch[3 * k + 1],
                self.env_pos_scratch[3 * k + 2],
            ]);
            env_q.push(self.env_q_scratch[k]);
        }
        Ok((cell, sub_pos, env_idx, env_pos, env_q))
    }

    /// Add external ML/MM subset forces H2D onto `d_forces` and symmetric virial onto `d_virial`.
    pub fn add_subset_forces(
        &mut self,
        subset: &[usize],
        forces: &[Vec3],
        virial: [[f64; 3]; 3],
    ) -> Result<(), String> {
        let n = subset.len();
        if n == 0 {
            return Ok(());
        }
        if forces.len() != n {
            return Err("add_subset_forces length mismatch".into());
        }
        let mut idx_i32 = Vec::with_capacity(n);
        for &i in subset {
            if i >= self.n_atoms {
                return Err(format!("add_subset_forces atom index {i} out of 0..{}", self.n_atoms));
            }
            let ii = i32::try_from(i).map_err(|_| "subset index exceeds i32::MAX".to_string())?;
            idx_i32.push(ii);
        }
        let mut flat = Vec::with_capacity(3 * n);
        for f in forces {
            flat.extend_from_slice(f);
        }
        let vir6 = [
            virial[0][0],
            virial[1][1],
            virial[2][2],
            0.5 * (virial[0][1] + virial[1][0]),
            0.5 * (virial[0][2] + virial[2][0]),
            0.5 * (virial[1][2] + virial[2][1]),
        ];
        let st = unsafe {
            dynamol_cuda_resident_add_subset_forces(
                self.ptr,
                idx_i32.as_ptr(),
                n as i32,
                flat.as_ptr(),
                vir6.as_ptr(),
            )
        };
        if st != 0 {
            return Err(format!("CUDA add_subset_forces failed with status {st}"));
        }
        Ok(())
    }

    /// Execute only the f64 post-force leapfrog + LINCS/SETTLE + velocity/box integration step
    /// (used by GPU-Hybrid ML/MM after injecting external subset forces into `d_forces`).
    #[allow(clippy::type_complexity)]
    pub fn integrate_f64(
        &mut self,
        dt: f64,
        v_scale: f64,
        mu_xy: f64,
        mu_z: f64,
    ) -> Result<(f64, [[f64; 3]; 3], [f64; 6]), String> {
        let mut ke = 0.0f64;
        let mut v6 = [0.0f64; 6];
        let mut ke6 = [0.0f64; 6];
        let mut err = 0u32;
        let st = unsafe {
            dynamol_cuda_resident_integrate_f64(
                self.ptr,
                dt,
                v_scale,
                mu_xy,
                mu_z,
                &mut ke,
                v6.as_mut_ptr(),
                ke6.as_mut_ptr(),
                &mut err,
            )
        };
        if st != 0 {
            return Err(format!("CUDA integrate_f64 failed with status {st}"));
        }
        if err != 0 {
            return Err(format!("CUDA integrate_f64 runtime error flag 0x{err:x}"));
        }
        let vir = [
            [v6[0], v6[3], v6[4]],
            [v6[3], v6[1], v6[5]],
            [v6[4], v6[5], v6[2]],
        ];
        Ok((ke, vir, ke6))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn set_alchemical(
        &mut self,
        mask: &[bool],
        q_orig: &[f64],
        lambda_vdw: f64,
        lambda_coul: f64,
        sc_alpha: f64,
        sc_power: u32,
        sc_sigma: f64,
        sc_coul: bool,
        couple_intramol: bool,
    ) -> Result<(), String> {
        if mask.len() != self.n_atoms || q_orig.len() != self.n_atoms {
            return Err("alchemical mask/q_orig length mismatch".into());
        }
        if !(lambda_vdw.is_finite() && (0.0..=1.0).contains(&lambda_vdw))
            || !(lambda_coul.is_finite() && (0.0..=1.0).contains(&lambda_coul))
            || !(sc_alpha.is_finite() && sc_alpha >= 0.0)
            || (sc_power != 1 && sc_power != 2)
            || !(sc_sigma.is_finite() && sc_sigma > 0.0)
        {
            return Err("ResidentGpuEngine::set_alchemical invalid parameters".into());
        }
        let mask_u8: Vec<u8> = mask.iter().map(|&b| u8::from(b)).collect();
        let st = unsafe {
            dynamol_cuda_resident_set_alchemical(
                self.ptr,
                mask_u8.as_ptr(),
                q_orig.as_ptr(),
                self.n_atoms as i32,
                lambda_vdw,
                lambda_coul,
                sc_alpha,
                sc_power as i32,
                sc_sigma,
                i32::from(sc_coul),
                i32::from(couple_intramol),
            )
        };
        if st == 3 {
            return Err("3dc alchemical State B net charge exceeds neutrality tolerance 1e-4 e".into());
        }
        if st != 0 {
            return Err(format!("CUDA set_alchemical failed with status {st}"));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn set_rest2_params(
        &mut self,
        charges: &[f64],
        pair_c6: &[f64],
        pair_c12: &[f64],
        bonds: &[BondGpu],
        angles: &[AngleGpu],
        ub_angles: &[UbAngleGpu],
        dihs: &[DihedralGpu],
        rb_dihs: &[RbDihedralGpu],
        harm_imps: &[HarmonicImproperGpu],
        pairs_14: &[Pair14Gpu],
    ) -> Result<(), String> {
        if charges.len() != self.n_atoms {
            return Err("set_rest2_params charge length mismatch".into());
        }
        let st = unsafe {
            dynamol_cuda_resident_set_rest2_params(
                self.ptr,
                charges.as_ptr(),
                self.n_atoms as i32,
                pair_c6.as_ptr(),
                pair_c12.as_ptr(),
                if bonds.is_empty() { std::ptr::null() } else { bonds.as_ptr() },
                bonds.len() as i32,
                if angles.is_empty() { std::ptr::null() } else { angles.as_ptr() },
                angles.len() as i32,
                if ub_angles.is_empty() { std::ptr::null() } else { ub_angles.as_ptr() },
                ub_angles.len() as i32,
                if dihs.is_empty() { std::ptr::null() } else { dihs.as_ptr() },
                dihs.len() as i32,
                if rb_dihs.is_empty() { std::ptr::null() } else { rb_dihs.as_ptr() },
                rb_dihs.len() as i32,
                if harm_imps.is_empty() { std::ptr::null() } else { harm_imps.as_ptr() },
                harm_imps.len() as i32,
                if pairs_14.is_empty() { std::ptr::null() } else { pairs_14.as_ptr() },
                pairs_14.len() as i32,
            )
        };
        if st != 0 {
            return Err(format!("CUDA set_rest2_params failed with status {st}"));
        }
        Ok(())
    }

    /// Pre-allocate and upload a device-resident REST2 Hamiltonian state slot (`d_rest2_states[state_id]`)
    /// so swaps can switch pointers without clearing CUDA Graph caches or re-uploading parameters.
    #[allow(clippy::too_many_arguments)]
    pub fn register_rest2_state(
        &mut self,
        state_id: usize,
        charges: &[f64],
        pair_c6: &[f64],
        pair_c12: &[f64],
        bonds: &[BondGpu],
        angles: &[AngleGpu],
        ub_angles: &[UbAngleGpu],
        dihs: &[DihedralGpu],
        rb_dihs: &[RbDihedralGpu],
        harm_imps: &[HarmonicImproperGpu],
        pairs_14: &[Pair14Gpu],
    ) -> Result<(), String> {
        if charges.len() != self.n_atoms {
            return Err("register_rest2_state charge length mismatch".into());
        }
        let expected_pair = self.n_types * self.n_types;
        if pair_c6.len() != expected_pair || pair_c12.len() != expected_pair {
            return Err(format!(
                "register_rest2_state pair matrix length mismatch: got ({}, {}), expected {expected_pair}",
                pair_c6.len(),
                pair_c12.len()
            ));
        }
        let sid = i32::try_from(state_id).map_err(|_| "state_id out of range".to_string())?;
        let st = unsafe {
            dynamol_cuda_resident_register_rest2_state(
                self.ptr,
                sid,
                charges.as_ptr(),
                self.n_atoms as i32,
                pair_c6.as_ptr(),
                pair_c12.as_ptr(),
                if bonds.is_empty() { std::ptr::null() } else { bonds.as_ptr() },
                bonds.len() as i32,
                if angles.is_empty() { std::ptr::null() } else { angles.as_ptr() },
                angles.len() as i32,
                if ub_angles.is_empty() { std::ptr::null() } else { ub_angles.as_ptr() },
                ub_angles.len() as i32,
                if dihs.is_empty() { std::ptr::null() } else { dihs.as_ptr() },
                dihs.len() as i32,
                if rb_dihs.is_empty() { std::ptr::null() } else { rb_dihs.as_ptr() },
                rb_dihs.len() as i32,
                if harm_imps.is_empty() { std::ptr::null() } else { harm_imps.as_ptr() },
                harm_imps.len() as i32,
                if pairs_14.is_empty() { std::ptr::null() } else { pairs_14.as_ptr() },
                pairs_14.len() as i32,
            )
        };
        if st != 0 {
            return Err(format!("CUDA register_rest2_state({state_id}) failed with status {st}"));
        }
        Ok(())
    }

    /// Switch active GPU REST2 parameters to pre-registered `state_id` in O(1) without clearing CUDA Graphs.
    pub fn select_rest2_state(&mut self, state_id: usize) -> Result<(), String> {
        let sid = i32::try_from(state_id).map_err(|_| "state_id out of range".to_string())?;
        let st = unsafe { dynamol_cuda_resident_select_rest2_state(self.ptr, sid) };
        if st != 0 {
            return Err(format!("CUDA select_rest2_state({state_id}) failed with status {st}"));
        }
        Ok(())
    }

    /// Pre-register all alchemical HREX states on GPU so swaps & `u_nk` evaluations switch state
    /// without clearing CUDA Graph caches or re-uploading masks/charges.
    #[allow(clippy::too_many_arguments)]
    pub fn register_alchemical_states(
        &mut self,
        mask: &[bool],
        q_orig: &[f64],
        lambdas_vdw: &[f64],
        lambdas_coul: &[f64],
        sc_alpha: f64,
        sc_power: u32,
        sc_sigma: f64,
        sc_coul: bool,
        couple_intramol: bool,
    ) -> Result<(), String> {
        if mask.len() != self.n_atoms || q_orig.len() != self.n_atoms {
            return Err("register_alchemical_states mask/q_orig length mismatch".into());
        }
        if lambdas_vdw.is_empty() || lambdas_vdw.len() != lambdas_coul.len() {
            return Err("register_alchemical_states lambda vector length mismatch".into());
        }
        for (&lv, &lc) in lambdas_vdw.iter().zip(lambdas_coul) {
            if !(lv.is_finite() && (0.0..=1.0).contains(&lv))
                || !(lc.is_finite() && (0.0..=1.0).contains(&lc))
            {
                return Err("register_alchemical_states invalid lambda".into());
            }
        }
        if !(sc_alpha.is_finite() && sc_alpha >= 0.0)
            || (sc_power != 1 && sc_power != 2)
            || !(sc_sigma.is_finite() && sc_sigma > 0.0)
        {
            return Err("ResidentGpuEngine::register_alchemical_states invalid parameters".into());
        }
        let mask_u8: Vec<u8> = mask.iter().map(|&b| u8::from(b)).collect();
        let st = unsafe {
            dynamol_cuda_resident_register_alchemical_states(
                self.ptr,
                mask_u8.as_ptr(),
                q_orig.as_ptr(),
                self.n_atoms as i32,
                lambdas_vdw.as_ptr(),
                lambdas_coul.as_ptr(),
                lambdas_vdw.len() as i32,
                sc_alpha,
                sc_power as i32,
                sc_sigma,
                i32::from(sc_coul),
                i32::from(couple_intramol),
            )
        };
        if st == 3 {
            return Err("3dc alchemical State B net charge exceeds neutrality tolerance 1e-4 e".into());
        }
        if st != 0 {
            return Err(format!("CUDA register_alchemical_states failed with status {st}"));
        }
        Ok(())
    }

    /// Switch active GPU alchemical HREX state in O(1) without clearing CUDA Graphs.
    pub fn select_alchemical_state(&mut self, state_id: usize) -> Result<(), String> {
        let sid = i32::try_from(state_id).map_err(|_| "state_id out of range".to_string())?;
        let st = unsafe { dynamol_cuda_resident_select_alchemical_state(self.ptr, sid) };
        if st != 0 {
            return Err(format!("CUDA select_alchemical_state({state_id}) failed with status {st}"));
        }
        Ok(())
    }

    /// Return `(graph_captures, graph_launches)` telemetry for this GPU engine instance.
    pub fn graph_stats(&self) -> (u64, u64) {
        let mut captures = 0u64;
        let mut launches = 0u64;
        unsafe {
            dynamol_cuda_resident_graph_stats(self.ptr, &mut captures, &mut launches);
        }
        (captures, launches)
    }

    pub fn prepare_async_traj(&mut self) -> Result<(), String> {
        let st = unsafe { dynamol_cuda_resident_prepare_io(self.ptr) };
        if st != 0 {
            return Err(format!("CUDA prepare_async_traj failed with status {st}"));
        }
        Ok(())
    }

    pub fn queue_async_pos_copy(&mut self, slot: usize) -> Result<(), String> {
        let s = slot & 1;
        if self.io_slot_in_flight[s] {
            return Err(format!("CUDA queue_async_pos_copy slot {s} is already in flight"));
        }
        let st = unsafe { dynamol_cuda_resident_queue_pos_copy(self.ptr, s as i32) };
        if st != 0 {
            return Err(format!("CUDA queue_async_pos_copy failed with status {st}"));
        }
        self.io_slot_in_flight[s] = true;
        Ok(())
    }

    pub fn collect_async_pos_copy(&mut self, slot: usize, out_pos: &mut Vec<Vec3>) -> Result<Cell, String> {
        let s = slot & 1;
        if !self.io_slot_in_flight[s] {
            return Err(format!("CUDA collect_async_pos_copy slot {s} has no pending copy"));
        }
        out_pos.resize(self.n_atoms, [0.0; 3]);
        let mut c = [0.0f64; 6];
        let st = unsafe {
            dynamol_cuda_resident_collect_pos_copy(
                self.ptr,
                s as i32,
                out_pos.as_mut_ptr().cast::<f64>(),
                c.as_mut_ptr(),
            )
        };
        self.io_slot_in_flight[s] = false;
        if st != 0 {
            return Err(format!("CUDA collect_async_pos_copy failed with status {st}"));
        }
        Ok(Cell {
            diagonal: [c[0], c[1], c[2]],
            tilt: [c[3], c[4], c[5]],
        })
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

/// Query the number of visible CUDA GPUs on the current node.
pub fn cuda_device_count() -> Result<usize, String> {
    let mut cnt: i32 = 0;
    let st = unsafe { dynamol_cuda_get_device_count(&mut cnt) };
    if st != 0 || cnt < 0 {
        return Err(format!("CUDA get_device_count failed with status {st}"));
    }
    Ok(cnt as usize)
}

/// Bind the calling host thread to `device_id` (`0..cuda_device_count()`) for multi-GPU execution.
pub fn set_cuda_device(device_id: usize) -> Result<(), String> {
    let id_i32 = i32::try_from(device_id).map_err(|_| "invalid CUDA device_id")?;
    let st = unsafe { dynamol_cuda_set_device(id_i32) };
    if st != 0 {
        return Err(format!("CUDA set_device({device_id}) failed with status {st}"));
    }
    Ok(())
}
