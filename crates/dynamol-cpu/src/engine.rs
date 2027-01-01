//! Unified full-force-field CPU f64 MD engine combining:
//! - M2 bonded (bonds/1, angles/1, dihedrals/9 proper, dihedrals/4 improper)
//! - M2 multi-type LJ + exclusions + LJ-14
//! - M3A SPME (direct, reciprocal, self, exclusions, Coul-14, optional shift)
//! - M3A LINCS + Leap-frog, V-rescale, C-rescale (isotropic / semi-isotropic), atomic checkpoints
//! - M3B 2D film (extended electrostatic box, 3dc dipole correction, dual 9-3 Z-walls)

use crate::alchemical::{AlchemicalConfig, evaluate_alchemical_nonbonded};
use crate::bonded::{self, Potential as BondedPot};
use crate::ensemble::{BarostatMode, CRescale, Checkpoint, KB, RngState, VRescale};
use crate::film::{
    WallAtomParams, ZWallConfig, evaluate_3dc, evaluate_3dc_alchemical, evaluate_z_walls_93,
};
use crate::lincs::{BondConstraint, LincsSystem, leapfrog_step_with_settle};
use crate::metad::{
    GaussianHill, GaussianHill2D, Metadynamics2DState, MetadynamicsState, evaluate_metadynamics,
    evaluate_metadynamics_2d,
};
use crate::molecular;
use crate::settle::{SettleConstraint, SettleSystem};
use crate::spme::{SpmeParams, evaluate_spme_ml_backreaction, evaluate_spme_with_query};
use crate::vsite::{VSiteSystem, VirtualSite, mic_vec};
use dynamol_core::cmap::CmapGrid;
use dynamol_core::evaporation::{DynamicSystemState, EvaporationConfig, EvaporationEvent};
use dynamol_core::external_force::{ExternalForceHook, select_env_atoms};
use dynamol_core::nonbonded::{AtomType, Input as NbInput, Pair as NbPair};
use dynamol_core::{Cell, Modifier, Vec3};
use std::collections::{HashMap, HashSet};
use std::path::Path;

#[derive(Debug, Clone)]
pub struct BondedTerm {
    pub atoms: Vec<usize>,
    pub kind: BondedKind,
    pub potential: BondedPot,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BondedKind {
    Bond,
    Angle,
    ProperDihedral,
    ImproperDihedral,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PositionRestraint {
    pub atom: usize,
    pub ref_pos: Vec3,
    pub fc: Vec3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CmapTerm {
    pub atoms: [usize; 5],
    pub grid_idx: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct UmbrellaRestraint {
    pub group_a: Vec<usize>,
    pub weights_a: Vec<f64>,
    pub group_b: Vec<usize>,
    pub weights_b: Vec<f64>,
    pub z0_nm: f64,
    pub k_kj_mol_nm2: f64,
}

#[derive(Debug, Clone)]
pub struct FullTopology {
    pub atom_types: Vec<AtomType>,
    pub atom_type_ids: Vec<usize>,
    pub masses: Vec<f64>,
    pub charges: Vec<f64>,
    pub exclusions: Vec<Vec<usize>>,
    pub excl_set: HashSet<(usize, usize)>,
    pub lj_pairs: Vec<NbPair>,
    pub lj_pair_matrix: Vec<[f64; 2]>,
    pub lj_pair_14_c6_c12: Vec<[f64; 2]>,
    pub coul_14_scales: HashMap<(usize, usize), f64>,
    pub bonded: Vec<BondedTerm>,
    pub constraints: Vec<BondConstraint>,
    pub explicit_constraints: Vec<BondConstraint>,
    pub settles: Vec<SettleConstraint>,
    pub vsites: Vec<VirtualSite>,
    pub posres: Vec<PositionRestraint>,
    pub cmaps: Vec<CmapTerm>,
    pub cmap_grids: Vec<CmapGrid>,
    pub umbrella: Option<UmbrellaRestraint>,
    pub metad: Option<MetadynamicsState>,
    pub metad2d: Option<Metadynamics2DState>,
    pub alchemical: Option<AlchemicalConfig>,
    pub external_forces: Vec<ExternalForceHook>,
    pub wall_params: Vec<WallAtomParams>,
    pub comb_rule: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DispCorr {
    #[default]
    None,
    EnerPres,
}

impl FullTopology {
    /// Return active LINCS constraints: explicit `[ constraints ]` are always enforced,
    /// while H-bond constraints inferred from `[ bonds ]` are included when `use_lincs` is set.
    pub fn active_constraints(&self, use_lincs: bool) -> Vec<BondConstraint> {
        let mut out = self.explicit_constraints.clone();
        if use_lincs {
            out.extend_from_slice(&self.constraints);
        }
        out
    }

    /// Return `(atom_index_0based, charge)` for any external-force / ML subset atom that still
    /// carries a non-zero classical partial charge in `self.charges`.
    pub fn nonzero_external_force_subset_charges(&self) -> Vec<(usize, f64)> {
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        for hook in &self.external_forces {
            for &idx in hook.0.subset_atoms() {
                if idx < self.charges.len() && seen.insert(idx) {
                    let q = self.charges[idx];
                    if q.abs() > 1e-12 {
                        out.push((idx, q));
                    }
                }
            }
        }
        out
    }

    /// Zero out classical `.top` charges on all ML/external-force subset atoms to prevent
    /// QM-QM and QM-MM electrostatic double counting. Returns `(n_zeroed, max_abs_charge)`.
    pub fn zero_external_force_subset_charges(&mut self) -> (usize, f64) {
        let mut n_zeroed = 0usize;
        let mut max_q = 0.0f64;
        for hook in &self.external_forces {
            for &idx in hook.0.subset_atoms() {
                if idx < self.charges.len() {
                    let q = self.charges[idx];
                    if q != 0.0 {
                        max_q = max_q.max(q.abs());
                        n_zeroed += 1;
                        self.charges[idx] = 0.0;
                    }
                }
            }
        }
        (n_zeroed, max_q)
    }

    /// GROMACS-aligned average LJ dispersion coefficient `<C6>` (kJ/mol * nm^6) over all
    /// unexcluded ordered atom pairs `(i != j, (i, j) not excluded)` for `comb_rule` 1, 2, or 3
    /// including any `[ nonbond_params ]` cross-overrides in `lj_pair_matrix`.
    pub fn avg_c6(&self) -> f64 {
        let n = self.atom_type_ids.len();
        if n < 2 || self.atom_types.is_empty() {
            return 0.0;
        }
        let nt = self.atom_types.len();
        let mut counts = vec![0usize; nt];
        for &tid in &self.atom_type_ids {
            counts[tid] += 1;
        }
        let mut c6_mat = vec![0.0f64; nt * nt];
        if self.lj_pair_matrix.len() == nt * nt {
            for (dst, pair) in c6_mat.iter_mut().zip(&self.lj_pair_matrix) {
                *dst = pair[0];
            }
        } else {
            for ti in 0..nt {
                let ai = &self.atom_types[ti];
                for tj in 0..nt {
                    let aj = &self.atom_types[tj];
                    let sig = if self.comb_rule == 3 {
                        (ai.sigma * aj.sigma).sqrt()
                    } else {
                        0.5 * (ai.sigma + aj.sigma)
                    };
                    let eps = (ai.epsilon * aj.epsilon).sqrt();
                    let s2 = sig * sig;
                    let s6 = s2 * s2 * s2;
                    c6_mat[ti * nt + tj] = 4.0 * eps * s6;
                }
            }
        }
        let mut sum_all = 0.0;
        let mut sum_self = 0.0;
        for ti in 0..nt {
            let ni = counts[ti] as f64;
            if ni == 0.0 {
                continue;
            }
            sum_self += ni * c6_mat[ti * nt + ti];
            for tj in 0..nt {
                let nj = counts[tj] as f64;
                if nj > 0.0 {
                    sum_all += ni * nj * c6_mat[ti * nt + tj];
                }
            }
        }
        let mut sum_excl = 0.0;
        for &(a, b) in &self.excl_set {
            let ta = self.atom_type_ids[a];
            let tb = self.atom_type_ids[b];
            sum_excl += 2.0 * c6_mat[ta * nt + tb];
        }
        let n_unex = (n * (n - 1)).saturating_sub(2 * self.excl_set.len());
        if n_unex == 0 {
            return 0.0;
        }
        ((sum_all - sum_self - sum_excl) / (n_unex as f64)).max(0.0)
    }

    /// Return `(avg_c6(lambda_vdw), d_avg_c6 / d_lambda_vdw)` for alchemical `DispCorr = EnerPres`.
    pub fn avg_c6_alchemical(&self, alc: &AlchemicalConfig) -> (f64, f64) {
        let n = self.atom_type_ids.len();
        if n < 2 || self.atom_types.is_empty() {
            return (0.0, 0.0);
        }
        let nt = self.atom_types.len();
        let mut c6_mat = vec![0.0f64; nt * nt];
        if self.lj_pair_matrix.len() == nt * nt {
            for (dst, pair) in c6_mat.iter_mut().zip(&self.lj_pair_matrix) {
                *dst = pair[0];
            }
        } else {
            for ti in 0..nt {
                let ai = &self.atom_types[ti];
                for tj in 0..nt {
                    let aj = &self.atom_types[tj];
                    let sig = if self.comb_rule == 3 {
                        (ai.sigma * aj.sigma).sqrt()
                    } else {
                        0.5 * (ai.sigma + aj.sigma)
                    };
                    let eps = (ai.epsilon * aj.epsilon).sqrt();
                    c6_mat[ti * nt + tj] = 4.0 * eps * sig.powi(6);
                }
            }
        }
        let mut cnt_p = vec![0usize; nt];
        let mut cnt_u = vec![0usize; nt];
        for (i, &tid) in self.atom_type_ids.iter().enumerate() {
            if alc.perturbed_atoms.get(i).copied().unwrap_or(false) {
                cnt_p[tid] += 1;
            } else {
                cnt_u[tid] += 1;
            }
        }
        let mut sum_pert_all = 0.0;
        for ti in 0..nt {
            let pi = cnt_p[ti] as f64;
            let ui = cnt_u[ti] as f64;
            for tj in 0..nt {
                let pj = cnt_p[tj] as f64;
                let uj = cnt_u[tj] as f64;
                let c6 = c6_mat[ti * nt + tj];
                // Solute-solvent cross pairs (both orderings)
                sum_pert_all += (pi * uj + ui * pj) * c6;
                if alc.couple_intramol {
                    sum_pert_all += pi * pj * c6;
                }
            }
            if alc.couple_intramol {
                sum_pert_all -= pi * c6_mat[ti * nt + ti];
            }
        }
        let mut sum_pert_excl = 0.0;
        for &(a, b) in &self.excl_set {
            if alc.is_pair_perturbed(a, b) {
                let ta = self.atom_type_ids[a];
                let tb = self.atom_type_ids[b];
                sum_pert_excl += 2.0 * c6_mat[ta * nt + tb];
            }
        }
        let n_unex = (n * (n - 1)).saturating_sub(2 * self.excl_set.len());
        if n_unex == 0 {
            return (0.0, 0.0);
        }
        let c6_a = self.avg_c6();
        let c6_pert = ((sum_pert_all - sum_pert_excl) / (n_unex as f64)).max(0.0);
        ((c6_a - alc.lambda_vdw * c6_pert).max(0.0), -c6_pert)
    }

    /// Hot-rebuild full topology, exclusions, 1-4 pairs, bonded terms, and LINCS constraints
    /// after an M4 evaporation transaction removes whole molecules.
    pub fn rebuild_from_kept_indices(&self, kept_old: &[usize]) -> Self {
        let old_n = self.masses.len();
        let new_n = kept_old.len();
        let mut old_to_new = vec![None; old_n];
        for (new_i, &old_i) in kept_old.iter().enumerate() {
            old_to_new[old_i] = Some(new_i);
        }

        let atom_type_ids = kept_old.iter().map(|&i| self.atom_type_ids[i]).collect();
        let masses = kept_old.iter().map(|&i| self.masses[i]).collect();
        let charges = kept_old.iter().map(|&i| self.charges[i]).collect();
        let wall_params = kept_old.iter().map(|&i| self.wall_params[i]).collect();

        let mut exclusions = vec![Vec::new(); new_n];
        let mut excl_set = HashSet::new();
        for (new_i, &old_i) in kept_old.iter().enumerate() {
            exclusions[new_i].push(new_i);
            for &old_j in &self.exclusions[old_i] {
                if let Some(new_j) = old_to_new[old_j] {
                    exclusions[new_i].push(new_j);
                    if new_i < new_j {
                        excl_set.insert((new_i, new_j));
                    }
                }
            }
            exclusions[new_i].sort_unstable();
            exclusions[new_i].dedup();
        }

        let mut lj_pairs = Vec::new();
        let mut lj_pair_14_c6_c12 = Vec::new();
        for (idx, p) in self.lj_pairs.iter().enumerate() {
            if let (Some(na), Some(nb)) = (old_to_new[p.atoms[0]], old_to_new[p.atoms[1]]) {
                let (a, b) = if na < nb { (na, nb) } else { (nb, na) };
                lj_pairs.push(NbPair {
                    atoms: [a, b],
                    parameters: p.parameters,
                });
                if let Some(&c) = self.lj_pair_14_c6_c12.get(idx) {
                    lj_pair_14_c6_c12.push(c);
                }
            }
        }

        let mut coul_14_scales = HashMap::new();
        for (&(oa, ob), &scale) in &self.coul_14_scales {
            if let (Some(na), Some(nb)) = (old_to_new[oa], old_to_new[ob]) {
                let (a, b) = if na < nb { (na, nb) } else { (nb, na) };
                coul_14_scales.insert((a, b), scale);
            }
        }

        let mut bonded = Vec::new();
        for term in &self.bonded {
            let mapped: Option<Vec<usize>> = term.atoms.iter().map(|&a| old_to_new[a]).collect();
            if let Some(atoms) = mapped {
                bonded.push(BondedTerm {
                    atoms,
                    kind: term.kind,
                    potential: term.potential,
                });
            }
        }

        let mut constraints = Vec::new();
        for c in &self.constraints {
            if let (Some(ni), Some(nj)) = (old_to_new[c.i], old_to_new[c.j]) {
                constraints.push(BondConstraint {
                    i: ni,
                    j: nj,
                    length: c.length,
                });
            }
        }

        let mut explicit_constraints = Vec::new();
        for c in &self.explicit_constraints {
            if let (Some(ni), Some(nj)) = (old_to_new[c.i], old_to_new[c.j]) {
                explicit_constraints.push(BondConstraint {
                    i: ni,
                    j: nj,
                    length: c.length,
                });
            }
        }

        let mut settles = Vec::new();
        for s in &self.settles {
            if let (Some(now), Some(nh1), Some(nh2)) =
                (old_to_new[s.ow], old_to_new[s.hw1], old_to_new[s.hw2])
            {
                settles.push(SettleConstraint {
                    ow: now,
                    hw1: nh1,
                    hw2: nh2,
                    d_oh: s.d_oh,
                    d_hh: s.d_hh,
                });
            }
        }

        let mut vsites = Vec::new();
        for v in &self.vsites {
            if let Some(mapped) = v.remap(&old_to_new) {
                vsites.push(mapped);
            }
        }

        let mut posres = Vec::new();
        for pr in &self.posres {
            if let Some(na) = old_to_new[pr.atom] {
                posres.push(PositionRestraint {
                    atom: na,
                    ref_pos: pr.ref_pos,
                    fc: pr.fc,
                });
            }
        }

        let mut cmaps = Vec::new();
        for cm in &self.cmaps {
            if let (Some(a0), Some(a1), Some(a2), Some(a3), Some(a4)) = (
                old_to_new[cm.atoms[0]],
                old_to_new[cm.atoms[1]],
                old_to_new[cm.atoms[2]],
                old_to_new[cm.atoms[3]],
                old_to_new[cm.atoms[4]],
            ) {
                cmaps.push(CmapTerm {
                    atoms: [a0, a1, a2, a3, a4],
                    grid_idx: cm.grid_idx,
                });
            }
        }

        let umbrella = self.umbrella.as_ref().and_then(|u| {
            let ga: Option<Vec<usize>> = u.group_a.iter().map(|&a| old_to_new[a]).collect();
            let gb: Option<Vec<usize>> = u.group_b.iter().map(|&a| old_to_new[a]).collect();
            match (ga, gb) {
                (Some(group_a), Some(group_b)) if !group_a.is_empty() => Some(UmbrellaRestraint {
                    group_a,
                    weights_a: u.weights_a.clone(),
                    group_b,
                    weights_b: u.weights_b.clone(),
                    z0_nm: u.z0_nm,
                    k_kj_mol_nm2: u.k_kj_mol_nm2,
                }),
                _ => None,
            }
        });

        Self {
            atom_types: self.atom_types.clone(),
            atom_type_ids,
            masses,
            charges,
            exclusions,
            excl_set,
            lj_pairs,
            lj_pair_matrix: self.lj_pair_matrix.clone(),
            lj_pair_14_c6_c12,
            coul_14_scales,
            bonded,
            constraints,
            explicit_constraints,
            settles,
            vsites,
            posres,
            cmaps,
            cmap_grids: self.cmap_grids.clone(),
            umbrella,
            metad: None,
            metad2d: None,
            alchemical: None,
            external_forces: Vec::new(),
            wall_params,
            comb_rule: self.comb_rule,
        }
    }
}

/// Analytical isotropic long-range LJ dispersion energy and diagonal virial correction
/// aligned with GROMACS `DispCorr = EnerPres`.
/// Returns `(u_disp_kj_mol, vir_diag_kj_mol)` where `vir_xx = vir_yy = vir_zz = vir_diag`.
pub fn dispersion_correction(
    n_atoms: usize,
    volume_nm3: f64,
    avg_c6: f64,
    rc_nm: f64,
    lj_modifier: Modifier,
    mode: DispCorr,
) -> (f64, f64) {
    if mode == DispCorr::None || n_atoms < 2 || volume_nm3 <= 0.0 || avg_c6 <= 0.0 || rc_nm <= 0.0 {
        return (0.0, 0.0);
    }
    let nf = n_atoms as f64;
    let rc3 = rc_nm * rc_nm * rc_nm;
    let u_tail = -(2.0 * std::f64::consts::PI * nf * nf / (3.0 * volume_nm3)) * (avg_c6 / rc3);
    // Constant potential shift adds zero force/virial; pressure/virial correction depends only on r > rc tail:
    // P_dc = -(4*pi*N^2 / (3*V^2)) * <C6>/rc^3  =>  Xi_xx = Xi_yy = Xi_zz = -0.5 * V * P_dc = -u_tail.
    let (u_disp, vir_diag) = match lj_modifier {
        Modifier::PotentialShift => {
            // Undo the constant dispersion shift (+<C6>/rc^6) over expected non-self pairs inside r < rc
            let rc6 = rc3 * rc3;
            (u_tail + u_tail + 0.5 * nf * (avg_c6 / rc6), -u_tail)
        }
        Modifier::ForceSwitch { start } => {
            let rc6 = rc3 * rc3;
            let rs = start;
            let w = rc_nm - rs;
            let u6 = -avg_c6 / rc6;
            let f6 = 6.0 * u6 / rc_nm;
            let s6 = -7.0 * f6 / rc_nm;
            let a6 = (w * s6 - 3.0 * f6) / (w * w);
            let b6 = (2.0 * f6 - w * s6) / (w * w * w);
            let c_sh = u6 - a6 * (w * w * w) / 3.0 - b6 * (w * w * w * w) / 4.0;
            let ik = |k: i32| {
                w.powi(k + 3) / ((k + 3) as f64)
                    + 2.0 * rs * w.powi(k + 2) / ((k + 2) as f64)
                    + rs * rs * w.powi(k + 1) / ((k + 1) as f64)
            };
            let jk = |k: i32| {
                w.powi(k + 4) / ((k + 4) as f64)
                    + 3.0 * rs * w.powi(k + 3) / ((k + 3) as f64)
                    + 3.0 * rs * rs * w.powi(k + 2) / ((k + 2) as f64)
                    + rs * rs * rs * w.powi(k + 1) / ((k + 1) as f64)
            };
            let pref = 2.0 * std::f64::consts::PI * nf * nf / volume_nm3;
            let u_sh_int = pref * (rc3 / 3.0) * c_sh - 0.5 * nf * c_sh;
            let u_sw_int = pref * ((a6 / 3.0) * ik(3) + (b6 / 4.0) * ik(4));
            let vir_sw = (pref / 6.0) * (a6 * jk(2) + b6 * jk(3));
            (u_tail + u_sh_int + u_sw_int, -u_tail + vir_sw)
        }
        Modifier::Plain => (u_tail, -u_tail),
    };
    (u_disp, vir_diag)
}

#[derive(Debug, Clone)]
pub struct RunConfig {
    pub dt_ps: f64,
    pub steps: u64,
    pub stride: u64,
    pub lj_cutoff_nm: f64,
    pub lj_modifier: Modifier,
    pub disp_corr: DispCorr,
    pub spme: Option<SpmeParams>,
    pub spme_zero_net_force: bool,
    pub ewald_zfac: f64,
    pub enable_3dc: bool,
    pub z_walls: Option<ZWallConfig>,
    pub use_lincs: bool,
    pub lincs_order: usize,
    pub lincs_iter: usize,
    pub temp_ref_k: Option<f64>,
    pub temp_end_k: Option<f64>,
    pub tau_t_ps: f64,
    pub pressure_bar: Option<f64>,
    pub barostat_mode: BarostatMode,
    pub barostat_scale_vel: bool,
    pub tau_p_ps: f64,
    pub compressibility_bar_inv: f64,
    pub rng_seed: u64,
}

#[derive(Debug, Clone, Default)]
pub struct EnergyBreakdown {
    pub bond: f64,
    pub angle: f64,
    pub proper_dih: f64,
    pub improper_dih: f64,
    pub lj_sr: f64,
    pub lj_14: f64,
    pub disp_corr: f64,
    pub coul_direct: f64,
    pub coul_recip: f64,
    pub coul_self: f64,
    pub coul_excl: f64,
    pub coul_14: f64,
    pub slab_3dc: f64,
    pub z_walls: f64,
    pub posres: f64,
    pub umbrella: f64,
    pub metad: f64,
    pub external: f64,
    pub dhdl_vdw: f64,
    pub dhdl_coul: f64,
}

impl EnergyBreakdown {
    pub fn total_potential(&self) -> f64 {
        self.bond
            + self.angle
            + self.proper_dih
            + self.improper_dih
            + self.lj_sr
            + self.lj_14
            + self.disp_corr
            + self.coul_direct
            + self.coul_recip
            + self.coul_self
            + self.coul_excl
            + self.coul_14
            + self.slab_3dc
            + self.z_walls
            + self.posres
            + self.umbrella
            + self.metad
            + self.external
    }
}

#[derive(Debug, Clone)]
pub struct EvalResult {
    pub energies: EnergyBreakdown,
    pub forces: Vec<Vec3>,
    pub virial: [[f64; 3]; 3],
}

#[derive(Debug, Clone)]
pub struct StepRecord {
    pub step: u64,
    pub time_ps: f64,
    pub potential_kj: f64,
    pub kinetic_kj: f64,
    pub total_kj: f64,
    pub temperature_k: f64,
    pub pressure_bar: f64,
    pub pressure_diag_bar: [f64; 3],
    pub box_diag: [f64; 3],
    pub dhdl_vdw: f64,
    pub dhdl_coul: f64,
}

#[derive(Debug, Clone)]
pub struct SampledFrame {
    pub topology_version: u64,
    pub step: u64,
    pub time_ps: f64,
    pub cell: Cell,
    pub positions: Vec<Vec3>,
}

#[derive(Debug, Clone)]
pub struct RunSummary {
    pub final_step: u64,
    pub final_time_ps: f64,
    pub final_topology_version: u64,
    pub final_cell: Cell,
    pub final_positions: Vec<Vec3>,
    pub final_velocities: Vec<Vec3>,
    pub final_rng: RngState,
    pub bath_energy_kj: f64,
    pub initial_eval: EvalResult,
    pub trajectory: Vec<StepRecord>,
    pub sampled_frames: Vec<SampledFrame>,
    pub evaporation_events: Vec<EvaporationEvent>,
    pub final_segment_counts: Vec<usize>,
    pub final_metad_hills: Vec<GaussianHill>,
    pub final_metad2d_hills: Vec<GaussianHill2D>,
}

fn add_virial(dst: &mut [[f64; 3]; 3], src: &[[f64; 3]; 3]) {
    for a in 0..3 {
        for b in 0..3 {
            dst[a][b] += src[a][b];
        }
    }
}

/// Evaluate harmonic `[ position_restraints ]` (`funct = 1`) with full triclinic PBC MIC
/// and symmetric affine-strain virial tensor `Xi_ab = -0.25 * (r_tilde_a F_b + r_tilde_b F_a)`.
pub fn evaluate_position_restraints(
    cell: Cell,
    positions: &[Vec3],
    posres: &[PositionRestraint],
    forces: &mut [Vec3],
    virial: &mut [[f64; 3]; 3],
) -> Result<f64, String> {
    let mut energy = 0.0;
    for (idx, pr) in posres.iter().enumerate() {
        if pr.atom >= positions.len() {
            return Err(format!(
                "position_restraints entry {idx} atom {} out of bounds ({})",
                pr.atom,
                positions.len()
            ));
        }
        if !pr.fc.iter().all(|&k| k.is_finite() && k >= 0.0)
            || !pr.ref_pos.iter().all(|&x| x.is_finite())
        {
            return Err(format!("position_restraints entry {idx} invalid params or ref_pos"));
        }
        let d = mic_vec(cell, positions[pr.atom], pr.ref_pos);
        let mut f = [0.0; 3];
        let mut r_tilde = [0.0; 3];
        for a in 0..3 {
            energy += 0.5 * pr.fc[a] * d[a] * d[a];
            f[a] = -pr.fc[a] * d[a];
            forces[pr.atom][a] += f[a];
            r_tilde[a] = pr.ref_pos[a] + d[a];
        }
        for a in 0..3 {
            for b in 0..3 {
                virial[a][b] -= 0.25 * (r_tilde[a] * f[b] + r_tilde[b] * f[a]);
            }
        }
    }
    Ok(energy)
}

pub fn evaluate_umbrella_restraint(
    cell: Cell,
    positions: &[Vec3],
    umb: &UmbrellaRestraint,
    forces: &mut [Vec3],
    virial: &mut [[f64; 3]; 3],
) -> Result<(f64, f64), String> {
    if umb.group_a.is_empty() {
        return Ok((0.0, 0.0));
    }
    let lz = cell.diagonal[2];
    let r0_a = positions[umb.group_a[0]];
    let z_a: f64 = r0_a[2]
        + umb
            .group_a
            .iter()
            .zip(&umb.weights_a)
            .map(|(&idx, &w)| mic_vec(cell, positions[idx], r0_a)[2] * w)
            .sum::<f64>();
    if !z_a.is_finite() {
        return Err("non-finite umbrella group A COM".into());
    }
    let dz = if umb.group_b.is_empty() {
        let mut d = z_a - umb.z0_nm;
        if lz > 0.0 {
            d -= lz * (d / lz).round();
        }
        d
    } else {
        let r0_b = positions[umb.group_b[0]];
        let z_b: f64 = r0_b[2]
            + umb
                .group_b
                .iter()
                .zip(&umb.weights_b)
                .map(|(&idx, &w)| mic_vec(cell, positions[idx], r0_b)[2] * w)
                .sum::<f64>();
        if !z_b.is_finite() {
            return Err("non-finite umbrella group B COM".into());
        }
        let mut d = (z_a - z_b) - umb.z0_nm;
        if lz > 0.0 {
            d -= lz * (d / lz).round();
        }
        d
    };
    let rz_vir = umb.z0_nm + dz;
    let u = 0.5 * umb.k_kj_mol_nm2 * dz * dz;
    let f_tot = -umb.k_kj_mol_nm2 * dz;
    for (&idx, &w) in umb.group_a.iter().zip(&umb.weights_a) {
        forces[idx][2] += f_tot * w;
    }
    if !umb.group_b.is_empty() {
        for (&idx, &w) in umb.group_b.iter().zip(&umb.weights_b) {
            forces[idx][2] -= f_tot * w;
        }
    }
    virial[2][2] += -0.5 * rz_vir * f_tot;
    Ok((u, rz_vir))
}

/// Evaluate all active force-field components on a single configuration.
pub fn evaluate_full(
    cell: Cell,
    positions: &[Vec3],
    topo: &FullTopology,
    cfg: &RunConfig,
) -> Result<EvalResult, String> {
    let n = positions.len();
    let vsite_sys = if topo.vsites.is_empty() {
        None
    } else {
        Some(VSiteSystem::new(topo.vsites.clone(), &topo.masses)?)
    };
    let mut reconstructed_pos;
    let eval_pos: &[Vec3] = if let Some(ref vs) = vsite_sys {
        reconstructed_pos = positions.to_vec();
        vs.construct_positions(cell, &mut reconstructed_pos)?;
        &reconstructed_pos
    } else {
        positions
    };

    let mut energies = EnergyBreakdown::default();
    let mut forces = vec![[0.0; 3]; n];
    let mut virial = [[0.0; 3]; 3];

    // 1. Bonded interactions (bonds/1, angles/1, dihedrals/9 proper, dihedrals/4 improper)
    for term in &topo.bonded {
        let local_xyz: Vec<Vec3> = term.atoms.iter().map(|&idx| eval_pos[idx]).collect();
        let sp = bonded::evaluate(cell, &local_xyz, term.potential)?;
        match term.kind {
            BondedKind::Bond => energies.bond += sp.energy,
            BondedKind::Angle => energies.angle += sp.energy,
            BondedKind::ProperDihedral => energies.proper_dih += sp.energy,
            BondedKind::ImproperDihedral => energies.improper_dih += sp.energy,
        }
        for (&atom_idx, f) in term.atoms.iter().zip(&sp.forces) {
            for a in 0..3 {
                forces[atom_idx][a] += f[a];
            }
        }
        add_virial(&mut virial, &sp.virial);
    }
    for cm in &topo.cmaps {
        let xyz5: [Vec3; 5] = std::array::from_fn(|k| eval_pos[cm.atoms[k]]);
        let sp = bonded::evaluate_cmap(cell, &xyz5, &topo.cmap_grids[cm.grid_idx])?;
        energies.proper_dih += sp.energy;
        for (&atom_idx, f) in cm.atoms.iter().zip(&sp.forces) {
            for a in 0..3 {
                forces[atom_idx][a] += f[a];
            }
        }
        add_virial(&mut virial, &sp.virial);
    }

    // 2 & 3. Nonbonded LJ + SPME electrostatics (standard or Alchemical FEP/TI soft-core)
    let mut pme_hook_offsets: Vec<(usize, usize)> = Vec::new();
    let mut pme_query_pos: Vec<Vec3> = Vec::new();
    for hook in &topo.external_forces {
        if hook.0.pme_enabled() {
            let start = pme_query_pos.len();
            for &idx in hook.0.subset_atoms() {
                if idx < n {
                    pme_query_pos.push(eval_pos[idx]);
                }
            }
            pme_hook_offsets.push((start, pme_query_pos.len()));
        } else {
            pme_hook_offsets.push((0, 0));
        }
    }
    let mut pme_phi_all: Vec<f64> = vec![0.0; pme_query_pos.len()];
    let mut pme_efield_all: Vec<Vec3> = vec![[0.0; 3]; pme_query_pos.len()];
    let mut spme_net_f = [0.0f64; 3];
    if let Some(ref alc) = topo.alchemical {
        let mut ewald_cell = cell;
        ewald_cell.diagonal[2] *= cfg.ewald_zfac;
        let lj_14_pairs: Vec<[usize; 2]> = topo.lj_pairs.iter().map(|p| p.atoms).collect();
        let nt = topo.atom_types.len();
        let pair_mat: Vec<[f64; 2]> = if topo.lj_pair_matrix.len() == nt * nt {
            topo.lj_pair_matrix.clone()
        } else {
            let mut m = vec![[0.0; 2]; nt * nt];
            for ti in 0..nt {
                for tj in 0..nt {
                    let ai = &topo.atom_types[ti];
                    let aj = &topo.atom_types[tj];
                    let sig = if topo.comb_rule == 3 {
                        (ai.sigma * aj.sigma).sqrt()
                    } else {
                        0.5 * (ai.sigma + aj.sigma)
                    };
                    let eps = (ai.epsilon * aj.epsilon).sqrt();
                    m[ti * nt + tj] = [4.0 * eps * sig.powi(6), 4.0 * eps * sig.powi(12)];
                }
            }
            m
        };
        let pair_14_c: Vec<[f64; 2]> = if topo.lj_pair_14_c6_c12.len() == topo.lj_pairs.len() {
            topo.lj_pair_14_c6_c12.clone()
        } else {
            topo.lj_pairs
                .iter()
                .map(|p| {
                    let s = p.parameters.sigma;
                    let e = p.parameters.epsilon;
                    [4.0 * e * s.powi(6), 4.0 * e * s.powi(12)]
                })
                .collect()
        };
        let alc_out = evaluate_alchemical_nonbonded(
            cell,
            ewald_cell,
            eval_pos,
            &topo.atom_type_ids,
            nt,
            &pair_mat,
            &lj_14_pairs,
            &pair_14_c,
            &topo.charges,
            &topo.excl_set,
            &topo.coul_14_scales,
            cfg.lj_cutoff_nm,
            cfg.lj_modifier,
            cfg.spme,
            alc,
        )?;
        energies.lj_sr = alc_out.lj_sr;
        energies.lj_14 = alc_out.lj_14;
        energies.coul_direct = alc_out.coul_direct;
        energies.coul_recip = alc_out.coul_recip;
        energies.coul_self = alc_out.coul_self;
        energies.coul_excl = alc_out.coul_excl;
        energies.coul_14 = alc_out.coul_14;
        energies.dhdl_vdw = alc_out.dhdl_vdw;
        energies.dhdl_coul = alc_out.dhdl_coul;
        for (dst, src) in forces.iter_mut().zip(&alc_out.forces) {
            for a in 0..3 {
                dst[a] += src[a];
            }
        }
        for (dst, &src) in spme_net_f.iter_mut().zip(&alc_out.spme_net_force) {
            *dst += src;
        }
        add_virial(&mut virial, &alc_out.virial);
    } else {
        // 2. Multi-type LJ + exclusions + LJ-14
        let nb_in = NbInput {
            positions: eval_pos,
            types: &topo.atom_types,
            atom_types: &topo.atom_type_ids,
            exclusions: &topo.exclusions,
            pairs: &topo.lj_pairs,
            cutoff: cfg.lj_cutoff_nm,
            modifier: cfg.lj_modifier,
        };
        let nb_out = if topo.lj_pair_matrix.len() == topo.atom_types.len() * topo.atom_types.len()
            && topo.lj_pair_14_c6_c12.len() == topo.lj_pairs.len()
        {
            molecular::evaluate_with_pair_matrix(
                cell,
                &nb_in,
                &topo.lj_pair_matrix,
                &topo.lj_pair_14_c6_c12,
            )?
        } else {
            molecular::evaluate_with_comb_rule(cell, &nb_in, topo.comb_rule)?
        };
        energies.lj_sr = nb_out.regular.energy;
        energies.lj_14 = nb_out.special.energy;
        for (dst, (f_reg, f_sp)) in forces
            .iter_mut()
            .zip(nb_out.regular.forces.iter().zip(&nb_out.special.forces))
        {
            for a in 0..3 {
                dst[a] += f_reg[a] + f_sp[a];
            }
        }
        add_virial(&mut virial, &nb_out.regular.virial);
        add_virial(&mut virial, &nb_out.special.virial);

        // 3. SPME electrostatics (with optional ewald_zfac extended Z box for 3dc slabs)
        if let Some(spme_params) = cfg.spme {
            let mut ewald_cell = cell;
            ewald_cell.diagonal[2] *= cfg.ewald_zfac;
            let (spme_out, q_phi, q_ef) = evaluate_spme_with_query(
                ewald_cell,
                eval_pos,
                &topo.charges,
                &topo.excl_set,
                &topo.coul_14_scales,
                spme_params,
                &pme_query_pos,
            )?;
            pme_phi_all = q_phi;
            pme_efield_all = q_ef;
            energies.coul_direct = spme_out.energy_direct;
            energies.coul_recip = spme_out.energy_recip;
            energies.coul_self = spme_out.energy_self;
            energies.coul_excl = spme_out.energy_excl;
            energies.coul_14 = spme_out.energy_coul_14;
            for (dst, src) in forces.iter_mut().zip(&spme_out.forces) {
                for a in 0..3 {
                    dst[a] += src[a];
                    spme_net_f[a] += src[a];
                }
            }
            add_virial(&mut virial, &spme_out.virial);
        }
    }

    // 4. M3B 3dc Yeh-Berkowitz dipole correction (standard or alchemical dual-state)
    if cfg.enable_3dc {
        if let Some(ref alc) = topo.alchemical {
            let q_b: Vec<f64> = topo
                .charges
                .iter()
                .enumerate()
                .map(|(i, &q)| if alc.perturbed_atoms[i] { 0.0 } else { q })
                .collect();
            let (dc, dhdl_3dc) = evaluate_3dc_alchemical(
                cell,
                eval_pos,
                &topo.charges,
                &q_b,
                alc.lambda_coul,
                cfg.ewald_zfac,
            )?;
            energies.slab_3dc = dc.energy;
            energies.dhdl_coul += dhdl_3dc;
            for (dst, src) in forces.iter_mut().zip(&dc.forces) {
                for a in 0..3 {
                    dst[a] += src[a];
                }
            }
            add_virial(&mut virial, &dc.virial);
        } else {
            let dc = evaluate_3dc(cell, eval_pos, &topo.charges, cfg.ewald_zfac)?;
            energies.slab_3dc = dc.energy;
            for (dst, src) in forces.iter_mut().zip(&dc.forces) {
                for a in 0..3 {
                    dst[a] += src[a];
                }
            }
            add_virial(&mut virial, &dc.virial);
        }
    }

    // 5. M3B dual 9-3 Z-walls
    if let Some(w_cfg) = cfg.z_walls {
        let w = evaluate_z_walls_93(cell, eval_pos, &topo.wall_params, w_cfg)?;
        energies.z_walls = w.energy;
        for (dst, src) in forces.iter_mut().zip(&w.forces) {
            for a in 0..3 {
                dst[a] += src[a];
            }
        }
        add_virial(&mut virial, &w.virial);
    }

    // 5a. Harmonic [ position_restraints ] (funct = 1)
    if !topo.posres.is_empty() {
        energies.posres =
            evaluate_position_restraints(cell, eval_pos, &topo.posres, &mut forces, &mut virial)?;
    }
    // 5a'. Harmonic Z Umbrella Sampling restraint
    if let Some(ref umb) = topo.umbrella {
        let (u_umb, _) =
            evaluate_umbrella_restraint(cell, eval_pos, umb, &mut forces, &mut virial)?;
        energies.umbrella = u_umb;
    }
    // 5a''. Well-Tempered Metadynamics bias (1D and/or 2D)
    if let Some(ref metad) = topo.metad {
        let (u_metad, _) =
            evaluate_metadynamics(cell, eval_pos, metad, &mut forces, &mut virial)?;
        energies.metad += u_metad;
    }
    if let Some(ref metad2d) = topo.metad2d {
        let (u_metad2d, _) =
            evaluate_metadynamics_2d(cell, eval_pos, metad2d, &mut forces, &mut virial)?;
        energies.metad += u_metad2d;
    }
    // 5a'''. Custom External Force / ML-MM Plugin Hooks (v1 mechanical + v2 dynamic electrostatic + v3 PME)
    if !topo.external_forces.is_empty() {
        for (h_idx, hook) in topo.external_forces.iter().enumerate() {
            let subset = hook.0.subset_atoms();
            let mut sub_pos = Vec::with_capacity(subset.len());
            for &idx in subset {
                if idx >= n {
                    return Err(format!(
                        "external force '{}' atom {idx} out of bounds ({n})",
                        hook.0.name()
                    ));
                }
                sub_pos.push(eval_pos[idx]);
            }
            let mut sub_f = vec![[0.0; 3]; subset.len()];
            let mut sub_v = [[0.0; 3]; 3];
            let use_pme = hook.0.pme_enabled();
            let (pme_start, pme_end) = pme_hook_offsets.get(h_idx).copied().unwrap_or((0, 0));
            let u_ext = if let Some(rc_env) = hook.0.env_cutoff_nm() {
                let (env_idx, env_pos, env_q) =
                    select_env_atoms(cell, eval_pos, subset, &topo.charges, rc_env);
                let mut env_f = vec![[0.0; 3]; env_idx.len()];
                let e = if use_pme && pme_end - pme_start == subset.len() {
                    hook.0.evaluate_with_env_pme(
                        cell,
                        &sub_pos,
                        &env_idx,
                        &env_pos,
                        &env_q,
                        &pme_phi_all[pme_start..pme_end],
                        &pme_efield_all[pme_start..pme_end],
                        &mut sub_f,
                        &mut env_f,
                        &mut sub_v,
                    )?
                } else {
                    hook.0.evaluate_with_env(
                        cell,
                        &sub_pos,
                        &env_idx,
                        &env_pos,
                        &env_q,
                        &mut sub_f,
                        &mut env_f,
                        &mut sub_v,
                    )?
                };
                for (&gidx, ef) in env_idx.iter().zip(&env_f) {
                    for a in 0..3 {
                        forces[gidx][a] += ef[a];
                    }
                }
                e
            } else if use_pme && pme_end - pme_start == subset.len() {
                hook.0.evaluate_with_env_pme(
                    cell,
                    &sub_pos,
                    &[],
                    &[],
                    &[],
                    &pme_phi_all[pme_start..pme_end],
                    &pme_efield_all[pme_start..pme_end],
                    &mut sub_f,
                    &mut [],
                    &mut sub_v,
                )?
            } else {
                hook.0.evaluate(cell, &sub_pos, &mut sub_f, &mut sub_v)?
            };
            energies.external += u_ext;
            for (&idx, f) in subset.iter().zip(&sub_f) {
                for a in 0..3 {
                    forces[idx][a] += f[a];
                }
            }
            add_virial(&mut virial, &sub_v);
            if use_pme
                && let Some(spme_params) = cfg.spme
                && pme_end - pme_start == subset.len()
            {
                let mut ml_q = vec![0.0f64; subset.len()];
                if hook.0.pme_ml_charges(&mut ml_q) {
                    let mut ewald_cell = cell;
                    ewald_cell.diagonal[2] *= cfg.ewald_zfac;
                    let (back_f, back_vir) = evaluate_spme_ml_backreaction(
                        ewald_cell,
                        eval_pos,
                        &topo.charges,
                        subset,
                        &ml_q,
                        spme_params,
                    )?;
                    for (dst, src) in forces.iter_mut().zip(&back_f) {
                        for a in 0..3 {
                            dst[a] += src[a];
                            spme_net_f[a] += src[a];
                        }
                    }
                    for (&qi, &ef) in ml_q.iter().zip(&pme_efield_all[pme_start..pme_end]) {
                        for a in 0..3 {
                            spme_net_f[a] += qi * ef[a];
                        }
                    }
                    add_virial(&mut virial, &back_vir);
                }
            }
        }
    }

    if cfg.spme_zero_net_force && cfg.spme.is_some() {
        let m_tot: f64 = topo.masses.iter().filter(|&&m| m > 0.0).sum();
        if m_tot > 0.0 {
            for (f, &m) in forces.iter_mut().zip(&topo.masses) {
                if m > 0.0 {
                    let w = m / m_tot;
                    for a in 0..3 {
                        f[a] -= w * spme_net_f[a];
                    }
                }
            }
        }
    }

    // 5b. Redistribute virtual site forces & transfer virial onto constructing atoms
    if let Some(ref vs) = vsite_sys {
        vs.redistribute_forces(cell, eval_pos, &mut forces, &mut virial)?;
    }

    // 6. Analytical isotropic long-range LJ dispersion correction (DispCorr = EnerPres)
    if cfg.disp_corr == DispCorr::EnerPres {
        let vol = cell.diagonal[0] * cell.diagonal[1] * cell.diagonal[2];
        let (avg_c6_eff, d_avg_c6_dlam) = if let Some(ref alc) = topo.alchemical {
            topo.avg_c6_alchemical(alc)
        } else {
            (topo.avg_c6(), 0.0)
        };
        let (u_dc, vir_dc) = dispersion_correction(
            n,
            vol,
            avg_c6_eff,
            cfg.lj_cutoff_nm,
            cfg.lj_modifier,
            cfg.disp_corr,
        );
        energies.disp_corr = u_dc;
        if d_avg_c6_dlam != 0.0 {
            let (du_dc, _) = dispersion_correction(
                n,
                vol,
                -d_avg_c6_dlam,
                cfg.lj_cutoff_nm,
                cfg.lj_modifier,
                cfg.disp_corr,
            );
            energies.dhdl_vdw -= du_dc;
        }
        virial[0][0] += vir_dc;
        virial[1][1] += vir_dc;
        virial[2][2] += vir_dc;
    }

    Ok(EvalResult {
        energies,
        forces,
        virial,
    })
}

/// Run (or resume from a Checkpoint) full-force-field MD on CPU f64, with optional
/// live mid-loop M4 solvent evaporation and topology/LINCS/DOF hot-rebuild.
#[allow(clippy::too_many_arguments)]
pub fn run_md(
    mut cell: Cell,
    mut positions: Vec<Vec3>,
    mut velocities: Vec<Vec3>,
    topo: &FullTopology,
    cfg: &RunConfig,
    resume_cpt: Option<&Checkpoint>,
    save_cpt_path: Option<&Path>,
    mut evap_runtime: Option<(&mut DynamicSystemState, &EvaporationConfig, u64)>,
) -> Result<RunSummary, String> {
    let mut active_topo = topo.clone();
    let (mut step, mut time_ps, mut rng, init_bath) = if let Some(cpt) = resume_cpt {
        if cpt.positions.len() != positions.len() || cpt.velocities.len() != velocities.len() {
            return Err(format!(
                "checkpoint atom count mismatch: expected {}, got pos={} vel={}",
                positions.len(),
                cpt.positions.len(),
                cpt.velocities.len()
            ));
        }
        cell = cpt.cell;
        positions = cpt.positions.clone();
        velocities = cpt.velocities.clone();
        (cpt.step, cpt.time_ps, cpt.rng, cpt.bath_energy_kj)
    } else {
        (0u64, 0.0f64, RngState::from_seed(cfg.rng_seed), 0.0f64)
    };
    let mut topo_ver = evap_runtime.as_ref().map_or(0, |(ds, _, _)| ds.topology_version);

    let com_mode: u8 = if cfg.temp_ref_k.is_some()
        && active_topo.posres.is_empty()
        && active_topo
            .umbrella
            .as_ref()
            .is_none_or(|u| !u.group_b.is_empty())
    {
        if cfg.z_walls.is_some() { 2 } else { 1 }
    } else {
        0
    };
    let com_dof = match com_mode {
        1 => 3usize,
        2 => 2usize,
        _ => 0usize,
    };
    let remove_com = |vels: &mut [Vec3], masses: &[f64]| {
        if com_mode == 0 || vels.is_empty() {
            return;
        }
        let mut px = 0.0;
        let mut py = 0.0;
        let mut pz = 0.0;
        let mut m_tot = 0.0;
        for (v, &m) in vels.iter().zip(masses) {
            px += m * v[0];
            py += m * v[1];
            pz += m * v[2];
            m_tot += m;
        }
        if m_tot > 0.0 {
            let vcx = px / m_tot;
            let vcy = py / m_tot;
            let vcz = if com_mode == 1 { pz / m_tot } else { 0.0 };
            for (v, &m) in vels.iter_mut().zip(masses) {
                if m > 0.0 {
                    v[0] -= vcx;
                    v[1] -= vcy;
                    v[2] -= vcz;
                }
            }
        }
    };

    let mut lincs = LincsSystem::new(
        active_topo.active_constraints(cfg.use_lincs),
        &active_topo.masses,
        cfg.lincs_order,
        cfg.lincs_iter,
    )?;
    let mut settle = SettleSystem::new(active_topo.settles.clone(), &active_topo.masses)?;
    let mut vsites = VSiteSystem::new(active_topo.vsites.clone(), &active_topo.masses)?;
    if !vsites.is_empty() {
        vsites.construct_positions(cell, &mut positions)?;
        for s in &vsites.sites {
            velocities[s.vsite] = [0.0; 3];
        }
    }
    if resume_cpt.is_none() {
        if !lincs.constraints.is_empty() {
            lincs.constrain_velocities(cell, &positions, &mut velocities)?;
        }
        if !settle.is_empty() {
            settle.constrain_velocities(cell, &positions, &mut velocities)?;
        }
        remove_com(&mut velocities, &active_topo.masses);
    }
    let massive_atoms = active_topo.masses.iter().filter(|&&m| m > 0.0).count();
    let mut dof = (3 * massive_atoms)
        .saturating_sub(lincs.dof_removed() + settle.dof_removed() + com_dof)
        .max(1);

    if let Some(t_end) = cfg.temp_end_k
        && (!t_end.is_finite() || t_end <= 0.0)
    {
        return Err("V-rescale temp_end_k must be > 0".into());
    }
    let mut thermo = match cfg.temp_ref_k {
        Some(t_ref) => {
            let mut vr = VRescale::new(t_ref, cfg.tau_t_ps, dof)?;
            vr.bath_energy_kj = init_bath;
            Some(vr)
        }
        None => None,
    };
    let mut baro = cfg.pressure_bar.map(|p_ref| CRescale {
        mode: cfg.barostat_mode,
        p_ref_bar: p_ref,
        tau_p_ps: cfg.tau_p_ps,
        compressibility_bar_inv: cfg.compressibility_bar_inv,
        temp_ref_k: cfg.temp_ref_k.unwrap_or(0.0),
    });

    let initial_eval = evaluate_full(cell, &positions, &active_topo, cfg)?;
    let mut cur_eval = initial_eval.clone();
    let mut trajectory = Vec::new();
    let mut sampled_frames = vec![SampledFrame {
        topology_version: topo_ver,
        step,
        time_ps,
        cell,
        positions: positions.clone(),
    }];
    let mut evaporation_events = Vec::new();

    let ke_of = |vels: &[Vec3], masses: &[f64]| -> f64 {
        vels.iter()
            .zip(masses)
            .map(|(v, &m)| 0.5 * m * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]))
            .sum()
    };

    if cfg.steps == 0 {
        let ke0 = ke_of(&velocities, &active_topo.masses);
        let pot0 = cur_eval.energies.total_potential();
        let p_t = CRescale::pressure_tensor_bar(cell, &velocities, &active_topo.masses, cur_eval.virial);
        let p_iso = (p_t[0][0] + p_t[1][1] + p_t[2][2]) / 3.0;
        trajectory.push(StepRecord {
            step,
            time_ps,
            potential_kj: pot0,
            kinetic_kj: ke0,
            total_kj: pot0 + ke0,
            temperature_k: 2.0 * ke0 / ((dof as f64) * KB),
            pressure_bar: p_iso,
            pressure_diag_bar: [p_t[0][0], p_t[1][1], p_t[2][2]],
            box_diag: cell.diagonal,
            dhdl_vdw: cur_eval.energies.dhdl_vdw,
            dhdl_coul: cur_eval.energies.dhdl_coul,
        });
    } else {
        for s in 1..=cfg.steps {
            let (mut e_kin, vir_constr) = leapfrog_step_with_settle(
                cell,
                &mut positions,
                &mut velocities,
                &cur_eval.forces,
                &active_topo.masses,
                &lincs,
                &settle,
                cfg.dt_ps,
            )?;
            if !vsites.is_empty() {
                vsites.construct_positions(cell, &mut positions)?;
            }
            let mut total_vir = cur_eval.virial;
            add_virial(&mut total_vir, &vir_constr);

            let cur_temp_ref = cfg.temp_ref_k.map(|t0| {
                if let Some(t1) = cfg.temp_end_k {
                    let frac = (s as f64) / (cfg.steps.max(1) as f64);
                    t0 + (t1 - t0) * frac
                } else {
                    t0
                }
            });
            if let Some(ref mut vr) = thermo {
                if let Some(t_cur) = cur_temp_ref {
                    vr.temp_ref_k = t_cur;
                }
                vr.apply(&mut velocities, &active_topo.masses, cfg.dt_ps, &mut rng);
                e_kin = ke_of(&velocities, &active_topo.masses);
            }
            if com_mode > 0 && s.is_multiple_of(10) {
                remove_com(&mut velocities, &active_topo.masses);
                e_kin = ke_of(&velocities, &active_topo.masses);
            }
            let p_tensor =
                CRescale::pressure_tensor_bar(cell, &velocities, &active_topo.masses, total_vir);
            if let Some(ref mut br) = baro {
                if let Some(t_cur) = cur_temp_ref {
                    br.temp_ref_k = t_cur;
                }
                let vel_opt = if cfg.barostat_scale_vel {
                    Some(velocities.as_mut_slice())
                } else {
                    None
                };
                br.apply_with_velocities(
                    &mut cell,
                    &mut positions,
                    vel_opt,
                    p_tensor,
                    cfg.dt_ps,
                    &mut rng,
                );
                if !vsites.is_empty() {
                    vsites.construct_positions(cell, &mut positions)?;
                }
                if cfg.barostat_scale_vel {
                    e_kin = ke_of(&velocities, &active_topo.masses);
                }
            }

            step += 1;
            time_ps += cfg.dt_ps;

            // Live mid-loop M4 evaporation transaction & hot-rebuild at full step boundary
            if let Some((ref mut dyn_state, ecfg, evap_every)) = evap_runtime
                && evap_every > 0
                && s.is_multiple_of(evap_every)
            {
                dyn_state.positions.clone_from(&positions);
                dyn_state.velocities.clone_from(&velocities);
                let prev_stable = dyn_state.compact_to_stable.clone();
                if let Some(ev) = dyn_state.try_evaporate_step(step, time_ps, ecfg)? {
                    let surviving: HashSet<u64> =
                        dyn_state.compact_to_stable.iter().copied().collect();
                    let kept_old: Vec<usize> = prev_stable
                        .iter()
                        .enumerate()
                        .filter(|&(_, sid)| surviving.contains(sid))
                        .map(|(idx, _)| idx)
                        .collect();
                    active_topo = active_topo.rebuild_from_kept_indices(&kept_old);
                    positions = dyn_state.positions.clone();
                    velocities = dyn_state.velocities.clone();
                    topo_ver = ev.to_version;
                    lincs = LincsSystem::new(
                        active_topo.active_constraints(cfg.use_lincs),
                        &active_topo.masses,
                        cfg.lincs_order,
                        cfg.lincs_iter,
                    )?;
                    settle = SettleSystem::new(active_topo.settles.clone(), &active_topo.masses)?;
                    vsites = VSiteSystem::new(active_topo.vsites.clone(), &active_topo.masses)?;
                    let massive_now = active_topo.masses.iter().filter(|&&m| m > 0.0).count();
                    dof = (3 * massive_now)
                        .saturating_sub(lincs.dof_removed() + settle.dof_removed() + com_dof)
                        .max(1);
                    if let Some(ref mut vr) = thermo {
                        vr.dof = dof;
                    }
                    evaporation_events.push(ev);
                }
            }

            // Well-Tempered Metadynamics hill deposition every `pace` steps
            if let Some(ref mut metad) = active_topo.metad
                && metad.pace > 0
                && step.is_multiple_of(metad.pace)
            {
                let mut f_dummy = vec![[0.0; 3]; positions.len()];
                let mut v_dummy = [[0.0; 3]; 3];
                let (_, cv_val) =
                    evaluate_metadynamics(cell, &positions, metad, &mut f_dummy, &mut v_dummy)?;
                let period = metad.period(cell);
                metad.deposit_hill(cv_val, period);
            }
            if let Some(ref mut metad2d) = active_topo.metad2d
                && metad2d.pace > 0
                && step.is_multiple_of(metad2d.pace)
            {
                let mut f_dummy = vec![[0.0; 3]; positions.len()];
                let mut v_dummy = [[0.0; 3]; 3];
                let (_, cv_vals) =
                    evaluate_metadynamics_2d(cell, &positions, metad2d, &mut f_dummy, &mut v_dummy)?;
                let periods = metad2d.periods(cell);
                metad2d.deposit_hill(cv_vals, periods);
            }

            cur_eval = evaluate_full(cell, &positions, &active_topo, cfg)?;

            if s == 1 || s == cfg.steps || (cfg.stride > 0 && s.is_multiple_of(cfg.stride)) {
                let pot = cur_eval.energies.total_potential();
                let p_iso = (p_tensor[0][0] + p_tensor[1][1] + p_tensor[2][2]) / 3.0;
                trajectory.push(StepRecord {
                    step,
                    time_ps,
                    potential_kj: pot,
                    kinetic_kj: e_kin,
                    total_kj: pot + e_kin,
                    temperature_k: 2.0 * e_kin / ((dof as f64) * KB),
                    pressure_bar: p_iso,
                    pressure_diag_bar: [p_tensor[0][0], p_tensor[1][1], p_tensor[2][2]],
                    box_diag: cell.diagonal,
                    dhdl_vdw: cur_eval.energies.dhdl_vdw,
                    dhdl_coul: cur_eval.energies.dhdl_coul,
                });
                sampled_frames.push(SampledFrame {
                    topology_version: topo_ver,
                    step,
                    time_ps,
                    cell,
                    positions: positions.clone(),
                });
            }
        }
    }

    let bath_energy_kj = thermo.as_ref().map_or(init_bath, |t| t.bath_energy_kj);
    if let Some(path) = save_cpt_path {
        let (schema_version, topology_version, segment_counts, surviving_mol_ids) =
            if let Some((ds, _, _)) = evap_runtime.as_ref() {
                (
                    2,
                    ds.topology_version,
                    ds.segment_counts.clone(),
                    ds.active_molecules.iter().map(|m| m.mol_id).collect(),
                )
            } else {
                (1, 0, Vec::new(), Vec::new())
            };
        let cpt = Checkpoint {
            schema_version,
            step,
            time_ps,
            cell,
            positions: positions.clone(),
            velocities: velocities.clone(),
            rng,
            bath_energy_kj,
            topology_version,
            segment_counts,
            surviving_mol_ids,
        };
        cpt.save_atomic(path)?;
    }

    let final_segment_counts = evap_runtime
        .as_ref()
        .map(|(ds, _, _)| ds.segment_counts.clone())
        .unwrap_or_default();

    let final_metad_hills = active_topo
        .metad
        .as_ref()
        .map(|m| m.hills.clone())
        .unwrap_or_default();
    let final_metad2d_hills = active_topo
        .metad2d
        .as_ref()
        .map(|m| m.hills.clone())
        .unwrap_or_default();

    Ok(RunSummary {
        final_step: step,
        final_time_ps: time_ps,
        final_topology_version: topo_ver,
        final_cell: cell,
        final_positions: positions,
        final_velocities: velocities,
        final_rng: rng,
        bath_energy_kj,
        initial_eval,
        trajectory,
        sampled_frames,
        evaporation_events,
        final_segment_counts,
        final_metad_hills,
        final_metad2d_hills,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dispcorr_enerpres_matches_gromacs_tail_and_virial_relation() {
        let n = 1287usize;
        let vol = 154.37046367f64;
        let avg_c6 = 1.055026804796e-3f64;
        let rc = 1.0f64;

        let (u_plain, vir_plain) =
            dispersion_correction(n, vol, avg_c6, rc, Modifier::Plain, DispCorr::EnerPres);
        let (u_shift, vir_shift) = dispersion_correction(
            n,
            vol,
            avg_c6,
            rc,
            Modifier::PotentialShift,
            DispCorr::EnerPres,
        );
        // Exact GROMACS 2026.3 double values on 1,287-atom PM6:HDO:BT1 at rc=1.0 nm
        assert!((u_plain - (-23.709095860720)).abs() < 1e-8, "u_plain={u_plain}");
        assert!((u_shift - (-46.739281972554)).abs() < 1e-8, "u_shift={u_shift}");
        assert!((vir_plain - 23.709095860720).abs() < 1e-8, "vir_plain={vir_plain}");
        assert!((vir_shift - vir_plain).abs() < 1e-14);
        // Volume derivative check: P_dc = -2*vir_diag/V = -d(U_tail)/dV * 2? Wait:
        // U_tail ~ V^-1 => -dU_tail/dV = U_tail/V, and P_dc = 2*U_tail/V = -2*vir_diag/V (r^-6 scaling)
        let dv = 1e-5 * vol;
        let (u_p, _) =
            dispersion_correction(n, vol + dv, avg_c6, rc, Modifier::Plain, DispCorr::EnerPres);
        let (u_m, _) =
            dispersion_correction(n, vol - dv, avg_c6, rc, Modifier::Plain, DispCorr::EnerPres);
        let du_dv = (u_p - u_m) / (2.0 * dv);
        assert!(((-2.0 * vir_plain / vol) - (-2.0 * du_dv)).abs() < 1e-10);
    }

    #[test]
    fn position_restraints_forces_and_virial_match_finite_differences_in_triclinic_pbc() {
        let cell = Cell {
            diagonal: [3.2, 3.0, 3.4],
            tilt: [0.35, -0.25, 0.3],
        };
        // Atom 1 intentionally sits across a skewed triclinic boundary relative to its ref_pos
        let ref_positions = [[0.50, 0.50, 0.50], [0.02, 0.03, 0.01]];
        let positions = [[0.53, 0.46, 0.55], [3.18 - 0.0, 3.01 - 0.0, 3.38]];
        let posres = [
            PositionRestraint {
                atom: 0,
                ref_pos: ref_positions[0],
                fc: [1000.0, 1500.0, 2200.0],
            },
            PositionRestraint {
                atom: 1,
                ref_pos: ref_positions[1],
                fc: [800.0, 1200.0, 1700.0],
            },
        ];
        let mut forces = vec![[0.0; 3]; 2];
        let mut vir = [[0.0; 3]; 3];
        let u0 = evaluate_position_restraints(cell, &positions, &posres, &mut forces, &mut vir).unwrap();
        assert!(u0 > 0.0);

        let h = 1e-6;
        for atom in 0..2 {
            for axis in 0..3 {
                let mut pp = positions;
                let mut pm = positions;
                pp[atom][axis] += h;
                pm[atom][axis] -= h;
                let up = evaluate_position_restraints(cell, &pp, &posres, &mut [[0.0; 3]; 2], &mut [[0.0; 3]; 3]).unwrap();
                let um = evaluate_position_restraints(cell, &pm, &posres, &mut [[0.0; 3]; 2], &mut [[0.0; 3]; 3]).unwrap();
                let f_fd = -(up - um) / (2.0 * h);
                assert!((forces[atom][axis] - f_fd).abs() < 1e-6, "posres force mismatch");
            }
        }

        // Affine box strain: r_i' = (I+E) r_i, H' = (I+E) H with fixed ref_pos
        let eps = 1e-6;
        let shift_i = |p: Vec3, r: Vec3| -> Vec3 {
            let d = mic_vec(cell, p, r);
            [r[0] + d[0], r[1] + d[1], r[2] + d[2]]
        };
        let r0_tilde = [shift_i(positions[0], ref_positions[0]), shift_i(positions[1], ref_positions[1])];
        for a in 0..3 {
            for b in a..3 {
                let eval_strain = |sgn: f64| -> f64 {
                    let mut e_mat = [[0.0; 3]; 3];
                    if a == b {
                        e_mat[a][a] = sgn * eps;
                    } else {
                        e_mat[a][b] = 0.5 * sgn * eps;
                        e_mat[b][a] = 0.5 * sgn * eps;
                    }
                    let mut u = 0.0;
                    for (idx, pr) in posres.iter().enumerate() {
                        let v = r0_tilde[idx];
                        let rs: Vec3 = std::array::from_fn(|r| v[r] + (0..3).map(|k| e_mat[r][k] * v[k]).sum::<f64>());
                        for (&r_k, (&ref_k, &fc_k)) in rs.iter().zip(pr.ref_pos.iter().zip(pr.fc.iter())) {
                            let dk = r_k - ref_k;
                            u += 0.5 * fc_k * dk * dk;
                        }
                    }
                    u
                };
                let vir_fd = (eval_strain(1.0) - eval_strain(-1.0)) / (4.0 * eps);
                let vir_ana = 0.5 * (vir[a][b] + vir[b][a]);
                assert!(
                    (vir_ana - vir_fd).abs() < 1e-6,
                    "posres virial ({a},{b}) mismatch: ana={vir_ana} fd={vir_fd}"
                );
            }
        }
    }

    #[test]
    fn cmap_and_umbrella_fd_force_and_virial() {
        let cell = Cell {
            diagonal: [4.2, 4.0, 4.4],
            tilt: [0.35, -0.25, 0.3],
        };

        // 1. CHARMM CMAP bicubic spline analytical force & virial vs finite differences
        let n_grid = 24usize;
        let step = (2.0 * std::f64::consts::PI) / (n_grid as f64);
        let mut raw_grid = Vec::with_capacity(n_grid * n_grid);
        for i in 0..n_grid {
            let phi = -std::f64::consts::PI + (i as f64) * step;
            for j in 0..n_grid {
                let psi = -std::f64::consts::PI + (j as f64) * step;
                raw_grid.push(4.0 * phi.sin() + 2.5 * (2.0 * psi).cos() + 1.5 * (phi - psi).sin());
            }
        }
        let grid = dynamol_core::cmap::CmapGrid::from_raw(n_grid, n_grid, &raw_grid).unwrap();
        let xyz = [
            [0.50, 0.40, 0.60],
            [0.64, 0.43, 0.62],
            [0.72, 0.56, 0.65],
            [0.86, 0.53, 0.72],
            [0.95, 0.64, 0.69],
        ];
        let sp = crate::bonded::evaluate_cmap(cell, &xyz, &grid).unwrap();
        let h = 1e-6;
        for atom in 0..5 {
            for axis in 0..3 {
                let mut pp = xyz;
                let mut pm = xyz;
                pp[atom][axis] += h;
                pm[atom][axis] -= h;
                let up = crate::bonded::evaluate_cmap(cell, &pp, &grid).unwrap().energy;
                let um = crate::bonded::evaluate_cmap(cell, &pm, &grid).unwrap().energy;
                let f_fd = -(up - um) / (2.0 * h);
                assert!(
                    (sp.forces[atom][axis] - f_fd).abs() < 1e-6,
                    "cmap force ({atom},{axis}) mismatch: ana={} fd={f_fd}",
                    sp.forces[atom][axis]
                );
            }
        }
        let eps = 1e-6;
        for a in 0..3 {
            for b in a..3 {
                let eval_strain = |sign: f64| -> f64 {
                    let s = sign * eps;
                    let mut p_def = xyz;
                    for p in &mut p_def {
                        let old = *p;
                        p[a] += s * old[b];
                    }
                    let mut m = [
                        [cell.diagonal[0], cell.tilt[0], cell.tilt[1]],
                        [0.0, cell.diagonal[1], cell.tilt[2]],
                        [0.0, 0.0, cell.diagonal[2]],
                    ];
                    let row_b = m[b];
                    for (dst, &src) in m[a].iter_mut().zip(row_b.iter()) {
                        *dst += s * src;
                    }
                    let c_def = Cell {
                        diagonal: [m[0][0], m[1][1], m[2][2]],
                        tilt: [m[0][1], m[0][2], m[1][2]],
                    };
                    crate::bonded::evaluate_cmap(c_def, &p_def, &grid).unwrap().energy
                };
                let vir_fd = (eval_strain(1.0) - eval_strain(-1.0)) / (4.0 * eps);
                let vir_ana = 0.5 * (sp.virial[a][b] + sp.virial[b][a]);
                assert!(
                    (vir_ana - vir_fd).abs() < 1e-6,
                    "cmap virial ({a},{b}) mismatch: ana={vir_ana} fd={vir_fd}"
                );
            }
        }

        // 2. Umbrella Z-restraint (1-group & 2-group across PBC) force & virial vs finite differences
        let u_pos = [
            [0.5, 0.5, 0.15],
            [0.6, 0.5, 4.35], // wrapped across z=4.4 boundary relative to atom 0
            [1.5, 1.5, 2.30],
            [1.6, 1.5, 2.50],
        ];
        for two_group in [false, true] {
            let umb = if two_group {
                UmbrellaRestraint {
                    group_a: vec![0, 1],
                    weights_a: vec![0.4, 0.6],
                    group_b: vec![2, 3],
                    weights_b: vec![0.5, 0.5],
                    z0_nm: -2.10,
                    k_kj_mol_nm2: 1250.0,
                }
            } else {
                UmbrellaRestraint {
                    group_a: vec![0, 1],
                    weights_a: vec![0.4, 0.6],
                    group_b: Vec::new(),
                    weights_b: Vec::new(),
                    z0_nm: 0.25,
                    k_kj_mol_nm2: 950.0,
                }
            };
            let mut f = vec![[0.0; 3]; u_pos.len()];
            let mut v = [[0.0; 3]; 3];
            let (u0, _cv) = evaluate_umbrella_restraint(cell, &u_pos, &umb, &mut f, &mut v).unwrap();
            assert!(u0 > 0.0);
            for atom in 0..u_pos.len() {
                for axis in 0..3 {
                    let mut pp = u_pos;
                    let mut pm = u_pos;
                    pp[atom][axis] += h;
                    pm[atom][axis] -= h;
                    let mut fp = vec![[0.0; 3]; u_pos.len()];
                    let mut vp = [[0.0; 3]; 3];
                    let (up, _) = evaluate_umbrella_restraint(cell, &pp, &umb, &mut fp, &mut vp).unwrap();
                    let mut fm = vec![[0.0; 3]; u_pos.len()];
                    let mut vm = [[0.0; 3]; 3];
                    let (um, _) = evaluate_umbrella_restraint(cell, &pm, &umb, &mut fm, &mut vm).unwrap();
                    let f_fd = -(up - um) / (2.0 * h);
                    assert!(
                        (f[atom][axis] - f_fd).abs() < 1e-6,
                        "umbrella(two={two_group}) force ({atom},{axis}) mismatch: ana={} fd={f_fd}",
                        f[atom][axis]
                    );
                }
            }
            let eval_z_strain = |sign: f64| -> f64 {
                let s = sign * eps;
                let mut p_def = u_pos;
                for p in &mut p_def {
                    p[2] *= 1.0 + s;
                }
                let c_def = Cell {
                    diagonal: [cell.diagonal[0], cell.diagonal[1], cell.diagonal[2] * (1.0 + s)],
                    tilt: cell.tilt,
                };
                let mut f_tmp = vec![[0.0; 3]; p_def.len()];
                let mut v_tmp = [[0.0; 3]; 3];
                evaluate_umbrella_restraint(c_def, &p_def, &umb, &mut f_tmp, &mut v_tmp)
                    .unwrap()
                    .0
            };
            let vir_zz_fd = (eval_z_strain(1.0) - eval_z_strain(-1.0)) / (4.0 * eps);
            assert!(
                (v[2][2] - vir_zz_fd).abs() < 1e-6,
                "umbrella(two={two_group}) vir_zz mismatch: ana={} fd={vir_zz_fd}",
                v[2][2]
            );
        }
    }

    #[test]
    fn cpu_linear_annealing_ramps_temperature_and_rejects_invalid_temp_end() {
        let n = 8usize;
        let cell = Cell {
            diagonal: [6.0, 6.0, 6.0],
            tilt: [0.0; 3],
        };
        let positions: Vec<Vec3> = (0..n)
            .map(|i| {
                let ix = (i & 1) as f64;
                let iy = ((i >> 1) & 1) as f64;
                let iz = ((i >> 2) & 1) as f64;
                [1.0 + 2.0 * ix, 1.0 + 2.0 * iy, 1.0 + 2.0 * iz]
            })
            .collect();
        let velocities: Vec<Vec3> = (0..n)
            .map(|i| {
                let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
                [0.25 * sign, -0.15 * sign, 0.20 * sign]
            })
            .collect();
        let topo = FullTopology {
            atom_types: vec![AtomType {
                sigma: 0.34,
                epsilon: 0.10,
            }],
            atom_type_ids: vec![0; n],
            masses: vec![12.0; n],
            charges: vec![0.0; n],
            exclusions: (0..n).map(|i| vec![i]).collect(),
            excl_set: HashSet::new(),
            lj_pairs: Vec::new(),
            lj_pair_matrix: vec![[0.0, 0.0]],
            lj_pair_14_c6_c12: Vec::new(),
            coul_14_scales: HashMap::new(),
            bonded: Vec::new(),
            constraints: Vec::new(),
            explicit_constraints: Vec::new(),
            settles: Vec::new(),
            vsites: Vec::new(),
            posres: Vec::new(),
            cmaps: Vec::new(),
            cmap_grids: Vec::new(),
            umbrella: None,
            metad: None,
            metad2d: None,
            alchemical: None,
            external_forces: Vec::new(),
            wall_params: Vec::new(),
            comb_rule: 2,
        };

        let make_cfg = |t0: f64, t1: Option<f64>| RunConfig {
            dt_ps: 0.001,
            steps: 300,
            stride: 10,
            lj_cutoff_nm: 1.0,
            lj_modifier: Modifier::Plain,
            disp_corr: DispCorr::None,
            spme: None,
            spme_zero_net_force: false,
            ewald_zfac: 1.0,
            enable_3dc: false,
            z_walls: None,
            use_lincs: false,
            lincs_order: 4,
            lincs_iter: 1,
            temp_ref_k: Some(t0),
            temp_end_k: t1,
            tau_t_ps: 0.005,
            pressure_bar: None,
            barostat_mode: BarostatMode::Isotropic,
            barostat_scale_vel: false,
            tau_p_ps: 1.0,
            compressibility_bar_inv: 4.5e-5,
            rng_seed: 20270101,
        };

        // Invalid temp_end_k must fail closed before stepping.
        for bad_t in [0.0, -50.0, f64::NAN] {
            let err = run_md(
                cell,
                positions.clone(),
                velocities.clone(),
                &topo,
                &make_cfg(300.0, Some(bad_t)),
                None,
                None,
                None,
            )
            .expect_err("non-positive or NaN temp_end_k must be rejected");
            assert!(
                err.contains("temp_end_k"),
                "unexpected error for bad temp_end_k={bad_t}: {err}"
            );
        }

        // Heating ramp 100 K -> 600 K vs cooling ramp 600 K -> 100 K.
        let heat = run_md(
            cell,
            positions.clone(),
            velocities.clone(),
            &topo,
            &make_cfg(100.0, Some(600.0)),
            None,
            None,
            None,
        )
        .expect("heating ramp run_md");
        let cool = run_md(
            cell,
            positions,
            velocities,
            &topo,
            &make_cfg(600.0, Some(100.0)),
            None,
            None,
            None,
        )
        .expect("cooling ramp run_md");

        let tail_avg = |recs: &[StepRecord]| -> f64 {
            let tail = &recs[recs.len().saturating_sub(6)..];
            tail.iter().map(|r| r.temperature_k).sum::<f64>() / (tail.len() as f64)
        };
        let t_heat = tail_avg(&heat.trajectory);
        let t_cool = tail_avg(&cool.trajectory);
        assert!(
            t_heat > 350.0 && t_cool < 250.0 && t_heat > t_cool + 200.0,
            "CPU annealing ramp did not separate heating/cooling temperatures: heat={t_heat:.1} K, cool={t_cool:.1} K"
        );
    }
}
