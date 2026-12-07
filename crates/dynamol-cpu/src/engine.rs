//! Unified full-force-field CPU f64 MD engine combining:
//! - M2 bonded (bonds/1, angles/1, dihedrals/9 proper, dihedrals/4 improper)
//! - M2 multi-type LJ + exclusions + LJ-14
//! - M3A SPME (direct, reciprocal, self, exclusions, Coul-14, optional shift)
//! - M3A LINCS + Leap-frog, V-rescale, C-rescale (isotropic / semi-isotropic), atomic checkpoints
//! - M3B 2D film (extended electrostatic box, 3dc dipole correction, dual 9-3 Z-walls)

use crate::bonded::{self, Potential as BondedPot};
use crate::ensemble::{BarostatMode, CRescale, Checkpoint, KB, RngState, VRescale};
use crate::film::{WallAtomParams, ZWallConfig, evaluate_3dc, evaluate_z_walls_93};
use crate::lincs::{BondConstraint, LincsSystem, leapfrog_step};
use crate::molecular;
use crate::spme::{SpmeParams, evaluate_spme};
use dynamol_core::evaporation::{DynamicSystemState, EvaporationConfig, EvaporationEvent};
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

#[derive(Debug, Clone)]
pub struct FullTopology {
    pub atom_types: Vec<AtomType>,
    pub atom_type_ids: Vec<usize>,
    pub masses: Vec<f64>,
    pub charges: Vec<f64>,
    pub exclusions: Vec<Vec<usize>>,
    pub excl_set: HashSet<(usize, usize)>,
    pub lj_pairs: Vec<NbPair>,
    pub coul_14_scales: HashMap<(usize, usize), f64>,
    pub bonded: Vec<BondedTerm>,
    pub constraints: Vec<BondConstraint>,
    pub wall_params: Vec<WallAtomParams>,
}

impl FullTopology {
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
        for p in &self.lj_pairs {
            if let (Some(na), Some(nb)) = (old_to_new[p.atoms[0]], old_to_new[p.atoms[1]]) {
                let (a, b) = if na < nb { (na, nb) } else { (nb, na) };
                lj_pairs.push(NbPair {
                    atoms: [a, b],
                    parameters: p.parameters,
                });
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

        Self {
            atom_types: self.atom_types.clone(),
            atom_type_ids,
            masses,
            charges,
            exclusions,
            excl_set,
            lj_pairs,
            coul_14_scales,
            bonded,
            constraints,
            wall_params,
        }
    }
}

#[derive(Debug, Clone)]
pub struct RunConfig {
    pub dt_ps: f64,
    pub steps: u64,
    pub stride: u64,
    pub lj_cutoff_nm: f64,
    pub lj_modifier: Modifier,
    pub spme: Option<SpmeParams>,
    pub ewald_zfac: f64,
    pub enable_3dc: bool,
    pub z_walls: Option<ZWallConfig>,
    pub use_lincs: bool,
    pub lincs_order: usize,
    pub lincs_iter: usize,
    pub temp_ref_k: Option<f64>,
    pub tau_t_ps: f64,
    pub pressure_bar: Option<f64>,
    pub barostat_mode: BarostatMode,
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
    pub coul_direct: f64,
    pub coul_recip: f64,
    pub coul_self: f64,
    pub coul_excl: f64,
    pub coul_14: f64,
    pub slab_3dc: f64,
    pub z_walls: f64,
}

impl EnergyBreakdown {
    pub fn total_potential(&self) -> f64 {
        self.bond
            + self.angle
            + self.proper_dih
            + self.improper_dih
            + self.lj_sr
            + self.lj_14
            + self.coul_direct
            + self.coul_recip
            + self.coul_self
            + self.coul_excl
            + self.coul_14
            + self.slab_3dc
            + self.z_walls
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
    pub box_diag: [f64; 3],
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
}

fn add_virial(dst: &mut [[f64; 3]; 3], src: &[[f64; 3]; 3]) {
    for a in 0..3 {
        for b in 0..3 {
            dst[a][b] += src[a][b];
        }
    }
}

/// Evaluate all active force-field components on a single configuration.
pub fn evaluate_full(
    cell: Cell,
    positions: &[Vec3],
    topo: &FullTopology,
    cfg: &RunConfig,
) -> Result<EvalResult, String> {
    let n = positions.len();
    let mut energies = EnergyBreakdown::default();
    let mut forces = vec![[0.0; 3]; n];
    let mut virial = [[0.0; 3]; 3];

    // 1. Bonded interactions (bonds/1, angles/1, dihedrals/9 proper, dihedrals/4 improper)
    for term in &topo.bonded {
        let local_xyz: Vec<Vec3> = term.atoms.iter().map(|&idx| positions[idx]).collect();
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

    // 2. Multi-type LJ + exclusions + LJ-14
    let nb_in = NbInput {
        positions,
        types: &topo.atom_types,
        atom_types: &topo.atom_type_ids,
        exclusions: &topo.exclusions,
        pairs: &topo.lj_pairs,
        cutoff: cfg.lj_cutoff_nm,
        modifier: cfg.lj_modifier,
    };
    let nb_out = molecular::evaluate(cell, &nb_in)?;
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
        let spme_out = evaluate_spme(
            ewald_cell,
            positions,
            &topo.charges,
            &topo.excl_set,
            &topo.coul_14_scales,
            spme_params,
        )?;
        energies.coul_direct = spme_out.energy_direct;
        energies.coul_recip = spme_out.energy_recip;
        energies.coul_self = spme_out.energy_self;
        energies.coul_excl = spme_out.energy_excl;
        energies.coul_14 = spme_out.energy_coul_14;
        for (dst, src) in forces.iter_mut().zip(&spme_out.forces) {
            for a in 0..3 {
                dst[a] += src[a];
            }
        }
        add_virial(&mut virial, &spme_out.virial);
    }

    // 4. M3B 3dc Yeh-Berkowitz dipole correction
    if cfg.enable_3dc {
        let dc = evaluate_3dc(cell, positions, &topo.charges, cfg.ewald_zfac)?;
        energies.slab_3dc = dc.energy;
        for (dst, src) in forces.iter_mut().zip(&dc.forces) {
            for a in 0..3 {
                dst[a] += src[a];
            }
        }
        add_virial(&mut virial, &dc.virial);
    }

    // 5. M3B dual 9-3 Z-walls
    if let Some(w_cfg) = cfg.z_walls {
        let w = evaluate_z_walls_93(cell, positions, &topo.wall_params, w_cfg)?;
        energies.z_walls = w.energy;
        for (dst, src) in forces.iter_mut().zip(&w.forces) {
            for a in 0..3 {
                dst[a] += src[a];
            }
        }
        add_virial(&mut virial, &w.virial);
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
        cell = cpt.cell;
        positions = cpt.positions.clone();
        velocities = cpt.velocities.clone();
        (cpt.step, cpt.time_ps, cpt.rng, cpt.bath_energy_kj)
    } else {
        (0u64, 0.0f64, RngState::from_seed(cfg.rng_seed), 0.0f64)
    };
    let mut topo_ver = evap_runtime.as_ref().map_or(0, |(ds, _, _)| ds.topology_version);

    let mut lincs = LincsSystem::new(
        if cfg.use_lincs {
            active_topo.constraints.clone()
        } else {
            Vec::new()
        },
        &active_topo.masses,
        cfg.lincs_order,
        cfg.lincs_iter,
    )?;
    let mut dof = (3 * positions.len()).saturating_sub(lincs.dof_removed()).max(1);

    let mut thermo = match cfg.temp_ref_k {
        Some(t_ref) => {
            let mut vr = VRescale::new(t_ref, cfg.tau_t_ps, dof)?;
            vr.bath_energy_kj = init_bath;
            Some(vr)
        }
        None => None,
    };
    let baro = cfg.pressure_bar.map(|p_ref| CRescale {
        mode: cfg.barostat_mode,
        p_ref_bar: p_ref,
        tau_p_ps: cfg.tau_p_ps,
        compressibility_bar_inv: cfg.compressibility_bar_inv,
        temp_ref_k: cfg.temp_ref_k.unwrap_or(300.0),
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
            box_diag: cell.diagonal,
        });
    } else {
        for s in 1..=cfg.steps {
            let (e_kin, vir_constr) = leapfrog_step(
                cell,
                &mut positions,
                &mut velocities,
                &cur_eval.forces,
                &active_topo.masses,
                &lincs,
                cfg.dt_ps,
            )?;
            let mut total_vir = cur_eval.virial;
            add_virial(&mut total_vir, &vir_constr);

            if let Some(ref mut vr) = thermo {
                vr.apply(&mut velocities, &active_topo.masses, cfg.dt_ps, &mut rng);
            }
            let p_tensor =
                CRescale::pressure_tensor_bar(cell, &velocities, &active_topo.masses, total_vir);
            if let Some(ref br) = baro {
                br.apply(&mut cell, &mut positions, p_tensor, cfg.dt_ps, &mut rng);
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
                        if cfg.use_lincs {
                            active_topo.constraints.clone()
                        } else {
                            Vec::new()
                        },
                        &active_topo.masses,
                        cfg.lincs_order,
                        cfg.lincs_iter,
                    )?;
                    dof = (3 * positions.len())
                        .saturating_sub(lincs.dof_removed())
                        .max(1);
                    if let Some(ref mut vr) = thermo {
                        vr.dof = dof;
                    }
                    evaporation_events.push(ev);
                }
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
                    box_diag: cell.diagonal,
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
        let cpt = Checkpoint {
            schema_version: 1,
            step,
            time_ps,
            cell,
            positions: positions.clone(),
            velocities: velocities.clone(),
            rng,
            bath_energy_kj,
        };
        cpt.save_atomic(path)?;
    }

    let final_segment_counts = evap_runtime
        .as_ref()
        .map(|(ds, _, _)| ds.segment_counts.clone())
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
    })
}
