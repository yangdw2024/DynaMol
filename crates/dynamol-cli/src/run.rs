//! Unified `dynamol run` and `dynamol resume` CLI commands for full-force-field CPU f64 & CUDA GPU MD.

use dynamol_core::Modifier;
use dynamol_core::cmap::CmapGrid;
use dynamol_core::evaporation::{DynamicSystemState, EvaporationConfig, MoleculeInstance};
use dynamol_core::external_force::{
    DynamicLibExternalForce, ExternalForceHook, Morse3BodyRefPotential, OnnxCAbiExternalForce,
    ShmExternalForce,
};
#[cfg(feature = "cuda")]
use dynamol_core::external_force::select_env_atoms;
use dynamol_core::nonbonded::{AtomType, Pair as NbPair};
use dynamol_cpu::alchemical::AlchemicalConfig;
use dynamol_cpu::bonded::Potential as BondedPot;
#[cfg(feature = "cuda")]
use dynamol_cpu::engine::{
    EnergyBreakdown, EvalResult, RunSummary, StepRecord, dispersion_correction,
};
use dynamol_cpu::engine::{
    BondedKind, BondedTerm, CmapTerm, DispCorr, FullTopology, PositionRestraint, RunConfig,
    UmbrellaRestraint, run_md,
};
#[cfg(feature = "cuda")]
use dynamol_cpu::ensemble::{CRescale, KB, KJ_MOL_NM3_TO_BAR, RngState};
use dynamol_cpu::ensemble::{BarostatMode, Checkpoint};
use dynamol_cpu::film::{WallAtomParams, ZWallConfig};
use dynamol_cpu::lincs::{BondConstraint, LincsSystem};
use dynamol_cpu::metad::{CollectiveVariable, Metadynamics2DState, MetadynamicsState};
use dynamol_cpu::settle::{SettleConstraint, SettleSystem};
use dynamol_cpu::spme::SpmeParams;
use dynamol_cpu::vsite::{VSiteKind, VSiteSystem, VirtualSite};
#[cfg(feature = "cuda")]
use dynamol_cuda::m3::{AngleGpu, BondGpu, DihedralGpu};
#[cfg(feature = "cuda")]
use dynamol_cuda::resident::{
    CmapGpu, HarmonicImproperGpu, LincsGpu, Pair14Gpu, PosResGpu, RbDihedralGpu,
    ResidentGpuEngine, SettleGpu, UbAngleGpu, VSiteGpu,
};
use dynamol_io::traj::{TrajFrame, TrajWriter};
use dynamol_io::xtc::XtcWriter;
use serde_json::json;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Debug, Default, Clone, Copy)]
struct GpuRunStats {
    peak_vram_bytes: u64,
    nb_total_rebuilds: u64,
    nb_disp_rebuilds: u64,
    evap_probes: u64,
    evap_d2h_skipped: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ConstraintMode {
    None,
    HBonds,
    AllBonds,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct TopologyBuildOptions {
    pub constraint_mode: ConstraintMode,
    pub hmr_factor: Option<f64>,
}

impl Default for TopologyBuildOptions {
    fn default() -> Self {
        Self {
            constraint_mode: ConstraintMode::None,
            hmr_factor: None,
        }
    }
}

pub(crate) fn build_full_topology_with_options(
    model: &dynamol_io::Model,
    wall_type_name: Option<&str>,
    ref_positions: &[[f64; 3]],
    opts: TopologyBuildOptions,
) -> Result<FullTopology, String> {
    let n = model.gro.atoms.len();
    let mut type_index = BTreeMap::<String, usize>::new();
    let mut atom_types = Vec::<AtomType>::new();
    let mut raw_types = Vec::<&dynamol_io::top::AtomType>::new();
    for (name, at) in &model.top.atom_types {
        let idx = atom_types.len();
        type_index.insert(name.clone(), idx);
        atom_types.push(AtomType {
            sigma: at.sigma,
            epsilon: at.epsilon,
        });
        raw_types.push(at);
    }
    let nt = atom_types.len();
    let comb_rule = model.top.defaults.comb_rule;
    let mut lj_pair_matrix = vec![[0.0f64; 2]; nt * nt];
    for ti in 0..nt {
        let ai = raw_types[ti];
        for tj in 0..nt {
            let aj = raw_types[tj];
            let (c6, c12) = if comb_rule == 1 {
                ((ai.c6 * aj.c6).sqrt(), (ai.c12 * aj.c12).sqrt())
            } else {
                let sig = if comb_rule == 3 {
                    (ai.sigma * aj.sigma).sqrt()
                } else {
                    0.5 * (ai.sigma + aj.sigma)
                };
                let eps = (ai.epsilon * aj.epsilon).sqrt();
                (4.0 * eps * sig.powi(6), 4.0 * eps * sig.powi(12))
            };
            lj_pair_matrix[ti * nt + tj] = [c6, c12];
        }
    }
    for nb in &model.top.nonbond_params {
        if let (Some(&ti), Some(&tj)) = (type_index.get(&nb.types[0]), type_index.get(&nb.types[1]))
        {
            lj_pair_matrix[ti * nt + tj] = [nb.c6, nb.c12];
            lj_pair_matrix[tj * nt + ti] = [nb.c6, nb.c12];
        }
    }
    let wall_at = wall_type_name
        .and_then(|w| model.top.atom_types.get(w))
        .map(|at| (at.sigma, at.epsilon));

    let mut atom_type_ids = Vec::with_capacity(n);
    let mut masses = Vec::with_capacity(n);
    let mut charges = Vec::with_capacity(n);
    let mut exclusions = vec![Vec::<usize>::new(); n];
    let mut excl_set = HashSet::<(usize, usize)>::new();
    let mut lj_pairs = Vec::<NbPair>::new();
    let mut lj_pair_14_c6_c12 = Vec::<[f64; 2]>::new();
    let mut coul_14_scales = HashMap::<(usize, usize), f64>::new();
    let mut bonded = Vec::<BondedTerm>::new();
    let mut constraints = Vec::<BondConstraint>::new();
    let mut explicit_constraints = Vec::<BondConstraint>::new();
    let mut settles = Vec::<SettleConstraint>::new();
    let mut vsites = Vec::<VirtualSite>::new();
    let mut posres = Vec::<PositionRestraint>::new();
    let mut cmaps = Vec::<CmapTerm>::new();
    let mut cmap_grids = Vec::<CmapGrid>::with_capacity(model.top.cmap_types.len());
    for ct in &model.top.cmap_types {
        cmap_grids.push(CmapGrid::from_raw(ct.n_phi, ct.n_psi, &ct.grid)?);
    }
    let mut wall_params = Vec::with_capacity(n);

    let fudge_qq = model.top.defaults.fudge_qq;
    let mut offset = 0usize;

    if let Some(factor) = opts.hmr_factor
        && (!factor.is_finite() || factor < 1.0)
    {
        return Err(format!("invalid --hmr factor {factor} (must be >= 1.0)"));
    }

    for block in &model.top.blocks {
        let tmpl = &model.top.templates[&block.name];
        let norm = &model.normalized[&block.name];
        let n_m = tmpl.atoms.len();
        let orig_masses: Vec<f64> = tmpl.atoms.iter().map(|a| a.mass).collect();
        let mut hmr_masses = orig_masses.clone();
        if let Some(factor) = opts.hmr_factor {
            let mut tmpl_settle = HashSet::<usize>::new();
            let mut tmpl_vsite = HashSet::<usize>::new();
            let mut tmpl_adj = vec![Vec::<usize>::new(); n_m];
            for term in &tmpl.terms {
                match (term.kind.as_str(), term.function) {
                    ("settles", Some(1)) if !term.atoms.is_empty() => {
                        let ow = term.atoms[0] - 1;
                        tmpl_settle.insert(ow);
                        tmpl_settle.insert(ow + 1);
                        tmpl_settle.insert(ow + 2);
                    }
                    ("virtual_sites2" | "virtual_sites3" | "virtual_sites4", _)
                        if !term.atoms.is_empty() =>
                    {
                        tmpl_vsite.insert(term.atoms[0] - 1);
                    }
                    ("bonds" | "constraints", Some(1)) if term.atoms.len() == 2 => {
                        let a = term.atoms[0] - 1;
                        let b = term.atoms[1] - 1;
                        if !tmpl_adj[a].contains(&b) {
                            tmpl_adj[a].push(b);
                        }
                        if !tmpl_adj[b].contains(&a) {
                            tmpl_adj[b].push(a);
                        }
                    }
                    _ => {}
                }
            }
            for h_idx in 0..n_m {
                let mh = orig_masses[h_idx];
                if mh > 0.0
                    && mh < 1.5
                    && !tmpl_settle.contains(&h_idx)
                    && !tmpl_vsite.contains(&h_idx)
                {
                    let heavy_nbrs: Vec<usize> = tmpl_adj[h_idx]
                        .iter()
                        .copied()
                        .filter(|&nb| {
                            orig_masses[nb] >= 1.5
                                && !tmpl_settle.contains(&nb)
                                && !tmpl_vsite.contains(&nb)
                        })
                        .collect();
                    if !heavy_nbrs.is_empty() {
                        let dm = (factor - 1.0) * mh;
                        hmr_masses[h_idx] += dm;
                        let share = dm / (heavy_nbrs.len() as f64);
                        for nb in heavy_nbrs {
                            hmr_masses[nb] -= share;
                        }
                    }
                }
            }
            for (idx_m, &m_hmr) in hmr_masses.iter().enumerate() {
                if tmpl_vsite.contains(&idx_m) {
                    if m_hmr != 0.0 {
                        return Err(format!("HMR attempted to modify virtual site mass in {}", block.name));
                    }
                } else if m_hmr <= 0.0 {
                    return Err(format!(
                        "HMR factor {factor} produces non-positive heavy atom mass ({m_hmr:.4} amu) on atom {} of {}",
                        idx_m + 1, block.name
                    ));
                }
            }
            let sum_orig: f64 = orig_masses.iter().sum();
            let sum_hmr: f64 = hmr_masses.iter().sum();
            if (sum_orig - sum_hmr).abs() > 1e-9 * sum_orig.max(1.0) {
                return Err(format!("HMR total mass conservation failed in {}", block.name));
            }
        }
        for _ in 0..block.count {
            for (local_idx, a) in tmpl.atoms.iter().enumerate() {
                let tid = *type_index
                    .get(&a.atom_type)
                    .ok_or_else(|| format!("unknown atom type {}", a.atom_type))?;
                atom_type_ids.push(tid);
                masses.push(hmr_masses[local_idx]);
                charges.push(a.charge);
                let (wsig, weps) = if let Some((ws, we)) = wall_at {
                    let at = &atom_types[tid];
                    (0.5 * (at.sigma + ws), (at.epsilon * we).sqrt())
                } else {
                    let at = &atom_types[tid];
                    (at.sigma, at.epsilon)
                };
                wall_params.push(WallAtomParams {
                    sigma: wsig,
                    epsilon: weps,
                });
            }
            // Exclusions (symmetric, including self, as required by nonbonded::Input::validate)
            for (local_i, excl_list) in norm.exclusions.iter().enumerate() {
                let gi = offset + local_i;
                exclusions[gi].push(gi);
                for &local_j in excl_list {
                    let gj = offset + local_j;
                    exclusions[gi].push(gj);
                    exclusions[gj].push(gi);
                    if gi < gj {
                        excl_set.insert((gi, gj));
                    } else if gj < gi {
                        excl_set.insert((gj, gi));
                    }
                }
            }
            // 1-4 pairs (LJ-14 + Coul-14)
            for p in &norm.pairs {
                let gi = offset + p.atoms[0];
                let gj = offset + p.atoms[1];
                let (a, b) = if gi < gj { (gi, gj) } else { (gj, gi) };
                lj_pairs.push(NbPair {
                    atoms: [a, b],
                    parameters: AtomType {
                        sigma: p.sigma_nm,
                        epsilon: p.epsilon_kj_mol,
                    },
                });
                lj_pair_14_c6_c12.push([p.c6_kj_mol_nm6, p.c12_kj_mol_nm12]);
                *coul_14_scales.entry((a, b)).or_insert(0.0) += fudge_qq;
            }
            for row in &mut exclusions[offset..(offset + n_m)] {
                row.sort_unstable();
                row.dedup();
            }
            // Pre-scan explicit [ constraints ], [ settles ], and [ virtual_sites3 ]
            let mut explicit_pairs = HashSet::<(usize, usize)>::new();
            let mut mol_settle_atoms = HashSet::<usize>::new();
            let mut mol_vsite_atoms = HashSet::<usize>::new();
            for term in &tmpl.terms {
                match (term.kind.as_str(), term.function) {
                    ("constraints", Some(1)) if term.atoms.len() == 2 && !term.params.is_empty() => {
                        let i = offset + term.atoms[0] - 1;
                        let j = offset + term.atoms[1] - 1;
                        let key = if i < j { (i, j) } else { (j, i) };
                        if !explicit_pairs.insert(key) {
                            return Err(format!(
                                "duplicate [ constraints ] entry for atoms ({}, {}) in {}",
                                term.atoms[0], term.atoms[1], block.name
                            ));
                        }
                        explicit_constraints.push(BondConstraint {
                            i,
                            j,
                            length: term.params[0],
                        });
                    }
                    ("settles", Some(1)) if term.atoms.len() == 1 && term.params.len() >= 2 => {
                        let ow = offset + term.atoms[0] - 1;
                        mol_settle_atoms.insert(ow);
                        mol_settle_atoms.insert(ow + 1);
                        mol_settle_atoms.insert(ow + 2);
                        settles.push(SettleConstraint {
                            ow,
                            hw1: ow + 1,
                            hw2: ow + 2,
                            d_oh: term.params[0],
                            d_hh: term.params[1],
                        });
                    }
                    ("virtual_sites2", Some(1)) if term.atoms.len() == 3 && !term.params.is_empty() => {
                        let vsite = offset + term.atoms[0] - 1;
                        mol_vsite_atoms.insert(vsite);
                        vsites.push(VirtualSite {
                            vsite,
                            kind: VSiteKind::TwoLinear {
                                i: offset + term.atoms[1] - 1,
                                j: offset + term.atoms[2] - 1,
                                a: term.params[0],
                            },
                        });
                    }
                    ("virtual_sites2", Some(2)) if term.atoms.len() == 3 && !term.params.is_empty() => {
                        let vsite = offset + term.atoms[0] - 1;
                        mol_vsite_atoms.insert(vsite);
                        vsites.push(VirtualSite {
                            vsite,
                            kind: VSiteKind::TwoFixedDist {
                                i: offset + term.atoms[1] - 1,
                                j: offset + term.atoms[2] - 1,
                                d: term.params[0],
                            },
                        });
                    }
                    ("virtual_sites3", Some(1)) if term.atoms.len() == 4 && term.params.len() >= 2 => {
                        let vsite = offset + term.atoms[0] - 1;
                        mol_vsite_atoms.insert(vsite);
                        vsites.push(VirtualSite {
                            vsite,
                            kind: VSiteKind::ThreeLinear {
                                i: offset + term.atoms[1] - 1,
                                j: offset + term.atoms[2] - 1,
                                k: offset + term.atoms[3] - 1,
                                a: term.params[0],
                                b: term.params[1],
                            },
                        });
                    }
                    ("virtual_sites3", Some(2)) if term.atoms.len() == 4 && term.params.len() >= 2 => {
                        let vsite = offset + term.atoms[0] - 1;
                        mol_vsite_atoms.insert(vsite);
                        vsites.push(VirtualSite {
                            vsite,
                            kind: VSiteKind::ThreeFixedDist {
                                i: offset + term.atoms[1] - 1,
                                j: offset + term.atoms[2] - 1,
                                k: offset + term.atoms[3] - 1,
                                a: term.params[0],
                                d: term.params[1],
                            },
                        });
                    }
                    ("virtual_sites3", Some(4)) if term.atoms.len() == 4 && term.params.len() >= 3 => {
                        let vsite = offset + term.atoms[0] - 1;
                        mol_vsite_atoms.insert(vsite);
                        vsites.push(VirtualSite {
                            vsite,
                            kind: VSiteKind::ThreeOutOfPlane {
                                i: offset + term.atoms[1] - 1,
                                j: offset + term.atoms[2] - 1,
                                k: offset + term.atoms[3] - 1,
                                a: term.params[0],
                                b: term.params[1],
                                c: term.params[2],
                            },
                        });
                    }
                    ("virtual_sites4", Some(2)) if term.atoms.len() == 5 && term.params.len() >= 3 => {
                        let vsite = offset + term.atoms[0] - 1;
                        mol_vsite_atoms.insert(vsite);
                        vsites.push(VirtualSite {
                            vsite,
                            kind: VSiteKind::FourFixedDistNormal {
                                i: offset + term.atoms[1] - 1,
                                j: offset + term.atoms[2] - 1,
                                k: offset + term.atoms[3] - 1,
                                l: offset + term.atoms[4] - 1,
                                a: term.params[0],
                                b: term.params[1],
                                c: term.params[2],
                            },
                        });
                    }
                    ("position_restraints", Some(1)) if term.atoms.len() == 1 && term.params.len() >= 3 => {
                        let atom = offset + term.atoms[0] - 1;
                        posres.push(PositionRestraint {
                            atom,
                            ref_pos: ref_positions[atom],
                            fc: [term.params[0], term.params[1], term.params[2]],
                        });
                    }
                    _ => {}
                }
            }
            for &(a, b) in &explicit_pairs {
                if mol_settle_atoms.contains(&a) || mol_settle_atoms.contains(&b) {
                    return Err(format!(
                        "[ constraints ] cannot overlap [ settles ] atoms in {}",
                        block.name
                    ));
                }
                if mol_vsite_atoms.contains(&a) || mol_vsite_atoms.contains(&b) {
                    return Err(format!(
                        "[ constraints ] cannot act on [ virtual_sites* ] atom in {}",
                        block.name
                    ));
                }
            }
            for &va in &mol_vsite_atoms {
                if mol_settle_atoms.contains(&va) {
                    return Err(format!(
                        "[ virtual_sites* ] target cannot overlap [ settles ] atoms in {}",
                        block.name
                    ));
                }
            }

            // Bonded terms & LINCS constraints (using pre-HMR original masses for H-bond detection)
            for term in &tmpl.terms {
                match (term.kind.as_str(), term.function) {
                    ("bonds", Some(1)) if term.atoms.len() == 2 && term.params.len() >= 2 => {
                        let i = offset + term.atoms[0] - 1;
                        let j = offset + term.atoms[1] - 1;
                        let key = if i < j { (i, j) } else { (j, i) };
                        if explicit_pairs.contains(&key) {
                            continue;
                        }
                        let touches_protected = mol_settle_atoms.contains(&i)
                            || mol_settle_atoms.contains(&j)
                            || mol_vsite_atoms.contains(&i)
                            || mol_vsite_atoms.contains(&j);
                        let is_h_bond = orig_masses[term.atoms[0] - 1] < 1.5
                            || orig_masses[term.atoms[1] - 1] < 1.5;
                        let is_constrained = !touches_protected
                            && match opts.constraint_mode {
                                ConstraintMode::None => false,
                                ConstraintMode::HBonds => is_h_bond,
                                ConstraintMode::AllBonds => true,
                            };
                        if !is_constrained {
                            bonded.push(BondedTerm {
                                atoms: vec![i, j],
                                kind: BondedKind::Bond,
                                potential: BondedPot::Bond {
                                    length_nm: term.params[0],
                                    k: term.params[1],
                                },
                            });
                        }
                        if !touches_protected
                            && (is_h_bond || opts.constraint_mode == ConstraintMode::AllBonds)
                        {
                            constraints.push(BondConstraint {
                                i,
                                j,
                                length: term.params[0],
                            });
                        }
                    }
                    ("angles", Some(1)) if term.atoms.len() == 3 && term.params.len() >= 2 => {
                        bonded.push(BondedTerm {
                            atoms: vec![
                                offset + term.atoms[0] - 1,
                                offset + term.atoms[1] - 1,
                                offset + term.atoms[2] - 1,
                            ],
                            kind: BondedKind::Angle,
                            potential: BondedPot::Angle {
                                radians: term.params[0].to_radians(),
                                k: term.params[1],
                            },
                        });
                    }
                    ("angles", Some(5)) if term.atoms.len() == 3 && term.params.len() >= 4 => {
                        bonded.push(BondedTerm {
                            atoms: vec![
                                offset + term.atoms[0] - 1,
                                offset + term.atoms[1] - 1,
                                offset + term.atoms[2] - 1,
                            ],
                            kind: BondedKind::Angle,
                            potential: BondedPot::UreyBradley {
                                radians: term.params[0].to_radians(),
                                k_theta: term.params[1],
                                r13_nm: term.params[2],
                                k_ub: term.params[3],
                            },
                        });
                    }
                    ("dihedrals", Some(1 | 9)) if term.atoms.len() == 4 && term.params.len() >= 3 => {
                        bonded.push(BondedTerm {
                            atoms: vec![
                                offset + term.atoms[0] - 1,
                                offset + term.atoms[1] - 1,
                                offset + term.atoms[2] - 1,
                                offset + term.atoms[3] - 1,
                            ],
                            kind: BondedKind::ProperDihedral,
                            potential: BondedPot::Periodic {
                                phase_radians: term.params[0].to_radians(),
                                k: term.params[1],
                                multiplicity: term.params[2].round() as u32,
                            },
                        });
                    }
                    ("dihedrals", Some(2)) if term.atoms.len() == 4 && term.params.len() >= 2 => {
                        bonded.push(BondedTerm {
                            atoms: vec![
                                offset + term.atoms[0] - 1,
                                offset + term.atoms[1] - 1,
                                offset + term.atoms[2] - 1,
                                offset + term.atoms[3] - 1,
                            ],
                            kind: BondedKind::ImproperDihedral,
                            potential: BondedPot::ImproperHarmonic {
                                xi0_radians: term.params[0].to_radians(),
                                k: term.params[1],
                            },
                        });
                    }
                    ("dihedrals", Some(3)) if term.atoms.len() == 4 && term.params.len() >= 6 => {
                        bonded.push(BondedTerm {
                            atoms: vec![
                                offset + term.atoms[0] - 1,
                                offset + term.atoms[1] - 1,
                                offset + term.atoms[2] - 1,
                                offset + term.atoms[3] - 1,
                            ],
                            kind: BondedKind::ProperDihedral,
                            potential: BondedPot::RyckaertBellemans {
                                c: [
                                    term.params[0],
                                    term.params[1],
                                    term.params[2],
                                    term.params[3],
                                    term.params[4],
                                    term.params[5],
                                ],
                            },
                        });
                    }
                    ("dihedrals", Some(4)) if term.atoms.len() == 4 && term.params.len() >= 3 => {
                        bonded.push(BondedTerm {
                            atoms: vec![
                                offset + term.atoms[0] - 1,
                                offset + term.atoms[1] - 1,
                                offset + term.atoms[2] - 1,
                                offset + term.atoms[3] - 1,
                            ],
                            kind: BondedKind::ImproperDihedral,
                            potential: BondedPot::Periodic {
                                phase_radians: term.params[0].to_radians(),
                                k: term.params[1],
                                multiplicity: term.params[2].round() as u32,
                            },
                        });
                    }
                    ("cmap", Some(1)) if term.atoms.len() == 5 && !term.params.is_empty() => {
                        let grid_idx = term.params[0].round() as usize;
                        if grid_idx >= cmap_grids.len() {
                            return Err(format!("invalid CMAP grid index {grid_idx}"));
                        }
                        cmaps.push(CmapTerm {
                            atoms: [
                                offset + term.atoms[0] - 1,
                                offset + term.atoms[1] - 1,
                                offset + term.atoms[2] - 1,
                                offset + term.atoms[3] - 1,
                                offset + term.atoms[4] - 1,
                            ],
                            grid_idx,
                        });
                    }
                    _ => {}
                }
            }
            offset += n_m;
        }
    }

    // Exclude atoms already governed by [ settles ] from H-bond LINCS constraints
    if !settles.is_empty() && !constraints.is_empty() {
        let mut settle_atoms = vec![false; n];
        for s in &settles {
            if s.ow < n { settle_atoms[s.ow] = true; }
            if s.hw1 < n { settle_atoms[s.hw1] = true; }
            if s.hw2 < n { settle_atoms[s.hw2] = true; }
        }
        constraints.retain(|c| !settle_atoms[c.i] && !settle_atoms[c.j]);
    }

    Ok(FullTopology {
        atom_types,
        atom_type_ids,
        masses,
        charges,
        exclusions,
        excl_set,
        lj_pairs,
        lj_pair_matrix,
        lj_pair_14_c6_c12,
        coul_14_scales,
        bonded,
        constraints,
        explicit_constraints,
        settles,
        vsites,
        posres,
        cmaps,
        cmap_grids,
        umbrella: None,
        metad: None,
        metad2d: None,
        alchemical: None,
        external_forces: Vec::new(),
        wall_params,
        comb_rule: model.top.defaults.comb_rule as u8,
    })
}

pub(crate) struct CommonSimParams {
    pub dt_ps: f64,
    pub steps: u64,
    pub stride: u64,
    pub cutoff: f64,
    pub lj_mod: Modifier,
    pub use_force_switch: bool,
    pub lj_rswitch: Option<f64>,
    pub disp_corr: DispCorr,
    pub enable_spme: bool,
    pub spme_grid: [usize; 3],
    pub spme_grid_explicit: bool,
    pub fourier_spacing_nm: Option<f64>,
    pub ewald_rtol: f64,
    pub coul_shift: bool,
    pub ewald_zfac: f64,
    pub enable_3dc: bool,
    pub enable_walls: bool,
    pub wall_density: f64,
    pub wall_r_linpot: f64,
    pub wall_type: Option<String>,
    pub constraint_mode: ConstraintMode,
    pub lincs_order: usize,
    pub lincs_order_explicit: bool,
    pub lincs_iter: usize,
    pub lincs_iter_explicit: bool,
    pub hmr_factor: Option<f64>,
    pub temp_ref_k: Option<f64>,
    pub tau_t_ps: f64,
    pub pressure_bar: Option<f64>,
    pub baro_mode: BarostatMode,
    pub tau_p_ps: f64,
    pub compressibility: f64,
    pub rng_seed: u64,
    pub nstlist: usize,
    pub minimize_steps: u64,
    pub minimize_step_nm: f64,
}

impl Default for CommonSimParams {
    fn default() -> Self {
        Self {
            dt_ps: 0.002,
            steps: 0,
            stride: 10,
            cutoff: 1.2,
            lj_mod: Modifier::PotentialShift,
            use_force_switch: false,
            lj_rswitch: None,
            disp_corr: DispCorr::None,
            enable_spme: true,
            spme_grid: [32, 32, 32],
            spme_grid_explicit: false,
            fourier_spacing_nm: None,
            ewald_rtol: 1e-5,
            coul_shift: true,
            ewald_zfac: 1.0,
            enable_3dc: false,
            enable_walls: false,
            wall_density: 10.0,
            wall_r_linpot: 0.2,
            wall_type: None,
            constraint_mode: ConstraintMode::None,
            lincs_order: 4,
            lincs_order_explicit: false,
            lincs_iter: 1,
            lincs_iter_explicit: false,
            hmr_factor: None,
            temp_ref_k: None,
            tau_t_ps: 0.5,
            pressure_bar: None,
            baro_mode: BarostatMode::Isotropic,
            tau_p_ps: 2.0,
            compressibility: 4.5e-5,
            rng_seed: 42,
            nstlist: 10,
            minimize_steps: 0,
            minimize_step_nm: 0.001,
        }
    }
}

pub(crate) fn apply_mdp_to_params(
    mdp: &dynamol_io::mdp::MdpConfig,
    p: &mut CommonSimParams,
) {
    use dynamol_io::mdp::{MdpBarostatMode, MdpConstraintMode, MdpLjModifier};
    if let Some(ref integ) = mdp.integrator
        && integ == "steep"
        && let Some(ns) = mdp.nsteps
    {
        p.minimize_steps = ns;
        p.steps = 0;
    } else if let Some(ns) = mdp.nsteps {
        p.steps = ns;
    }
    if let Some(dt) = mdp.dt_ps { p.dt_ps = dt; }
    if let Some(es) = mdp.em_step_nm { p.minimize_step_nm = es; }
    if let Some(st) = mdp.stride { p.stride = st; }
    if let Some(nl) = mdp.nstlist { p.nstlist = nl; }
    if let Some(rc) = mdp.cutoff_nm { p.cutoff = rc; }
    if let Some(lm) = mdp.lj_modifier {
        match lm {
            MdpLjModifier::Plain => { p.use_force_switch = false; p.lj_mod = Modifier::Plain; }
            MdpLjModifier::PotentialShift => { p.use_force_switch = false; p.lj_mod = Modifier::PotentialShift; }
            MdpLjModifier::ForceSwitch => { p.use_force_switch = true; }
        }
    }
    if let Some(rs) = mdp.lj_rswitch_nm { p.lj_rswitch = Some(rs); }
    if let Some(dc) = mdp.disp_corr_enerpres {
        p.disp_corr = if dc { DispCorr::EnerPres } else { DispCorr::None };
    }
    if let Some(sp) = mdp.enable_spme { p.enable_spme = sp; }
    if let Some(cs) = mdp.coul_shift { p.coul_shift = cs; }
    if let Some(grid) = mdp.spme_grid {
        p.spme_grid = grid;
        p.spme_grid_explicit = true;
    }
    if let Some(fs) = mdp.fourier_spacing_nm { p.fourier_spacing_nm = Some(fs); }
    if let Some(rt) = mdp.ewald_rtol { p.ewald_rtol = rt; }
    if let Some(dc3) = mdp.enable_3dc { p.enable_3dc = dc3; }
    if let Some(zf) = mdp.ewald_zfac { p.ewald_zfac = zf; }
    if let Some(cm) = mdp.constraints {
        p.constraint_mode = match cm {
            MdpConstraintMode::None => ConstraintMode::None,
            MdpConstraintMode::HBonds => ConstraintMode::HBonds,
            MdpConstraintMode::AllBonds => ConstraintMode::AllBonds,
        };
    }
    if let Some(lo) = mdp.lincs_order {
        p.lincs_order = lo;
        p.lincs_order_explicit = true;
    }
    if let Some(li) = mdp.lincs_iter {
        p.lincs_iter = li;
        p.lincs_iter_explicit = true;
    }
    if mdp.thermostat_enabled == Some(false) {
        p.temp_ref_k = None;
    } else if let Some(tr) = mdp.temp_ref_k {
        p.temp_ref_k = Some(tr);
    }
    if let Some(tt) = mdp.tau_t_ps { p.tau_t_ps = tt; }
    if mdp.barostat_enabled == Some(false) {
        p.pressure_bar = None;
    } else if let Some(pr) = mdp.pressure_bar {
        p.pressure_bar = Some(pr);
    }
    if let Some(bm) = mdp.barostat_mode {
        p.baro_mode = match bm {
            MdpBarostatMode::Isotropic => BarostatMode::Isotropic,
            MdpBarostatMode::SemiIsotropicXyOnly => BarostatMode::SemiIsotropicXyOnly,
            MdpBarostatMode::SemiIsotropicZOnly => BarostatMode::SemiIsotropicZOnly,
            MdpBarostatMode::Anisotropic => BarostatMode::Anisotropic,
        };
    }
    if let Some(tp) = mdp.tau_p_ps { p.tau_p_ps = tp; }
    if let Some(comp) = mdp.compressibility_bar_inv { p.compressibility = comp; }
    if let Some(ew) = mdp.enable_walls { p.enable_walls = ew; }
    if let Some(wd) = mdp.wall_density { p.wall_density = wd; }
    if let Some(wr) = mdp.wall_r_linpot { p.wall_r_linpot = wr; }
    if let Some(ref wt) = mdp.wall_type { p.wall_type = Some(wt.clone()); }
    if let Some(sd) = mdp.rng_seed { p.rng_seed = sd; }
}

pub fn run_cli(is_resume: bool, args: &[String]) -> Result<(), String> {
    let mut gro: Option<PathBuf> = None;
    let mut ref_gro: Option<PathBuf> = None;
    let mut top: Option<PathBuf> = None;
    let mut mdp_path: Option<PathBuf> = None;
    let mut cpt_in: Option<PathBuf> = None;
    let mut cpt_out: Option<PathBuf> = None;
    let mut barostat_scale_vel = true;
    let mut print_forces = false;
    let mut traj_out: Option<PathBuf> = None;
    let mut traj_compressed = false;
    let mut gro_out: Option<PathBuf> = None;
    let mut top_out: Option<PathBuf> = None;
    let mut evap_z: Option<f64> = None;
    let mut evap_every = 5_u64;
    let mut evap_templates = Vec::<String>::new();
    let mut device = String::from("cpu");
    let mut gpu_fast = false;
    let mut nstcouple = 1_usize;
    let mut temp_end_k: Option<f64> = None;
    let mut pull_z: Option<f64> = None;
    let mut pull_k: Option<f64> = None;
    let mut pull_group: Option<String> = None;
    let mut pull_ref: Option<String> = None;
    let mut pmf_out: Option<PathBuf> = None;
    let mut metad_enable = false;
    let mut metad_cv = String::from("dist");
    let mut metad_atoms: Option<String> = None;
    let mut metad_group_a: Option<String> = None;
    let mut metad_group_b: Option<String> = None;
    let mut metad_atoms2: Option<String> = None;
    let mut metad_group2_a: Option<String> = None;
    let mut metad_group2_b: Option<String> = None;
    let mut metad_hill_height: f64 = 1.2;
    let mut metad_hill_width_str = String::from("0.1");
    let mut metad_biasfactor: f64 = 10.0;
    let mut metad_pace: u64 = 100;
    let mut metad_hills_out: Option<PathBuf> = None;
    let mut metad_fes_out: Option<PathBuf> = None;
    let mut lambda_vdw: Option<f64> = None;
    let mut lambda_coul: Option<f64> = None;
    let mut sc_alpha: f64 = 0.5;
    let mut sc_power: u32 = 1;
    let mut sc_sigma: f64 = 0.3;
    let mut sc_coul = false;
    let mut couple_moltype: Option<String> = None;
    let mut couple_intramol = false;
    let mut dhdl_out: Option<PathBuf> = None;
    let mut fep_eval_lambdas_spec: Option<String> = None;
    let mut fep_out: Option<PathBuf> = None;
    let mut external_force_spec: Option<String> = None;
    let mut external_force_lib: Option<PathBuf> = None;
    let mut external_force_shm: Option<PathBuf> = None;
    let mut external_force_onnx: Option<PathBuf> = None;
    let mut external_force_config: Option<String> = None;
    let mut external_force_atoms: Option<String> = None;
    let mut external_force_pme = false;
    let mut mlmm_zero_subset_charges = false;
    let mut mlmm_strict_charges = false;
    let mut spme_zero_net_force = false;
    let mut no_barostat = false;
    let mut telemetry_jsonl_out: Option<PathBuf> = None;
    let mut telemetry_append = false;
    let mut telemetry_stage: Option<String> = None;
    let mut xvg_out_dir: Option<PathBuf> = None;
    let mut molnova_scene_out: Option<PathBuf> = None;

    // First scan for --mdp so explicit CLI flags always override .mdp defaults regardless of order.
    let mut p = CommonSimParams::default();
    let mut idx_scan = 0;
    while idx_scan < args.len() {
        if args[idx_scan] == "--mdp" {
            let val = args
                .get(idx_scan + 1)
                .ok_or("missing value for --mdp")?;
            mdp_path = Some(PathBuf::from(val));
            idx_scan += 2;
        } else {
            idx_scan += 1;
        }
    }
    if let Some(ref mp) = mdp_path {
        let mdp = dynamol_io::mdp::read_mdp(mp)?;
        apply_mdp_to_params(&mdp, &mut p);
    }

    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        let next = |idx: usize| -> Result<&str, String> {
            args.get(idx + 1)
                .map(String::as_str)
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match flag {
            "--mdp" => { i += 2; }
            "--gro" => { gro = Some(PathBuf::from(next(i)?)); i += 2; }
            "--ref-gro" => { ref_gro = Some(PathBuf::from(next(i)?)); i += 2; }
            "--pull-z" => { pull_z = Some(next(i)?.parse().map_err(|_| "bad --pull-z")?); i += 2; }
            "--pull-k" => { pull_k = Some(next(i)?.parse().map_err(|_| "bad --pull-k")?); i += 2; }
            "--pull-group" => { pull_group = Some(next(i)?.to_string()); i += 2; }
            "--pull-ref" => { pull_ref = Some(next(i)?.to_string()); i += 2; }
            "--pmf-out" => { pmf_out = Some(PathBuf::from(next(i)?)); i += 2; }
            "--metad" => { metad_enable = true; i += 1; }
            "--cv" => { metad_cv = next(i)?.to_ascii_lowercase(); i += 2; }
            "--cv-atoms" => { metad_atoms = Some(next(i)?.to_string()); i += 2; }
            "--cv-group-a" => { metad_group_a = Some(next(i)?.to_string()); i += 2; }
            "--cv-group-b" => { metad_group_b = Some(next(i)?.to_string()); i += 2; }
            "--cv2-atoms" => { metad_atoms2 = Some(next(i)?.to_string()); i += 2; }
            "--cv2-group-a" => { metad_group2_a = Some(next(i)?.to_string()); i += 2; }
            "--cv2-group-b" => { metad_group2_b = Some(next(i)?.to_string()); i += 2; }
            "--hill-height" => { metad_hill_height = next(i)?.parse().map_err(|_| "bad --hill-height")?; i += 2; }
            "--hill-width" => { metad_hill_width_str = next(i)?.to_string(); i += 2; }
            "--biasfactor" => { metad_biasfactor = next(i)?.parse().map_err(|_| "bad --biasfactor")?; i += 2; }
            "--pace" => { metad_pace = next(i)?.parse().map_err(|_| "bad --pace")?; i += 2; }
            "--metad-hills" => { metad_hills_out = Some(PathBuf::from(next(i)?)); i += 2; }
            "--metad-fes" => { metad_fes_out = Some(PathBuf::from(next(i)?)); i += 2; }
            "--lambda-vdw" => { lambda_vdw = Some(next(i)?.parse().map_err(|_| "bad --lambda-vdw")?); i += 2; }
            "--lambda-coul" => { lambda_coul = Some(next(i)?.parse().map_err(|_| "bad --lambda-coul")?); i += 2; }
            "--sc-alpha" => { sc_alpha = next(i)?.parse().map_err(|_| "bad --sc-alpha")?; i += 2; }
            "--sc-power" => { sc_power = next(i)?.parse().map_err(|_| "bad --sc-power")?; i += 2; }
            "--sc-sigma" => { sc_sigma = next(i)?.parse().map_err(|_| "bad --sc-sigma")?; i += 2; }
            "--sc-coul" => { sc_coul = true; i += 1; }
            "--couple-moltype" => { couple_moltype = Some(next(i)?.to_string()); i += 2; }
            "--couple-intramol" => { couple_intramol = true; i += 1; }
            "--dhdl-out" => { dhdl_out = Some(PathBuf::from(next(i)?)); i += 2; }
            "--fep-eval-lambdas" => { fep_eval_lambdas_spec = Some(next(i)?.to_string()); i += 2; }
            "--fep-out" => { fep_out = Some(PathBuf::from(next(i)?)); i += 2; }
            "--external-force" => { external_force_spec = Some(next(i)?.to_string()); i += 2; }
            "--external-force-lib" => { external_force_lib = Some(PathBuf::from(next(i)?)); i += 2; }
            "--external-force-shm" => { external_force_shm = Some(PathBuf::from(next(i)?)); i += 2; }
            "--external-force-onnx" => { external_force_onnx = Some(PathBuf::from(next(i)?)); i += 2; }
            "--external-force-config" => { external_force_config = Some(next(i)?.to_string()); i += 2; }
            "--external-force-atoms" => { external_force_atoms = Some(next(i)?.to_string()); i += 2; }
            "--external-force-pme" => { external_force_pme = true; i += 1; }
            "--mlmm-zero-subset-charges" => { mlmm_zero_subset_charges = true; i += 1; }
            "--mlmm-strict-charges" => { mlmm_strict_charges = true; i += 1; }
            "--spme-zero-net-force" => { spme_zero_net_force = true; i += 1; }
            "--umbrella" => {
                let parts: Vec<&str> = next(i)?.split(',').collect();
                if parts.len() < 2 {
                    return Err("usage: --umbrella <z0_nm>,<k_kj_mol_nm2>[,<group>[,<ref>]]".into());
                }
                pull_z = Some(parts[0].parse().map_err(|_| "bad --umbrella z0")?);
                pull_k = Some(parts[1].parse().map_err(|_| "bad --umbrella k")?);
                if let Some(g) = parts.get(2) && !g.is_empty() {
                    pull_group = Some((*g).to_string());
                }
                if let Some(r) = parts.get(3) && !r.is_empty() {
                    pull_ref = Some((*r).to_string());
                }
                i += 2;
            }
            "--top" => { top = Some(PathBuf::from(next(i)?)); i += 2; }
            "--checkpoint-in" => { cpt_in = Some(PathBuf::from(next(i)?)); i += 2; }
            "--checkpoint-out" => { cpt_out = Some(PathBuf::from(next(i)?)); i += 2; }
            "--dt" => { p.dt_ps = next(i)?.parse().map_err(|_| "bad --dt")?; i += 2; }
            "--steps" => { p.steps = next(i)?.parse().map_err(|_| "bad --steps")?; i += 2; }
            "--stride" => { p.stride = next(i)?.parse().map_err(|_| "bad --stride")?; i += 2; }
            "--cutoff" => { p.cutoff = next(i)?.parse().map_err(|_| "bad --cutoff")?; i += 2; }
            "--lj-modifier" => {
                match next(i)?.to_ascii_lowercase().as_str() {
                    "plain" | "none" => {
                        p.use_force_switch = false;
                        p.lj_mod = Modifier::Plain;
                    }
                    "shift" | "potential-shift" => {
                        p.use_force_switch = false;
                        p.lj_mod = Modifier::PotentialShift;
                    }
                    "switch" | "force-switch" => {
                        p.use_force_switch = true;
                    }
                    other => return Err(format!("unknown --lj-modifier {other}")),
                };
                i += 2;
            }
            "--lj-rswitch" => {
                let sw: f64 = next(i)?.parse().map_err(|_| "bad --lj-rswitch")?;
                p.lj_rswitch = Some(sw);
                i += 2;
            }
            "--dispcorr" => {
                p.disp_corr = match next(i)?.to_ascii_lowercase().as_str() {
                    "no" | "none" => DispCorr::None,
                    "enerpres" => DispCorr::EnerPres,
                    other => return Err(format!("unknown --dispcorr {other} (expected none|enerpres)")),
                };
                i += 2;
            }
            "--no-spme" => { p.enable_spme = false; i += 1; }
            "--spme-grid" => {
                let parts: Vec<usize> = next(i)?
                    .split(',')
                    .map(|s| s.parse::<usize>().map_err(|_| "bad --spme-grid"))
                    .collect::<Result<_, _>>()?;
                if parts.len() != 3 {
                    return Err("--spme-grid requires Nx,Ny,Nz".into());
                }
                p.spme_grid = [parts[0], parts[1], parts[2]];
                p.spme_grid_explicit = true;
                i += 2;
            }
            "--ewald-rtol" => { p.ewald_rtol = next(i)?.parse().map_err(|_| "bad --ewald-rtol")?; i += 2; }
            "--no-coul-shift" => { p.coul_shift = false; i += 1; }
            "--ewald-zfac" => { p.ewald_zfac = next(i)?.parse().map_err(|_| "bad --ewald-zfac")?; i += 2; }
            "--3dc" => { p.enable_3dc = true; i += 1; }
            "--z-walls" => { p.enable_walls = true; i += 1; }
            "--wall-density" => { p.wall_density = next(i)?.parse().map_err(|_| "bad --wall-density")?; i += 2; }
            "--wall-r-linpot" => { p.wall_r_linpot = next(i)?.parse().map_err(|_| "bad --wall-r-linpot")?; i += 2; }
            "--wall-type" => { p.wall_type = Some(next(i)?.to_string()); i += 2; }
            "--lincs" => {
                if p.constraint_mode == ConstraintMode::None {
                    p.constraint_mode = ConstraintMode::HBonds;
                }
                i += 1;
            }
            "--constraints" => {
                p.constraint_mode = match next(i)?.to_ascii_lowercase().as_str() {
                    "none" | "no" => ConstraintMode::None,
                    "h-bonds" | "hbonds" => ConstraintMode::HBonds,
                    "all-bonds" | "allbonds" => ConstraintMode::AllBonds,
                    other => return Err(format!("unknown --constraints {other} (expected none|h-bonds|all-bonds)")),
                };
                i += 2;
            }
            "--lincs-order" => {
                p.lincs_order = next(i)?.parse().map_err(|_| "bad --lincs-order")?;
                p.lincs_order_explicit = true;
                i += 2;
            }
            "--lincs-iter" => {
                p.lincs_iter = next(i)?.parse().map_err(|_| "bad --lincs-iter")?;
                p.lincs_iter_explicit = true;
                i += 2;
            }
            "--hmr" => {
                if let Some(nxt) = args.get(i + 1)
                    && !nxt.starts_with('-')
                    && let Ok(val) = nxt.parse::<f64>()
                {
                    if !val.is_finite() || val < 1.0 {
                        return Err(format!("--hmr factor must be finite and >= 1.0, got {val}"));
                    }
                    p.hmr_factor = Some(val);
                    i += 2;
                } else {
                    p.hmr_factor = Some(3.0);
                    i += 1;
                }
            }
            "--temp" => { p.temp_ref_k = Some(next(i)?.parse().map_err(|_| "bad --temp")?); i += 2; }
            "--tau-t" => { p.tau_t_ps = next(i)?.parse().map_err(|_| "bad --tau-t")?; i += 2; }
            "--pressure" => { p.pressure_bar = Some(next(i)?.parse().map_err(|_| "bad --pressure")?); i += 2; }
            "--semiisotropic" => { p.baro_mode = BarostatMode::SemiIsotropicXyOnly; i += 1; }
            "--semiisotropic-z" => { p.baro_mode = BarostatMode::SemiIsotropicZOnly; i += 1; }
            "--anisotropic" => { p.baro_mode = BarostatMode::Anisotropic; i += 1; }
            "--barostat-scale-vel" => { barostat_scale_vel = true; i += 1; }
            "--no-barostat-scale-vel" => { barostat_scale_vel = false; i += 1; }
            "--tau-p" => { p.tau_p_ps = next(i)?.parse().map_err(|_| "bad --tau-p")?; i += 2; }
            "--compressibility" => { p.compressibility = next(i)?.parse().map_err(|_| "bad --compressibility")?; i += 2; }
            "--seed" => { p.rng_seed = next(i)?.parse().map_err(|_| "bad --seed")?; i += 2; }
            "--print-forces" => { print_forces = true; i += 1; }
            "--traj-out" => { traj_out = Some(PathBuf::from(next(i)?)); i += 2; }
            "--traj-compressed" => { traj_compressed = true; i += 1; }
            "--gro-out" => { gro_out = Some(PathBuf::from(next(i)?)); i += 2; }
            "--top-out" => { top_out = Some(PathBuf::from(next(i)?)); i += 2; }
            "--evap-z" => { evap_z = Some(next(i)?.parse().map_err(|_| "bad --evap-z")?); i += 2; }
            "--evap-every" => { evap_every = next(i)?.parse().map_err(|_| "bad --evap-every")?; i += 2; }
            "--evap-template" => {
                for part in next(i)?.split(',') {
                    let s = part.trim();
                    if !s.is_empty() {
                        evap_templates.push(s.to_string());
                    }
                }
                i += 2;
            }
            "--device" => { device = next(i)?.to_ascii_lowercase(); i += 2; }
            "--fast" => { gpu_fast = true; i += 1; }
            "--deterministic" => { gpu_fast = false; i += 1; }
            "--nstlist" => { p.nstlist = next(i)?.parse().map_err(|_| "bad --nstlist")?; i += 2; }
            "--nstcouple" => { nstcouple = next(i)?.parse().map_err(|_| "bad --nstcouple")?; i += 2; }
            "--temp-end" => { temp_end_k = Some(next(i)?.parse().map_err(|_| "bad --temp-end")?); i += 2; }
            "--minimize-steps" => { p.minimize_steps = next(i)?.parse().map_err(|_| "bad --minimize-steps")?; i += 2; }
            "--minimize-step-nm" => { p.minimize_step_nm = next(i)?.parse().map_err(|_| "bad --minimize-step-nm")?; i += 2; }
            "--no-barostat" => { no_barostat = true; i += 1; }
            "--telemetry-jsonl" => { telemetry_jsonl_out = Some(PathBuf::from(next(i)?)); i += 2; }
            "--telemetry-append" => { telemetry_append = true; i += 1; }
            "--telemetry-stage" => { telemetry_stage = Some(next(i)?.to_string()); i += 2; }
            "--xvg-out" => { xvg_out_dir = Some(PathBuf::from(next(i)?)); i += 2; }
            "--molnova-scene" => { molnova_scene_out = Some(PathBuf::from(next(i)?)); i += 2; }
            other => return Err(format!("unknown flag {other}")),
        }
    }

    if p.use_force_switch {
        p.lj_mod = Modifier::ForceSwitch {
            start: p.lj_rswitch.unwrap_or(p.cutoff * 0.8),
        };
    }
    if p.baro_mode == BarostatMode::Anisotropic && (p.enable_3dc || p.enable_walls) {
        return Err(
            "--anisotropic barostat is incompatible with --3dc or --z-walls (use --semiisotropic instead)"
                .into(),
        );
    }

    let gro_path = gro.ok_or("missing --gro <frame.gro>")?;
    let top_path = top.ok_or("missing --top <system.top>")?;
    let resume_cpt = if is_resume {
        let path_c = cpt_in.as_deref().ok_or("dynamol resume requires --checkpoint-in <file.cpt>")?;
        Some(Checkpoint::load_verified(path_c)?)
    } else if let Some(ref path_c) = cpt_in {
        Some(Checkpoint::load_verified(path_c)?)
    } else {
        None
    };

    let model = dynamol_io::load(&gro_path, &top_path)?;
    if !p.spme_grid_explicit
        && let Some(fs) = p.fourier_spacing_nm
        && fs > 0.0
    {
        let diag = model.gro.cell.diagonal;
        let z_ext = diag[2] * p.ewald_zfac;
        let to_grid = |len: f64| -> usize {
            let n = (len / fs).ceil() as usize;
            let even = if n.is_multiple_of(2) { n } else { n + 1 };
            even.max(8)
        };
        p.spme_grid = [to_grid(diag[0]), to_grid(diag[1]), to_grid(z_ext)];
    }
    let mut positions: Vec<[f64; 3]> = model.gro.atoms.iter().map(|a| a.position).collect();
    let ref_positions: Vec<[f64; 3]> = if let Some(ref rg) = ref_gro {
        let rgro = dynamol_io::gro::read_gro(rg)?;
        if rgro.atoms.len() != model.gro.atoms.len() {
            return Err(format!(
                "--ref-gro {} atom count ({}) mismatches --gro ({})",
                rg.display(),
                rgro.atoms.len(),
                model.gro.atoms.len()
            ));
        }
        rgro.atoms.iter().map(|a| a.position).collect()
    } else {
        positions.clone()
    };
    let mut topo = build_full_topology_with_options(
        &model,
        p.wall_type.as_deref(),
        &ref_positions,
        TopologyBuildOptions {
            constraint_mode: p.constraint_mode,
            hmr_factor: p.hmr_factor,
        },
    )?;
    if let Some(z0_nm) = pull_z {
        let k_umb = pull_k.unwrap_or(1000.0);
        let (group_a, weights_a) = resolve_mass_group(&model, &topo.masses, pull_group.as_deref(), true)?;
        let (group_b, weights_b) = resolve_mass_group(&model, &topo.masses, pull_ref.as_deref(), false)?;
        topo.umbrella = Some(UmbrellaRestraint {
            group_a,
            weights_a,
            group_b,
            weights_b,
            z0_nm,
            k_kj_mol_nm2: k_umb,
        });
    }
    if metad_enable {
        let resolve_metad_group = |spec_opt: Option<&str>, default_mol_idx: usize| -> Result<(Vec<usize>, Vec<f64>), String> {
            let indices: Vec<usize> = match spec_opt {
                Some(spec) => {
                    let s = spec.trim();
                    if let Some((a, b)) = s.split_once('-').or_else(|| s.split_once(".."))
                        && let (Ok(start), Ok(end)) = (a.trim().parse::<usize>(), b.trim().parse::<usize>())
                    {
                        if start == 0 || end < start || end > topo.masses.len() {
                            return Err(format!("atom range {s} out of 1..={}", topo.masses.len()));
                        }
                        (start - 1..end).collect()
                    } else if s.chars().all(|c| c.is_ascii_digit() || c == ',' || c.is_whitespace()) {
                        let mut v = Vec::new();
                        for tok in s.split(',') {
                            let idx: usize = tok.trim().parse().map_err(|_| format!("bad atom index {tok}"))?;
                            if idx == 0 || idx > topo.masses.len() {
                                return Err(format!("atom index {idx} out of 1..={}", topo.masses.len()));
                            }
                            v.push(idx - 1);
                        }
                        v
                    } else {
                        let mut v = Vec::new();
                        let mut off = 0usize;
                        for block in &model.top.blocks {
                            let tmpl = &model.top.templates[&block.name];
                            let n_m = tmpl.atoms.len();
                            for _ in 0..block.count {
                                if block.name.eq_ignore_ascii_case(s) {
                                    v.extend(off..off + n_m);
                                }
                                off += n_m;
                            }
                        }
                        if v.is_empty() {
                            return Err(format!("MetaD group '{s}' matched 0 atoms"));
                        }
                        v
                    }
                }
                None => {
                    let mut mol_ranges = Vec::new();
                    let mut off = 0usize;
                    for block in &model.top.blocks {
                        let n_m = model.top.templates[&block.name].atoms.len();
                        for _ in 0..block.count {
                            mol_ranges.push(off..off + n_m);
                            off += n_m;
                        }
                    }
                    if let Some(r) = mol_ranges.get(default_mol_idx) {
                        r.clone().collect()
                    } else if default_mol_idx == 0 {
                        (0..topo.masses.len()).collect()
                    } else {
                        Vec::new()
                    }
                }
            };
            if indices.is_empty() {
                return Ok((Vec::new(), Vec::new()));
            }
            let m_tot: f64 = indices.iter().map(|&idx| topo.masses[idx]).sum();
            let weights: Vec<f64> = if m_tot > 0.0 {
                indices.iter().map(|&idx| topo.masses[idx] / m_tot).collect()
            } else {
                vec![1.0 / (indices.len() as f64); indices.len()]
            };
            Ok((indices, weights))
        };
        let parse_atoms_n = |spec_opt: Option<&str>, expected: usize| -> Result<Vec<usize>, String> {
            if let Some(spec) = spec_opt {
                let mut v = Vec::new();
                for tok in spec.split(',') {
                    let idx: usize = tok.trim().parse().map_err(|_| format!("bad --cv-atoms index {tok}"))?;
                    if idx == 0 || idx > topo.masses.len() {
                        return Err(format!("--cv-atoms index {idx} out of 1..={}", topo.masses.len()));
                    }
                    v.push(idx - 1);
                }
                if v.len() != expected {
                    return Err(format!("--cv {metad_cv} requires {expected} atom indices in --cv-atoms"));
                }
                Ok(v)
            } else {
                if topo.masses.len() < expected {
                    return Err(format!("system has < {expected} atoms for --cv {metad_cv}"));
                }
                Ok((0..expected).collect())
            }
        };
        let build_cv = |cv_kind: &str,
                        atoms_spec: Option<&str>,
                        ga_spec: Option<&str>,
                        gb_spec: Option<&str>|
         -> Result<CollectiveVariable, String> {
            match cv_kind.trim() {
                "dist" | "distance" => {
                    let (group_a, weights_a) = resolve_metad_group(ga_spec, 0)?;
                    let (group_b, weights_b) = resolve_metad_group(gb_spec, 1)?;
                    Ok(CollectiveVariable::ComDist {
                        group_a,
                        weights_a,
                        group_b,
                        weights_b,
                    })
                }
                "z" | "comz" => {
                    let (group_a, weights_a) = resolve_metad_group(ga_spec, 0)?;
                    let (group_b, weights_b) = if gb_spec.is_some() {
                        resolve_metad_group(gb_spec, 1)?
                    } else {
                        (Vec::new(), Vec::new())
                    };
                    Ok(CollectiveVariable::ComZ {
                        group_a,
                        weights_a,
                        group_b,
                        weights_b,
                        periodic: true,
                    })
                }
                "angle" => {
                    let a = parse_atoms_n(atoms_spec, 3)?;
                    Ok(CollectiveVariable::Angle {
                        atoms: [a[0], a[1], a[2]],
                    })
                }
                "dihedral" | "torsion" => {
                    let a = parse_atoms_n(atoms_spec, 4)?;
                    Ok(CollectiveVariable::Dihedral {
                        atoms: [a[0], a[1], a[2], a[3]],
                    })
                }
                other => Err(format!("unknown --cv '{other}' (expected dist|z|angle|dihedral)")),
            }
        };
        let ga_spec = metad_group_a.as_deref().or(pull_group.as_deref());
        let gb_spec = metad_group_b.as_deref().or(pull_ref.as_deref());
        let t_metad = p.temp_ref_k.unwrap_or(300.0);
        let cv_parts: Vec<&str> = metad_cv.split(',').map(str::trim).filter(|s| !s.is_empty()).collect();
        let width_parts: Vec<f64> = metad_hill_width_str
            .split(',')
            .map(|s| s.trim().parse::<f64>().map_err(|_| "bad --hill-width".to_string()))
            .collect::<Result<Vec<_>, _>>()?;
        if cv_parts.len() == 2 {
            let cv0 = build_cv(cv_parts[0], metad_atoms.as_deref(), ga_spec, gb_spec)?;
            let ga2 = metad_group2_a.as_deref().or(ga_spec);
            let gb2 = metad_group2_b.as_deref().or(gb_spec);
            let atoms2 = metad_atoms2.as_deref().or(metad_atoms.as_deref());
            let cv1 = build_cv(cv_parts[1], atoms2, ga2, gb2)?;
            let w0 = width_parts[0];
            let w1 = *width_parts.get(1).unwrap_or(&w0);
            topo.metad2d = Some(Metadynamics2DState::new(
                [cv0, cv1],
                metad_hill_height,
                [w0, w1],
                metad_biasfactor,
                t_metad,
                metad_pace,
            )?);
        } else if cv_parts.len() == 1 {
            let cv = build_cv(cv_parts[0], metad_atoms.as_deref(), ga_spec, gb_spec)?;
            topo.metad = Some(MetadynamicsState::new(
                cv,
                metad_hill_height,
                width_parts[0],
                metad_biasfactor,
                t_metad,
                metad_pace,
            )?);
        } else {
            return Err("invalid --cv: specify 1 CV or 2 comma-separated CVs (e.g. dist,dihedral)".into());
        }
    }
    if lambda_vdw.is_some()
        || lambda_coul.is_some()
        || dhdl_out.is_some()
        || fep_eval_lambdas_spec.is_some()
    {
        let lv = lambda_vdw.unwrap_or(0.0);
        let lc = lambda_coul.unwrap_or(0.0);
        let mut perturbed_atoms = vec![false; topo.masses.len()];
        let target_mol = couple_moltype
            .clone()
            .or_else(|| model.top.blocks.first().map(|b| b.name.clone()))
            .ok_or_else(|| "no [ molecules ] entries for alchemical decoupling".to_string())?;
        let mut off = 0usize;
        let mut matched = 0usize;
        for block in &model.top.blocks {
            let n_m = model.top.templates[&block.name].atoms.len();
            for _ in 0..block.count {
                if block.name.eq_ignore_ascii_case(&target_mol) {
                    for slot in &mut perturbed_atoms[off..off + n_m] {
                        *slot = true;
                    }
                    matched += n_m;
                }
                off += n_m;
            }
        }
        if matched == 0 {
            return Err(format!("--couple-moltype '{target_mol}' matched 0 atoms"));
        }
        let alc = AlchemicalConfig {
            perturbed_atoms,
            lambda_vdw: lv,
            lambda_coul: lc,
            sc_alpha,
            sc_power,
            sc_sigma,
            sc_coul,
            couple_intramol,
        };
        alc.validate(topo.masses.len())?;
        topo.alchemical = Some(alc);
    }
    if external_force_spec.is_some()
        || external_force_lib.is_some()
        || external_force_shm.is_some()
        || external_force_onnx.is_some()
    {
        let subset: Vec<usize> = match external_force_atoms.as_deref() {
            Some(spec) => {
                let s = spec.trim();
                if let Some((a, b)) = s.split_once('-').or_else(|| s.split_once(".."))
                    && let (Ok(start), Ok(end)) = (a.trim().parse::<usize>(), b.trim().parse::<usize>())
                {
                    if start == 0 || end < start || end > topo.masses.len() {
                        return Err(format!("--external-force-atoms range {s} out of 1..={}", topo.masses.len()));
                    }
                    (start - 1..end).collect()
                } else {
                    let mut v = Vec::new();
                    for tok in s.split(',') {
                        let idx: usize = tok.trim().parse().map_err(|_| format!("bad --external-force-atoms {tok}"))?;
                        if idx == 0 || idx > topo.masses.len() {
                            return Err(format!("--external-force-atoms index {idx} out of 1..={}", topo.masses.len()));
                        }
                        v.push(idx - 1);
                    }
                    v
                }
            }
            None => (0..topo.masses.len()).collect(),
        };
        if let Some(ref ext_spec) = external_force_spec {
            match ext_spec.to_ascii_lowercase().as_str() {
                "morse3body" | "morse_3body_ref" => {
                    let pot = Morse3BodyRefPotential {
                        subset: subset.clone(),
                        ..Default::default()
                    };
                    topo.external_forces.push(ExternalForceHook(std::sync::Arc::new(pot)));
                }
                other => {
                    return Err(format!(
                        "unknown --external-force '{other}' (supported: morse3body, or use --external-force-lib / --external-force-shm)"
                    ));
                }
            }
        }
        if let Some(ref lib_path) = external_force_lib
            && external_force_onnx.is_none()
        {
            let prov = DynamicLibExternalForce::load(
                lib_path,
                subset.clone(),
                external_force_config.as_deref(),
            )?;
            topo.external_forces.push(ExternalForceHook(std::sync::Arc::new(prov)));
        }
        if let Some(ref onnx_path) = external_force_onnx {
            fn infer_z_from_mass(m: f64) -> i64 {
                const TABLE: &[(f64, i64, f64)] = &[
                    (1.008, 1, 0.25),   // H
                    (4.0026, 2, 0.30),  // He
                    (6.94, 3, 0.40),    // Li
                    (9.012, 4, 0.40),   // Be
                    (10.81, 5, 0.45),   // B
                    (12.011, 6, 0.40),  // C
                    (14.007, 7, 0.40),  // N
                    (15.999, 8, 0.40),  // O
                    (18.998, 9, 0.40),  // F
                    (20.180, 10, 0.40), // Ne
                    (22.990, 11, 0.50), // Na
                    (24.305, 12, 0.50), // Mg
                    (26.982, 13, 0.50), // Al
                    (28.085, 14, 0.50), // Si
                    (30.974, 15, 0.50), // P
                    (32.06, 16, 0.50),  // S
                    (35.45, 17, 0.60),  // Cl
                    (39.098, 19, 0.45), // K
                    (39.948, 18, 0.35), // Ar
                    (40.078, 20, 0.45), // Ca
                    (55.845, 26, 0.80), // Fe
                    (63.546, 29, 0.80), // Cu
                    (65.38, 30, 0.80),  // Zn
                    (78.971, 34, 0.50), // Se
                    (79.904, 35, 0.55), // Br
                    (126.904, 53, 0.90),// I
                    (195.084, 78, 0.90),// Pt
                    (196.967, 79, 0.90),// Au
                ];
                let mut best = (f64::INFINITY, 1i64);
                for &(mass, z, tol) in TABLE {
                    let d = (m - mass).abs();
                    if d < tol && d < best.0 {
                        best = (d, z);
                    }
                }
                best.1
            }
            let inferred_z: Vec<i64> = subset.iter().map(|&idx| infer_z_from_mass(topo.masses[idx])).collect();
            let base_cfg_text = match &external_force_config {
                Some(raw) => {
                    let t = raw.trim();
                    if !t.is_empty() && !t.starts_with('{') {
                        Some(std::fs::read_to_string(t).map_err(|e| {
                            format!("failed to read external-force config '{t}': {e}")
                        })?)
                    } else {
                        Some(t.to_string())
                    }
                }
                None => None,
            };
            let zs_arr: Vec<String> = inferred_z.iter().map(|z| z.to_string()).collect();
            let zs_json = format!("\"atomic_numbers\":[{}]", zs_arr.join(","));
            let cfg_with_ort = match (&external_force_lib, base_cfg_text) {
                (Some(lp), Some(cfg_str)) => {
                    let t = cfg_str.trim();
                    if t.is_empty() {
                        let esc = lp.display().to_string().replace('\\', "\\\\").replace('"', "\\\"");
                        Some(format!("{{\"ort_lib\":\"{esc}\",{zs_json}}}"))
                    } else if t.starts_with('{') && t.ends_with('}') && t.len() >= 2 {
                        let mut additions = Vec::new();
                        if !t.contains("\"ort_lib\"") {
                            let esc = lp.display().to_string().replace('\\', "\\\\").replace('"', "\\\"");
                            additions.push(format!("\"ort_lib\":\"{esc}\""));
                        }
                        if !t.contains("\"atomic_numbers\"") {
                            additions.push(zs_json);
                        }
                        if additions.is_empty() {
                            Some(t.to_string())
                        } else {
                            let inner = t[1..t.len() - 1].trim();
                            if inner.is_empty() {
                                Some(format!("{{{}}}", additions.join(",")))
                            } else {
                                Some(format!("{{{},{inner}}}", additions.join(",")))
                            }
                        }
                    } else {
                        Some(cfg_str)
                    }
                }
                (Some(lp), None) => {
                    let esc = lp.display().to_string().replace('\\', "\\\\").replace('"', "\\\"");
                    Some(format!("{{\"ort_lib\":\"{esc}\",{zs_json}}}"))
                }
                (None, Some(cfg_str)) => {
                    let t = cfg_str.trim();
                    if t.starts_with('{') && t.ends_with('}') && !t.contains("\"atomic_numbers\"") {
                        let inner = t[1..t.len() - 1].trim();
                        if inner.is_empty() {
                            Some(format!("{{{zs_json}}}"))
                        } else {
                            Some(format!("{{{zs_json},{inner}}}"))
                        }
                    } else {
                        Some(cfg_str)
                    }
                }
                (None, None) => Some(format!("{{{zs_json}}}")),
            };
            let prov = OnnxCAbiExternalForce::load(
                onnx_path,
                subset.clone(),
                cfg_with_ort.as_deref(),
            )?;
            topo.external_forces.push(ExternalForceHook(std::sync::Arc::new(prov)));
        }
        if let Some(ref shm_path) = external_force_shm {
            let prov = ShmExternalForce::open(shm_path, subset, 30_000)?;
            topo.external_forces.push(ExternalForceHook(std::sync::Arc::new(prov)));
        }
    }
    let mut velocities: Vec<[f64; 3]> = model
        .gro
        .atoms
        .iter()
        .map(|a| a.velocity.unwrap_or([0.0; 3]))
        .collect();
    let mut p_init = [0.0f64; 3];
    if external_force_pme && !topo.external_forces.iter().any(|h| h.0.pme_enabled()) {
        return Err(
            "--external-force-pme requires an SHM v3 or PME-enabled ML/MM provider (enable_pme=True)".into(),
        );
    }
    let mut mlmm_zeroed_count = 0usize;
    let mlmm_nonzero_classical_count = if mlmm_zero_subset_charges {
        let (n_z, _) = topo.zero_external_force_subset_charges();
        mlmm_zeroed_count = n_z;
        0usize
    } else if !topo.external_forces.is_empty() {
        let nonzero = topo.nonzero_external_force_subset_charges();
        if external_force_pme && !nonzero.is_empty() {
            if mlmm_strict_charges {
                return Err(format!(
                    "PME-ML/MM double-counting guard: {} ML subset atom(s) (first 1-based idx={}, q={:.4} e) have non-zero classical charges in .top while --external-force-pme is enabled. Pass --mlmm-zero-subset-charges to zero ML subset classical charges automatically.",
                    nonzero.len(),
                    nonzero[0].0 + 1,
                    nonzero[0].1
                ));
            }
            eprintln!(
                "[WARN] PME-ML/MM double-counting risk: {} ML subset atom(s) (first 1-based idx={}, q={:.4} e) carry non-zero classical charges in .top. Pass --mlmm-zero-subset-charges to zero them automatically.",
                nonzero.len(),
                nonzero[0].0 + 1,
                nonzero[0].1
            );
        }
        nonzero.len()
    } else {
        0usize
    };
    for (v, &m) in velocities.iter().zip(&topo.masses) {
        if m > 0.0 {
            p_init[0] += m * v[0];
            p_init[1] += m * v[1];
            p_init[2] += m * v[2];
        }
    }

    let use_lincs = p.constraint_mode != ConstraintMode::None;
    let lincs_order = if p.lincs_order_explicit {
        p.lincs_order
    } else if p.constraint_mode == ConstraintMode::AllBonds {
        6
    } else {
        4
    };
    let lincs_iter = if p.lincs_iter_explicit {
        p.lincs_iter
    } else if p.constraint_mode == ConstraintMode::AllBonds {
        2
    } else {
        1
    };

    if no_barostat {
        p.pressure_bar = None;
    }

    let cfg = RunConfig {
        dt_ps: p.dt_ps,
        steps: p.steps,
        stride: p.stride,
        lj_cutoff_nm: p.cutoff,
        lj_modifier: p.lj_mod,
        disp_corr: p.disp_corr,
        spme: if p.enable_spme {
            Some(SpmeParams {
                cutoff: p.cutoff,
                ewald_rtol: p.ewald_rtol,
                grid: p.spme_grid,
                order: 4,
                shift: p.coul_shift,
            })
        } else {
            None
        },
        spme_zero_net_force,
        ewald_zfac: p.ewald_zfac,
        enable_3dc: p.enable_3dc,
        z_walls: if p.enable_walls {
            Some(ZWallConfig {
                enable_bottom: true,
                enable_top: true,
                density_nm3: p.wall_density,
                cutoff_nm: f64::INFINITY,
                r_linpot_nm: p.wall_r_linpot,
            })
        } else {
            None
        },
        use_lincs,
        lincs_order,
        lincs_iter,
        temp_ref_k: p.temp_ref_k,
        tau_t_ps: p.tau_t_ps,
        pressure_bar: p.pressure_bar,
        barostat_mode: p.baro_mode,
        barostat_scale_vel,
        tau_p_ps: p.tau_p_ps,
        compressibility_bar_inv: p.compressibility,
        rng_seed: p.rng_seed,
    };

    let mut dyn_state_opt = if evap_z.is_some() {
        let mut mols = Vec::new();
        let mut off = 0usize;
        let mut mid = 1u64;
        for (seg_idx, block) in model.top.blocks.iter().enumerate() {
            let n_m = model.top.templates[&block.name].atoms.len();
            for _ in 0..block.count {
                let ids: Vec<u64> = (off..(off + n_m)).map(|x| x as u64).collect();
                mols.push(MoleculeInstance {
                    mol_id: mid,
                    template_name: block.name.clone(),
                    segment_index: seg_idx,
                    stable_atom_ids: ids,
                });
                mid += 1;
                off += n_m;
            }
        }
        Some(DynamicSystemState::new(
            mols,
            positions.clone(),
            velocities.clone(),
            topo.masses.clone(),
            topo.charges.clone(),
            model.top.blocks.len(),
        )?)
    } else {
        None
    };

    if let Some(ref cpt) = resume_cpt
        && (cpt.topology_version > 0
            || (!cpt.surviving_mol_ids.is_empty() && cpt.positions.len() != positions.len()))
    {
        if cpt.surviving_mol_ids.is_empty() {
            return Err(format!(
                "checkpoint was saved after evaporation (topology_version={}, {} atoms vs {} in --gro), but lacks surviving_mol_ids metadata; resume with the evaporated --gro-out/--top-out files",
                cpt.topology_version,
                cpt.positions.len(),
                positions.len()
            ));
        }
        if !cpt.segment_counts.is_empty() && cpt.segment_counts.len() != model.top.blocks.len() {
            return Err(format!(
                "evaporated checkpoint segment_counts length ({}) != --top [molecules] block count ({})",
                cpt.segment_counts.len(),
                model.top.blocks.len()
            ));
        }
        let surviving_set: HashSet<u64> = cpt.surviving_mol_ids.iter().copied().collect();
        let mut off = 0usize;
        let mut mid = 1u64;
        let mut kept_indices = Vec::with_capacity(cpt.positions.len());
        let mut kept_mols = Vec::with_capacity(cpt.surviving_mol_ids.len());
        for (seg_idx, block) in model.top.blocks.iter().enumerate() {
            let n_m = model.top.templates[&block.name].atoms.len();
            for _ in 0..block.count {
                if surviving_set.contains(&mid) {
                    let ids: Vec<u64> = (off..(off + n_m)).map(|x| x as u64).collect();
                    kept_indices.extend(off..(off + n_m));
                    kept_mols.push(MoleculeInstance {
                        mol_id: mid,
                        template_name: block.name.clone(),
                        segment_index: seg_idx,
                        stable_atom_ids: ids,
                    });
                }
                mid += 1;
                off += n_m;
            }
        }
        if kept_indices.len() != cpt.positions.len() {
            return Err(format!(
                "evaporated checkpoint surviving_mol_ids resolved to {} atoms, but checkpoint has {} atoms (verify --top matches original system)",
                kept_indices.len(),
                cpt.positions.len()
            ));
        }
        topo = topo.rebuild_from_kept_indices(&kept_indices);
        positions = cpt.positions.clone();
        velocities = cpt.velocities.clone();
        if evap_z.is_some() {
            let mut ds = DynamicSystemState::new(
                kept_mols,
                positions.clone(),
                velocities.clone(),
                topo.masses.clone(),
                topo.charges.clone(),
                model.top.blocks.len(),
            )?;
            ds.topology_version = cpt.topology_version;
            if !cpt.segment_counts.is_empty() {
                ds.segment_counts = cpt.segment_counts.clone();
            }
            dyn_state_opt = Some(ds);
        }
    }
    let evap_set: HashSet<String> = if evap_templates.is_empty() {
        HashSet::from([String::from("CF")])
    } else {
        evap_templates.into_iter().collect()
    };
    let evap_cfg_opt = evap_z.map(|z_abs| EvaporationConfig {
        z_absorb_nm: z_abs,
        evaporable_templates: evap_set,
        max_removals_per_step: None,
        max_mol_charge_residual_e: 1e-4,
    });

    let mut telemetry_writer = match telemetry_jsonl_out.as_deref() {
        Some(tp) => Some(crate::ecosystem::TelemetryJsonlWriter::open(
            tp,
            telemetry_append,
            telemetry_stage.clone(),
        )?),
        None => None,
    };
    let mut cpu_em_fmax: Option<f64> = None;

    let t0 = Instant::now();
    let nstlist = p.nstlist;
    let steps = p.steps;
    let dt_ps = p.dt_ps;
    let minimize_steps = p.minimize_steps;
    let minimize_step_nm = p.minimize_step_nm;
    let (summary, gpu_stats, traj_streamed): (dynamol_cpu::engine::RunSummary, GpuRunStats, bool) = match device.as_str() {
        "cpu" => {
            if minimize_steps > 0 && resume_cpt.is_none() {
                let (_em_pe, fmax) = cpu_steepest_descent_minimize(
                    model.gro.cell,
                    &mut positions,
                    &topo,
                    &cfg,
                    minimize_steps,
                    minimize_step_nm,
                )?;
                cpu_em_fmax = Some(fmax);
                if let Some(ref mut ds) = dyn_state_opt {
                    ds.positions.clone_from(&positions);
                }
            }
            let s = match (&mut dyn_state_opt, &evap_cfg_opt) {
                (Some(ds), Some(ecfg)) => run_md(
                    model.gro.cell,
                    positions,
                    velocities,
                    &topo,
                    &cfg,
                    resume_cpt.as_ref(),
                    cpt_out.as_deref().map(Path::new),
                    Some((ds, ecfg, evap_every)),
                )?,
                _ => run_md(
                    model.gro.cell,
                    positions,
                    velocities,
                    &topo,
                    &cfg,
                    resume_cpt.as_ref(),
                    cpt_out.as_deref().map(Path::new),
                    None,
                )?,
            };
            if let Some(ref mut tw) = telemetry_writer {
                let cpu_elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let cpu_ns_day = if steps > 0 && cpu_elapsed_ms > 0.0 {
                    ((steps as f64) * dt_ps / 1000.0) * (86_400_000.0 / cpu_elapsed_ms)
                } else {
                    0.0
                };
                let cur_masses: &[f64] = dyn_state_opt
                    .as_ref()
                    .map_or(&topo.masses, |ds| &ds.masses);
                let total_mass_amu: f64 = cur_masses.iter().copied().filter(|m| *m > 0.0).sum();
                let n_atoms_now = summary_atom_count(&s, cur_masses.len());
                let n_recs = s.trajectory.len();
                for (idx, rec) in s.trajectory.iter().enumerate() {
                    let is_last = idx + 1 == n_recs;
                    tw.emit(crate::ecosystem::TelemetryFrame {
                        stage_override: None,
                        step: rec.step,
                        time_ps: rec.time_ps,
                        pot_kj: rec.potential_kj,
                        kin_kj: Some(rec.kinetic_kj),
                        tot_kj: Some(rec.total_kj),
                        temp_k: Some(rec.temperature_k),
                        pressure_bar: Some(rec.pressure_bar),
                        box_diag_nm: rec.box_diag,
                        total_mass_amu,
                        atoms: n_atoms_now,
                        ns_per_day: if steps > 0 { Some(cpu_ns_day) } else { None },
                        vram_mib: None,
                        evap_count: evap_cfg_opt.as_ref().map(|_| s.evaporation_events.len() as u64),
                        fmax_kj_mol_nm: if steps == 0 { cpu_em_fmax } else { None },
                        finished: is_last,
                        converged: if steps == 0 { cpu_em_fmax.map(|fm| fm <= 1000.0) } else { None },
                    })?;
                }
            }
            (s, GpuRunStats::default(), false)
        }
        "cuda" => {
            #[cfg(feature = "cuda")]
            {
                let evap_arg = match (&mut dyn_state_opt, &evap_cfg_opt) {
                    (Some(ds), Some(ecfg)) => Some((ds, ecfg, evap_every)),
                    _ => None,
                };
                let (s, gs) = run_md_cuda(
                    model.gro.cell,
                    positions,
                    velocities,
                    &topo,
                    &cfg,
                    resume_cpt.as_ref(),
                    cpt_out.as_deref().map(Path::new),
                    evap_arg,
                    gpu_fast,
                    nstlist,
                    nstcouple,
                    temp_end_k,
                    minimize_steps,
                    minimize_step_nm,
                    print_forces,
                    traj_out.as_deref().map(|p| (p, traj_compressed)),
                    fep_eval_lambdas_spec.is_some(),
                    telemetry_writer.as_mut(),
                )?;
                (s, gs, traj_out.is_some())
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = (gpu_fast, nstlist, nstcouple, temp_end_k, minimize_steps, minimize_step_nm);
                return Err(
                    "CUDA execution requires building dynamol-cli with --features cuda".into(),
                );
            }
        }
        other => return Err(format!("unknown --device {other} (expected cpu or cuda)")),
    };
    let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let ms_per_step = if steps > 0 { wall_ms / (steps as f64) } else { 0.0 };
    let ns_per_day = if ms_per_step > 0.0 {
        (dt_ps / 1000.0) * (86_400_000.0 / ms_per_step)
    } else {
        0.0
    };

    if let Some(ref tpath) = traj_out {
        if !traj_streamed {
            let is_xtc = tpath
                .extension()
                .and_then(|s| s.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("xtc"));
            if is_xtc {
                let mut by_ver: BTreeMap<u64, Vec<&dynamol_cpu::engine::SampledFrame>> = BTreeMap::new();
                for fr in &summary.sampled_frames {
                    by_ver.entry(fr.topology_version).or_default().push(fr);
                }
                let multi_ver = by_ver.len() > 1;
                for (ver, vframes) in &by_ver {
                    let out_path = if multi_ver {
                        let stem = tpath
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .unwrap_or("traj");
                        tpath.with_file_name(format!("{stem}_v{ver}.xtc"))
                    } else {
                        tpath.clone()
                    };
                    let mut xw = XtcWriter::create(&out_path)?;
                    for fr in vframes {
                        xw.write_frame(&TrajFrame {
                            topology_version: fr.topology_version,
                            step: fr.step,
                            time_ps: fr.time_ps,
                            cell: fr.cell,
                            positions: fr.positions.clone(),
                        })?;
                    }
                    xw.flush()?;
                }
            } else {
                let mut tw = if traj_compressed {
                    TrajWriter::create_compressed(tpath)?
                } else {
                    TrajWriter::create(tpath)?
                };
                for fr in &summary.sampled_frames {
                    tw.write_frame(&TrajFrame {
                        topology_version: fr.topology_version,
                        step: fr.step,
                        time_ps: fr.time_ps,
                        cell: fr.cell,
                        positions: fr.positions.clone(),
                    })?;
                }
                tw.flush()?;
            }
        }
        if !summary.evaporation_events.is_empty() {
            let mut cur_blocks: Vec<(String, usize)> = model
                .top
                .blocks
                .iter()
                .map(|b| (b.name.clone(), b.count))
                .collect();
            let total_init_mols: usize = cur_blocks.iter().map(|(_, c)| *c).sum();
            let mut surviving_ids: Vec<u64> = (1..=(total_init_mols as u64)).collect();
            let init_ver = summary
                .evaporation_events
                .first()
                .map_or(0, |e| e.from_version);
            let mut versions_map: BTreeMap<String, Vec<(String, usize)>> = BTreeMap::new();
            let mut mol_ids_map: BTreeMap<String, Vec<u64>> = BTreeMap::new();
            versions_map.insert(init_ver.to_string(), cur_blocks.clone());
            mol_ids_map.insert(init_ver.to_string(), surviving_ids.clone());
            for ev in &summary.evaporation_events {
                let mut rm_ids = HashSet::new();
                for rm in &ev.removed {
                    if let Some(slot) = cur_blocks.get_mut(rm.segment_index) {
                        slot.1 = slot.1.saturating_sub(1);
                    }
                    rm_ids.insert(rm.mol_id);
                }
                surviving_ids.retain(|id| !rm_ids.contains(id));
                versions_map.insert(ev.to_version.to_string(), cur_blocks.clone());
                mol_ids_map.insert(ev.to_version.to_string(), surviving_ids.clone());
            }
            let topo_sidecar = PathBuf::from(format!("{}.topo.json", tpath.display()));
            let payload = serde_json::to_string_pretty(&json!({
                "versions": versions_map,
                "surviving_mol_ids": mol_ids_map,
            }))
            .map_err(|e| e.to_string())?;
            fs::write(&topo_sidecar, payload)
                .map_err(|e| format!("write {}: {e}", topo_sidecar.display()))?;
        }
    }

    if let Some(ref gpath) = gro_out {
        write_final_gro(
            gpath,
            &model,
            dyn_state_opt.as_ref(),
            &summary.final_positions,
            &summary.final_velocities,
            summary.final_cell,
        )?;
    }
    if let Some(ref tp_out) = top_out {
        write_updated_top(&top_path, tp_out, &model, &summary.final_segment_counts)?;
    }

    let evap_events_json: Vec<_> = summary
        .evaporation_events
        .iter()
        .map(|ev| {
            json!({
                "step": ev.step,
                "time_ps": ev.time_ps,
                "from_version": ev.from_version,
                "to_version": ev.to_version,
                "removed_molecules": ev.removed.len(),
                "removed_mass_amu": ev.total_removed_mass_amu,
                "removed_charge_e": ev.total_removed_charge_e,
                "removed_ke_kj": ev.total_removed_ke_kj,
                "delta_dof": ev.delta_dof,
            })
        })
        .collect();

    if let Some(ref pmf_path) = pmf_out
        && let Some(ref umb) = topo.umbrella
    {
        if let Some(parent) = pmf_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let mut w = BufWriter::new(File::create(pmf_path).map_err(|e| e.to_string())?);
        writeln!(w, "step,time_ps,z_com_nm,z0_nm,u_umbrella_kj,force_z_kj_mol_nm")
            .map_err(|e| e.to_string())?;
        let mut dummy_f = vec![[0.0; 3]; topo.masses.len()];
        let mut dummy_v = [[0.0; 3]; 3];
        let mut pmf_wrote_traj = false;
        if let Some(ref tp) = traj_out {
            let mut seg_paths = Vec::new();
            if tp.exists() {
                seg_paths.push(tp.clone());
            } else if let (Some(stem), Some(ext)) = (tp.file_stem().and_then(|s| s.to_str()), tp.extension().and_then(|s| s.to_str())) {
                let parent = tp.parent().unwrap_or_else(|| Path::new("."));
                for v in 0..64u64 {
                    let cand = parent.join(format!("{stem}_v{v}.{ext}"));
                    if cand.exists() {
                        seg_paths.push(cand);
                    } else if v > 0 {
                        break;
                    }
                }
            }
            for seg in seg_paths {
                pmf_wrote_traj = true;
                dynamol_io::traj::for_each_trajectory_chunk(&seg, 1, 0, None, 32, |chunk| {
                    for f in chunk {
                        let max_a = umb.group_a.iter().chain(umb.group_b.iter()).copied().max().unwrap_or(0);
                        if max_a >= f.positions.len() {
                            continue;
                        }
                        if dummy_f.len() < f.positions.len() {
                            dummy_f.resize(f.positions.len(), [0.0; 3]);
                        }
                        dummy_f.fill([0.0; 3]);
                        dummy_v = [[0.0; 3]; 3];
                        let (u_umb, z_cur) = dynamol_cpu::engine::evaluate_umbrella_restraint(
                            f.cell,
                            &f.positions,
                            umb,
                            &mut dummy_f,
                            &mut dummy_v,
                        )?;
                        let fz = -umb.k_kj_mol_nm2 * (z_cur - umb.z0_nm);
                        writeln!(
                            w,
                            "{},{:.6},{:.6},{:.6},{:.6},{:.6}",
                            f.step, f.time_ps, z_cur, umb.z0_nm, u_umb, fz
                        )
                        .map_err(|e| e.to_string())?;
                    }
                    Ok(())
                })?;
            }
        }
        if !pmf_wrote_traj {
            let max_a = umb.group_a.iter().chain(umb.group_b.iter()).copied().max().unwrap_or(0);
            if max_a < summary.final_positions.len() {
                let (u_umb, z_cur) = dynamol_cpu::engine::evaluate_umbrella_restraint(
                    summary.final_cell,
                    &summary.final_positions,
                    umb,
                    &mut dummy_f,
                    &mut dummy_v,
                )?;
                let fz = -umb.k_kj_mol_nm2 * (z_cur - umb.z0_nm);
                writeln!(
                    w,
                    "{},{:.6},{:.6},{:.6},{:.6},{:.6}",
                    summary.final_step, summary.final_time_ps, z_cur, umb.z0_nm, u_umb, fz
                )
                .map_err(|e| e.to_string())?;
            }
        }
        w.flush().map_err(|e| e.to_string())?;
    }

    if let Some(ref hills_path) = metad_hills_out {
        if let Some(parent) = hills_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| format!("create dir failed: {e}"))?;
        }
        let mut w = BufWriter::new(
            File::create(hills_path)
                .map_err(|e| format!("create {} failed: {e}", hills_path.display()))?,
        );
        if topo.metad2d.is_some() {
            writeln!(w, "hill_idx,center0,center1,height_kj_mol,sigma0,sigma1")
                .map_err(|e| e.to_string())?;
            for (idx, h) in summary.final_metad2d_hills.iter().enumerate() {
                writeln!(
                    w,
                    "{},{:.8},{:.8},{:.8},{:.8},{:.8}",
                    idx, h.center[0], h.center[1], h.height, h.sigma[0], h.sigma[1]
                )
                .map_err(|e| e.to_string())?;
            }
        } else {
            writeln!(w, "hill_idx,center,height_kj_mol,sigma").map_err(|e| e.to_string())?;
            for (idx, h) in summary.final_metad_hills.iter().enumerate() {
                writeln!(w, "{},{:.8},{:.8},{:.8}", idx, h.center, h.height, h.sigma)
                    .map_err(|e| e.to_string())?;
            }
        }
        w.flush().map_err(|e| e.to_string())?;
    }
    if let Some(ref fes_path) = metad_fes_out {
        if let Some(ref mut metad2d) = topo.metad2d {
            metad2d.hills = summary.final_metad2d_hills.clone();
            let periods = metad2d.periods(summary.final_cell);
            let axis_range = |dim: usize| -> (f64, f64) {
                if let Some(per) = periods[dim] {
                    if matches!(metad2d.cvs[dim], CollectiveVariable::Dihedral { .. }) {
                        (-std::f64::consts::PI, std::f64::consts::PI)
                    } else {
                        (0.0, per)
                    }
                } else if !metad2d.hills.is_empty() {
                    let min_c = metad2d
                        .hills
                        .iter()
                        .map(|h| h.center[dim])
                        .fold(f64::INFINITY, f64::min);
                    let max_c = metad2d
                        .hills
                        .iter()
                        .map(|h| h.center[dim])
                        .fold(f64::NEG_INFINITY, f64::max);
                    (
                        min_c - 2.0 * metad2d.hill_width[dim],
                        max_c + 2.0 * metad2d.hill_width[dim],
                    )
                } else {
                    (0.0, 1.0)
                }
            };
            let (lo0, hi0) = axis_range(0);
            let (lo1, hi1) = axis_range(1);
            let n_grid = 40usize;
            let g0: Vec<f64> = (0..n_grid)
                .map(|k| lo0 + (hi0 - lo0) * (k as f64) / ((n_grid - 1) as f64))
                .collect();
            let g1: Vec<f64> = (0..n_grid)
                .map(|k| lo1 + (hi1 - lo1) * (k as f64) / ((n_grid - 1) as f64))
                .collect();
            let fes2d = metad2d.reconstruct_fes_2d(&g0, &g1, periods);
            if let Some(parent) = fes_path.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent).map_err(|e| format!("create dir failed: {e}"))?;
            }
            let mut w = BufWriter::new(
                File::create(fes_path)
                    .map_err(|e| format!("create {} failed: {e}", fes_path.display()))?,
            );
            writeln!(w, "cv0,cv1,fes_kj_mol").map_err(|e| e.to_string())?;
            for (i0, &s0) in g0.iter().enumerate() {
                for (i1, &s1) in g1.iter().enumerate() {
                    writeln!(w, "{:.8},{:.8},{:.8}", s0, s1, fes2d[i0][i1])
                        .map_err(|e| e.to_string())?;
                }
            }
            w.flush().map_err(|e| e.to_string())?;
        } else if let Some(ref mut metad) = topo.metad {
            metad.hills = summary.final_metad_hills.clone();
            let period = metad.period(summary.final_cell);
            let (lo, hi) = if let Some(per) = period {
                if matches!(metad.cv, CollectiveVariable::Dihedral { .. }) {
                    (-std::f64::consts::PI, std::f64::consts::PI)
                } else {
                    (0.0, per)
                }
            } else if !metad.hills.is_empty() {
                let min_c = metad.hills.iter().map(|h| h.center).fold(f64::INFINITY, f64::min);
                let max_c = metad.hills.iter().map(|h| h.center).fold(f64::NEG_INFINITY, f64::max);
                (min_c - 2.0 * metad.hill_width, max_c + 2.0 * metad.hill_width)
            } else {
                (0.0, 1.0)
            };
            let n_grid = 100usize;
            let grid: Vec<f64> = (0..n_grid)
                .map(|k| lo + (hi - lo) * (k as f64) / ((n_grid - 1) as f64))
                .collect();
            let fes = metad.reconstruct_fes(&grid, period);
            if let Some(parent) = fes_path.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent).map_err(|e| format!("create dir failed: {e}"))?;
            }
            let mut w = BufWriter::new(
                File::create(fes_path)
                    .map_err(|e| format!("create {} failed: {e}", fes_path.display()))?,
            );
            writeln!(w, "cv,fes_kj_mol").map_err(|e| e.to_string())?;
            for (&s, &f) in grid.iter().zip(&fes) {
                writeln!(w, "{:.8},{:.8}", s, f).map_err(|e| e.to_string())?;
            }
            w.flush().map_err(|e| e.to_string())?;
        }
    }
    // Parse --fep-eval-lambdas (supports `l0,l1,...` or `lv0:lc0,lv1:lc1,...`) and evaluate U_k(x_n)
    let fep_eval_states: Vec<(f64, f64)> = if let Some(ref spec) = fep_eval_lambdas_spec {
        let mut pairs = Vec::new();
        for tok in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            if let Some((a, b)) = tok.split_once(':') {
                let lv: f64 = a.trim().parse().map_err(|_| format!("bad --fep-eval-lambdas token '{tok}'"))?;
                let lc: f64 = b.trim().parse().map_err(|_| format!("bad --fep-eval-lambdas token '{tok}'"))?;
                pairs.push((lv, lc));
            } else {
                let l: f64 = tok.parse().map_err(|_| format!("bad --fep-eval-lambdas token '{tok}'"))?;
                if lambda_coul.is_some() && lambda_vdw.is_none() {
                    pairs.push((0.0, l));
                } else if lambda_vdw.is_some() && lambda_coul.is_none() {
                    pairs.push((l, 0.0));
                } else {
                    pairs.push((l, l));
                }
            }
        }
        if pairs.is_empty() {
            return Err("--fep-eval-lambdas requires at least one lambda value".into());
        }
        pairs
    } else {
        Vec::new()
    };

    let fep_u_matrix: Vec<Vec<f64>> = if !fep_eval_states.is_empty() {
        let mut eval_topo = topo.clone();
        let mut rows = Vec::with_capacity(summary.sampled_frames.len());
        for fr in &summary.sampled_frames {
            let mut u_row = Vec::with_capacity(fep_eval_states.len());
            for &(lv_k, lc_k) in &fep_eval_states {
                if let Some(ref mut alc) = eval_topo.alchemical {
                    alc.lambda_vdw = lv_k;
                    alc.lambda_coul = lc_k;
                }
                let ev = dynamol_cpu::engine::evaluate_full(fr.cell, &fr.positions, &eval_topo, &cfg)?;
                u_row.push(ev.energies.total_potential());
            }
            rows.push(u_row);
        }
        rows
    } else {
        Vec::new()
    };

    if let Some(ref fep_path) = fep_out
        && !fep_eval_states.is_empty()
    {
        if let Some(parent) = fep_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| format!("create dir failed: {e}"))?;
        }
        let states_json: Vec<serde_json::Value> = fep_eval_states
            .iter()
            .enumerate()
            .map(|(idx, &(lv_k, lc_k))| {
                json!({
                    "index": idx,
                    "lambda_vdw": lv_k,
                    "lambda_coul": lc_k,
                    "label": format!("lv{lv_k:.3}_lc{lc_k:.3}"),
                })
            })
            .collect();
        let payload = json!({
            "temperature_k": cfg.temp_ref_k.unwrap_or(300.0),
            "simulated_lambda_vdw": topo.alchemical.as_ref().map_or(0.0, |a| a.lambda_vdw),
            "simulated_lambda_coul": topo.alchemical.as_ref().map_or(0.0, |a| a.lambda_coul),
            "states": states_json,
            "n_samples": fep_u_matrix.len(),
            "u_kj_mol": fep_u_matrix,
        });
        fs::write(
            fep_path,
            serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?,
        )
        .map_err(|e| format!("write {} failed: {e}", fep_path.display()))?;
    }

    if let Some(ref dhdl_path) = dhdl_out {
        if let Some(parent) = dhdl_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| format!("create dir failed: {e}"))?;
        }
        let mut w = BufWriter::new(
            File::create(dhdl_path)
                .map_err(|e| format!("create {} failed: {e}", dhdl_path.display()))?,
        );
        let lv = topo.alchemical.as_ref().map_or(0.0, |a| a.lambda_vdw);
        let lc = topo.alchemical.as_ref().map_or(0.0, |a| a.lambda_coul);
        if !fep_eval_states.is_empty() {
            let spec_str: Vec<String> = fep_eval_states
                .iter()
                .map(|&(a, b)| format!("{a:.6}:{b:.6}"))
                .collect();
            writeln!(w, "# fep_eval_lambdas={}", spec_str.join(",")).map_err(|e| e.to_string())?;
        }
        write!(
            w,
            "step,time_ps,lambda_vdw,lambda_coul,dhdl_vdw_kj_mol,dhdl_coul_kj_mol,dhdl_total_kj_mol"
        )
        .map_err(|e| e.to_string())?;
        for k in 0..fep_eval_states.len() {
            write!(w, ",u_state_{k}_kj_mol").map_err(|e| e.to_string())?;
        }
        writeln!(w).map_err(|e| e.to_string())?;
        for (idx, t) in summary.trajectory.iter().enumerate() {
            write!(
                w,
                "{},{:.6},{:.6},{:.6},{:.8},{:.8},{:.8}",
                t.step,
                t.time_ps,
                lv,
                lc,
                t.dhdl_vdw,
                t.dhdl_coul,
                t.dhdl_vdw + t.dhdl_coul
            )
            .map_err(|e| e.to_string())?;
            if let Some(u_row) = fep_u_matrix.get(idx) {
                for &u_val in u_row {
                    write!(w, ",{u_val:.10}").map_err(|e| e.to_string())?;
                }
            }
            writeln!(w).map_err(|e| e.to_string())?;
        }
        w.flush().map_err(|e| e.to_string())?;
    }

    let e = &summary.initial_eval.energies;
    let mut out = json!({
        "device": device,
        "gpu_mode": if device == "cuda" { if gpu_fast { "fast-mixed" } else { "deterministic-f64" } } else { "cpu-f64" },
        "peak_vram_mib": (gpu_stats.peak_vram_bytes as f64) / (1024.0 * 1024.0),
        "gpu_nb_rebuilds": gpu_stats.nb_total_rebuilds,
        "gpu_nb_disp_rebuilds": gpu_stats.nb_disp_rebuilds,
        "gpu_evap_probes": gpu_stats.evap_probes,
        "gpu_evap_d2h_skipped": gpu_stats.evap_d2h_skipped,
        "wall_ms": wall_ms,
        "ms_per_step": ms_per_step,
        "ns_per_day": ns_per_day,
        "atoms_initial": model.gro.atoms.len(),
        "atoms_final": summary.final_positions.len(),
        "atoms": model.gro.atoms.len(),
        "final_step": summary.final_step,
        "final_time_ps": summary.final_time_ps,
        "metad_hills_count": summary.final_metad_hills.len() + summary.final_metad2d_hills.len(),
        "final_topology_version": summary.final_topology_version,
        "final_segment_counts": summary.final_segment_counts,
        "evaporation_events": evap_events_json,
        "final_box_diag_nm": summary.final_cell.diagonal,
        "initial_energies_kj_mol": {
            "bond": e.bond,
            "angle": e.angle,
            "proper_dih": e.proper_dih,
            "improper_dih": e.improper_dih,
            "lj_sr": e.lj_sr,
            "lj_14": e.lj_14,
            "disp_corr": e.disp_corr,
            "coul_direct": e.coul_direct,
            "coul_recip": e.coul_recip,
            "coul_self": e.coul_self,
            "coul_excl": e.coul_excl,
            "coul_14": e.coul_14,
            "slab_3dc": e.slab_3dc,
            "z_walls": e.z_walls,
            "posres": e.posres,
            "umbrella": e.umbrella,
            "metad": e.metad,
            "external": e.external,
            "dhdl_vdw_kj_mol": e.dhdl_vdw,
            "dhdl_coul_kj_mol": e.dhdl_coul,
            "total_potential": e.total_potential(),
        },
        "initial_virial_kj_mol": summary.initial_eval.virial,
        "trajectory": summary.trajectory.iter().map(|t| json!({
            "step": t.step,
            "time_ps": t.time_ps,
            "potential_kj": t.potential_kj,
            "kinetic_kj": t.kinetic_kj,
            "total_kj": t.total_kj,
            "temperature_k": t.temperature_k,
            "pressure_bar": t.pressure_bar,
            "pressure_diag_bar": t.pressure_diag_bar,
            "box_diag": t.box_diag,
        })).collect::<Vec<_>>(),
    });
    let final_masses: &[f64] = dyn_state_opt
        .as_ref()
        .map_or(&topo.masses, |ds| &ds.masses);
    if summary.final_velocities.len() != final_masses.len() {
        return Err(format!(
            "final velocity/mass length mismatch ({} vs {})",
            summary.final_velocities.len(),
            final_masses.len()
        ));
    }
    let mut p_final = [0.0f64; 3];
    for (v, &m) in summary.final_velocities.iter().zip(final_masses) {
        if m > 0.0 {
            p_final[0] += m * v[0];
            p_final[1] += m * v[1];
            p_final[2] += m * v[2];
        }
    }
    let dp = [
        p_final[0] - p_init[0],
        p_final[1] - p_init[1],
        p_final[2] - p_init[2],
    ];
    let momentum_drift_norm = (dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2]).sqrt();
    out["initial_momentum_amu_nm_ps"] = json!(p_init);
    out["final_momentum_amu_nm_ps"] = json!(p_final);
    out["momentum_drift_norm"] = json!(momentum_drift_norm);
    if !topo.external_forces.is_empty() {
        out["mlmm_subset_charges_zeroed"] = json!(mlmm_zero_subset_charges);
        out["mlmm_zeroed_charge_count"] = json!(mlmm_zeroed_count);
        out["mlmm_nonzero_classical_charges_count"] = json!(mlmm_nonzero_classical_count);
    }
    if let Some(fmax) = cpu_em_fmax {
        out["minimize_fmax_kj_mol_nm"] = json!(fmax);
    }
    if let Some(ref tp) = telemetry_jsonl_out {
        out["telemetry_jsonl"] = json!(tp.display().to_string());
    }
    if let Some(ref xdir) = xvg_out_dir {
        let total_mass_final: f64 = final_masses.iter().copied().filter(|m| *m > 0.0).sum();
        let xvg_files = crate::ecosystem::write_xvg_suite(xdir, &summary.trajectory, total_mass_final)?;
        out["xvg_files"] = json!(xvg_files);
    }
    if let Some(ref mscene) = molnova_scene_out {
        let mut res_names: Vec<String> = model.top.blocks.iter().map(|b| b.name.clone()).collect();
        if res_names.is_empty() {
            for a in &model.gro.atoms {
                if !res_names.contains(&a.residue_name) {
                    res_names.push(a.residue_name.clone());
                }
            }
        }
        let struct_for_scene = gro_out.as_deref().unwrap_or(&gro_path);
        let top_for_scene = top_out.as_deref().unwrap_or(&top_path);
        let scene_title = model.top.system.trim();
        let title_str = if scene_title.is_empty() { "DynaMol MD Scene" } else { scene_title };
        crate::ecosystem::write_molnova_scene_v1(
            mscene,
            title_str,
            struct_for_scene,
            traj_out.as_deref(),
            Some(top_for_scene),
            &res_names,
        )?;
        out["molnova_scene"] = json!(mscene.display().to_string());
    }
    if print_forces {
        out["initial_forces_kj_mol_nm"] = json!(summary.initial_eval.forces);
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&out).map_err(|e| e.to_string())?
    );
    Ok(())
}

pub(crate) fn resolve_mass_group(
    model: &dynamol_io::Model,
    masses: &[f64],
    spec_opt: Option<&str>,
    default_first_mol: bool,
) -> Result<(Vec<usize>, Vec<f64>), String> {
    let indices: Vec<usize> = match spec_opt {
        Some(spec) => {
            let s = spec.trim();
            if let Some((a, b)) = s.split_once('-').or_else(|| s.split_once(".."))
                && let (Ok(start), Ok(end)) = (a.trim().parse::<usize>(), b.trim().parse::<usize>())
            {
                if start == 0 || end < start || end > masses.len() {
                    return Err(format!("atom range {s} out of 1..={}", masses.len()));
                }
                (start - 1..end).collect()
            } else if s.chars().all(|c| c.is_ascii_digit() || c == ',' || c.is_whitespace()) {
                let mut v = Vec::new();
                for tok in s.split(',') {
                    let idx: usize = tok.trim().parse().map_err(|_| format!("bad atom index {tok}"))?;
                    if idx == 0 || idx > masses.len() {
                        return Err(format!("atom index {idx} out of 1..={}", masses.len()));
                    }
                    v.push(idx - 1);
                }
                v
            } else {
                let mut v = Vec::new();
                let mut off = 0usize;
                for block in &model.top.blocks {
                    let tmpl = &model.top.templates[&block.name];
                    let n_m = tmpl.atoms.len();
                    for _ in 0..block.count {
                        if block.name.eq_ignore_ascii_case(s) {
                            v.extend(off..off + n_m);
                        }
                        off += n_m;
                    }
                }
                if v.is_empty() {
                    return Err(format!("pull group template '{s}' matched 0 atoms"));
                }
                v
            }
        }
        None if default_first_mol => {
            if let Some(first_blk) = model.top.blocks.first() {
                let n_m = model.top.templates[&first_blk.name].atoms.len();
                (0..n_m).collect()
            } else {
                (0..masses.len()).collect()
            }
        }
        None => Vec::new(),
    };
    if indices.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let m_tot: f64 = indices.iter().map(|&idx| masses[idx]).sum();
    let weights: Vec<f64> = if m_tot > 0.0 {
        indices.iter().map(|&idx| masses[idx] / m_tot).collect()
    } else {
        vec![1.0 / (indices.len() as f64); indices.len()]
    };
    Ok((indices, weights))
}

#[cfg(feature = "cuda")]
pub(crate) fn build_resident_gpu_engine(
    cell: dynamol_core::Cell,
    positions: &[dynamol_core::Vec3],
    velocities: &[dynamol_core::Vec3],
    topo: &FullTopology,
    cfg: &RunConfig,
    fast_mode: bool,
    nstlist: usize,
) -> Result<ResidentGpuEngine, String> {
    let spme = cfg.spme.unwrap_or(SpmeParams {
        cutoff: cfg.lj_cutoff_nm,
        ewald_rtol: 1e-5,
        grid: [32, 32, 32],
        order: 4,
        shift: true,
    });
    let beta = if cfg.spme.is_some() { spme.beta()? } else { 0.0 };
    let spme_grid = if cfg.spme.is_some() {
        spme.grid
    } else {
        [8, 8, 8]
    };

    let atom_types_i32: Vec<i32> = topo.atom_type_ids.iter().map(|&t| t as i32).collect();
    let type_sig: Vec<f64> = topo.atom_types.iter().map(|t| t.sigma).collect();
    let type_eps: Vec<f64> = topo.atom_types.iter().map(|t| t.epsilon).collect();
    let wall_sig: Vec<f64> = topo.wall_params.iter().map(|w| w.sigma).collect();
    let wall_eps: Vec<f64> = topo.wall_params.iter().map(|w| w.epsilon).collect();

    let mut excl_off = Vec::with_capacity(topo.exclusions.len() + 1);
    let mut excl_idx = Vec::new();
    excl_off.push(0i32);
    for row in &topo.exclusions {
        for &j in row {
            excl_idx.push(j as i32);
        }
        excl_off.push(excl_idx.len() as i32);
    }

    let mut bonds = Vec::new();
    let mut angles = Vec::new();
    let mut ub_angles = Vec::new();
    let mut dihedrals = Vec::new();
    let mut rb_dihedrals = Vec::new();
    let mut harm_impropers = Vec::new();
    for term in &topo.bonded {
        match term.potential {
            BondedPot::Bond { length_nm, k } => bonds.push(BondGpu {
                i: term.atoms[0] as i32,
                j: term.atoms[1] as i32,
                r0: length_nm,
                k,
            }),
            BondedPot::Angle { radians, k } => angles.push(AngleGpu {
                i: term.atoms[0] as i32,
                j: term.atoms[1] as i32,
                k: term.atoms[2] as i32,
                theta0: radians,
                k_theta: k,
            }),
            BondedPot::UreyBradley {
                radians,
                k_theta,
                r13_nm,
                k_ub,
            } => ub_angles.push(UbAngleGpu {
                i: term.atoms[0] as i32,
                j: term.atoms[1] as i32,
                k: term.atoms[2] as i32,
                theta0: radians,
                k_theta,
                r13_0: r13_nm,
                k_ub,
            }),
            BondedPot::Periodic {
                phase_radians,
                k,
                multiplicity,
            } => dihedrals.push(DihedralGpu {
                i: term.atoms[0] as i32,
                j: term.atoms[1] as i32,
                k: term.atoms[2] as i32,
                l: term.atoms[3] as i32,
                phi0: phase_radians,
                k_phi: k,
                mult: multiplicity as i32,
            }),
            BondedPot::RyckaertBellemans { c } => rb_dihedrals.push(RbDihedralGpu {
                i: term.atoms[0] as i32,
                j: term.atoms[1] as i32,
                k: term.atoms[2] as i32,
                l: term.atoms[3] as i32,
                c,
            }),
            BondedPot::ImproperHarmonic { xi0_radians, k } => {
                harm_impropers.push(HarmonicImproperGpu {
                    i: term.atoms[0] as i32,
                    j: term.atoms[1] as i32,
                    k: term.atoms[2] as i32,
                    l: term.atoms[3] as i32,
                    xi0: xi0_radians,
                    k_xi: k,
                })
            }
        }
    }

    let mut pairs_14 = Vec::with_capacity(topo.lj_pairs.len());
    let mut seen_coul_14 = HashSet::<(usize, usize)>::new();
    for (idx, p) in topo.lj_pairs.iter().enumerate() {
        let (a, b) = if p.atoms[0] < p.atoms[1] {
            (p.atoms[0], p.atoms[1])
        } else {
            (p.atoms[1], p.atoms[0])
        };
        let fudge_qq = if seen_coul_14.insert((a, b)) {
            topo.coul_14_scales.get(&(a, b)).copied().unwrap_or(0.0)
        } else {
            0.0
        };
        let [c6, c12] = topo
            .lj_pair_14_c6_c12
            .get(idx)
            .copied()
            .unwrap_or_else(|| {
                let s6 = p.parameters.sigma.powi(6);
                [4.0 * p.parameters.epsilon * s6, 4.0 * p.parameters.epsilon * s6 * s6]
            });
        pairs_14.push(Pair14Gpu {
            i: a as i32,
            j: b as i32,
            sigma: p.parameters.sigma,
            epsilon: p.parameters.epsilon,
            fudge_qq,
            c6,
            c12,
        });
    }

    let lincs: Vec<LincsGpu> = topo
        .active_constraints(cfg.use_lincs)
        .into_iter()
        .map(|c| LincsGpu {
            i: c.i as i32,
            j: c.j as i32,
            length: c.length,
        })
        .collect();

    let settles: Vec<SettleGpu> = topo
        .settles
        .iter()
        .map(|s| SettleGpu {
            ow: s.ow as i32,
            hw1: s.hw1 as i32,
            hw2: s.hw2 as i32,
            d_oh: s.d_oh,
            d_hh: s.d_hh,
        })
        .collect();

    let vsites: Vec<VSiteGpu> = topo
        .vsites
        .iter()
        .map(|v| {
            let (kind, i, j, k, l, a, b, c) = match v.kind {
                VSiteKind::TwoLinear { i, j, a } => (21, i as i32, j as i32, -1, -1, a, 0.0, 0.0),
                VSiteKind::TwoFixedDist { i, j, d } => (22, i as i32, j as i32, -1, -1, d, 0.0, 0.0),
                VSiteKind::ThreeLinear { i, j, k, a, b } => (31, i as i32, j as i32, k as i32, -1, a, b, 0.0),
                VSiteKind::ThreeFixedDist { i, j, k, a, d } => (32, i as i32, j as i32, k as i32, -1, a, d, 0.0),
                VSiteKind::ThreeOutOfPlane { i, j, k, a, b, c } => (34, i as i32, j as i32, k as i32, -1, a, b, c),
                VSiteKind::FourFixedDistNormal { i, j, k, l, a, b, c } => (42, i as i32, j as i32, k as i32, l as i32, a, b, c),
            };
            VSiteGpu {
                vsite: v.vsite as i32,
                i,
                j,
                k,
                l,
                kind,
                a,
                b,
                c,
            }
        })
        .collect();

    let (enable_walls, wall_rho, wall_r_linpot) = match cfg.z_walls {
        Some(w) => (true, w.density_nm3, w.r_linpot_nm),
        None => (false, 0.0, 0.0),
    };

    let remove_com_mode: u8 = if cfg.temp_ref_k.is_some()
        && topo.posres.is_empty()
        && topo
            .umbrella
            .as_ref()
            .is_none_or(|u| !u.group_b.is_empty())
    {
        if cfg.z_walls.is_some() { 2 } else { 1 }
    } else {
        0
    };

    let (lj_shift, lj_rswitch) = match cfg.lj_modifier {
        Modifier::PotentialShift => (true, 0.0),
        Modifier::Plain => (false, 0.0),
        Modifier::ForceSwitch { start } => (false, start),
    };
    let coul_shift = cfg.spme.as_ref().is_none_or(|spme| spme.shift);

    let mut eng = ResidentGpuEngine::new(
        positions,
        velocities,
        &topo.masses,
        &topo.charges,
        &atom_types_i32,
        &type_sig,
        &type_eps,
        &wall_sig,
        &wall_eps,
        &excl_off,
        &excl_idx,
        &bonds,
        &angles,
        &ub_angles,
        &dihedrals,
        &rb_dihedrals,
        &harm_impropers,
        &pairs_14,
        &lincs,
        &settles,
        &vsites,
        cell,
        cfg.lj_cutoff_nm,
        beta,
        spme_grid,
        cfg.ewald_zfac,
        cfg.enable_3dc,
        enable_walls,
        wall_rho,
        wall_r_linpot,
        fast_mode,
        nstlist.max(1),
        remove_com_mode,
        lj_shift,
        coul_shift,
        topo.comb_rule,
        lj_rswitch,
    )?;
    if topo.lj_pair_matrix.len() == topo.atom_types.len() * topo.atom_types.len() {
        let (pair_c6, pair_c12): (Vec<f64>, Vec<f64>) = topo
            .lj_pair_matrix
            .iter()
            .map(|&[c6, c12]| (c6, c12))
            .unzip();
        eng.set_pair_matrix(&pair_c6, &pair_c12)?;
    }
    eng.set_lincs_params(cfg.lincs_order, cfg.lincs_iter)?;
    if cfg.spme_zero_net_force {
        eng.set_spme_zero_net_force(true)?;
    }
    if !topo.posres.is_empty() {
        let posres_gpu: Vec<PosResGpu> = topo
            .posres
            .iter()
            .map(|pr| PosResGpu {
                atom: pr.atom as i32,
                _pad: 0,
                ref_pos: pr.ref_pos,
                fc: pr.fc,
            })
            .collect();
        eng.set_position_restraints(&posres_gpu)?;
    }
    if !topo.cmaps.is_empty() {
        let mut grid_offsets = Vec::with_capacity(topo.cmap_grids.len());
        let mut flat_coeffs = Vec::<f64>::new();
        for g in &topo.cmap_grids {
            grid_offsets.push((flat_coeffs.len() / 16) as i32);
            for c in &g.coeffs {
                flat_coeffs.extend_from_slice(c);
            }
        }
        let cmaps_gpu: Vec<CmapGpu> = topo
            .cmaps
            .iter()
            .map(|cm| {
                let g = &topo.cmap_grids[cm.grid_idx];
                CmapGpu {
                    i: cm.atoms[0] as i32,
                    j: cm.atoms[1] as i32,
                    k: cm.atoms[2] as i32,
                    l: cm.atoms[3] as i32,
                    m: cm.atoms[4] as i32,
                    grid_offset: grid_offsets[cm.grid_idx],
                    n_phi: g.n_phi as i32,
                    n_psi: g.n_psi as i32,
                }
            })
            .collect();
        eng.set_cmaps(&cmaps_gpu, &flat_coeffs)?;
    }
    if let Some(ref umb) = topo.umbrella {
        let ga: Vec<i32> = umb.group_a.iter().map(|&a| a as i32).collect();
        let gb: Vec<i32> = umb.group_b.iter().map(|&a| a as i32).collect();
        eng.set_umbrella(
            &ga,
            &umb.weights_a,
            &gb,
            &umb.weights_b,
            umb.z0_nm,
            umb.k_kj_mol_nm2,
        )?;
    }
    if let Some(ref metad) = topo.metad {
        let mut flat_hills = Vec::with_capacity(metad.hills.len() * 3);
        for h in &metad.hills {
            flat_hills.push(h.center);
            flat_hills.push(h.height);
            flat_hills.push(h.sigma);
        }
        match &metad.cv {
            CollectiveVariable::ComZ {
                group_a,
                weights_a,
                group_b,
                weights_b,
                periodic,
            } => {
                let ga: Vec<i32> = group_a.iter().map(|&a| a as i32).collect();
                let gb: Vec<i32> = group_b.iter().map(|&a| a as i32).collect();
                eng.set_metad(1, *periodic, [0; 4], &ga, weights_a, &gb, weights_b, &flat_hills)?;
            }
            CollectiveVariable::ComDist {
                group_a,
                weights_a,
                group_b,
                weights_b,
            } => {
                let ga: Vec<i32> = group_a.iter().map(|&a| a as i32).collect();
                let gb: Vec<i32> = group_b.iter().map(|&a| a as i32).collect();
                eng.set_metad(2, false, [0; 4], &ga, weights_a, &gb, weights_b, &flat_hills)?;
            }
            CollectiveVariable::Angle { atoms } => {
                eng.set_metad(
                    3,
                    false,
                    [atoms[0] as i32, atoms[1] as i32, atoms[2] as i32, 0],
                    &[],
                    &[],
                    &[],
                    &[],
                    &flat_hills,
                )?;
            }
            CollectiveVariable::Dihedral { atoms } => {
                eng.set_metad(
                    4,
                    true,
                    [
                        atoms[0] as i32,
                        atoms[1] as i32,
                        atoms[2] as i32,
                        atoms[3] as i32,
                    ],
                    &[],
                    &[],
                    &[],
                    &[],
                    &flat_hills,
                )?;
            }
        }
    }
    if let Some(ref metad2d) = topo.metad2d {
        let mut flat_hills = Vec::with_capacity(metad2d.hills.len() * 5);
        for h in &metad2d.hills {
            flat_hills.push(h.center[0]);
            flat_hills.push(h.center[1]);
            flat_hills.push(h.height);
            flat_hills.push(h.sigma[0]);
            flat_hills.push(h.sigma[1]);
        }
        type EncodedCv = (i32, bool, [i32; 4], Vec<i32>, Vec<f64>, Vec<i32>, Vec<f64>);
        let encode_cv = |cv: &CollectiveVariable| -> EncodedCv {
            match cv {
                CollectiveVariable::ComZ { group_a, weights_a, group_b, weights_b, periodic } => (
                    1, *periodic, [0; 4],
                    group_a.iter().map(|&a| a as i32).collect(), weights_a.clone(),
                    group_b.iter().map(|&a| a as i32).collect(), weights_b.clone(),
                ),
                CollectiveVariable::ComDist { group_a, weights_a, group_b, weights_b } => (
                    2, false, [0; 4],
                    group_a.iter().map(|&a| a as i32).collect(), weights_a.clone(),
                    group_b.iter().map(|&a| a as i32).collect(), weights_b.clone(),
                ),
                CollectiveVariable::Angle { atoms } => (
                    3, false, [atoms[0] as i32, atoms[1] as i32, atoms[2] as i32, 0],
                    Vec::new(), Vec::new(), Vec::new(), Vec::new(),
                ),
                CollectiveVariable::Dihedral { atoms } => (
                    4, true, [atoms[0] as i32, atoms[1] as i32, atoms[2] as i32, atoms[3] as i32],
                    Vec::new(), Vec::new(), Vec::new(), Vec::new(),
                ),
            }
        };
        let (k0, p0, a0, ga0, wa0, gb0, wb0) = encode_cv(&metad2d.cvs[0]);
        let (k1, p1, a1, ga1, wa1, gb1, wb1) = encode_cv(&metad2d.cvs[1]);
        eng.set_metad2d(
            k0, p0, a0, &ga0, &wa0, &gb0, &wb0,
            k1, p1, a1, &ga1, &wa1, &gb1, &wb1,
            &flat_hills,
        )?;
    }
    if let Some(ref alc) = topo.alchemical {
        eng.set_alchemical(
            &alc.perturbed_atoms,
            &topo.charges,
            alc.lambda_vdw,
            alc.lambda_coul,
            alc.sc_alpha,
            alc.sc_power,
            alc.sc_sigma,
            alc.sc_coul,
            alc.couple_intramol,
        )?;
    }
    Ok(eng)
}

#[cfg(feature = "cuda")]
fn remove_com_velocity(velocities: &mut [dynamol_core::Vec3], masses: &[f64], com_mode: u8) {
    if com_mode == 0 || velocities.is_empty() {
        return;
    }
    let mut px = 0.0f64;
    let mut py = 0.0f64;
    let mut pz = 0.0f64;
    let mut m_tot = 0.0f64;
    for (v, &m) in velocities.iter().zip(masses) {
        px += m * v[0];
        py += m * v[1];
        pz += m * v[2];
        m_tot += m;
    }
    if m_tot <= 0.0 {
        return;
    }
    let vcx = px / m_tot;
    let vcy = py / m_tot;
    let vcz = if com_mode == 1 { pz / m_tot } else { 0.0 };
    for (v, &m) in velocities.iter_mut().zip(masses) {
        if m > 0.0 {
            v[0] -= vcx;
            v[1] -= vcy;
            v[2] -= vcz;
        }
    }
}

fn write_final_gro(
    path: &Path,
    model: &dynamol_io::Model,
    dyn_state: Option<&DynamicSystemState>,
    positions: &[[f64; 3]],
    velocities: &[[f64; 3]],
    cell: dynamol_core::Cell,
) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    writeln!(w, "DynaMol stage output").map_err(|e| e.to_string())?;
    writeln!(w, "{:5}", positions.len()).map_err(|e| e.to_string())?;
    if let Some(ds) = dyn_state {
        for (i, (&sid, (p, v))) in ds
            .compact_to_stable
            .iter()
            .zip(positions.iter().zip(velocities.iter()))
            .enumerate()
        {
            let orig = &model.gro.atoms[sid as usize];
            let r5: String = orig.residue_name.chars().take(5).collect();
            let a5: String = orig.atom_name.chars().take(5).collect();
            writeln!(
                w,
                "{:5}{:<5}{:>5}{:5}{:8.3}{:8.3}{:8.3}{:8.4}{:8.4}{:8.4}",
                orig.residue_number % 100_000,
                r5,
                a5,
                (i + 1) % 100_000,
                p[0],
                p[1],
                p[2],
                v[0],
                v[1],
                v[2]
            )
            .map_err(|e| e.to_string())?;
        }
    } else {
        for (i, (orig, (p, v))) in model
            .gro
            .atoms
            .iter()
            .zip(positions.iter().zip(velocities.iter()))
            .enumerate()
        {
            let r5: String = orig.residue_name.chars().take(5).collect();
            let a5: String = orig.atom_name.chars().take(5).collect();
            writeln!(
                w,
                "{:5}{:<5}{:>5}{:5}{:8.3}{:8.3}{:8.3}{:8.4}{:8.4}{:8.4}",
                orig.residue_number % 100_000,
                r5,
                a5,
                (i + 1) % 100_000,
                p[0],
                p[1],
                p[2],
                v[0],
                v[1],
                v[2]
            )
            .map_err(|e| e.to_string())?;
        }
    }
    let d = cell.diagonal;
    let t = cell.tilt;
    if t.iter().all(|&x| x == 0.0) {
        writeln!(w, "{:10.5}{:10.5}{:10.5}", d[0], d[1], d[2]).map_err(|e| e.to_string())?;
    } else {
        writeln!(
            w,
            "{:10.5}{:10.5}{:10.5}{:10.5}{:10.5}{:10.5}{:10.5}{:10.5}{:10.5}",
            d[0], d[1], d[2], 0.0, 0.0, t[0], 0.0, t[1], t[2]
        )
        .map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())
}

fn write_updated_top(
    orig_top: &Path,
    out_top: &Path,
    model: &dynamol_io::Model,
    seg_counts: &[usize],
) -> Result<(), String> {
    let bytes = fs::read(orig_top).map_err(|e| format!("read {}: {e}", orig_top.display()))?;
    let raw = String::from_utf8_lossy(&bytes);
    let mut out = String::new();
    for line in raw.lines() {
        if line.trim().to_ascii_lowercase().starts_with("[ molecules ]") {
            break;
        }
        out.push_str(line);
        out.push('\n');
    }
    out.push_str("[ molecules ]\n");
    for (idx, block) in model.top.blocks.iter().enumerate() {
        let cnt = seg_counts.get(idx).copied().unwrap_or(block.count);
        if cnt > 0 {
            out.push_str(&format!("{} {cnt}\n", block.name));
        }
    }
    fs::write(out_top, out).map_err(|e| format!("write {}: {e}", out_top.display()))
}

#[cfg(feature = "cuda")]
fn sync_gpu_evap_watch(
    eng: &mut ResidentGpuEngine,
    dyn_state: &DynamicSystemState,
    evap_cfg: &EvaporationConfig,
) -> Result<(), String> {
    let mut ranges = Vec::new();
    let mut cursor = 0i32;
    for m in &dyn_state.active_molecules {
        let len = m.stable_atom_ids.len() as i32;
        if evap_cfg.evaporable_templates.contains(&m.template_name) {
            ranges.push((cursor, cursor + len));
        }
        cursor += len;
    }
    eng.set_evap_watch(&ranges, evap_cfg.z_absorb_nm)
}

#[cfg(feature = "cuda")]
struct AsyncTrajMsg {
    topology_version: u64,
    step: u64,
    time_ps: f64,
    cell: dynamol_core::Cell,
    positions: Vec<dynamol_core::Vec3>,
}

#[cfg(feature = "cuda")]
struct AsyncTrajWriter {
    tx: Option<std::sync::mpsc::SyncSender<AsyncTrajMsg>>,
    rx_free: std::sync::mpsc::Receiver<Vec<dynamol_core::Vec3>>,
    handle: Option<std::thread::JoinHandle<Result<(), String>>>,
}

#[cfg(feature = "cuda")]
impl AsyncTrajWriter {
    fn spawn(path: &Path, compressed: bool) -> Result<Self, String> {
        let base_path = path.to_path_buf();
        let is_xtc = base_path
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("xtc"));
        let mut init_xtc = if is_xtc {
            Some(XtcWriter::create(&base_path)?)
        } else {
            None
        };
        let mut init_dmtj = if !is_xtc {
            Some(if compressed {
                TrajWriter::create_compressed(&base_path)?
            } else {
                TrajWriter::create(&base_path)?
            })
        } else {
            None
        };
        let (tx, rx) = std::sync::mpsc::sync_channel::<AsyncTrajMsg>(3);
        let (tx_free, rx_free) = std::sync::mpsc::sync_channel::<Vec<dynamol_core::Vec3>>(4);
        let handle = std::thread::Builder::new()
            .name("dynamol-traj-io".into())
            .spawn(move || -> Result<(), String> {
                let mut cur_xtc_ver: Option<u64> = None;
                let mut split_mode = false;
                while let Ok(msg) = rx.recv() {
                    let frame = TrajFrame {
                        topology_version: msg.topology_version,
                        step: msg.step,
                        time_ps: msg.time_ps,
                        cell: msg.cell,
                        positions: msg.positions,
                    };
                    if is_xtc {
                        if let Some(prev_ver) = cur_xtc_ver
                            && prev_ver != frame.topology_version
                        {
                            if let Some(mut old_w) = init_xtc.take() {
                                old_w.flush()?;
                            }
                            let stem = base_path
                                .file_stem()
                                .and_then(|s| s.to_str())
                                .unwrap_or("traj");
                            if !split_mode {
                                split_mode = true;
                                let renamed = base_path.with_file_name(format!("{stem}_v{prev_ver}.xtc"));
                                fs::rename(&base_path, &renamed).map_err(|e| {
                                    format!("rename {} -> {}: {e}", base_path.display(), renamed.display())
                                })?;
                            }
                            let new_path = base_path.with_file_name(format!("{stem}_v{}.xtc", frame.topology_version));
                            init_xtc = Some(XtcWriter::create(&new_path)?);
                        }
                        cur_xtc_ver = Some(frame.topology_version);
                        if let Some(ref mut xw) = init_xtc {
                            xw.write_frame(&frame)?;
                        }
                    } else if let Some(ref mut tw) = init_dmtj {
                        tw.write_frame(&frame)?;
                    }
                    let _ = tx_free.try_send(frame.positions);
                }
                if let Some(ref mut xw) = init_xtc {
                    xw.flush()?;
                }
                if let Some(ref mut tw) = init_dmtj {
                    tw.flush()?;
                }
                Ok(())
            })
            .map_err(|e| format!("spawn trajectory writer thread: {e}"))?;
        Ok(Self {
            tx: Some(tx),
            rx_free,
            handle: Some(handle),
        })
    }

    fn acquire_buf(&self, n_atoms: usize) -> Vec<dynamol_core::Vec3> {
        let mut buf = self
            .rx_free
            .try_recv()
            .unwrap_or_else(|_| Vec::with_capacity(n_atoms));
        buf.resize(n_atoms, [0.0; 3]);
        buf
    }

    fn send_frame(
        &mut self,
        topology_version: u64,
        step: u64,
        time_ps: f64,
        cell: dynamol_core::Cell,
        positions: Vec<dynamol_core::Vec3>,
    ) -> Result<(), String> {
        let Some(ref tx) = self.tx else {
            return Err("async trajectory writer already closed".into());
        };
        if tx
            .send(AsyncTrajMsg {
                topology_version,
                step,
                time_ps,
                cell,
                positions,
            })
            .is_err()
        {
            if let Some(h) = self.handle.take() {
                match h.join() {
                    Ok(Err(e)) => return Err(e),
                    Ok(Ok(())) => return Err("trajectory writer thread exited unexpectedly".into()),
                    Err(_) => return Err("trajectory writer thread panicked".into()),
                }
            }
            return Err("trajectory writer channel closed".into());
        }
        Ok(())
    }

    fn finish(mut self) -> Result<(), String> {
        self.tx.take();
        if let Some(h) = self.handle.take() {
            return match h.join() {
                Ok(res) => res,
                Err(_) => Err("trajectory writer thread panicked".into()),
            };
        }
        Ok(())
    }
}

#[cfg(feature = "cuda")]
impl Drop for AsyncTrajWriter {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn run_md_cuda(
    mut cell: dynamol_core::Cell,
    mut positions: Vec<dynamol_core::Vec3>,
    mut velocities: Vec<dynamol_core::Vec3>,
    topo: &FullTopology,
    cfg: &RunConfig,
    resume_from: Option<&Checkpoint>,
    checkpoint_out: Option<&Path>,
    mut evaporation: Option<(&mut DynamicSystemState, &EvaporationConfig, u64)>,
    fast_mode: bool,
    nstlist: usize,
    nstcouple: usize,
    temp_end_k: Option<f64>,
    minimize_steps: u64,
    minimize_step_nm: f64,
    read_initial_forces: bool,
    traj_sink: Option<(&Path, bool)>,
    collect_frames: bool,
    mut telemetry_writer: Option<&mut crate::ecosystem::TelemetryJsonlWriter>,
) -> Result<(RunSummary, GpuRunStats), String> {
    let effective_fast = fast_mode && topo.alchemical.is_none();
    let fast_mode = effective_fast;
    let mut step_offset = 0u64;
    let mut time_ps = 0.0f64;
    let mut rng = RngState::from_seed(cfg.rng_seed);
    let mut bath_energy_kj = 0.0f64;

    if let Some(cpt) = resume_from {
        if cpt.positions.len() != positions.len() || cpt.velocities.len() != velocities.len() {
            return Err("checkpoint atom count mismatch".into());
        }
        cell = cpt.cell;
        positions = cpt.positions.clone();
        velocities = cpt.velocities.clone();
        rng = cpt.rng;
        step_offset = cpt.step;
        time_ps = cpt.time_ps;
        bath_energy_kj = cpt.bath_energy_kj;
    }

    let com_mode: u8 = if cfg.temp_ref_k.is_some()
        && topo.posres.is_empty()
        && topo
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
    let mut active_topo = topo.clone();
    if !active_topo.vsites.is_empty() && resume_from.is_none() {
        let vsite_init = VSiteSystem::new(active_topo.vsites.clone(), &active_topo.masses)?;
        vsite_init.construct_positions(cell, &mut positions)?;
    }
    let init_lincs = active_topo.active_constraints(cfg.use_lincs);
    if !init_lincs.is_empty() && resume_from.is_none() {
        let lincs_init = LincsSystem::new(
            init_lincs,
            &active_topo.masses,
            cfg.lincs_order,
            cfg.lincs_iter,
        )?;
        lincs_init.constrain_velocities(cell, &positions, &mut velocities)?;
    }
    if !active_topo.settles.is_empty() && resume_from.is_none() {
        let settle_init = SettleSystem::new(active_topo.settles.clone(), &active_topo.masses)?;
        settle_init.constrain_velocities(cell, &positions, &mut velocities)?;
    }
    if resume_from.is_none() {
        for (v, &m) in velocities.iter_mut().zip(&active_topo.masses) {
            if m <= 0.0 {
                *v = [0.0; 3];
            }
        }
        remove_com_velocity(&mut velocities, &active_topo.masses, com_mode);
    }
    let mut avg_c6 = if cfg.disp_corr == DispCorr::EnerPres {
        active_topo.avg_c6()
    } else {
        0.0
    };
    let mut eng = build_resident_gpu_engine(
        cell,
        &positions,
        &velocities,
        &active_topo,
        cfg,
        fast_mode,
        nstlist,
    )?;
    if let Some((ref dyn_state, evap_cfg, _)) = evaporation {
        sync_gpu_evap_watch(&mut eng, dyn_state, evap_cfg)?;
    }

    let mut peak_vram = 0u64;
    let mut nb_total_rebuilds = 0u64;
    let mut nb_disp_rebuilds = 0u64;
    let mut evap_probes = 0u64;
    let mut evap_d2h_skipped = 0u64;
    if minimize_steps > 0 {
        for _ in 0..minimize_steps {
            let (_em, vm) = eng.eval_and_step(false, cfg.dt_ps, 1.0, 1.0, 1.0)?;
            peak_vram = peak_vram.max(vm);
            if !active_topo.external_forces.is_empty() {
                for hook in &active_topo.external_forces {
                    let subset = hook.0.subset_atoms();
                    let mut sub_f = vec![[0.0; 3]; subset.len()];
                    let mut sub_v = [[0.0; 3]; 3];
                    let pme_pair = if hook.0.pme_enabled() {
                        Some(eng.gather_pme_potential(subset)?)
                    } else {
                        None
                    };
                    if let Some(rc_env) = hook.0.env_cutoff_nm() {
                        let (cur_cell, sub_pos, env_idx, env_pos, env_q) =
                            eng.gather_env_atoms(subset, rc_env)?;
                        let mut env_f = vec![[0.0; 3]; env_idx.len()];
                        let _ = if let Some((ref phi, ref ef)) = pme_pair {
                            hook.0.evaluate_with_env_pme(
                                cur_cell,
                                &sub_pos,
                                &env_idx,
                                &env_pos,
                                &env_q,
                                phi,
                                ef,
                                &mut sub_f,
                                &mut env_f,
                                &mut sub_v,
                            )?
                        } else {
                            hook.0.evaluate_with_env(
                                cur_cell,
                                &sub_pos,
                                &env_idx,
                                &env_pos,
                                &env_q,
                                &mut sub_f,
                                &mut env_f,
                                &mut sub_v,
                            )?
                        };
                        let mut all_idx = Vec::with_capacity(subset.len() + env_idx.len());
                        all_idx.extend_from_slice(subset);
                        all_idx.extend_from_slice(&env_idx);
                        let mut all_f = Vec::with_capacity(sub_f.len() + env_f.len());
                        all_f.extend_from_slice(&sub_f);
                        all_f.extend_from_slice(&env_f);
                        eng.add_subset_forces(&all_idx, &all_f, sub_v)?;
                    } else {
                        let (sub_cell, sub_pos) = eng.gather_subset_pos(subset)?;
                        let _ = if let Some((ref phi, ref ef)) = pme_pair {
                            hook.0.evaluate_with_env_pme(
                                sub_cell,
                                &sub_pos,
                                &[],
                                &[],
                                &[],
                                phi,
                                ef,
                                &mut sub_f,
                                &mut [],
                                &mut sub_v,
                            )?
                        } else {
                            hook.0.evaluate(sub_cell, &sub_pos, &mut sub_f, &mut sub_v)?
                        };
                        eng.add_subset_forces(subset, &sub_f, sub_v)?;
                    }
                    if hook.0.pme_enabled() {
                        let mut ml_q = vec![0.0f64; subset.len()];
                        if hook.0.pme_ml_charges(&mut ml_q) {
                            eng.apply_pme_ml_backreaction(subset, &ml_q)?;
                        }
                    }
                }
                if cfg.spme_zero_net_force {
                    eng.zero_net_force()?;
                }
            }
            eng.minimize_step(minimize_step_nm, minimize_step_nm)?;
        }
        let (p_m, v_m, c_m) = eng.get_state()?;
        positions = p_m;
        velocities = v_m;
        cell = c_m;
    }
    let (e0, vram0) = eng.eval_and_step(false, cfg.dt_ps, 1.0, 1.0, 1.0)?;
    peak_vram = peak_vram.max(vram0);

    let mut initial_forces = if read_initial_forces {
        eng.get_forces()?
    } else {
        Vec::new()
    };

    let vol0 = cell.diagonal[0] * cell.diagonal[1] * cell.diagonal[2];
    let (avg_c6_eff, d_avg_c6_dlam) = if let Some(ref alc) = active_topo.alchemical {
        active_topo.avg_c6_alchemical(alc)
    } else {
        (avg_c6, 0.0)
    };
    let (u_dc0, vir_dc0) = dispersion_correction(
        active_topo.masses.len(),
        vol0,
        avg_c6_eff,
        cfg.lj_cutoff_nm,
        cfg.lj_modifier,
        cfg.disp_corr,
    );
    let du_dc0_dhdl = if d_avg_c6_dlam != 0.0 {
        -dispersion_correction(
            active_topo.masses.len(),
            vol0,
            -d_avg_c6_dlam,
            cfg.lj_cutoff_nm,
            cfg.lj_modifier,
            cfg.disp_corr,
        )
        .0
    } else {
        0.0
    };
    let mut vir0 = e0.virial;
    vir0[0][0] += vir_dc0;
    vir0[1][1] += vir_dc0;
    vir0[2][2] += vir_dc0;
    let mut ext_e0 = 0.0f64;
    if !active_topo.external_forces.is_empty() {
        for hook in &active_topo.external_forces {
            let subset = hook.0.subset_atoms();
            let sub_pos: Vec<[f64; 3]> = subset.iter().map(|&idx| positions[idx]).collect();
            let mut sub_f = vec![[0.0; 3]; subset.len()];
            let mut sub_v = [[0.0; 3]; 3];
            let pme_pair = if hook.0.pme_enabled() {
                Some(eng.gather_pme_potential(subset)?)
            } else {
                None
            };
            if let Some(rc_env) = hook.0.env_cutoff_nm() {
                let (env_idx, env_pos, env_q) = select_env_atoms(
                    cell,
                    &positions,
                    subset,
                    &active_topo.charges,
                    rc_env,
                );
                let mut env_f = vec![[0.0; 3]; env_idx.len()];
                ext_e0 += if let Some((ref phi, ref ef)) = pme_pair {
                    hook.0.evaluate_with_env_pme(
                        cell,
                        &sub_pos,
                        &env_idx,
                        &env_pos,
                        &env_q,
                        phi,
                        ef,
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
                if read_initial_forces {
                    for (&gidx, ef) in env_idx.iter().zip(&env_f) {
                        if let Some(dst) = initial_forces.get_mut(gidx) {
                            for a in 0..3 {
                                dst[a] += ef[a];
                            }
                        }
                    }
                }
            } else {
                ext_e0 += if let Some((ref phi, ref ef)) = pme_pair {
                    hook.0.evaluate_with_env_pme(
                        cell,
                        &sub_pos,
                        &[],
                        &[],
                        &[],
                        phi,
                        ef,
                        &mut sub_f,
                        &mut [],
                        &mut sub_v,
                    )?
                } else {
                    hook.0.evaluate(cell, &sub_pos, &mut sub_f, &mut sub_v)?
                };
            }
            for a in 0..3 {
                for b in 0..3 {
                    vir0[a][b] += sub_v[a][b];
                }
            }
            if read_initial_forces {
                for (&gidx, sf) in subset.iter().zip(&sub_f) {
                    if let Some(dst) = initial_forces.get_mut(gidx) {
                        for a in 0..3 {
                            dst[a] += sf[a];
                        }
                    }
                }
            }
            if hook.0.pme_enabled()
                && let Some(spme_params) = cfg.spme
            {
                let mut ml_q = vec![0.0f64; subset.len()];
                if hook.0.pme_ml_charges(&mut ml_q) {
                    let mut ewald_cell = cell;
                    ewald_cell.diagonal[2] *= cfg.ewald_zfac;
                    let (back_f, back_vir) = dynamol_cpu::spme::evaluate_spme_ml_backreaction(
                        ewald_cell,
                        &positions,
                        &active_topo.charges,
                        subset,
                        &ml_q,
                        spme_params,
                    )?;
                    if read_initial_forces {
                        for (dst, src) in initial_forces.iter_mut().zip(&back_f) {
                            for a in 0..3 {
                                dst[a] += src[a];
                            }
                        }
                    }
                    for a in 0..3 {
                        for b in 0..3 {
                            vir0[a][b] += back_vir[a][b];
                        }
                    }
                }
            }
        }
    }

    let initial_eval = EvalResult {
        energies: EnergyBreakdown {
            bond: e0.bond,
            angle: e0.angle,
            proper_dih: e0.dihedral,
            improper_dih: 0.0,
            lj_sr: e0.lj_sr,
            lj_14: e0.lj_14,
            disp_corr: u_dc0,
            coul_direct: e0.coul_sr,
            coul_recip: e0.coul_recip,
            coul_self: e0.coul_self,
            coul_excl: e0.coul_excl_14,
            coul_14: 0.0,
            slab_3dc: e0.slab_3dc,
            z_walls: e0.z_walls,
            posres: e0.posres,
            umbrella: e0.umbrella,
            metad: e0.metad,
            external: ext_e0,
            dhdl_vdw: e0.dhdl_vdw + du_dc0_dhdl,
            dhdl_coul: e0.dhdl_coul,
        },
        forces: initial_forces,
        virial: vir0,
    };

    let mut ke0_diag = [0.0f64; 3];
    for (v, &m) in velocities.iter().zip(&active_topo.masses) {
        ke0_diag[0] += 0.5 * m * v[0] * v[0];
        ke0_diag[1] += 0.5 * m * v[1] * v[1];
        ke0_diag[2] += 0.5 * m * v[2] * v[2];
    }
    let ke0: f64 = ke0_diag[0] + ke0_diag[1] + ke0_diag[2];
    let massive_atoms = active_topo.masses.iter().filter(|&&m| m > 0.0).count();
    let mut dof = (3 * massive_atoms)
        .saturating_sub(
            active_topo.active_constraints(cfg.use_lincs).len()
                + 3 * active_topo.settles.len()
                + com_dof,
        )
        .max(1);

    let mut trajectory = Vec::new();
    let mut sampled_frames = Vec::new();
    let mut evaporation_events = Vec::new();
    let mut cur_topo_version = evaporation
        .as_ref()
        .map_or(0, |(ds, _, _)| ds.topology_version);

    let push_record = |traj: &mut Vec<StepRecord>,
                       step: u64,
                       t_ps: f64,
                       pe: f64,
                       ke: f64,
                       ke_d: [f64; 3],
                       vir: [[f64; 3]; 3],
                       cur_dof: usize,
                       c: dynamol_core::Cell,
                       dhdl_v: f64,
                       dhdl_c: f64| {
        let temp_k = 2.0 * ke / (cur_dof as f64 * KB);
        let vol = c.diagonal[0] * c.diagonal[1] * c.diagonal[2];
        let p_xx = (2.0 / vol) * (ke_d[0] - vir[0][0]) * KJ_MOL_NM3_TO_BAR;
        let p_yy = (2.0 / vol) * (ke_d[1] - vir[1][1]) * KJ_MOL_NM3_TO_BAR;
        let p_zz = (2.0 / vol) * (ke_d[2] - vir[2][2]) * KJ_MOL_NM3_TO_BAR;
        let p_bar = (p_xx + p_yy + p_zz) / 3.0;
        traj.push(StepRecord {
            step,
            time_ps: t_ps,
            potential_kj: pe,
            kinetic_kj: ke,
            total_kj: pe + ke,
            temperature_k: temp_k,
            pressure_bar: p_bar,
            pressure_diag_bar: [p_xx, p_yy, p_zz],
            box_diag: c.diagonal,
            dhdl_vdw: dhdl_v,
            dhdl_coul: dhdl_c,
        });
    };

    let mut active_total_mass_amu: f64 = active_topo
        .masses
        .iter()
        .copied()
        .filter(|m| *m > 0.0)
        .sum();
    let t_cuda_wall = Instant::now();
    push_record(
        &mut trajectory,
        step_offset,
        time_ps,
        e0.total_potential() + u_dc0 + ext_e0,
        ke0,
        ke0_diag,
        vir0,
        dof,
        cell,
        e0.dhdl_vdw + du_dc0_dhdl,
        e0.dhdl_coul,
    );
    if let Some(tw) = telemetry_writer.as_deref_mut()
        && let Some(rec0) = trajectory.last()
    {
        tw.emit(crate::ecosystem::TelemetryFrame {
            stage_override: None,
            step: rec0.step,
            time_ps: rec0.time_ps,
            pot_kj: rec0.potential_kj,
            kin_kj: Some(rec0.kinetic_kj),
            tot_kj: Some(rec0.total_kj),
            temp_k: Some(rec0.temperature_k),
            pressure_bar: Some(rec0.pressure_bar),
            box_diag_nm: rec0.box_diag,
            total_mass_amu: active_total_mass_amu,
            atoms: positions.len(),
            ns_per_day: None,
            vram_mib: Some((peak_vram as f64) / (1024.0 * 1024.0)),
            evap_count: evaporation.as_ref().map(|_| 0u64),
            fmax_kj_mol_nm: None,
            finished: cfg.steps == 0,
            converged: if cfg.steps == 0 && minimize_steps > 0 { Some(true) } else { None },
        })?;
    }
    if collect_frames {
        sampled_frames.push(dynamol_cpu::engine::SampledFrame {
            topology_version: cur_topo_version,
            step: step_offset,
            time_ps,
            cell,
            positions: positions.clone(),
        });
    }
    let mut async_writer = match traj_sink {
        Some((p, comp)) => {
            eng.prepare_async_traj()?;
            Some(AsyncTrajWriter::spawn(p, comp)?)
        }
        None => None,
    };
    if let Some(ref mut aw) = async_writer {
        let mut buf0 = aw.acquire_buf(positions.len());
        buf0.copy_from_slice(&positions);
        aw.send_frame(cur_topo_version, step_offset, time_ps, cell, buf0)?;
    }
    let mut next_io_slot = 0usize;
    let mut pending_io: Option<(usize, u64, f64, u64, usize)> = None;

    let burst_stride = if fast_mode && active_topo.external_forces.is_empty() {
        nstcouple.max(1) as u64
    } else {
        1
    };
    let mut s = 1u64;
    let mut loop_err: Option<String> = None;
    while s <= cfg.steps {
        // Compute safe burst chunk length (never crossing stride, evap_every, or cfg.steps)
        let mut chunk = burst_stride.min(cfg.steps - s + 1);
        if cfg.stride > 0 {
            let rem = cfg.stride - ((s - 1) % cfg.stride);
            chunk = chunk.min(rem);
        }
        if let Some((_, _, evap_every)) = evaporation
            && evap_every > 0
        {
            let rem = evap_every - ((s - 1) % evap_every);
            chunk = chunk.min(rem);
        }
        if let Some(ref metad) = active_topo.metad
            && metad.pace > 0
        {
            let abs_prev = step_offset + s - 1;
            let rem = metad.pace - (abs_prev % metad.pace);
            chunk = chunk.min(rem);
        }
        if let Some(ref metad2d) = active_topo.metad2d
            && metad2d.pace > 0
        {
            let abs_prev = step_offset + s - 1;
            let rem = metad2d.pace - (abs_prev % metad2d.pace);
            chunk = chunk.min(rem);
        }
        let s_end = s + chunk - 1;
        let dt_eff = cfg.dt_ps * (chunk as f64);

        // Linear temperature annealing support: interpolate T_ref(s_end) when --temp-end is set
        let cur_temp_ref = cfg.temp_ref_k.map(|t0| {
            if let Some(t1) = temp_end_k {
                let frac = (s_end as f64) / (cfg.steps.max(1) as f64);
                t0 + (t1 - t0) * frac
            } else {
                t0
            }
        });

        let mut ext_energy_step = 0.0f64;
        let (es, vram_s) = if !active_topo.external_forces.is_empty() {
            // GPU-Hybrid ML/MM path:
            // 1. Evaluate classical forces on GPU (f64) without integrating
            let (mut es_cl, vram_cl) = match eng.eval_and_step(false, cfg.dt_ps, 1.0, 1.0, 1.0) {
                Ok(v) => v,
                Err(e) => {
                    loop_err = Some(e);
                    break;
                }
            };
            // 2. Gather subset (and GPU-native screened MM env) coordinates D2H, evaluate external ML/MM hook(s), add forces H2D
            let mut ext_err: Option<String> = None;
            for hook in &active_topo.external_forces {
                let subset = hook.0.subset_atoms();
                let mut sub_f = vec![[0.0; 3]; subset.len()];
                let mut sub_v = [[0.0; 3]; 3];
                let pme_pair = if hook.0.pme_enabled() {
                    match eng.gather_pme_potential(subset) {
                        Ok(v) => Some(v),
                        Err(e) => {
                            ext_err = Some(e);
                            break;
                        }
                    }
                } else {
                    None
                };
                if let Some(rc_env) = hook.0.env_cutoff_nm() {
                    match eng.gather_env_atoms(subset, rc_env) {
                        Ok((cur_cell, sub_pos, env_idx, env_pos, env_q)) => {
                            let mut env_f = vec![[0.0; 3]; env_idx.len()];
                            let res = if let Some((ref phi, ref ef)) = pme_pair {
                                hook.0.evaluate_with_env_pme(
                                    cur_cell,
                                    &sub_pos,
                                    &env_idx,
                                    &env_pos,
                                    &env_q,
                                    phi,
                                    ef,
                                    &mut sub_f,
                                    &mut env_f,
                                    &mut sub_v,
                                )
                            } else {
                                hook.0.evaluate_with_env(
                                    cur_cell,
                                    &sub_pos,
                                    &env_idx,
                                    &env_pos,
                                    &env_q,
                                    &mut sub_f,
                                    &mut env_f,
                                    &mut sub_v,
                                )
                            };
                            match res {
                                Ok(e_ext) => {
                                    ext_energy_step += e_ext;
                                    let mut all_idx = Vec::with_capacity(subset.len() + env_idx.len());
                                    all_idx.extend_from_slice(subset);
                                    all_idx.extend_from_slice(&env_idx);
                                    let mut all_f = Vec::with_capacity(sub_f.len() + env_f.len());
                                    all_f.extend_from_slice(&sub_f);
                                    all_f.extend_from_slice(&env_f);
                                    if let Err(e) = eng.add_subset_forces(&all_idx, &all_f, sub_v) {
                                        ext_err = Some(e);
                                        break;
                                    }
                                }
                                Err(e) => {
                                    ext_err = Some(e);
                                    break;
                                }
                            }
                        }
                        Err(e) => {
                            ext_err = Some(e);
                            break;
                        }
                    }
                } else {
                    match eng.gather_subset_pos(subset) {
                        Ok((sub_cell, sub_pos)) => {
                            let res = if let Some((ref phi, ref ef)) = pme_pair {
                                hook.0.evaluate_with_env_pme(
                                    sub_cell,
                                    &sub_pos,
                                    &[],
                                    &[],
                                    &[],
                                    phi,
                                    ef,
                                    &mut sub_f,
                                    &mut [],
                                    &mut sub_v,
                                )
                            } else {
                                hook.0.evaluate(sub_cell, &sub_pos, &mut sub_f, &mut sub_v)
                            };
                            match res {
                                Ok(e_ext) => {
                                    ext_energy_step += e_ext;
                                    if let Err(e) = eng.add_subset_forces(subset, &sub_f, sub_v) {
                                        ext_err = Some(e);
                                        break;
                                    }
                                }
                                Err(e) => {
                                    ext_err = Some(e);
                                    break;
                                }
                            }
                        }
                        Err(e) => {
                            ext_err = Some(e);
                            break;
                        }
                    }
                }
                if hook.0.pme_enabled() {
                    let mut ml_q = vec![0.0f64; subset.len()];
                    if hook.0.pme_ml_charges(&mut ml_q)
                        && let Err(e) = eng.apply_pme_ml_backreaction(subset, &ml_q)
                    {
                        ext_err = Some(e);
                        break;
                    }
                }
            }
            if let Some(e) = ext_err {
                loop_err = Some(e);
                break;
            }
            if cfg.spme_zero_net_force
                && let Err(e) = eng.zero_net_force()
            {
                loop_err = Some(e);
                break;
            }
            // 3. Execute GPU f64 leapfrog + LINCS/SETTLE integration with combined forces
            match eng.integrate_f64(cfg.dt_ps, 1.0, 1.0, 1.0) {
                Ok((ke_int, vir_int, ke6_int)) => {
                    es_cl.kinetic_kj = ke_int;
                    es_cl.virial = vir_int;
                    es_cl.ke_diag = [ke6_int[0], ke6_int[1], ke6_int[2]];
                    es_cl.ke_offdiag = [ke6_int[3], ke6_int[4], ke6_int[5]];
                    (es_cl, vram_cl)
                }
                Err(e) => {
                    loop_err = Some(e);
                    break;
                }
            }
        } else {
            let step_res = if chunk > 1 {
                eng.run_burst(chunk as usize, cfg.dt_ps, 1.0, 1.0, 1.0)
            } else {
                eng.eval_and_step(true, cfg.dt_ps, 1.0, 1.0, 1.0)
            };
            match step_res {
                Ok(v) => v,
                Err(e) => {
                    loop_err = Some(e);
                    break;
                }
            }
        };
        peak_vram = peak_vram.max(vram_s);
        let vol_prev = cell.diagonal[0] * cell.diagonal[1] * cell.diagonal[2];
        let (avg_c6_s, d_avg_c6_s) = if let Some(ref alc) = active_topo.alchemical {
            active_topo.avg_c6_alchemical(alc)
        } else {
            (avg_c6, 0.0)
        };
        let (u_dc_s, vir_dc_s) = dispersion_correction(
            active_topo.masses.len(),
            vol_prev,
            avg_c6_s,
            cfg.lj_cutoff_nm,
            cfg.lj_modifier,
            cfg.disp_corr,
        );
        let du_dc_s_dhdl = if d_avg_c6_s != 0.0 {
            -dispersion_correction(
                active_topo.masses.len(),
                vol_prev,
                -d_avg_c6_s,
                cfg.lj_cutoff_nm,
                cfg.lj_modifier,
                cfg.disp_corr,
            )
            .0
        } else {
            0.0
        };
        let mut cur_virial = es.virial;
        cur_virial[0][0] += vir_dc_s;
        cur_virial[1][1] += vir_dc_s;
        cur_virial[2][2] += vir_dc_s;

        // Instantaneous V-rescale factor from end-of-step kinetic energy & deterministic RNG
        let v_scale = if let Some(t_ref) = cur_temp_ref {
            if es.kinetic_kj > 0.0 {
                let nf = dof as f64;
                let k_bar = 0.5 * nf * KB * t_ref;
                let c = (-dt_eff / cfg.tau_t_ps).exp();
                let r = rng.normal();
                let sum_sq = if dof > 1 {
                    2.0 * rng.gamma(0.5 * (nf - 1.0))
                } else {
                    0.0
                };
                let k_new = (es.kinetic_kj
                    + (1.0 - c) * ((k_bar / nf) * (r * r + sum_sq) - es.kinetic_kj)
                    + 2.0 * r * (c * (1.0 - c) * k_bar * es.kinetic_kj / nf).sqrt())
                .max(1e-30);
                bath_energy_kj += es.kinetic_kj - k_new;
                (k_new / es.kinetic_kj).sqrt()
            } else {
                1.0
            }
        } else {
            1.0
        };
        let v2 = v_scale * v_scale;
        let ke_scaled = es.kinetic_kj * v2;
        let ke_diag_scaled = [
            es.ke_diag[0] * v2,
            es.ke_diag[1] * v2,
            es.ke_diag[2] * v2,
        ];
        let ke_off_scaled = [
            es.ke_offdiag[0] * v2,
            es.ke_offdiag[1] * v2,
            es.ke_offdiag[2] * v2,
        ];

        // Instantaneous full-virial 3x3 C-rescale matrix (isotropic / semiisotropic / anisotropic)
        let baro_mat = if let Some(p_ref) = cfg.pressure_bar {
            let t_ref = cur_temp_ref.unwrap_or(0.0);
            let pref = (2.0 / vol_prev) * KJ_MOL_NM3_TO_BAR;
            let p_tensor = [
                [
                    pref * (ke_diag_scaled[0] - cur_virial[0][0]),
                    pref * (ke_off_scaled[0] - cur_virial[0][1]),
                    pref * (ke_off_scaled[1] - cur_virial[0][2]),
                ],
                [
                    pref * (ke_off_scaled[0] - cur_virial[1][0]),
                    pref * (ke_diag_scaled[1] - cur_virial[1][1]),
                    pref * (ke_off_scaled[2] - cur_virial[1][2]),
                ],
                [
                    pref * (ke_off_scaled[1] - cur_virial[2][0]),
                    pref * (ke_off_scaled[2] - cur_virial[2][1]),
                    pref * (ke_diag_scaled[2] - cur_virial[2][2]),
                ],
            ];
            let br = CRescale {
                mode: cfg.barostat_mode,
                p_ref_bar: p_ref,
                tau_p_ps: cfg.tau_p_ps,
                compressibility_bar_inv: cfg.compressibility_bar_inv,
                temp_ref_k: t_ref,
            };
            br.compute_matrix(cell, p_tensor, dt_eff, &mut rng)
        } else {
            [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
        };
        let has_aniso = baro_mat[3] != 0.0
            || baro_mat[4] != 0.0
            || baro_mat[5] != 0.0
            || (baro_mat[0] - baro_mat[1]).abs() > 0.0;
        let has_box_scale = has_aniso
            || (baro_mat[0] - 1.0).abs() > 0.0
            || (baro_mat[2] - 1.0).abs() > 0.0;

        if has_aniso {
            eng.apply_thermo_baro_aniso(v_scale, baro_mat, cfg.barostat_scale_vel)?;
        } else if (v_scale - 1.0).abs() > 0.0 || has_box_scale {
            eng.apply_thermo_baro(v_scale, baro_mat[0], baro_mat[2], cfg.barostat_scale_vel)?;
        }

        // Exact O(1) post-barostat kinetic energy tensor K' = W K W^T (W = M^-T lower-triangular)
        let (ke_logged, ke_diag_logged) = if cfg.barostat_scale_vel && has_box_scale {
            let [w00, w11, w22, w01, w02, w12] = CRescale::invert_upper_triangular(baro_mat);
            let k = [
                [ke_diag_scaled[0], ke_off_scaled[0], ke_off_scaled[1]],
                [ke_off_scaled[0], ke_diag_scaled[1], ke_off_scaled[2]],
                [ke_off_scaled[1], ke_off_scaled[2], ke_diag_scaled[2]],
            ];
            let w = [[w00, 0.0, 0.0], [w01, w11, 0.0], [w02, w12, w22]];
            let mut wk = [[0.0f64; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    wk[i][j] = w[i][0] * k[0][j] + w[i][1] * k[1][j] + w[i][2] * k[2][j];
                }
            }
            let d0 = wk[0][0] * w[0][0];
            let d1 = wk[1][0] * w[1][0] + wk[1][1] * w[1][1];
            let d2 = wk[2][0] * w[2][0] + wk[2][1] * w[2][1] + wk[2][2] * w[2][2];
            (d0 + d1 + d2, [d0, d1, d2])
        } else {
            (ke_scaled, ke_diag_scaled)
        };

        time_ps += dt_eff;
        let abs_step = step_offset + s_end;
        if has_box_scale {
            CRescale::apply_matrix_to_cell(&mut cell, baro_mat);
        }
        let should_log = cfg.stride > 0 && (s_end.is_multiple_of(cfg.stride) || s_end == cfg.steps);
        if should_log {
            push_record(
                &mut trajectory,
                abs_step,
                time_ps,
                es.total_potential() + u_dc_s + ext_energy_step,
                ke_logged,
                ke_diag_logged,
                cur_virial,
                dof,
                cell,
                es.dhdl_vdw + du_dc_s_dhdl,
                es.dhdl_coul,
            );
            if let Some(tw) = telemetry_writer.as_deref_mut()
                && let Some(rec) = trajectory.last()
            {
                let elapsed_ms = t_cuda_wall.elapsed().as_secs_f64() * 1000.0;
                let live_ns_day = if elapsed_ms > 0.0 && s_end > 0 {
                    ((s_end as f64) * cfg.dt_ps / 1000.0) * (86_400_000.0 / elapsed_ms)
                } else {
                    0.0
                };
                tw.emit(crate::ecosystem::TelemetryFrame {
                    stage_override: None,
                    step: rec.step,
                    time_ps: rec.time_ps,
                    pot_kj: rec.potential_kj,
                    kin_kj: Some(rec.kinetic_kj),
                    tot_kj: Some(rec.total_kj),
                    temp_k: Some(rec.temperature_k),
                    pressure_bar: Some(rec.pressure_bar),
                    box_diag_nm: rec.box_diag,
                    total_mass_amu: active_total_mass_amu,
                    atoms: active_topo.masses.len(),
                    ns_per_day: Some(live_ns_day),
                    vram_mib: Some((peak_vram as f64) / (1024.0 * 1024.0)),
                    evap_count: evaporation.as_ref().map(|_| evaporation_events.len() as u64),
                    fmax_kj_mol_nm: None,
                    finished: s_end == cfg.steps,
                    converged: None,
                })?;
            }
            if collect_frames {
                let (fr_pos, _, fr_cell) = eng.get_state()?;
                sampled_frames.push(dynamol_cpu::engine::SampledFrame {
                    topology_version: cur_topo_version,
                    step: abs_step,
                    time_ps,
                    cell: fr_cell,
                    positions: fr_pos,
                });
            }
        }

        // Live mid-loop GPU M4 solvent evaporation with lightweight GPU absorption-zone probe
        if let Some((ref mut dyn_state, evap_cfg, evap_every)) = evaporation
            && evap_every > 0
            && s_end.is_multiple_of(evap_every)
        {
            evap_probes += 1;
            if eng.probe_evap()? {
                if let Some((slot, p_step, p_time, p_ver, p_nat)) = pending_io.take()
                    && let Some(ref mut aw) = async_writer
                {
                    let mut buf = aw.acquire_buf(p_nat);
                    let p_cell = eng.collect_async_pos_copy(slot, &mut buf)?;
                    aw.send_frame(p_ver, p_step, p_time, p_cell, buf)?;
                }
                let (cur_pos, cur_vel, cur_cell) = eng.get_state()?;
                cell = cur_cell;
                dyn_state.positions.clone_from(&cur_pos);
                dyn_state.velocities.clone_from(&cur_vel);
                let prev_stable = dyn_state.compact_to_stable.clone();
                if let Some(ev) = dyn_state.try_evaporate_step(abs_step, time_ps, evap_cfg)? {
                    let surviving: HashSet<u64> =
                        dyn_state.compact_to_stable.iter().copied().collect();
                    let kept_old: Vec<usize> = prev_stable
                        .iter()
                        .enumerate()
                        .filter(|&(_, sid)| surviving.contains(sid))
                        .map(|(idx, _)| idx)
                        .collect();
                    active_topo = active_topo.rebuild_from_kept_indices(&kept_old);
                    active_total_mass_amu = active_topo
                        .masses
                        .iter()
                        .copied()
                        .filter(|m| *m > 0.0)
                        .sum();
                    if cfg.disp_corr == DispCorr::EnerPres {
                        avg_c6 = active_topo.avg_c6();
                    }
                    positions = dyn_state.positions.clone();
                    velocities = dyn_state.velocities.clone();
                    let massive_now = active_topo.masses.iter().filter(|&&m| m > 0.0).count();
                    dof = (3 * massive_now)
                        .saturating_sub(
                            active_topo.active_constraints(cfg.use_lincs).len()
                                + 3 * active_topo.settles.len()
                                + com_dof,
                        )
                        .max(1);
                    cur_topo_version = ev.to_version;
                    evaporation_events.push(ev);
                    let (nt, nd) = eng.nb_stats();
                    nb_total_rebuilds += nt;
                    nb_disp_rebuilds += nd;
                    // Hot-rebuild GPU resident engine on surviving topology
                    drop(eng);
                    eng = build_resident_gpu_engine(
                        cell,
                        &positions,
                        &velocities,
                        &active_topo,
                        cfg,
                        fast_mode,
                        nstlist,
                    )?;
                    if async_writer.is_some() {
                        eng.prepare_async_traj()?;
                    }
                    sync_gpu_evap_watch(&mut eng, dyn_state, evap_cfg)?;
                }
            } else {
                evap_d2h_skipped += 1;
            }
        }

        if should_log && async_writer.is_some() && s_end < cfg.steps {
            if let Some((slot, p_step, p_time, p_ver, p_nat)) = pending_io.take()
                && let Some(ref mut aw) = async_writer
            {
                let mut buf = aw.acquire_buf(p_nat);
                let p_cell = eng.collect_async_pos_copy(slot, &mut buf)?;
                aw.send_frame(p_ver, p_step, p_time, p_cell, buf)?;
            }
            let slot = next_io_slot & 1;
            next_io_slot += 1;
            eng.queue_async_pos_copy(slot)?;
            pending_io = Some((slot, abs_step, time_ps, cur_topo_version, active_topo.masses.len()));
        }
        if let Some(ref mut metad) = active_topo.metad
            && metad.pace > 0
            && (step_offset + s_end).is_multiple_of(metad.pace)
        {
            let cv_val = eng.last_metad_cv()?;
            let period = metad.period(cell);
            metad.deposit_hill(cv_val, period);
            let mut flat = Vec::with_capacity(metad.hills.len() * 3);
            for h in &metad.hills {
                flat.push(h.center);
                flat.push(h.height);
                flat.push(h.sigma);
            }
            eng.set_metad_hills(&flat)?;
        }
        if let Some(ref mut metad2d) = active_topo.metad2d
            && metad2d.pace > 0
            && (step_offset + s_end).is_multiple_of(metad2d.pace)
        {
            let cv2 = eng.last_metad2d_cv()?;
            let periods = metad2d.periods(cell);
            metad2d.deposit_hill(cv2, periods);
            let mut flat = Vec::with_capacity(metad2d.hills.len() * 5);
            for h in &metad2d.hills {
                flat.push(h.center[0]);
                flat.push(h.center[1]);
                flat.push(h.height);
                flat.push(h.sigma[0]);
                flat.push(h.sigma[1]);
            }
            eng.set_metad2d_hills(&flat)?;
        }

        s = s_end + 1;
    }

    if let Some((slot, p_step, p_time, p_ver, p_nat)) = pending_io.take()
        && let Some(ref mut aw) = async_writer
    {
        let mut buf = aw.acquire_buf(p_nat);
        let p_cell = eng.collect_async_pos_copy(slot, &mut buf)?;
        aw.send_frame(p_ver, p_step, p_time, p_cell, buf)?;
    }

    if let Some(err) = loop_err {
        if let Some(aw) = async_writer.take() {
            let _ = aw.finish();
        }
        return Err(err);
    }

    let (final_positions, final_velocities, final_cell) = eng.get_state()?;
    let final_step = step_offset + cfg.steps;
    if cfg.steps > 0
        && let Some(ref mut aw) = async_writer
    {
        let mut buf = aw.acquire_buf(final_positions.len());
        buf.copy_from_slice(&final_positions);
        aw.send_frame(cur_topo_version, final_step, time_ps, final_cell, buf)?;
    }
    if let Some(aw) = async_writer.take() {
        aw.finish()?;
    }
    if let Some(path) = checkpoint_out {
        let (schema_version, topology_version, segment_counts, surviving_mol_ids) =
            if let Some((ds, _, _)) = evaporation.as_ref() {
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
            step: final_step,
            time_ps,
            cell: final_cell,
            positions: final_positions.clone(),
            velocities: final_velocities.clone(),
            rng,
            bath_energy_kj,
            topology_version,
            segment_counts,
            surviving_mol_ids,
        };
        cpt.save_atomic(path)?;
    }

    let final_segment_counts = evaporation
        .as_ref()
        .map(|(ds, _, _)| ds.segment_counts.clone())
        .unwrap_or_default();

    let (nt_fin, nd_fin) = eng.nb_stats();
    nb_total_rebuilds += nt_fin;
    nb_disp_rebuilds += nd_fin;

    Ok((
        RunSummary {
            final_step,
            final_time_ps: time_ps,
            final_topology_version: cur_topo_version,
            final_cell,
            final_positions,
            final_velocities,
            final_rng: rng,
            bath_energy_kj,
            initial_eval,
            trajectory,
            sampled_frames,
            evaporation_events,
            final_segment_counts,
            final_metad_hills: active_topo
                .metad
                .as_ref()
                .map(|m| m.hills.clone())
                .unwrap_or_default(),
            final_metad2d_hills: active_topo
                .metad2d
                .as_ref()
                .map(|m| m.hills.clone())
                .unwrap_or_default(),
        },
        GpuRunStats {
            peak_vram_bytes: peak_vram,
            nb_total_rebuilds,
            nb_disp_rebuilds,
            evap_probes,
            evap_d2h_skipped,
        },
    ))
}

fn summary_atom_count(s: &dynamol_cpu::engine::RunSummary, fallback: usize) -> usize {
    if !s.final_positions.is_empty() {
        s.final_positions.len()
    } else {
        fallback
    }
}

fn max_force_norm_massive(forces: &[dynamol_core::Vec3], masses: &[f64]) -> f64 {
    let mut fmax = 0.0_f64;
    for (f, &m) in forces.iter().zip(masses) {
        if m > 0.0 {
            let fnrm = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();
            if fnrm > fmax {
                fmax = fnrm;
            }
        }
    }
    fmax
}

fn cpu_steepest_descent_minimize(
    cell: dynamol_core::Cell,
    positions: &mut [dynamol_core::Vec3],
    topo: &FullTopology,
    cfg: &RunConfig,
    max_steps: u64,
    init_step_nm: f64,
) -> Result<(f64, f64), String> {
    let vsite_opt = if topo.vsites.is_empty() {
        None
    } else {
        Some(VSiteSystem::new(topo.vsites.clone(), &topo.masses)?)
    };
    if let Some(ref vs) = vsite_opt {
        vs.construct_positions(cell, positions)?;
    }
    let active_c = topo.active_constraints(cfg.use_lincs);
    let lincs_opt = if active_c.is_empty() {
        None
    } else {
        Some(LincsSystem::new(
            active_c,
            &topo.masses,
            cfg.lincs_order,
            cfg.lincs_iter,
        )?)
    };
    let settle_opt = if topo.settles.is_empty() {
        None
    } else {
        Some(SettleSystem::new(topo.settles.clone(), &topo.masses)?)
    };

    let mut cur = dynamol_cpu::engine::evaluate_full(cell, positions, topo, cfg)?;
    let mut cur_pe = cur.energies.total_potential();
    let mut fmax = max_force_norm_massive(&cur.forces, &topo.masses);
    let mut step_nm = init_step_nm.clamp(1e-5, 0.05);
    let mut trial = positions.to_vec();
    let dt_proj = cfg.dt_ps.max(0.001);

    for _ in 0..max_steps {
        if !fmax.is_finite() {
            return Err("non-finite force encountered during CPU steepest-descent minimization".into());
        }
        if fmax < 1e-4 || step_nm < 1e-8 {
            break;
        }
        trial.copy_from_slice(positions);
        let inv_fmax = 1.0 / fmax;
        for ((tp, f), &m) in trial.iter_mut().zip(&cur.forces).zip(&topo.masses) {
            if m > 0.0 {
                tp[0] += step_nm * f[0] * inv_fmax;
                tp[1] += step_nm * f[1] * inv_fmax;
                tp[2] += step_nm * f[2] * inv_fmax;
            }
        }
        if let Some(ref lincs) = lincs_opt {
            let _ = lincs.constrain_positions(cell, positions, &mut trial, dt_proj)?;
        }
        if let Some(ref settle) = settle_opt {
            let _ = settle.constrain_positions(cell, positions, &mut trial, dt_proj)?;
        }
        if let Some(ref vs) = vsite_opt {
            vs.construct_positions(cell, &mut trial)?;
        }
        let cand = dynamol_cpu::engine::evaluate_full(cell, &trial, topo, cfg)?;
        let cand_pe = cand.energies.total_potential();
        if cand_pe.is_finite() && cand_pe < cur_pe {
            positions.copy_from_slice(&trial);
            cur = cand;
            cur_pe = cand_pe;
            fmax = max_force_norm_massive(&cur.forces, &topo.masses);
            step_nm = (step_nm * 1.2).min(0.05);
        } else {
            step_nm *= 0.5;
        }
    }
    Ok((cur_pe, fmax))
}

#[cfg(test)]
mod tests {
    use super::{ConstraintMode, TopologyBuildOptions, build_full_topology_with_options};

    #[test]
    fn hmr_conserves_molecule_mass_and_protects_settle_and_vsites() {
        let top_src = "\
[ defaults ]
1 2 yes 0.5 0.83333333
[ atomtypes ]
c3  c3  6 12.011 0.0 A 0.340 0.360
hc  hc  1  1.008 0.0 A 0.260 0.065
OW  OW  8 15.9994 0.0 A 0.316 0.650
HW  HW  1  1.008  0.0 A 0.000 0.000
MW  MW  0  0.000  0.0 D 0.000 0.000
[ moleculetype ]
Eth 3
[ atoms ]
1 c3 1 ETH C1 1 0.0 12.011
2 c3 1 ETH C2 1 0.0 12.011
3 hc 1 ETH H1 1 0.0  1.008
4 hc 1 ETH H2 1 0.0  1.008
[ bonds ]
1 2 1 0.153 250000
1 3 1 0.109 300000
2 4 1 0.109 300000
[ moleculetype ]
VSOL 2
[ atoms ]
1 OW 1 VSW OW  1  0.00 15.9994
2 HW 1 VSW HW1 1  0.52  1.008
3 HW 1 VSW HW2 1  0.52  1.008
4 MW 1 VSW MW  1 -1.04  0.000
[ bonds ]
1 2 1 0.09572 450000
1 3 1 0.09572 450000
[ virtual_sites3 ]
4 1 2 3 1 0.128 0.128
[ moleculetype ]
SOL 2
[ atoms ]
1 OW 1 SOL OW  1 -0.8476 15.9994
2 HW 1 SOL HW1 1  0.4238  1.008
3 HW 1 SOL HW2 1  0.4238  1.008
[ settles ]
1 1 0.1000 0.1633
[ system ]
Mix
[ molecules ]
Eth 1
VSOL 1
SOL 1
";
        let gro_src = "\
Mix
11
    1ETH     C1    1   0.500   0.500   0.500
    1ETH     C2    2   0.653   0.500   0.500
    1ETH     H1    3   0.500   0.609   0.500
    1ETH     H2    4   0.653   0.609   0.500
    2VSW     OW    5   1.500   0.500   0.500
    2VSW    HW1    6   1.596   0.500   0.500
    2VSW    HW2    7   1.476   0.592   0.500
    2VSW     MW    8   1.510   0.512   0.500
    3SOL     OW    9   2.000   1.500   1.500
    3SOL    HW1   10   2.100   1.500   1.500
    3SOL    HW2   11   1.967   1.594   1.500
   3.00000   3.00000   3.00000
";
        let pid = std::process::id();
        let top_p = std::env::temp_dir().join(format!("dynamol-hmr-test-{pid}.top"));
        let gro_p = std::env::temp_dir().join(format!("dynamol-hmr-test-{pid}.gro"));
        std::fs::write(&top_p, top_src).unwrap();
        std::fs::write(&gro_p, gro_src).unwrap();
        let model = dynamol_io::load(&gro_p, &top_p).unwrap();
        let _ = std::fs::remove_file(&top_p);
        let _ = std::fs::remove_file(&gro_p);

        let opts_ref = TopologyBuildOptions {
            constraint_mode: ConstraintMode::HBonds,
            hmr_factor: None,
        };
        let opts_hmr = TopologyBuildOptions {
            constraint_mode: ConstraintMode::AllBonds,
            hmr_factor: Some(3.0),
        };
        let ref_topo = build_full_topology_with_options(&model, None, &[], opts_ref).unwrap();
        let hmr_topo = build_full_topology_with_options(&model, None, &[], opts_hmr).unwrap();

        // Total Eth mass strictly conserved
        let m_eth_ref: f64 = ref_topo.masses[0..4].iter().sum();
        let m_eth_hmr: f64 = hmr_topo.masses[0..4].iter().sum();
        assert!((m_eth_ref - m_eth_hmr).abs() < 1e-12);
        // Eth H redistributed 3x; C reduced symmetrically
        assert!((hmr_topo.masses[2] - 3.024).abs() < 1e-12);
        assert!((hmr_topo.masses[0] - (12.011 - 2.016)).abs() < 1e-12);
        // Virtual site MW stays 0.0; SOL (SETTLE) stays 1.008; all-bonds removes Eth C-C harmonic bond
        assert_eq!(hmr_topo.masses[7], 0.0);
        assert!((hmr_topo.masses[9] - 1.008).abs() < 1e-12);
        assert!((hmr_topo.masses[10] - 1.008).abs() < 1e-12);
        // Pre-HMR H-bonds in all-bonds are still detected (Eth 1-2,1-3,2-4 + VSOL 1-2,1-3)
        assert_eq!(hmr_topo.constraints.len(), 5);
        assert!(hmr_topo.bonded.is_empty());
    }
}

