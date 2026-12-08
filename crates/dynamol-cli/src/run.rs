//! Unified `dynamol run` and `dynamol resume` CLI commands for full-force-field CPU f64 & CUDA GPU MD.

use dynamol_core::Modifier;
use dynamol_core::evaporation::{DynamicSystemState, EvaporationConfig, MoleculeInstance};
use dynamol_core::nonbonded::{AtomType, Pair as NbPair};
use dynamol_cpu::bonded::Potential as BondedPot;
#[cfg(feature = "cuda")]
use dynamol_cpu::engine::{
    EnergyBreakdown, EvalResult, RunSummary, StepRecord, dispersion_correction,
};
use dynamol_cpu::engine::{
    BondedKind, BondedTerm, DispCorr, FullTopology, PositionRestraint, RunConfig, run_md,
};
#[cfg(feature = "cuda")]
use dynamol_cpu::ensemble::{CRescale, KB, KJ_MOL_NM3_TO_BAR, RngState};
use dynamol_cpu::ensemble::{BarostatMode, Checkpoint};
use dynamol_cpu::film::{WallAtomParams, ZWallConfig};
#[cfg(feature = "cuda")]
use dynamol_cpu::lincs::{BondConstraint, LincsSystem};
#[cfg(not(feature = "cuda"))]
use dynamol_cpu::lincs::BondConstraint;
#[cfg(feature = "cuda")]
use dynamol_cpu::settle::{SettleConstraint, SettleSystem};
#[cfg(not(feature = "cuda"))]
use dynamol_cpu::settle::SettleConstraint;
use dynamol_cpu::spme::SpmeParams;
#[cfg(feature = "cuda")]
use dynamol_cpu::vsite::VSiteSystem;
use dynamol_cpu::vsite::{VSiteKind, VirtualSite};
#[cfg(feature = "cuda")]
use dynamol_cuda::m3::{AngleGpu, BondGpu, DihedralGpu};
#[cfg(feature = "cuda")]
use dynamol_cuda::resident::{
    HarmonicImproperGpu, LincsGpu, Pair14Gpu, PosResGpu, RbDihedralGpu, ResidentGpuEngine,
    SettleGpu, UbAngleGpu, VSiteGpu,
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

fn build_full_topology(
    model: &dynamol_io::Model,
    wall_type_name: Option<&str>,
    ref_positions: &[[f64; 3]],
) -> Result<FullTopology, String> {
    let n = model.gro.atoms.len();
    let mut type_index = BTreeMap::<String, usize>::new();
    let mut atom_types = Vec::<AtomType>::new();
    for (name, at) in &model.top.atom_types {
        let idx = atom_types.len();
        type_index.insert(name.clone(), idx);
        atom_types.push(AtomType {
            sigma: at.sigma,
            epsilon: at.epsilon,
        });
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
    let mut coul_14_scales = HashMap::<(usize, usize), f64>::new();
    let mut bonded = Vec::<BondedTerm>::new();
    let mut constraints = Vec::<BondConstraint>::new();
    let mut explicit_constraints = Vec::<BondConstraint>::new();
    let mut settles = Vec::<SettleConstraint>::new();
    let mut vsites = Vec::<VirtualSite>::new();
    let mut posres = Vec::<PositionRestraint>::new();
    let mut wall_params = Vec::with_capacity(n);

    let fudge_qq = model.top.defaults.fudge_qq;
    let mut offset = 0usize;

    for block in &model.top.blocks {
        let tmpl = &model.top.templates[&block.name];
        let norm = &model.normalized[&block.name];
        let n_m = tmpl.atoms.len();
        for _ in 0..block.count {
            for a in &tmpl.atoms {
                let tid = *type_index
                    .get(&a.atom_type)
                    .ok_or_else(|| format!("unknown atom type {}", a.atom_type))?;
                atom_type_ids.push(tid);
                masses.push(a.mass);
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

            // Bonded terms & H-bond constraints
            for term in &tmpl.terms {
                match (term.kind.as_str(), term.function) {
                    ("bonds", Some(1)) if term.atoms.len() == 2 && term.params.len() >= 2 => {
                        let i = offset + term.atoms[0] - 1;
                        let j = offset + term.atoms[1] - 1;
                        let key = if i < j { (i, j) } else { (j, i) };
                        if explicit_pairs.contains(&key) {
                            continue;
                        }
                        bonded.push(BondedTerm {
                            atoms: vec![i, j],
                            kind: BondedKind::Bond,
                            potential: BondedPot::Bond {
                                length_nm: term.params[0],
                                k: term.params[1],
                            },
                        });
                        // H-bond constraint candidate (mass < 1.5 amu, excluding SETTLE and vsite atoms)
                        if (tmpl.atoms[term.atoms[0] - 1].mass < 1.5
                            || tmpl.atoms[term.atoms[1] - 1].mass < 1.5)
                            && !mol_settle_atoms.contains(&i)
                            && !mol_settle_atoms.contains(&j)
                            && !mol_vsite_atoms.contains(&i)
                            && !mol_vsite_atoms.contains(&j)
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
        coul_14_scales,
        bonded,
        constraints,
        explicit_constraints,
        settles,
        vsites,
        posres,
        wall_params,
        comb_rule: model.top.defaults.comb_rule as u8,
    })
}

pub fn run_cli(is_resume: bool, args: &[String]) -> Result<(), String> {
    let mut gro: Option<PathBuf> = None;
    let mut ref_gro: Option<PathBuf> = None;
    let mut top: Option<PathBuf> = None;
    let mut cpt_in: Option<PathBuf> = None;
    let mut cpt_out: Option<PathBuf> = None;
    let mut dt_ps = 0.002_f64;
    let mut steps = 0_u64;
    let mut stride = 10_u64;
    let mut cutoff = 1.2_f64;
    let mut lj_mod = Modifier::PotentialShift;
    let mut use_force_switch = false;
    let mut lj_rswitch: Option<f64> = None;
    let mut disp_corr = DispCorr::None;
    let mut enable_spme = true;
    let mut spme_grid = [32usize, 32, 32];
    let mut ewald_rtol = 1e-5_f64;
    let mut coul_shift = true;
    let mut ewald_zfac = 1.0_f64;
    let mut enable_3dc = false;
    let mut enable_walls = false;
    let mut wall_density = 10.0_f64;
    let mut wall_r_linpot = 0.2_f64;
    let mut wall_type: Option<String> = None;
    let mut use_lincs = false;
    let mut temp_ref_k: Option<f64> = None;
    let mut tau_t_ps = 0.5_f64;
    let mut pressure_bar: Option<f64> = None;
    let mut baro_mode = BarostatMode::Isotropic;
    let mut barostat_scale_vel = true;
    let mut tau_p_ps = 2.0_f64;
    let mut compressibility = 4.5e-5_f64;
    let mut rng_seed = 42_u64;
    let mut print_forces = false;
    let mut traj_out: Option<PathBuf> = None;
    let mut traj_compressed = false;
    let mut gro_out: Option<PathBuf> = None;
    let mut top_out: Option<PathBuf> = None;
    let mut evap_z: Option<f64> = None;
    let mut evap_every = 5_u64;
    let mut evap_template = String::from("CF");
    let mut device = String::from("cpu");
    let mut gpu_fast = false;
    let mut nstlist = 10_usize;
    let mut nstcouple = 1_usize;
    let mut temp_end_k: Option<f64> = None;
    let mut minimize_steps = 0_u64;
    let mut minimize_step_nm = 0.001_f64;

    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        let next = |idx: usize| -> Result<&str, String> {
            args.get(idx + 1)
                .map(String::as_str)
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match flag {
            "--gro" => { gro = Some(PathBuf::from(next(i)?)); i += 2; }
            "--ref-gro" => { ref_gro = Some(PathBuf::from(next(i)?)); i += 2; }
            "--top" => { top = Some(PathBuf::from(next(i)?)); i += 2; }
            "--checkpoint-in" => { cpt_in = Some(PathBuf::from(next(i)?)); i += 2; }
            "--checkpoint-out" => { cpt_out = Some(PathBuf::from(next(i)?)); i += 2; }
            "--dt" => { dt_ps = next(i)?.parse().map_err(|_| "bad --dt")?; i += 2; }
            "--steps" => { steps = next(i)?.parse().map_err(|_| "bad --steps")?; i += 2; }
            "--stride" => { stride = next(i)?.parse().map_err(|_| "bad --stride")?; i += 2; }
            "--cutoff" => { cutoff = next(i)?.parse().map_err(|_| "bad --cutoff")?; i += 2; }
            "--lj-modifier" => {
                match next(i)?.to_ascii_lowercase().as_str() {
                    "plain" | "none" => {
                        use_force_switch = false;
                        lj_mod = Modifier::Plain;
                    }
                    "shift" | "potential-shift" => {
                        use_force_switch = false;
                        lj_mod = Modifier::PotentialShift;
                    }
                    "switch" | "force-switch" => {
                        use_force_switch = true;
                    }
                    other => return Err(format!("unknown --lj-modifier {other}")),
                };
                i += 2;
            }
            "--lj-rswitch" => {
                let sw: f64 = next(i)?.parse().map_err(|_| "bad --lj-rswitch")?;
                lj_rswitch = Some(sw);
                i += 2;
            }
            "--dispcorr" => {
                disp_corr = match next(i)?.to_ascii_lowercase().as_str() {
                    "no" | "none" => DispCorr::None,
                    "enerpres" => DispCorr::EnerPres,
                    other => return Err(format!("unknown --dispcorr {other} (expected none|enerpres)")),
                };
                i += 2;
            }
            "--no-spme" => { enable_spme = false; i += 1; }
            "--spme-grid" => {
                let parts: Vec<usize> = next(i)?
                    .split(',')
                    .map(|s| s.parse::<usize>().map_err(|_| "bad --spme-grid"))
                    .collect::<Result<_, _>>()?;
                if parts.len() != 3 {
                    return Err("--spme-grid requires Nx,Ny,Nz".into());
                }
                spme_grid = [parts[0], parts[1], parts[2]];
                i += 2;
            }
            "--ewald-rtol" => { ewald_rtol = next(i)?.parse().map_err(|_| "bad --ewald-rtol")?; i += 2; }
            "--no-coul-shift" => { coul_shift = false; i += 1; }
            "--ewald-zfac" => { ewald_zfac = next(i)?.parse().map_err(|_| "bad --ewald-zfac")?; i += 2; }
            "--3dc" => { enable_3dc = true; i += 1; }
            "--z-walls" => { enable_walls = true; i += 1; }
            "--wall-density" => { wall_density = next(i)?.parse().map_err(|_| "bad --wall-density")?; i += 2; }
            "--wall-r-linpot" => { wall_r_linpot = next(i)?.parse().map_err(|_| "bad --wall-r-linpot")?; i += 2; }
            "--wall-type" => { wall_type = Some(next(i)?.to_string()); i += 2; }
            "--lincs" => { use_lincs = true; i += 1; }
            "--temp" => { temp_ref_k = Some(next(i)?.parse().map_err(|_| "bad --temp")?); i += 2; }
            "--tau-t" => { tau_t_ps = next(i)?.parse().map_err(|_| "bad --tau-t")?; i += 2; }
            "--pressure" => { pressure_bar = Some(next(i)?.parse().map_err(|_| "bad --pressure")?); i += 2; }
            "--semiisotropic" => { baro_mode = BarostatMode::SemiIsotropicXyOnly; i += 1; }
            "--semiisotropic-z" => { baro_mode = BarostatMode::SemiIsotropicZOnly; i += 1; }
            "--anisotropic" => { baro_mode = BarostatMode::Anisotropic; i += 1; }
            "--barostat-scale-vel" => { barostat_scale_vel = true; i += 1; }
            "--no-barostat-scale-vel" => { barostat_scale_vel = false; i += 1; }
            "--tau-p" => { tau_p_ps = next(i)?.parse().map_err(|_| "bad --tau-p")?; i += 2; }
            "--compressibility" => { compressibility = next(i)?.parse().map_err(|_| "bad --compressibility")?; i += 2; }
            "--seed" => { rng_seed = next(i)?.parse().map_err(|_| "bad --seed")?; i += 2; }
            "--print-forces" => { print_forces = true; i += 1; }
            "--traj-out" => { traj_out = Some(PathBuf::from(next(i)?)); i += 2; }
            "--traj-compressed" => { traj_compressed = true; i += 1; }
            "--gro-out" => { gro_out = Some(PathBuf::from(next(i)?)); i += 2; }
            "--top-out" => { top_out = Some(PathBuf::from(next(i)?)); i += 2; }
            "--evap-z" => { evap_z = Some(next(i)?.parse().map_err(|_| "bad --evap-z")?); i += 2; }
            "--evap-every" => { evap_every = next(i)?.parse().map_err(|_| "bad --evap-every")?; i += 2; }
            "--evap-template" => { evap_template = next(i)?.to_string(); i += 2; }
            "--device" => { device = next(i)?.to_ascii_lowercase(); i += 2; }
            "--fast" => { gpu_fast = true; i += 1; }
            "--deterministic" => { gpu_fast = false; i += 1; }
            "--nstlist" => { nstlist = next(i)?.parse().map_err(|_| "bad --nstlist")?; i += 2; }
            "--nstcouple" => { nstcouple = next(i)?.parse().map_err(|_| "bad --nstcouple")?; i += 2; }
            "--temp-end" => { temp_end_k = Some(next(i)?.parse().map_err(|_| "bad --temp-end")?); i += 2; }
            "--minimize-steps" => { minimize_steps = next(i)?.parse().map_err(|_| "bad --minimize-steps")?; i += 2; }
            "--minimize-step-nm" => { minimize_step_nm = next(i)?.parse().map_err(|_| "bad --minimize-step-nm")?; i += 2; }
            other => return Err(format!("unknown flag {other}")),
        }
    }

    if use_force_switch {
        lj_mod = Modifier::ForceSwitch {
            start: lj_rswitch.unwrap_or(cutoff * 0.8),
        };
    }
    if baro_mode == BarostatMode::Anisotropic && (enable_3dc || enable_walls) {
        return Err(
            "--anisotropic barostat is incompatible with --3dc or --z-walls (use --semiisotropic instead)"
                .into(),
        );
    }

    let gro_path = gro.ok_or("missing --gro <frame.gro>")?;
    let top_path = top.ok_or("missing --top <system.top>")?;
    let resume_cpt = if is_resume {
        let p = cpt_in.as_deref().ok_or("dynamol resume requires --checkpoint-in <file.cpt>")?;
        Some(Checkpoint::load_verified(p)?)
    } else if let Some(ref p) = cpt_in {
        Some(Checkpoint::load_verified(p)?)
    } else {
        None
    };

    let model = dynamol_io::load(&gro_path, &top_path)?;
    let positions: Vec<[f64; 3]> = model.gro.atoms.iter().map(|a| a.position).collect();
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
    let topo = build_full_topology(&model, wall_type.as_deref(), &ref_positions)?;
    let velocities: Vec<[f64; 3]> = model
        .gro
        .atoms
        .iter()
        .map(|a| a.velocity.unwrap_or([0.0; 3]))
        .collect();

    let cfg = RunConfig {
        dt_ps,
        steps,
        stride,
        lj_cutoff_nm: cutoff,
        lj_modifier: lj_mod,
        disp_corr,
        spme: if enable_spme {
            Some(SpmeParams {
                cutoff,
                ewald_rtol,
                grid: spme_grid,
                order: 4,
                shift: coul_shift,
            })
        } else {
            None
        },
        ewald_zfac,
        enable_3dc,
        z_walls: if enable_walls {
            Some(ZWallConfig {
                enable_bottom: true,
                enable_top: true,
                density_nm3: wall_density,
                cutoff_nm: f64::INFINITY,
                r_linpot_nm: wall_r_linpot,
            })
        } else {
            None
        },
        use_lincs,
        lincs_order: 4,
        lincs_iter: 1,
        temp_ref_k,
        tau_t_ps,
        pressure_bar,
        barostat_mode: baro_mode,
        barostat_scale_vel,
        tau_p_ps,
        compressibility_bar_inv: compressibility,
        rng_seed,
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
    let evap_cfg_opt = evap_z.map(|z_abs| EvaporationConfig {
        z_absorb_nm: z_abs,
        evaporable_templates: HashSet::from([evap_template]),
        max_removals_per_step: None,
        max_mol_charge_residual_e: 1e-4,
    });

    let t0 = Instant::now();
    let (summary, gpu_stats, traj_streamed): (dynamol_cpu::engine::RunSummary, GpuRunStats, bool) = match device.as_str() {
        "cpu" => {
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
    if print_forces {
        out["initial_forces_kj_mol_nm"] = json!(summary.initial_eval.forces);
    }
    println!("{}", serde_json::to_string_pretty(&out).unwrap());
    Ok(())
}

#[cfg(feature = "cuda")]
fn build_resident_gpu_engine(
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
    for p in &topo.lj_pairs {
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
        pairs_14.push(Pair14Gpu {
            i: a as i32,
            j: b as i32,
            sigma: p.parameters.sigma,
            epsilon: p.parameters.epsilon,
            fudge_qq,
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

    let remove_com_mode: u8 = if cfg.temp_ref_k.is_some() && topo.posres.is_empty() {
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
) -> Result<(RunSummary, GpuRunStats), String> {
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

    let com_mode: u8 = if cfg.temp_ref_k.is_some() && topo.posres.is_empty() {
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
            eng.minimize_step(minimize_step_nm, minimize_step_nm)?;
        }
        let (p_m, v_m, c_m) = eng.get_state()?;
        positions = p_m;
        velocities = v_m;
        cell = c_m;
    }
    let (e0, vram0) = eng.eval_and_step(false, cfg.dt_ps, 1.0, 1.0, 1.0)?;
    peak_vram = peak_vram.max(vram0);

    let initial_forces = if read_initial_forces {
        eng.get_forces()?
    } else {
        Vec::new()
    };

    let vol0 = cell.diagonal[0] * cell.diagonal[1] * cell.diagonal[2];
    let (u_dc0, vir_dc0) = dispersion_correction(
        active_topo.masses.len(),
        vol0,
        avg_c6,
        cfg.lj_cutoff_nm,
        cfg.lj_modifier,
        cfg.disp_corr,
    );
    let mut vir0 = e0.virial;
    vir0[0][0] += vir_dc0;
    vir0[1][1] += vir_dc0;
    vir0[2][2] += vir_dc0;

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
    let sampled_frames = Vec::new();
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
                       c: dynamol_core::Cell| {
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
        });
    };

    push_record(
        &mut trajectory,
        step_offset,
        time_ps,
        e0.total_potential() + u_dc0,
        ke0,
        ke0_diag,
        vir0,
        dof,
        cell,
    );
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

    let burst_stride = if fast_mode { nstcouple.max(1) as u64 } else { 1 };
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

        let step_res = if chunk > 1 {
            eng.run_burst(chunk as usize, cfg.dt_ps, 1.0, 1.0, 1.0)
        } else {
            eng.eval_and_step(true, cfg.dt_ps, 1.0, 1.0, 1.0)
        };
        let (es, vram_s) = match step_res {
            Ok(v) => v,
            Err(e) => {
                loop_err = Some(e);
                break;
            }
        };
        peak_vram = peak_vram.max(vram_s);
        let vol_prev = cell.diagonal[0] * cell.diagonal[1] * cell.diagonal[2];
        let (u_dc_s, vir_dc_s) = dispersion_correction(
            active_topo.masses.len(),
            vol_prev,
            avg_c6,
            cfg.lj_cutoff_nm,
            cfg.lj_modifier,
            cfg.disp_corr,
        );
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
                es.total_potential() + u_dc_s,
                ke_logged,
                ke_diag_logged,
                cur_virial,
                dof,
                cell,
            );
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
        let cpt = Checkpoint {
            schema_version: 1,
            step: final_step,
            time_ps,
            cell: final_cell,
            positions: final_positions.clone(),
            velocities: final_velocities.clone(),
            rng,
            bath_energy_kj,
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
