//! Unified `dynamol run` and `dynamol resume` CLI commands for full-force-field CPU f64 MD.

use dynamol_core::Modifier;
use dynamol_core::evaporation::{DynamicSystemState, EvaporationConfig, MoleculeInstance};
use dynamol_core::nonbonded::{AtomType, Pair as NbPair};
use dynamol_cpu::bonded::Potential as BondedPot;
use dynamol_cpu::engine::{BondedKind, BondedTerm, FullTopology, RunConfig, run_md};
use dynamol_cpu::ensemble::{BarostatMode, Checkpoint};
use dynamol_cpu::film::{WallAtomParams, ZWallConfig};
use dynamol_cpu::lincs::BondConstraint;
use dynamol_cpu::spme::SpmeParams;
use dynamol_io::traj::{TrajFrame, TrajWriter};
use serde_json::json;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};

fn build_full_topology(
    model: &dynamol_io::Model,
    wall_type_name: Option<&str>,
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
                coul_14_scales.insert((a, b), fudge_qq);
                if excl_set.insert((a, b)) {
                    exclusions[a].push(b);
                    exclusions[b].push(a);
                }
            }
            for row in &mut exclusions[offset..(offset + n_m)] {
                row.sort_unstable();
                row.dedup();
            }
            // Bonded terms & H-bond constraints
            for term in &tmpl.terms {
                match (term.kind.as_str(), term.function) {
                    ("bonds", Some(1)) if term.atoms.len() == 2 && term.params.len() >= 2 => {
                        let i = offset + term.atoms[0] - 1;
                        let j = offset + term.atoms[1] - 1;
                        bonded.push(BondedTerm {
                            atoms: vec![i, j],
                            kind: BondedKind::Bond,
                            potential: BondedPot::Bond {
                                length_nm: term.params[0],
                                k: term.params[1],
                            },
                        });
                        // H-bond constraint candidate (mass < 1.5 amu)
                        if tmpl.atoms[term.atoms[0] - 1].mass < 1.5
                            || tmpl.atoms[term.atoms[1] - 1].mass < 1.5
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
                    ("dihedrals", Some(9)) if term.atoms.len() == 4 && term.params.len() >= 3 => {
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
        wall_params,
    })
}

pub fn run_cli(is_resume: bool, args: &[String]) -> Result<(), String> {
    let mut gro: Option<PathBuf> = None;
    let mut top: Option<PathBuf> = None;
    let mut cpt_in: Option<PathBuf> = None;
    let mut cpt_out: Option<PathBuf> = None;
    let mut dt_ps = 0.002_f64;
    let mut steps = 0_u64;
    let mut stride = 10_u64;
    let mut cutoff = 1.2_f64;
    let mut lj_mod = Modifier::PotentialShift;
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
    let mut tau_p_ps = 2.0_f64;
    let mut compressibility = 4.5e-5_f64;
    let mut rng_seed = 42_u64;
    let mut print_forces = false;
    let mut traj_out: Option<PathBuf> = None;
    let mut evap_z: Option<f64> = None;
    let mut evap_every = 5_u64;
    let mut evap_template = String::from("CF");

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
            "--top" => { top = Some(PathBuf::from(next(i)?)); i += 2; }
            "--checkpoint-in" => { cpt_in = Some(PathBuf::from(next(i)?)); i += 2; }
            "--checkpoint-out" => { cpt_out = Some(PathBuf::from(next(i)?)); i += 2; }
            "--dt" => { dt_ps = next(i)?.parse().map_err(|_| "bad --dt")?; i += 2; }
            "--steps" => { steps = next(i)?.parse().map_err(|_| "bad --steps")?; i += 2; }
            "--stride" => { stride = next(i)?.parse().map_err(|_| "bad --stride")?; i += 2; }
            "--cutoff" => { cutoff = next(i)?.parse().map_err(|_| "bad --cutoff")?; i += 2; }
            "--lj-modifier" => {
                lj_mod = match next(i)? {
                    "plain" => Modifier::Plain,
                    "shift" => Modifier::PotentialShift,
                    other => return Err(format!("unknown --lj-modifier {other}")),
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
            "--tau-p" => { tau_p_ps = next(i)?.parse().map_err(|_| "bad --tau-p")?; i += 2; }
            "--compressibility" => { compressibility = next(i)?.parse().map_err(|_| "bad --compressibility")?; i += 2; }
            "--seed" => { rng_seed = next(i)?.parse().map_err(|_| "bad --seed")?; i += 2; }
            "--print-forces" => { print_forces = true; i += 1; }
            "--traj-out" => { traj_out = Some(PathBuf::from(next(i)?)); i += 2; }
            "--evap-z" => { evap_z = Some(next(i)?.parse().map_err(|_| "bad --evap-z")?); i += 2; }
            "--evap-every" => { evap_every = next(i)?.parse().map_err(|_| "bad --evap-every")?; i += 2; }
            "--evap-template" => { evap_template = next(i)?.to_string(); i += 2; }
            other => return Err(format!("unknown flag {other}")),
        }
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
    let topo = build_full_topology(&model, wall_type.as_deref())?;
    let positions: Vec<[f64; 3]> = model.gro.atoms.iter().map(|a| a.position).collect();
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

    let summary = match (&mut dyn_state_opt, &evap_cfg_opt) {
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

    if let Some(ref tpath) = traj_out {
        let mut tw = TrajWriter::create(tpath)?;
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
            "coul_direct": e.coul_direct,
            "coul_recip": e.coul_recip,
            "coul_self": e.coul_self,
            "coul_excl": e.coul_excl,
            "coul_14": e.coul_14,
            "slab_3dc": e.slab_3dc,
            "z_walls": e.z_walls,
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
            "box_diag": t.box_diag,
        })).collect::<Vec<_>>(),
    });
    if print_forces {
        out["initial_forces_kj_mol_nm"] = json!(summary.initial_eval.forces);
    }
    println!("{}", serde_json::to_string_pretty(&out).unwrap());
    Ok(())
}
