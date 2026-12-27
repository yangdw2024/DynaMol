#![allow(clippy::too_many_arguments)]
use super::*;

#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct GpuRunStats {
    pub(crate) peak_vram_bytes: u64,
    pub(crate) nb_total_rebuilds: u64,
    pub(crate) nb_disp_rebuilds: u64,
    pub(crate) evap_probes: u64,
    pub(crate) evap_d2h_skipped: u64,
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
    pub top_defines: Vec<String>,
    pub include_dirs: Vec<PathBuf>,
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
            top_defines: Vec::new(),
            include_dirs: Vec::new(),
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
            MdpBarostatMode::AnisotropicXy => BarostatMode::AnisotropicXy,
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
    for d in &mdp.defines {
        if !p.top_defines.contains(d) {
            p.top_defines.push(d.clone());
        }
    }
}

