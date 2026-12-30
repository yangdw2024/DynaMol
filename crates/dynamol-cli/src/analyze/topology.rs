use super::fvr::{bondi_radius_nm, ordered_pair_key};
use std::fs;
use dynamol_transport::{MolSpan, TransportTopology};
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

pub(crate) struct FrameTopology {
    pub(crate) atom_templates: Vec<String>,
    pub(crate) atom_mol_id: Vec<usize>,
    pub(crate) atom_is_heavy: Vec<bool>,
    pub(crate) atom_is_selected: Vec<bool>,
    pub(crate) atom_charges: Vec<f64>,
    pub(crate) atom_vdw_radii: Vec<f64>,
    pub(crate) mol_spans: Vec<MolSpan>,
    pub(crate) orient_spans: Vec<usize>,
    pub(crate) sel_counts_by_tmpl: BTreeMap<String, usize>,
    pub(crate) heavy_counts_by_tmpl: BTreeMap<String, usize>,
    pub(crate) mol_counts_by_tmpl: BTreeMap<String, usize>,
    pub(crate) total_sel_atoms: usize,
    pub(crate) used_fallback_heavy_sel: bool,
    pub(crate) tmpl_names: Vec<String>,
    pub(crate) atom_tmpl_id: Vec<usize>,
    pub(crate) mol_tmpl_id: Vec<usize>,
    pub(crate) atom_type_id: Vec<usize>,
    pub(crate) n_tmpls: usize,
    pub(crate) n_types: usize,
    pub(crate) pair_c6: Vec<f64>,
    pub(crate) pair_c12: Vec<f64>,
    pub(crate) pair_keys: Vec<String>,
}

impl FrameTopology {
    pub(crate) fn to_transport_topology(&self) -> TransportTopology {
        TransportTopology {
            atom_mol_id: self.atom_mol_id.clone(),
            atom_is_heavy: self.atom_is_heavy.clone(),
            atom_charges: self.atom_charges.clone(),
            mol_spans: self.mol_spans.clone(),
            tmpl_names: self.tmpl_names.clone(),
            atom_tmpl_id: self.atom_tmpl_id.clone(),
            mol_tmpl_id: self.mol_tmpl_id.clone(),
            n_tmpls: self.n_tmpls,
        }
    }

    pub(crate) fn from_blocks(
        top: &dynamol_io::top::Topology,
        blocks: &[(String, usize)],
        sel_type_set: &BTreeSet<String>,
        sel_res_set: &BTreeSet<String>,
    ) -> Self {
        let mut atom_templates = Vec::<String>::new();
        let mut atom_mol_id = Vec::<usize>::new();
        let mut atom_is_heavy = Vec::<bool>::new();
        let mut atom_is_selected = Vec::<bool>::new();
        let mut atom_charges = Vec::<f64>::new();
        let mut atom_vdw_radii = Vec::<f64>::new();
        let mut mol_spans = Vec::<MolSpan>::new();
        let mut orient_spans = Vec::<usize>::new();
        let mut sel_counts_by_tmpl: BTreeMap<String, usize> = BTreeMap::new();
        let mut heavy_counts_by_tmpl: BTreeMap<String, usize> = BTreeMap::new();
        let mut mol_counts_by_tmpl: BTreeMap<String, usize> = BTreeMap::new();
        let mut total_sel_atoms = 0usize;
        let mut used_fallback_heavy_sel = false;

        let mut tmpl_set = BTreeSet::<String>::new();
        for (bname, bcount) in blocks {
            if *bcount > 0 && top.templates.contains_key(bname) {
                tmpl_set.insert(bname.clone());
            }
        }
        let tmpl_names: Vec<String> = tmpl_set.into_iter().collect();
        let tmpl_to_id: BTreeMap<&str, usize> = tmpl_names
            .iter()
            .enumerate()
            .map(|(i, s)| (s.as_str(), i))
            .collect();
        let n_tmpls = tmpl_names.len();
        let mut pair_keys = vec![String::new(); n_tmpls * n_tmpls];
        for i in 0..n_tmpls {
            for j in i..n_tmpls {
                pair_keys[i * n_tmpls + j] = ordered_pair_key(&tmpl_names[i], &tmpl_names[j]);
            }
        }

        let mut type_names: Vec<String> = top.atom_types.keys().cloned().collect();
        type_names.sort();
        let mut type_to_id: BTreeMap<String, usize> = type_names
            .iter()
            .enumerate()
            .map(|(i, s)| (s.clone(), i))
            .collect();
        let dummy_type_id = type_names.len();
        let n_types = type_names.len() + 1;
        let comb_rule = top.defaults.comb_rule as u8;
        let mut pair_c6 = vec![0.0f64; n_types * n_types];
        let mut pair_c12 = vec![0.0f64; n_types * n_types];
        for (i, ni) in type_names.iter().enumerate() {
            let ai = &top.atom_types[ni];
            for (j, nj) in type_names.iter().enumerate() {
                let aj = &top.atom_types[nj];
                let (c6, c12) = if comb_rule == 1 {
                    ((ai.c6 * aj.c6).sqrt(), (ai.c12 * aj.c12).sqrt())
                } else {
                    let sig = if comb_rule == 3 {
                        (ai.sigma * aj.sigma).sqrt()
                    } else {
                        0.5 * (ai.sigma + aj.sigma)
                    };
                    let eps = (ai.epsilon * aj.epsilon).sqrt();
                    if sig > 0.0 && eps > 0.0 {
                        let s6 = sig.powi(6);
                        let c6v = 4.0 * eps * s6;
                        (c6v, c6v * s6)
                    } else {
                        (0.0, 0.0)
                    }
                };
                pair_c6[i * n_types + j] = c6;
                pair_c12[i * n_types + j] = c12;
            }
        }
        for nb in &top.nonbond_params {
            if let (Some(&ti), Some(&tj)) =
                (type_to_id.get(&nb.types[0]), type_to_id.get(&nb.types[1]))
            {
                pair_c6[ti * n_types + tj] = nb.c6;
                pair_c12[ti * n_types + tj] = nb.c12;
                pair_c6[tj * n_types + ti] = nb.c6;
                pair_c12[tj * n_types + ti] = nb.c12;
            }
        }

        let mut atom_tmpl_id = Vec::<usize>::new();
        let mut mol_tmpl_id = Vec::<usize>::new();
        let mut atom_type_id = Vec::<usize>::new();

        let mut off = 0usize;
        let mut mol_idx = 0usize;
        for (bname, bcount) in blocks {
            if *bcount == 0 {
                continue;
            }
            let Some(tmpl) = top.templates.get(bname) else {
                continue;
            };
            let tid = tmpl_to_id[bname.as_str()];
            let n_m = tmpl.atoms.len();
            let masses: Vec<f64> = tmpl.atoms.iter().map(|a| a.mass).collect();
            let total_mass: f64 = masses.iter().sum();
            let heavy_offsets: Vec<usize> = tmpl
                .atoms
                .iter()
                .enumerate()
                .filter_map(|(idx, a)| (a.mass > 2.0).then_some(idx))
                .collect();
            for _ in 0..*bcount {
                for a in &tmpl.atoms {
                    let is_h = a.mass > 2.0;
                    let type_ok = sel_type_set.contains(&a.atom_type.to_ascii_lowercase());
                    let res_ok = sel_res_set.is_empty()
                        || sel_res_set.contains(&a.residue.to_ascii_lowercase());
                    let is_sel = type_ok && res_ok;
                    let (sig, _eps) = top
                        .atom_types
                        .get(&a.atom_type)
                        .map_or((0.0, 0.0), |at| (at.sigma, at.epsilon));
                    let at_id = *type_to_id.entry(a.atom_type.clone()).or_insert(dummy_type_id);
                    atom_templates.push(bname.clone());
                    atom_tmpl_id.push(tid);
                    atom_type_id.push(at_id);
                    atom_mol_id.push(mol_idx);
                    atom_is_heavy.push(is_h);
                    atom_is_selected.push(is_sel);
                    atom_charges.push(a.charge);
                    atom_vdw_radii.push(bondi_radius_nm(a.mass, sig));
                    if is_h {
                        *heavy_counts_by_tmpl.entry(bname.clone()).or_insert(0) += 1;
                    }
                    if is_sel {
                        *sel_counts_by_tmpl.entry(bname.clone()).or_insert(0) += 1;
                        total_sel_atoms += 1;
                    }
                }
                if heavy_offsets.len() >= 10 {
                    orient_spans.push(mol_idx);
                }
                mol_spans.push(MolSpan {
                    template: bname.clone(),
                    start: off,
                    len: n_m,
                    masses: masses.clone(),
                    total_mass,
                    heavy_offsets: heavy_offsets.clone(),
                });
                mol_tmpl_id.push(tid);
                *mol_counts_by_tmpl.entry(bname.clone()).or_insert(0) += 1;
                off += n_m;
                mol_idx += 1;
            }
        }
        if total_sel_atoms == 0 && !atom_is_heavy.is_empty() {
            used_fallback_heavy_sel = true;
            for idx in 0..atom_is_heavy.len() {
                if atom_is_heavy[idx] {
                    atom_is_selected[idx] = true;
                    *sel_counts_by_tmpl
                        .entry(atom_templates[idx].clone())
                        .or_insert(0) += 1;
                    total_sel_atoms += 1;
                }
            }
        }
        Self {
            atom_templates,
            atom_mol_id,
            atom_is_heavy,
            atom_is_selected,
            atom_charges,
            atom_vdw_radii,
            mol_spans,
            orient_spans,
            sel_counts_by_tmpl,
            heavy_counts_by_tmpl,
            mol_counts_by_tmpl,
            total_sel_atoms,
            used_fallback_heavy_sel,
            tmpl_names,
            atom_tmpl_id,
            mol_tmpl_id,
            atom_type_id,
            n_tmpls,
            n_types,
            pair_c6,
            pair_c12,
            pair_keys,
        }
    }
}

type TopoSidecar = (
    BTreeMap<u64, Vec<(String, usize)>>,
    BTreeMap<u64, Vec<u64>>,
);

pub(crate) fn load_topo_sidecar(traj_path: &std::path::Path) -> TopoSidecar {
    let sidecar = PathBuf::from(format!("{}.topo.json", traj_path.display()));
    let Ok(txt) = fs::read_to_string(&sidecar) else {
        return (BTreeMap::new(), BTreeMap::new());
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&txt) else {
        return (BTreeMap::new(), BTreeMap::new());
    };
    let mut out = BTreeMap::new();
    let mut mol_ids = BTreeMap::new();
    if let Some(obj) = val.get("versions").and_then(|v| v.as_object()) {
        for (k, arr) in obj {
            let Ok(ver) = k.parse::<u64>() else { continue };
            let Some(items) = arr.as_array() else { continue };
            let mut blocks = Vec::new();
            for item in items {
                if let Some(pair) = item.as_array()
                    && pair.len() == 2
                    && let (Some(name), Some(cnt)) = (pair[0].as_str(), pair[1].as_u64())
                {
                    blocks.push((name.to_string(), cnt as usize));
                }
            }
            if !blocks.is_empty() {
                out.insert(ver, blocks);
            }
        }
    }
    if let Some(obj) = val.get("surviving_mol_ids").and_then(|v| v.as_object()) {
        for (k, arr) in obj {
            let Ok(ver) = k.parse::<u64>() else { continue };
            let Some(items) = arr.as_array() else { continue };
            let ids: Vec<u64> = items.iter().filter_map(|v| v.as_u64()).collect();
            if !ids.is_empty() {
                mol_ids.insert(ver, ids);
            }
        }
    }
    (out, mol_ids)
}

pub(crate) fn infer_evaporated_blocks(
    top: &dynamol_io::top::Topology,
    base_blocks: &[(String, usize)],
    target_atoms: usize,
) -> Option<Vec<(String, usize)>> {
    let base_atoms: usize = base_blocks
        .iter()
        .map(|(name, cnt)| top.templates.get(name).map_or(0, |t| t.atoms.len()) * (*cnt))
        .sum();
    if target_atoms == base_atoms {
        return Some(base_blocks.to_vec());
    }
    if target_atoms > base_atoms {
        return None;
    }
    let missing = base_atoms - target_atoms;
    // Scan in reverse so trailing solvent blocks match first when no sidecar is present.
    for idx in (0..base_blocks.len()).rev() {
        let (ref name, cnt) = base_blocks[idx];
        let nat = top.templates.get(name).map_or(0, |t| t.atoms.len());
        if nat > 0 && missing.is_multiple_of(nat) {
            let removed = missing / nat;
            if removed <= cnt {
                let mut inferred = base_blocks.to_vec();
                inferred[idx].1 -= removed;
                return Some(inferred);
            }
        }
    }
    None
}
