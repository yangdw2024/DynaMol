//! Molecular exclusions and resolved LJ-14 parameters, shared as input data only.
use crate::top::{Source, Topology};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PairOrigin {
    Explicit,
    Generated,
}

#[derive(Debug, Serialize)]
pub struct Pair {
    /// Zero-based local indices in original input order.
    pub atoms: [usize; 2],
    pub sigma_nm: f64,
    pub epsilon_kj_mol: f64,
    pub c6_kj_mol_nm6: f64,
    pub c12_kj_mol_nm12: f64,
    pub origin: PairOrigin,
    pub source: Source,
}

#[derive(Debug, Serialize)]
pub struct Molecule {
    /// Sorted zero-based local exclusions per atom, including self.
    pub exclusions: Vec<Vec<usize>>,
    /// Original pair ordering and repeated rows are retained.
    pub pairs: Vec<Pair>,
}

impl Molecule {
    pub fn excluded_pair_count(&self) -> usize {
        self.exclusions
            .iter()
            .enumerate()
            .map(|(i, row)| row.len() - row.partition_point(|&j| j <= i))
            .sum()
    }
}

pub fn resolve(top: &Topology) -> Result<BTreeMap<String, Molecule>, String> {
    let mut output = BTreeMap::new();
    for (name, template) in &top.templates {
        let n = template.atoms.len();
        let mut graph = vec![BTreeSet::new(); n];
        let mut explicit = vec![BTreeSet::new(); n];
        let mut pairs = Vec::new();
        for term in &template.terms {
            match term.kind.as_str() {
                "bonds" | "constraints" => {
                    let (i, j) = (term.atoms[0] - 1, term.atoms[1] - 1);
                    graph[i].insert(j);
                    graph[j].insert(i);
                }
                "settles" => {
                    let ow = term.atoms[0] - 1;
                    let hw1 = ow + 1;
                    let hw2 = ow + 2;
                    graph[ow].insert(hw1);
                    graph[hw1].insert(ow);
                    graph[ow].insert(hw2);
                    graph[hw2].insert(ow);
                    graph[hw1].insert(hw2);
                    graph[hw2].insert(hw1);
                }
                "exclusions" => {
                    let i = term.atoms[0] - 1;
                    for &local in &term.atoms[1..] {
                        let j = local - 1;
                        explicit[i].insert(j);
                        explicit[j].insert(i);
                    }
                }
                "pairs" => {
                    let atoms = [term.atoms[0] - 1, term.atoms[1] - 1];
                    let ta_name = &template.atoms[atoms[0]].atom_type;
                    let tb_name = &template.atoms[atoms[1]].atom_type;
                    let (sigma, epsilon, c6, c12, origin) = if term.params.is_empty() {
                        if let Some(pt) = top.pair_types.iter().rev().find(|pt| {
                            pt.function == term.function.unwrap_or(1)
                                && ((pt.types[0] == *ta_name && pt.types[1] == *tb_name)
                                    || (pt.types[0] == *tb_name && pt.types[1] == *ta_name))
                        }) {
                            (pt.sigma, pt.epsilon, pt.c6, pt.c12, PairOrigin::Generated)
                        } else if let Some(nb) = top.nonbond_params.iter().rev().find(|nb| {
                            nb.function == 1
                                && ((nb.types[0] == *ta_name && nb.types[1] == *tb_name)
                                    || (nb.types[0] == *tb_name && nb.types[1] == *ta_name))
                        }) {
                            if !top.defaults.gen_pairs {
                                return Err(format!(
                                    "{}:{}: unresolved [ pairs ] ({ta_name}, {tb_name}) with gen-pairs=no",
                                    term.source.file, term.source.line
                                ));
                            }
                            if top.defaults.comb_rule == 1 {
                                let c6_val = nb.c6 * top.defaults.fudge_lj;
                                let c12_val = nb.c12 * top.defaults.fudge_lj;
                                let (sig, eps, _, _) =
                                    crate::top::lj_from_raw(1, c6_val, c12_val);
                                (sig, eps, c6_val, c12_val, PairOrigin::Generated)
                            } else {
                                let sig = nb.sigma;
                                let eps = nb.epsilon * top.defaults.fudge_lj;
                                let c6_val = 4.0 * eps * sig.powi(6);
                                let c12_val = 4.0 * eps * sig.powi(12);
                                (sig, eps, c6_val, c12_val, PairOrigin::Generated)
                            }
                        } else {
                            if !top.defaults.gen_pairs {
                                return Err(format!(
                                    "{}:{}: unresolved [ pairs ] ({ta_name}, {tb_name}) with gen-pairs=no",
                                    term.source.file, term.source.line
                                ));
                            }
                            let a = &top.atom_types[ta_name];
                            let b = &top.atom_types[tb_name];
                            if top.defaults.comb_rule == 1 {
                                let c6_val = (a.c6 * b.c6).sqrt() * top.defaults.fudge_lj;
                                let c12_val = (a.c12 * b.c12).sqrt() * top.defaults.fudge_lj;
                                let (sig, eps, _, _) =
                                    crate::top::lj_from_raw(1, c6_val, c12_val);
                                (sig, eps, c6_val, c12_val, PairOrigin::Generated)
                            } else {
                                let sig = if top.defaults.comb_rule == 3 {
                                    (a.sigma * b.sigma).sqrt()
                                } else {
                                    a.sigma / 2.0 + b.sigma / 2.0
                                };
                                let eps = (a.epsilon.sqrt() * b.epsilon.sqrt())
                                    * top.defaults.fudge_lj;
                                let c6_val = 4.0 * eps * sig.powi(6);
                                let c12_val = 4.0 * eps * sig.powi(12);
                                (sig, eps, c6_val, c12_val, PairOrigin::Generated)
                            }
                        }
                    } else {
                        let (sig, eps, c6_val, c12_val) = crate::top::lj_from_raw(
                            top.defaults.comb_rule,
                            term.params[0],
                            term.params[1],
                        );
                        (sig, eps, c6_val, c12_val, PairOrigin::Explicit)
                    };
                    if ![sigma, epsilon, c6, c12].iter().all(|v| v.is_finite())
                        || (top.defaults.comb_rule != 1
                            && sigma > 0.0
                            && epsilon > 0.0
                            && (c6 == 0.0 || c12 == 0.0))
                    {
                        return Err(format!(
                            "{}:{}: unrepresentable LJ-14 coefficients for {name} atoms {} {}",
                            term.source.file, term.source.line, term.atoms[0], term.atoms[1]
                        ));
                    }
                    pairs.push(Pair {
                        atoms,
                        sigma_nm: sigma,
                        epsilon_kj_mol: epsilon,
                        c6_kj_mol_nm6: c6,
                        c12_kj_mol_nm12: c12,
                        origin,
                        source: term.source.clone(),
                    });
                }
                _ => (),
            }
        }
        let mut exclusions = Vec::with_capacity(n);
        for (atom, extra) in explicit.iter().enumerate() {
            let mut seen = BTreeSet::from([atom]);
            let mut frontier = vec![atom];
            for _ in 0..template.nrexcl {
                let mut next = Vec::new();
                for &i in &frontier {
                    for &j in &graph[i] {
                        if seen.insert(j) {
                            next.push(j);
                        }
                    }
                }
                if next.is_empty() {
                    break;
                }
                frontier = next;
            }
            seen.extend(extra);
            exclusions.push(seen.into_iter().collect());
        }
        output.insert(name.clone(), Molecule { exclusions, pairs });
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::top;
    fn topology(nrexcl: usize) -> Topology {
        let source = Source {
            file: "test.top".into(),
            line: 1,
        };
        let atoms = (1..=5)
            .map(|nr| top::Atom {
                nr,
                atom_type: "X".into(),
                resnr: 1,
                residue: "M".into(),
                name: format!("A{nr}"),
                cgnr: 1,
                charge: 0.0,
                mass: 12.0,
                source: source.clone(),
            })
            .collect();
        let terms = vec![
            ("bonds", vec![1, 2], vec![0.3, 1.0]),
            ("bonds", vec![2, 3], vec![0.3, 1.0]),
            ("bonds", vec![3, 4], vec![0.3, 1.0]),
            ("exclusions", vec![1, 5], vec![]),
            ("pairs", vec![1, 4], vec![]),
            ("pairs", vec![4, 1], vec![0.35, 0.21]),
        ]
        .into_iter()
        .map(|(kind, atoms, params)| top::Term {
            kind: kind.into(),
            atoms,
            function: Some(1),
            params,
            source: source.clone(),
        })
        .collect();
        Topology {
            system: "test".into(),
            defaults: top::Defaults {
                nbfunc: 1,
                comb_rule: 2,
                gen_pairs: true,
                fudge_lj: 0.5,
                fudge_qq: 1.0,
                source: source.clone(),
            },
            atom_types: BTreeMap::from([(
                "X".into(),
                top::AtomType {
                    index: 0,
                    bond_type: None,
                    atomic_number: Some(6),
                    mass: 12.0,
                    charge: 0.0,
                    particle_type: "A".into(),
                    sigma: 0.34,
                    epsilon: 0.4,
                    c6: 4.0 * 0.4 * 0.34_f64.powi(6),
                    c12: 4.0 * 0.4 * 0.34_f64.powi(12),
                    source: source.clone(),
                },
            )]),
            nonbond_params: Vec::new(),
            pair_types: Vec::new(),
            bond_types: Vec::new(),
            angle_types: Vec::new(),
            dihedral_types: Vec::new(),
            cmap_types: Vec::new(),
            templates: BTreeMap::from([(
                "M".into(),
                top::Molecule {
                    name: "M".into(),
                    nrexcl,
                    atoms,
                    terms,
                    source,
                },
            )]),
            blocks: Vec::new(),
            files: BTreeMap::new(),
        }
    }

    #[test]
    fn graph_distance_and_explicit_exclusions_have_separate_roles() {
        for (depth, expected) in [
            (0, vec![0, 4]),
            (1, vec![0, 1, 4]),
            (2, vec![0, 1, 2, 4]),
            (3, vec![0, 1, 2, 3, 4]),
        ] {
            let result = resolve(&topology(depth)).unwrap();
            let m = &result["M"];
            assert_eq!(m.exclusions[0], expected);
            assert_eq!(m.exclusions[4], vec![0, 4]);
            assert_eq!(m.pairs.len(), 2);
            assert_eq!(m.pairs[0].atoms, [0, 3]);
            assert!((m.pairs[0].epsilon_kj_mol - 0.2).abs() < 1e-15);
            assert_eq!(m.pairs[1].epsilon_kj_mol, 0.21);
        }
    }

    #[test]
    fn cycles_duplicate_edges_and_large_depth_reach_each_atom_once() {
        let mut top = topology(usize::MAX);
        let m = top.templates.get_mut("M").unwrap();
        m.terms.push(top::Term {
            kind: "bonds".into(),
            atoms: vec![4, 1],
            function: Some(1),
            params: vec![0.3, 1.0],
            source: m.source.clone(),
        });
        m.terms.push(top::Term {
            kind: "bonds".into(),
            atoms: vec![1, 2],
            function: Some(1),
            params: vec![0.3, 1.0],
            source: m.source.clone(),
        });
        let result = resolve(&top).unwrap();
        let m = &result["M"];
        assert_eq!(m.exclusions[2], vec![0, 1, 2, 3]);
        assert_eq!(m.excluded_pair_count(), 7);
    }

    #[test]
    fn refuses_nonrepresentable_coefficients_with_source_location() {
        let mut top = topology(3);
        top.atom_types.get_mut("X").unwrap().epsilon = f64::MAX;
        assert!(resolve(&top).unwrap_err().contains("test.top:1"));
    }

    #[test]
    fn constraints_funct1_generate_nrexcl_exclusions() {
        let mut top = topology(2);
        let m = top.templates.get_mut("M").unwrap();
        // Convert bond 1-2 to [ constraints ] funct=1 while keeping other bonds
        m.terms[0].kind = "constraints".into();
        m.terms[0].function = Some(1);
        m.terms[0].params = vec![0.15];
        let result = resolve(&top).unwrap();
        assert_eq!(result["M"].exclusions[0], vec![0, 1, 2, 4]);
    }
}
