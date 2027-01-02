use dynamol_core::{Cell, SinglePoint, Vec3};
use dynamol_cpu::bonded::{Potential, evaluate};
use dynamol_io::{Model, top::Term};
use serde_json::json;
use std::{
    collections::BTreeMap,
    io::{self, Write},
    path::Path,
};

const USAGE: &str = "usage: dynamol bonded-point --gro FRAME.gro --top SYSTEM.top";

pub(super) fn accumulate(
    out: &mut SinglePoint,
    local: &SinglePoint,
    indices: impl IntoIterator<Item = usize>,
) {
    out.energy += local.energy;
    for (i, force) in indices.into_iter().zip(&local.forces) {
        for (target, value) in out.forces[i].iter_mut().zip(force) {
            *target += value;
        }
    }
    for (a, b) in out
        .virial
        .iter_mut()
        .flatten()
        .zip(local.virial.iter().flatten())
    {
        *a += b;
    }
}

pub fn run(args: &[String]) -> Result<(), String> {
    if args
        .first()
        .is_some_and(|s| matches!(s.as_str(), "-h" | "--help" | "help"))
    {
        println!("{USAGE}");
        return Ok(());
    }
    let (mut gro, mut top) = (None, None);
    let mut args = args.iter();
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--gro" if gro.is_none() => gro = Some(args.next().ok_or(USAGE)?),
            "--top" if top.is_none() => top = Some(args.next().ok_or(USAGE)?),
            _ => return Err(USAGE.into()),
        }
    }
    let model = dynamol_io::load(Path::new(gro.ok_or(USAGE)?), Path::new(top.ok_or(USAGE)?))?;
    let plan = BondedPlan::new(&model);
    let positions: Vec<_> = model.gro.atoms.iter().map(|a| a.position).collect();
    let mut components = empty_components(positions.len());
    let total = plan.evaluate(&positions, Some(&mut components))?;
    let components:BTreeMap<_,_>=components.into_iter().map(|(name,value)| {
        let value=value.checked()?;
        Ok((name,json!({"energy_kj_mol":value.energy,"forces_kj_mol_nm":value.forces,"virial_kj_mol":value.virial})))
    }).collect::<Result<_,String>>()?;
    let result = json!({"schema_version":1,"scope":"bonded_only_candidate","atom_count":model.gro.atoms.len(),
        "energy_kj_mol":total.energy,"forces_kj_mol_nm":total.forces,"virial_kj_mol":total.virial,
        "components":components,"gro_sha256":model.gro.sha256,"topology_files_sha256":model.top.files});
    let mut output = io::BufWriter::new(io::stdout().lock());
    serde_json::to_writer_pretty(&mut output, &result).map_err(|e| e.to_string())?;
    writeln!(output)
        .and_then(|()| output.flush())
        .map_err(|e| e.to_string())
}

pub(super) type Components = BTreeMap<&'static str, SinglePoint>;

pub(super) fn empty_components(n: usize) -> Components {
    ["Bond", "Angle", "Proper-Dih.", "Per.-Imp.-Dih."]
        .into_iter()
        .map(|name| (name, SinglePoint::zeros(n)))
        .collect()
}

struct Block<'a> {
    name: &'a str,
    start: usize,
    count: usize,
    atoms_per_molecule: usize,
    terms: Vec<(&'a Term, &'static str, Potential)>,
}

pub(super) struct BondedPlan<'a> {
    cell: Cell,
    blocks: Vec<Block<'a>>,
}

fn potential(term: &Term) -> Option<(&'static str, Potential)> {
    let p = &term.params;
    Some(match (term.kind.as_str(), term.function) {
        ("bonds", Some(1)) => (
            "Bond",
            Potential::Bond {
                length_nm: p[0],
                k: p[1],
            },
        ),
        ("angles", Some(1)) => (
            "Angle",
            Potential::Angle {
                radians: p[0].to_radians(),
                k: p[1],
            },
        ),
        ("angles", Some(5)) => (
            "U-B",
            Potential::UreyBradley {
                radians: p[0].to_radians(),
                k_theta: p[1],
                r13_nm: p[2],
                k_ub: p[3],
            },
        ),
        ("dihedrals", Some(function @ (1 | 4 | 9))) => (
            if function == 4 {
                "Per.-Imp.-Dih."
            } else {
                "Proper-Dih."
            },
            Potential::Periodic {
                phase_radians: p[0].to_radians(),
                k: p[1],
                multiplicity: p[2] as u32,
            },
        ),
        _ => return None,
    })
}

impl<'a> BondedPlan<'a> {
    pub(super) fn new(model: &'a Model) -> Self {
        let blocks = model
            .top
            .blocks
            .iter()
            .zip(model.layout.blocks())
            .map(|(block, span)| {
                let terms = model.top.templates[&block.name]
                    .terms
                    .iter()
                    .filter_map(|term| potential(term).map(|(label, kernel)| (term, label, kernel)))
                    .collect();
                Block {
                    name: &block.name,
                    start: span.atoms.start,
                    count: block.count,
                    atoms_per_molecule: span.atoms_per_molecule,
                    terms,
                }
            })
            .collect();
        Self {
            cell: model.gro.cell,
            blocks,
        }
    }

    pub(super) fn evaluate(
        &self,
        positions: &[Vec3],
        mut components: Option<&mut Components>,
    ) -> Result<SinglePoint, String> {
        let mut total = SinglePoint::zeros(positions.len());
        // All supported bonded functions involve at most four atoms.
        let mut xyz = [[0.; 3]; 4];
        for block in &self.blocks {
            for copy in 0..block.count {
                let base = block.start + copy * block.atoms_per_molecule;
                for &(term, label, kernel) in &block.terms {
                    let indices = term.atoms.iter().map(|i| base + i - 1);
                    for (out, i) in xyz.iter_mut().zip(indices.clone()) {
                        *out = positions[i];
                    }
                    let local =
                        evaluate(self.cell, &xyz[..term.atoms.len()], kernel).map_err(|error| {
                            format!(
                                "{}:{}: {} copy {} {:?} atoms {:?}: {error}",
                                term.source.file,
                                term.source.line,
                                block.name,
                                copy + 1,
                                term.kind,
                                indices.clone().map(|i| i + 1).collect::<Vec<_>>()
                            )
                        })?;
                    if let Some(map) = components.as_deref_mut() {
                        accumulate(
                            map.entry(label)
                                .or_insert_with(|| SinglePoint::zeros(positions.len())),
                            &local,
                            indices.clone(),
                        );
                    }
                    accumulate(&mut total, &local, indices);
                }
            }
        }
        total.checked()
    }
}
