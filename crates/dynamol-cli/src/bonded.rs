use dynamol_core::SinglePoint;
use dynamol_cpu::bonded::{Potential, evaluate};
use serde_json::json;
use std::{
    collections::BTreeMap,
    io::{self, Write},
    path::Path,
};

const USAGE: &str = "usage: dynamol bonded-point --gro FRAME.gro --top SYSTEM.top";

pub(super) fn accumulate(out: &mut SinglePoint, local: &SinglePoint, indices: &[usize]) {
    out.energy += local.energy;
    for (&i, force) in indices.iter().zip(&local.forces) {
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
    let (total, components) = evaluate_model(&model)?;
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

pub(super) fn evaluate_model(
    model: &dynamol_io::Model,
) -> Result<(SinglePoint, Components), String> {
    let n = model.gro.atoms.len();
    let mut components: BTreeMap<&str, SinglePoint> =
        ["Bond", "Angle", "Proper-Dih.", "Per.-Imp.-Dih."]
            .into_iter()
            .map(|name| (name, SinglePoint::zeros(n)))
            .collect();
    let mut total = SinglePoint::zeros(n);
    for (block, span) in model.top.blocks.iter().zip(model.layout.blocks()) {
        let template = &model.top.templates[&block.name];
        // Convert angles exactly once per term, before expanding template copies.
        let terms: Vec<_> = template
            .terms
            .iter()
            .filter_map(|term| {
                let p = &term.params;
                let (label, potential) = match (term.kind.as_str(), term.function) {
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
                    ("dihedrals", Some(9)) => (
                        "Proper-Dih.",
                        Potential::Periodic {
                            phase_radians: p[0].to_radians(),
                            k: p[1],
                            multiplicity: p[2] as u32,
                        },
                    ),
                    ("dihedrals", Some(4)) => (
                        "Per.-Imp.-Dih.",
                        Potential::Periodic {
                            phase_radians: p[0].to_radians(),
                            k: p[1],
                            multiplicity: p[2] as u32,
                        },
                    ),
                    _ => return None,
                };
                Some((term, label, potential))
            })
            .collect();
        for copy in 0..block.count {
            let base = span.atoms.start + copy * span.atoms_per_molecule;
            for (term, label, potential) in &terms {
                let indices: Vec<_> = term.atoms.iter().map(|i| base + i - 1).collect();
                let xyz: Vec<_> = indices
                    .iter()
                    .map(|&i| model.gro.atoms[i].position)
                    .collect();
                let local = evaluate(model.gro.cell, &xyz, *potential).map_err(|error| {
                    format!(
                        "{}:{}: {} copy {} {:?} atoms {:?}: {error}",
                        term.source.file,
                        term.source.line,
                        block.name,
                        copy + 1,
                        term.kind,
                        indices.iter().map(|i| i + 1).collect::<Vec<_>>()
                    )
                })?;
                accumulate(
                    components.get_mut(label).expect("known bonded component"),
                    &local,
                    &indices,
                );
                accumulate(&mut total, &local, &indices);
            }
        }
    }
    let total = total.checked()?;
    let components = components
        .into_iter()
        .map(|(name, value)| Ok((name, value.checked()?)))
        .collect::<Result<_, String>>()?;
    Ok((total, components))
}
