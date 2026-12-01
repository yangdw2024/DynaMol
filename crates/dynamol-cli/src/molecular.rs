use dynamol_core::{
    Modifier,
    nonbonded::{AtomType, Input, Pair},
};
use serde_json::json;
use std::{
    collections::BTreeMap,
    io::{self, Write},
    path::Path,
};

const USAGE: &str = "usage: dynamol molecular-point <cpu|oracle> --gro FRAME --top SYSTEM --cutoff NM --modifier <plain|shift|force-switch> [--switch NM]";

pub fn run(args: &[String]) -> Result<(), String> {
    let (backend, rest) = args.split_first().ok_or(USAGE)?;
    let evaluator = match backend.as_str() {
        "cpu" => dynamol_cpu::molecular::evaluate,
        "oracle" => dynamol_oracle::molecular::evaluate,
        _ => return Err(USAGE.into()),
    };
    let mut options = BTreeMap::new();
    let mut args = rest.iter();
    while let Some(flag) = args.next() {
        if !matches!(
            flag.as_str(),
            "--gro" | "--top" | "--cutoff" | "--modifier" | "--switch"
        ) || options
            .insert(flag.as_str(), args.next().ok_or(USAGE)?)
            .is_some()
        {
            return Err(USAGE.into());
        }
    }
    let get = |key| options.get(key).copied().ok_or(USAGE);
    let number = |key| -> Result<f64, String> {
        get(key)?
            .parse()
            .map_err(|_| format!("invalid numeric {key}"))
    };
    let cutoff = number("--cutoff")?;
    let modifier = match get("--modifier")?.as_str() {
        "plain" if !options.contains_key("--switch") => Modifier::Plain,
        "shift" if !options.contains_key("--switch") => Modifier::PotentialShift,
        "force-switch" => Modifier::ForceSwitch {
            start: number("--switch")?,
        },
        _ => return Err(USAGE.into()),
    };
    let model = dynamol_io::load(Path::new(get("--gro")?), Path::new(get("--top")?))?;
    if model.charged_atoms != 0 {
        return Err(format!(
            "molecular-point requires zero partial charges; found {} charged atoms",
            model.charged_atoms
        ));
    }
    let n = model.gro.atoms.len();
    let types: Vec<_> = {
        let mut table: Vec<_> = model.top.atom_types.values().collect();
        table.sort_by_key(|t| t.index);
        table
            .into_iter()
            .map(|t| AtomType {
                sigma: t.sigma,
                epsilon: t.epsilon,
            })
            .collect()
    };
    let positions: Vec<_> = model.gro.atoms.iter().map(|a| a.position).collect();
    let mut atom_types = Vec::with_capacity(n);
    let mut exclusions = Vec::with_capacity(n);
    let mut pairs = Vec::new();
    for (block, span) in model.top.blocks.iter().zip(model.layout.blocks()) {
        let template = &model.top.templates[&block.name];
        let normalized = &model.normalized[&block.name];
        for copy in 0..block.count {
            let base = span.atoms.start + copy * span.atoms_per_molecule;
            for (i, atom) in template.atoms.iter().enumerate() {
                atom_types.push(model.top.atom_types[&atom.atom_type].index);
                exclusions.push(normalized.exclusions[i].iter().map(|j| base + j).collect());
            }
            for pair in &normalized.pairs {
                pairs.push(Pair {
                    atoms: pair.atoms.map(|i| base + i),
                    parameters: AtomType {
                        sigma: pair.sigma_nm,
                        epsilon: pair.epsilon_kj_mol,
                    },
                });
            }
        }
    }
    let nonbonded = evaluator(
        model.gro.cell,
        &Input {
            positions: &positions,
            types: &types,
            atom_types: &atom_types,
            exclusions: &exclusions,
            pairs: &pairs,
            cutoff,
            modifier,
        },
    )?;
    let (mut total, mut components) = super::bonded::evaluate_model(&model)?;
    let indices: Vec<_> = (0..n).collect();
    for (label, value) in [("LJ-(SR)", nonbonded.regular), ("LJ-14", nonbonded.special)] {
        super::bonded::accumulate(&mut total, &value, &indices);
        components.insert(label, value);
    }
    let total = total.checked()?;
    let components:BTreeMap<_,_>=components.into_iter().map(|(name,value)|(name,
        json!({"energy_kj_mol":value.energy,"forces_kj_mol_nm":value.forces,"virial_kj_mol":value.virial}))).collect();
    let result = json!({"schema_version":1,"scope":"neutral_molecular_candidate","nonbonded_backend":backend,
        "bonded_backend":"cpu_analytic_candidate","atom_count":n,"cutoff_nm":cutoff,"modifier":format!("{modifier:?}"),
        "energy_kj_mol":total.energy,"forces_kj_mol_nm":total.forces,"virial_kj_mol":total.virial,
        "components":components,"gro_sha256":model.gro.sha256,"topology_files_sha256":model.top.files});
    let mut output = io::BufWriter::new(io::stdout().lock());
    serde_json::to_writer_pretty(&mut output, &result).map_err(|e| e.to_string())?;
    writeln!(output)
        .and_then(|()| output.flush())
        .map_err(|e| e.to_string())
}
