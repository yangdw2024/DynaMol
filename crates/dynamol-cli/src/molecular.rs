use super::bonded::{BondedPlan, Components, accumulate, empty_components};
use dynamol_core::{
    Cell, Modifier, SinglePoint, Vec3,
    nonbonded::{AtomType, Input, Output, Pair},
};
use dynamol_io::Model;
use serde_json::json;
use std::{
    collections::BTreeMap,
    io::{self, Write},
    path::Path,
};

pub enum Operation {
    Point,
    Nve,
}

enum Nonbonded {
    Point(fn(Cell, &Input<'_>) -> Result<Output, String>),
    Buffered(Box<dynamol_cpu::molecular::VerletList>),
}

struct ForceField<'a> {
    bonded: BondedPlan<'a>,
    cell: Cell,
    types: Vec<AtomType>,
    atom_types: Vec<usize>,
    masses: Vec<f64>,
    exclusions: Vec<Vec<usize>>,
    pairs: Vec<Pair>,
    cutoff: f64,
    modifier: Modifier,
    nonbonded: Nonbonded,
}

impl<'a> ForceField<'a> {
    fn new(model: &'a Model, cutoff: f64, modifier: Modifier, nonbonded: Nonbonded) -> Self {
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
        let mut masses = Vec::with_capacity(n);
        let mut atom_types = Vec::with_capacity(n);
        let mut exclusions = Vec::with_capacity(n);
        let mut pairs = Vec::new();
        for (block, span) in model.top.blocks.iter().zip(model.layout.blocks()) {
            let template = &model.top.templates[&block.name];
            let normalized = &model.normalized[&block.name];
            for copy in 0..block.count {
                let base = span.atoms.start + copy * span.atoms_per_molecule;
                for (i, atom) in template.atoms.iter().enumerate() {
                    masses.push(atom.mass);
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

        Self {
            bonded: BondedPlan::new(model),
            cell: model.gro.cell,
            types,
            atom_types,
            masses,
            exclusions,
            pairs,
            cutoff,
            modifier,
            nonbonded,
        }
    }

    fn evaluate(
        &mut self,
        positions: &[Vec3],
        mut components: Option<&mut Components>,
    ) -> Result<SinglePoint, String> {
        let nonbonded = match &mut self.nonbonded {
            Nonbonded::Point(evaluate) => evaluate(
                self.cell,
                &Input {
                    positions,
                    types: &self.types,
                    atom_types: &self.atom_types,
                    exclusions: &self.exclusions,
                    pairs: &self.pairs,
                    cutoff: self.cutoff,
                    modifier: self.modifier,
                },
            )?,
            Nonbonded::Buffered(list) => list.evaluate(positions)?,
        };
        let mut total = self.bonded.evaluate(positions, components.as_deref_mut())?;
        for (label, value) in [("LJ-(SR)", nonbonded.regular), ("LJ-14", nonbonded.special)] {
            accumulate(&mut total, &value, 0..positions.len());
            if let Some(map) = components.as_deref_mut() {
                map.insert(label, value);
            }
        }
        total.checked()
    }

    fn enable_buffered_nve(&mut self, positions: &[Vec3]) -> Result<(), String> {
        let list = {
            let input = Input {
                positions,
                types: &self.types,
                atom_types: &self.atom_types,
                exclusions: &self.exclusions,
                pairs: &self.pairs,
                cutoff: self.cutoff,
                modifier: self.modifier,
            };
            dynamol_cpu::molecular::VerletList::new(self.cell, &input)?
        };
        drop(std::mem::take(&mut self.types));
        drop(std::mem::take(&mut self.atom_types));
        drop(std::mem::take(&mut self.exclusions));
        drop(std::mem::take(&mut self.pairs));
        self.nonbonded = Nonbonded::Buffered(Box::new(list));
        Ok(())
    }
}

pub fn run(operation: Operation, args: &[String]) -> Result<(), String> {
    let usage = match operation {
        Operation::Point => {
            "usage: dynamol molecular-point <cpu|oracle> --gro FRAME --top SYSTEM --cutoff NM --modifier <plain|shift|force-switch> [--switch NM]"
        }
        Operation::Nve => {
            "usage: dynamol molecular-nve <cpu|oracle> --gro FRAME --top SYSTEM --cutoff NM --modifier <plain|shift|force-switch> [--switch NM] --dt PS --steps N [--stride N]"
        }
    };
    if args
        .first()
        .is_some_and(|s| matches!(s.as_str(), "-h" | "--help" | "help"))
    {
        println!("{usage}");
        return Ok(());
    }
    let (backend, rest) = args.split_first().ok_or(usage)?;
    let evaluator: Nonbonded = match backend.as_str() {
        "cpu" => Nonbonded::Point(dynamol_cpu::molecular::evaluate),
        "oracle" => Nonbonded::Point(dynamol_oracle::molecular::evaluate),
        _ => return Err(usage.into()),
    };
    let mut options = BTreeMap::new();
    let mut args = rest.iter();
    while let Some(flag) = args.next() {
        let allowed = match flag.as_str() {
            "--gro" | "--top" | "--cutoff" | "--modifier" | "--switch" => true,
            "--dt" | "--steps" | "--stride" => matches!(operation, Operation::Nve),
            _ => false,
        };
        if !allowed
            || options
                .insert(flag.as_str(), args.next().ok_or(usage)?.as_str())
                .is_some()
        {
            return Err(usage.into());
        }
    }
    let get = |key| options.get(key).copied().ok_or(usage);
    let number = |key| -> Result<f64, String> {
        get(key)?
            .parse()
            .map_err(|_| format!("invalid numeric {key}"))
    };
    let cutoff = number("--cutoff")?;
    let modifier = match get("--modifier")? {
        "plain" if !options.contains_key("--switch") => Modifier::Plain,
        "shift" if !options.contains_key("--switch") => Modifier::PotentialShift,
        "force-switch" => Modifier::ForceSwitch {
            start: number("--switch")?,
        },
        _ => return Err(usage.into()),
    };
    let model = dynamol_io::load(Path::new(get("--gro")?), Path::new(get("--top")?))?;
    if model.charged_atoms != 0 {
        return Err(format!(
            "molecular force field requires zero partial charges; found {} charged atoms",
            model.charged_atoms
        ));
    }
    let positions: Vec<_> = model.gro.atoms.iter().map(|a| a.position).collect();
    let mut field = ForceField::new(&model, cutoff, modifier, evaluator);
    if matches!(operation, Operation::Nve) && backend == "cpu" {
        field.enable_buffered_nve(&positions)?;
    }
    if matches!(operation, Operation::Nve) {
        let dt = number("--dt")?;
        let steps = get("--steps")?
            .parse::<usize>()
            .map_err(|_| "invalid --steps")?;
        let stride = options
            .get("--stride")
            .copied()
            .unwrap_or("1")
            .parse::<usize>()
            .map_err(|_| "invalid --stride")?;
        let velocities = model
            .gro
            .atoms
            .iter()
            .map(|a| {
                a.velocity
                    .ok_or("molecular-nve requires GRO velocities for every atom")
            })
            .collect::<Result<_, _>>()?;
        let masses = std::mem::take(&mut field.masses);
        return super::molecular_nve::run(
            positions,
            velocities,
            masses,
            dt,
            steps,
            stride,
            |xyz| field.evaluate(xyz, None),
        );
    }
    let mut components = empty_components(positions.len());
    let total = field.evaluate(&positions, Some(&mut components))?;
    let components:BTreeMap<_,_>=components.into_iter().map(|(name,value)|{
        let value = value.checked()?;
        Ok((name, json!({"energy_kj_mol":value.energy,"forces_kj_mol_nm":value.forces,"virial_kj_mol":value.virial})))
    }).collect::<Result<_,String>>()?;
    let result = json!({"schema_version":1,"scope":"neutral_molecular_candidate","nonbonded_backend":backend,
        "bonded_backend":"cpu_analytic_candidate","atom_count":positions.len(),"cutoff_nm":cutoff,"modifier":format!("{modifier:?}"),
        "energy_kj_mol":total.energy,"forces_kj_mol_nm":total.forces,"virial_kj_mol":total.virial,
        "components":components,"gro_sha256":model.gro.sha256,"topology_files_sha256":model.top.files});
    let mut output = io::BufWriter::new(io::stdout().lock());
    serde_json::to_writer_pretty(&mut output, &result).map_err(|e| e.to_string())?;
    writeln!(output)
        .and_then(|()| output.flush())
        .map_err(|e| e.to_string())
}
