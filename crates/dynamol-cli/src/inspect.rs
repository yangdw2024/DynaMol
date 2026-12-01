use dynamol_io::{Model, load, term_label};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    io::{self, Write},
    path::Path,
};

const USAGE: &str = "usage: dynamol inspect --gro FRAME.gro --top SYSTEM.top [--json] [--atom N] [--details]\nN is the one-based expanded atom number. --details includes all local atoms and interaction parameters.";

fn atom_record(model: &Model, number: usize) -> Result<Value, String> {
    let index = number.checked_sub(1).ok_or("--atom starts at 1")?;
    let loc = model
        .layout
        .locate(index)
        .ok_or_else(|| format!("atom {number} exceeds {}", model.layout.atom_count()))?;
    let block = &model.top.blocks[loc.block];
    let template = &model.top.templates[&block.name];
    let atom = &template.atoms[loc.local_atom];
    let coord = &model.gro.atoms[index];
    let base = index - loc.local_atom;
    let normalized = &model.normalized[&block.name];
    let excluded: Vec<_> = normalized.exclusions[loc.local_atom]
        .iter()
        .map(|i| base + i + 1)
        .collect();
    let pairs: Vec<_> = normalized
        .pairs
        .iter()
        .filter(|pair| pair.atoms.contains(&loc.local_atom))
        .map(|pair| json!({"parameters":pair,"global_atom_numbers":pair.atoms.map(|i|base+i+1)}))
        .collect();
    let terms: Vec<_> = template
        .terms
        .iter()
        .filter(|t| t.atoms.contains(&atom.nr))
        .map(|t| {
            let global: Vec<_> = t.atoms.iter().map(|local| base + local).collect();
            json!({"term":t, "global_atom_numbers":global})
        })
        .collect();
    Ok(
        json!({"atom_number":number,"index":index,"block_number":loc.block+1,
        "molecule_number":loc.molecule+1,"copy_in_block":loc.copy_in_block+1,"template":block.name,
        "atom":atom,"gro_line":coord.line,"gro_display_id":coord.display_id,
        "gro_residue_number":coord.residue_number,"position_nm":coord.position,
        "velocity_nm_ps":coord.velocity,"interactions":terms,
        "excluded_atom_numbers":excluded,"resolved_pairs":pairs}),
    )
}

pub fn run(args: &[String]) -> Result<(), String> {
    if matches!(args, [flag] if flag == "--help" || flag == "-h") {
        println!("{USAGE}");
        return Ok(());
    }
    let (mut gro_path, mut top_path, mut atom) = (None, None, None);
    let mut details = false;
    let mut args = args.iter();
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--gro" if gro_path.is_none() => gro_path = Some(args.next().ok_or(USAGE)?),
            "--top" if top_path.is_none() => top_path = Some(args.next().ok_or(USAGE)?),
            "--atom" if atom.is_none() => {
                atom = Some(
                    args.next()
                        .ok_or(USAGE)?
                        .parse::<usize>()
                        .map_err(|_| "--atom needs a positive integer")?,
                )
            }
            "--details" => details = true,
            "--json" => (),
            _ => return Err(format!("unexpected or repeated argument {flag}\n{USAGE}")),
        }
    }
    let gro_path = Path::new(gro_path.ok_or(USAGE)?);
    let model = load(gro_path, Path::new(top_path.ok_or(USAGE)?))?;
    let blocks: Vec<_> = model.top.blocks.iter().zip(model.layout.blocks()).map(|(block,span)| {
        let range = if span.atoms.is_empty() {None} else {Some([span.atoms.start+1,span.atoms.end])};
        json!({"template":block.name,"copies":block.count,"atoms_per_molecule":span.atoms_per_molecule,
            "atom_numbers":range,"source": block.source})
    }).collect();
    let templates: BTreeMap<_, _> = model
        .top
        .templates
        .iter()
        .map(|(name, t)| {
            let mut counts = BTreeMap::new();
            for term in &t.terms {
                *counts.entry(term_label(term)).or_insert(0usize) += 1;
            }
            (
                name,
                json!({"nrexcl":t.nrexcl,"atoms":t.atoms.len(),"terms":counts,"source":t.source,
                    "excluded_unordered_nonself_pairs":model.normalized[name].excluded_pair_count()}),
            )
        })
        .collect();
    let gro = &model.gro;
    let mut result = json!({"schema_version":1,"system":model.top.system,
        "atom_count":model.layout.atom_count(),"molecule_count":model.layout.molecule_count(),
        "blocks":blocks,"types":model.top.atom_types,"templates":templates,"defaults":model.top.defaults,
        "mass_amu":model.mass_amu,"charge_e":model.charge_e,"charged_atom_count":model.charged_atoms,
        "term_counts":model.terms,"topology_files_sha256":model.top.files,
        "gro":{"file":gro_path,"title":gro.title,"sha256":gro.sha256,"position_decimals":gro.position_decimals,
            "velocities":gro.has_velocities,"cell_diagonal_nm":gro.cell.diagonal,"cell_bx_cx_cy_nm":gro.cell.tilt}});
    if let Some(number) = atom {
        result["selected_atom"] = atom_record(&model, number)?;
    }
    if details {
        result["normalized_templates"] =
            serde_json::to_value(&model.normalized).map_err(|e| e.to_string())?;
        let (positions, velocities) = gro.vector_digests();
        result["gro"]["position_f64le_sha256"] = json!(positions);
        result["gro"]["velocity_f64le_sha256"] = json!(velocities);
        result["template_details"] =
            serde_json::to_value(&model.top.templates).map_err(|e| e.to_string())?;
    }
    let mut output = io::BufWriter::new(io::stdout().lock());
    serde_json::to_writer_pretty(&mut output, &result).map_err(|e| e.to_string())?;
    writeln!(output)
        .and_then(|()| output.flush())
        .map_err(|e| e.to_string())
}
