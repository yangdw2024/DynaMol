//! Read-only import for the explicit subset of GROMACS molecular inputs.
pub mod gro;
pub mod mdp;
pub mod ndx;
pub mod normalize;
pub mod pdb;
pub mod top;
pub mod traj;
pub mod xtc;

use dynamol_core::molecule::Layout;
use std::{collections::BTreeMap, path::Path};

/// Expanded order is represented by ranges so large solvent blocks reuse a single template.
pub struct Model {
    pub gro: gro::Gro,
    pub top: top::Topology,
    pub layout: Layout,
    pub mass_amu: f64,
    pub charge_e: f64,
    pub charged_atoms: usize,
    pub terms: BTreeMap<String, usize>,
    pub normalized: BTreeMap<String, normalize::Molecule>,
}

#[derive(Default)]
struct Sum {
    value: f64,
    correction: f64,
}
impl Sum {
    fn add(&mut self, value: f64) {
        let adjusted = value - self.correction;
        let next = self.value + adjusted;
        self.correction = (next - self.value) - adjusted;
        self.value = next;
    }
}

pub fn term_label(term: &top::Term) -> String {
    match (term.kind.as_str(), term.function) {
        ("pairs", Some(1)) if term.params.is_empty() => "pairs/1/generated".into(),
        ("pairs", Some(1)) => "pairs/1/explicit".into(),
        (_, Some(function)) => format!("{}/{function}", term.kind),
        _ => term.kind.clone(),
    }
}

pub fn load(gro_path: &Path, top_path: &Path) -> Result<Model, String> {
    load_with_options(gro_path, top_path, &top::TopReadOptions::default())
}

pub fn load_with_options(
    gro_path: &Path,
    top_path: &Path,
    top_opts: &top::TopReadOptions,
) -> Result<Model, String> {
    let top = top::read_top_with_options(top_path, top_opts)?;
    let normalized = normalize::resolve(&top)?;
    let gro = gro::read_gro(gro_path)?;
    let mut layout = Layout::default();
    for block in &top.blocks {
        layout
            .push(block.count, top.templates[&block.name].atoms.len())
            .map_err(|e| format!("{}:{}: {e}", block.source.file, block.source.line))?;
    }
    if layout.atom_count() != gro.atoms.len() {
        return Err(format!(
            "{}:2: {} coordinate atoms, {} expanded from {}",
            gro_path.display(),
            gro.atoms.len(),
            layout.atom_count(),
            top_path.display()
        ));
    }
    let mut mass = Sum::default();
    let mut charge = Sum::default();
    let mut charged_atoms = 0;
    let mut terms = BTreeMap::<String, usize>::new();
    for (block, span) in top.blocks.iter().zip(layout.blocks()) {
        let template = &top.templates[&block.name];
        for term in &template.terms {
            let entry = terms.entry(term_label(term)).or_default();
            *entry = entry
                .checked_add(block.count)
                .ok_or("expanded term count overflow")?;
        }
        for (offset, coord) in gro.atoms[span.atoms.clone()].iter().enumerate() {
            let atom = &template.atoms[offset % span.atoms_per_molecule];
            if coord.atom_name != atom.name || coord.residue_name != atom.residue {
                return Err(format!(
                    "{}:{}: atom {} is {}/{}, expected {}/{} at {}:{} in {}",
                    gro_path.display(),
                    coord.line,
                    span.atoms.start + offset + 1,
                    coord.residue_name,
                    coord.atom_name,
                    atom.residue,
                    atom.name,
                    atom.source.file,
                    atom.source.line,
                    block.name
                ));
            }
            mass.add(atom.mass);
            charge.add(atom.charge);
            charged_atoms += usize::from(atom.charge != 0.0);
        }
    }
    if !mass.value.is_finite() || !charge.value.is_finite() {
        return Err("non-finite expanded mass or charge".into());
    }
    Ok(Model {
        top,
        gro,
        layout,
        mass_amu: mass.value,
        charge_e: charge.value,
        charged_atoms,
        terms,
        normalized,
    })
}
