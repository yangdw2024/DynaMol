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

/// Build a `Model` directly from a topology and checkpoint state (no `--gro` file required).
/// For post-evaporation checkpoints with `surviving_mol_ids`, atoms belonging to removed molecules
/// receive placeholder coordinates so callers can apply the surviving-molecule slice against the
/// original topology.
pub fn load_from_checkpoint_with_options(
    top_path: &Path,
    top_opts: &top::TopReadOptions,
    cell: dynamol_core::Cell,
    positions: &[dynamol_core::Vec3],
    velocities: &[dynamol_core::Vec3],
    surviving_mol_ids: &[u64],
) -> Result<Model, String> {
    let top = top::read_top_with_options(top_path, top_opts)?;
    let normalized = normalize::resolve(&top)?;
    let mut layout = Layout::default();
    for block in &top.blocks {
        layout
            .push(block.count, top.templates[&block.name].atoms.len())
            .map_err(|e| format!("{}:{}: {e}", block.source.file, block.source.line))?;
    }
    let full_count = layout.atom_count();
    let direct_match = positions.len() == full_count && velocities.len() == full_count;
    let surviving_set: std::collections::HashSet<u64> = surviving_mol_ids.iter().copied().collect();
    if !direct_match && surviving_set.is_empty() {
        return Err(format!(
            "checkpoint has {} atoms but {} expands to {} atoms (pass --gro or matching --top)",
            positions.len(),
            top_path.display(),
            full_count
        ));
    }
    let mut atoms = Vec::with_capacity(full_count);
    let mut mass = Sum::default();
    let mut charge = Sum::default();
    let mut charged_atoms = 0usize;
    let mut terms = BTreeMap::<String, usize>::new();
    let mut res_idx = 0u32;
    let mut mol_id = 0u64;
    let mut ckpt_cursor = 0usize;
    let mut atom_idx = 0usize;
    for block in &top.blocks {
        let template = &top.templates[&block.name];
        for term in &template.terms {
            let entry = terms.entry(term_label(term)).or_default();
            *entry = entry
                .checked_add(block.count)
                .ok_or("expanded term count overflow")?;
        }
        for _ in 0..block.count {
            mol_id += 1;
            res_idx = res_idx.wrapping_add(1);
            let alive = direct_match || surviving_set.contains(&mol_id);
            for atom in &template.atoms {
                let (pos, vel) = if direct_match {
                    (positions[atom_idx], Some(velocities[atom_idx]))
                } else if alive {
                    if ckpt_cursor >= positions.len() || ckpt_cursor >= velocities.len() {
                        return Err(format!(
                            "checkpoint surviving_mol_ids exceeded checkpoint atom count ({})",
                            positions.len()
                        ));
                    }
                    let pv = (positions[ckpt_cursor], Some(velocities[ckpt_cursor]));
                    ckpt_cursor += 1;
                    pv
                } else {
                    ([0.0; 3], Some([0.0; 3]))
                };
                atom_idx += 1;
                atoms.push(gro::GroAtom {
                    residue_number: res_idx,
                    residue_name: atom.residue.clone(),
                    atom_name: atom.name.clone(),
                    display_id: atom_idx as u32,
                    position: pos,
                    velocity: vel,
                    line: atom_idx,
                });
                mass.add(atom.mass);
                charge.add(atom.charge);
                charged_atoms += usize::from(atom.charge != 0.0);
            }
        }
    }
    if !direct_match && ckpt_cursor != positions.len() {
        return Err(format!(
            "evaporated checkpoint surviving_mol_ids resolved to {} atoms, but checkpoint has {} atoms (verify --top matches original system)",
            ckpt_cursor,
            positions.len()
        ));
    }
    if !mass.value.is_finite() || !charge.value.is_finite() {
        return Err("non-finite expanded mass or charge".into());
    }
    let gro = gro::Gro {
        title: format!("{} (from checkpoint)", top.system.trim()),
        atoms,
        cell,
        position_decimals: 6,
        has_velocities: true,
        sha256: String::new(),
    };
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    const SAMPLE_THREE_MOL_TOP: &str = "\
[ defaults ]
1 2 yes 0.5 0.8333

[ atomtypes ]
CA 6 12.011 0.0 A 0.34 0.36
HA 1  1.008 0.0 A 0.26 0.06

[ moleculetype ]
DIM 1

[ atoms ]
1 CA 1 DIM C1 1 -0.15 12.011
2 HA 1 DIM H1 1  0.15  1.008

[ bonds ]
1 2 1 0.109 284512.0

[ system ]
Evaporation Test System

[ molecules ]
DIM 3
";

    struct TempTopFile {
        path: PathBuf,
    }

    impl TempTopFile {
        fn new(contents: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "dynamol_io_ckpt_test_{}_{}.top",
                std::process::id(),
                id
            ));
            std::fs::write(&path, contents).expect("write temporary topology");
            Self { path }
        }
    }

    impl Drop for TempTopFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.path);
        }
    }

    fn test_cell() -> dynamol_core::Cell {
        dynamol_core::Cell {
            diagonal: [4.0, 4.0, 4.0],
            tilt: [0.0, 0.0, 0.0],
        }
    }

    #[test]
    fn load_from_checkpoint_direct_match_preserves_state_and_metadata() {
        let top_file = TempTopFile::new(SAMPLE_THREE_MOL_TOP);
        let positions = [
            [0.1, 0.2, 0.3],
            [0.2, 0.2, 0.3],
            [1.1, 1.2, 1.3],
            [1.2, 1.2, 1.3],
            [2.1, 2.2, 2.3],
            [2.2, 2.2, 2.3],
        ];
        let velocities = [
            [0.01, -0.02, 0.03],
            [-0.01, 0.02, -0.03],
            [0.04, -0.05, 0.06],
            [-0.04, 0.05, -0.06],
            [0.07, -0.08, 0.09],
            [-0.07, 0.08, -0.09],
        ];

        let model = load_from_checkpoint_with_options(
            &top_file.path,
            &top::TopReadOptions::default(),
            test_cell(),
            &positions,
            &velocities,
            &[],
        )
        .expect("direct checkpoint match should load");

        assert_eq!(model.gro.title, "Evaporation Test System (from checkpoint)");
        assert!(model.gro.has_velocities);
        assert_eq!(model.gro.cell.diagonal, [4.0, 4.0, 4.0]);
        assert_eq!(model.gro.atoms.len(), 6);
        assert_eq!(model.charged_atoms, 6);
        assert!((model.mass_amu - 3.0 * (12.011 + 1.008)).abs() < 1e-9);
        assert!(model.charge_e.abs() < 1e-9);
        assert_eq!(model.terms.get("bonds/1"), Some(&3));

        for (i, atom) in model.gro.atoms.iter().enumerate() {
            assert_eq!(atom.display_id, (i + 1) as u32);
            assert_eq!(atom.residue_number, (i / 2 + 1) as u32);
            assert_eq!(atom.position, positions[i]);
            assert_eq!(atom.velocity, Some(velocities[i]));
        }
    }

    #[test]
    fn load_from_checkpoint_evaporated_subset_maps_surviving_mols_and_zero_pads_removed() {
        let top_file = TempTopFile::new(SAMPLE_THREE_MOL_TOP);
        let positions = [
            [0.1, 0.2, 0.3],
            [0.2, 0.2, 0.3],
            [2.1, 2.2, 2.3],
            [2.2, 2.2, 2.3],
        ];
        let velocities = [
            [0.11, 0.12, 0.13],
            [0.14, 0.15, 0.16],
            [0.31, 0.32, 0.33],
            [0.34, 0.35, 0.36],
        ];

        let model = load_from_checkpoint_with_options(
            &top_file.path,
            &top::TopReadOptions::default(),
            test_cell(),
            &positions,
            &velocities,
            &[1, 3],
        )
        .expect("evaporated subset checkpoint should load");

        assert_eq!(model.gro.atoms.len(), 6);
        // Surviving molecule 1
        assert_eq!(model.gro.atoms[0].position, positions[0]);
        assert_eq!(model.gro.atoms[0].velocity, Some(velocities[0]));
        assert_eq!(model.gro.atoms[1].position, positions[1]);
        assert_eq!(model.gro.atoms[1].velocity, Some(velocities[1]));
        // Removed molecule 2 receives zero-padded placeholders
        assert_eq!(model.gro.atoms[2].position, [0.0; 3]);
        assert_eq!(model.gro.atoms[2].velocity, Some([0.0; 3]));
        assert_eq!(model.gro.atoms[3].position, [0.0; 3]);
        assert_eq!(model.gro.atoms[3].velocity, Some([0.0; 3]));
        // Surviving molecule 3
        assert_eq!(model.gro.atoms[4].position, positions[2]);
        assert_eq!(model.gro.atoms[4].velocity, Some(velocities[2]));
        assert_eq!(model.gro.atoms[5].position, positions[3]);
        assert_eq!(model.gro.atoms[5].velocity, Some(velocities[3]));
    }

    #[test]
    fn load_from_checkpoint_rejects_mismatched_counts_without_surviving_ids() {
        let top_file = TempTopFile::new(SAMPLE_THREE_MOL_TOP);
        let positions = [[0.0; 3]; 4];
        let velocities = [[0.0; 3]; 4];

        let err = load_from_checkpoint_with_options(
            &top_file.path,
            &top::TopReadOptions::default(),
            test_cell(),
            &positions,
            &velocities,
            &[],
        )
        .err()
        .expect("mismatched atom count without surviving_mol_ids must fail");

        assert!(
            err.contains("checkpoint has 4 atoms") && err.contains("expands to 6 atoms"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn load_from_checkpoint_rejects_inconsistent_surviving_mol_ids() {
        let top_file = TempTopFile::new(SAMPLE_THREE_MOL_TOP);
        let positions = [[0.0; 3]; 4];
        let velocities = [[0.0; 3]; 4];

        let err_overflow = load_from_checkpoint_with_options(
            &top_file.path,
            &top::TopReadOptions::default(),
            test_cell(),
            &positions,
            &velocities,
            &[1, 2, 3],
        )
        .err()
        .expect("surviving_mol_ids exceeding checkpoint atoms must fail");
        assert!(
            err_overflow.contains("exceeded checkpoint atom count (4)"),
            "unexpected overflow error: {err_overflow}"
        );

        let err_underflow = load_from_checkpoint_with_options(
            &top_file.path,
            &top::TopReadOptions::default(),
            test_cell(),
            &positions,
            &velocities,
            &[1],
        )
        .err()
        .expect("surviving_mol_ids resolving to fewer atoms than checkpoint must fail");
        assert!(
            err_underflow.contains("resolved to 2 atoms, but checkpoint has 4 atoms"),
            "unexpected underflow error: {err_underflow}"
        );

        let short_velocities = [[0.0; 3]; 3];
        let err_vel_short = load_from_checkpoint_with_options(
            &top_file.path,
            &top::TopReadOptions::default(),
            test_cell(),
            &positions,
            &short_velocities,
            &[1, 3],
        )
        .err()
        .expect("short velocity slice in evaporated subset must fail");
        assert!(
            err_vel_short.contains("exceeded checkpoint atom count (4)"),
            "unexpected velocity error: {err_vel_short}"
        );
    }
}
