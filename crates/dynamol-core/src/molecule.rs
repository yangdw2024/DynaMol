//! Stable zero-based indices in topology expansion order, independent of GRO display numbers.
use std::ops::Range;

#[derive(Debug)]
pub struct InstanceBlock {
    pub atoms: Range<usize>,
    pub molecules: Range<usize>,
    pub atoms_per_molecule: usize,
}

#[derive(Debug, Default)]
pub struct Layout {
    blocks: Vec<InstanceBlock>,
    atom_count: usize,
    molecule_count: usize,
}

#[derive(Debug, PartialEq)]
pub struct AtomLocation {
    pub block: usize,
    pub molecule: usize,
    pub copy_in_block: usize,
    pub local_atom: usize,
}

impl Layout {
    pub fn push(&mut self, copies: usize, atoms_per_molecule: usize) -> Result<(), String> {
        if atoms_per_molecule == 0 {
            return Err("empty molecule template".into());
        }
        let atoms = copies
            .checked_mul(atoms_per_molecule)
            .and_then(|n| self.atom_count.checked_add(n))
            .ok_or("atom count overflow")?;
        let molecules = self
            .molecule_count
            .checked_add(copies)
            .ok_or("molecule count overflow")?;
        self.blocks.push(InstanceBlock {
            atoms: self.atom_count..atoms,
            molecules: self.molecule_count..molecules,
            atoms_per_molecule,
        });
        self.atom_count = atoms;
        self.molecule_count = molecules;
        Ok(())
    }

    pub fn blocks(&self) -> &[InstanceBlock] {
        &self.blocks
    }
    pub fn atom_count(&self) -> usize {
        self.atom_count
    }
    pub fn molecule_count(&self) -> usize {
        self.molecule_count
    }

    pub fn locate(&self, atom: usize) -> Option<AtomLocation> {
        let block = self.blocks.partition_point(|entry| entry.atoms.end <= atom);
        let entry = self.blocks.get(block)?;
        let offset = atom - entry.atoms.start;
        let copy_in_block = offset / entry.atoms_per_molecule;
        Some(AtomLocation {
            block,
            molecule: entry.molecules.start + copy_in_block,
            copy_in_block,
            local_atom: offset % entry.atoms_per_molecule,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn empty_blocks_and_overflow_preserve_previous_ranges() {
        let mut layout = Layout::default();
        layout.push(2, 3).unwrap();
        layout.push(0, 1).unwrap();
        layout.push(1, 4).unwrap();
        assert!(layout.push(usize::MAX, 2).is_err());
        assert_eq!(
            layout.locate(6),
            Some(AtomLocation {
                block: 2,
                molecule: 2,
                copy_in_block: 0,
                local_atom: 0
            })
        );
        assert_eq!(layout.locate(10), None);
        assert_eq!(layout.atom_count(), 10);
    }
}
