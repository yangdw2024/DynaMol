//! Molecular nonbonded input data. All indices are zero-based expanded atom indices.
use crate::{Cell, Modifier, SinglePoint, Vec3};

#[derive(Clone, Copy, Debug)]
pub struct AtomType {
    pub sigma: f64,
    pub epsilon: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Pair {
    pub atoms: [usize; 2],
    pub parameters: AtomType,
}

pub struct Input<'a> {
    pub positions: &'a [Vec3],
    pub types: &'a [AtomType],
    pub atom_types: &'a [usize],
    pub exclusions: &'a [Vec<usize>],
    pub pairs: &'a [Pair],
    pub cutoff: f64,
    pub modifier: Modifier,
}

pub struct Output {
    pub regular: SinglePoint,
    pub special: SinglePoint,
}

impl Input<'_> {
    pub fn validate(&self, cell: Cell) -> Result<Cell, String> {
        let cell = cell.reduced()?;
        let n = self.positions.len();
        if n == 0 || self.atom_types.len() != n || self.exclusions.len() != n {
            return Err("invalid molecular nonbonded array lengths".into());
        }
        if !self.cutoff.is_finite()
            || self.cutoff <= 0.0
            || cell.diagonal.iter().any(|&d| self.cutoff >= d / 2.0)
        {
            return Err("invalid molecular cutoff or box limit".into());
        }
        if let Modifier::ForceSwitch { start } = self.modifier
            && !(start > 0.0 && start < self.cutoff)
        {
            return Err("invalid molecular force-switch start".into());
        }
        validate_positions(cell, self.positions)?;
        for t in self
            .types
            .iter()
            .chain(self.pairs.iter().map(|p| &p.parameters))
        {
            if !t.sigma.is_finite() || t.sigma < 0.0 || !t.epsilon.is_finite() || t.epsilon < 0.0 {
                return Err("invalid molecular LJ parameters".into());
            }
        }
        if self.atom_types.iter().any(|&t| t >= self.types.len()) {
            return Err("molecular atom type index outside table".into());
        }
        for (i, row) in self.exclusions.iter().enumerate() {
            if row.iter().any(|&j| j >= n)
                || row.windows(2).any(|p| p[0] >= p[1])
                || row.binary_search(&i).is_err()
            {
                return Err(format!("invalid sorted molecular exclusions at atom {i}"));
            }
            for &j in row {
                if self.exclusions[j].binary_search(&i).is_err() {
                    return Err(format!("asymmetric molecular exclusions {i} {j}"));
                }
            }
        }
        if self
            .pairs
            .iter()
            .any(|p| p.atoms[0] >= n || p.atoms[1] >= n || p.atoms[0] == p.atoms[1])
        {
            return Err("invalid molecular special pair indices".into());
        }
        Ok(cell)
    }
}

pub fn validate_positions(cell: Cell, positions: &[Vec3]) -> Result<(), String> {
    if positions.is_empty() {
        return Err("empty molecular coordinates".into());
    }
    for r in positions {
        if !cell
            .fractional(*r)
            .iter()
            .all(|v| v.abs() < (1_u64 << 52) as f64)
        {
            return Err("unrepresentable molecular coordinates".into());
        }
    }
    Ok(())
}
