#![allow(clippy::needless_range_loop)]
//! Typed LJ with production grid traversal and molecular exclusion data.
use super::{Grid, Potential, image, simd_lj};
use rayon::prelude::*;
use dynamol_core::{
    Cell, Lj, Modifier, SinglePoint, Vec3,
    nonbonded::{AtomType, Input, Output, Pair},
};

fn add(out: &mut SinglePoint, i: usize, j: usize, d: Vec3, p: &Potential) -> Result<(), String> {
    let r2 = d.iter().map(|v| v * v).sum();
    if r2 == 0.0 {
        return Err(format!("overlapping molecular atoms {i} {j}"));
    }
    let (energy, factor) = p.value(r2);
    out.energy += energy;
    for (axis, offset) in d.iter().enumerate() {
        let force = factor * offset;
        out.forces[i][axis] += force;
        out.forces[j][axis] -= force;
        for (row, x) in out.virial.iter_mut().zip(d) {
            row[axis] -= 0.5 * x * force;
        }
    }
    Ok(())
}

pub fn evaluate(cell: Cell, input: &Input<'_>) -> Result<Output, String> {
    evaluate_with_comb_rule(cell, input, 2)
}

pub fn evaluate_with_comb_rule(
    cell: Cell,
    input: &Input<'_>,
    comb_rule: u8,
) -> Result<Output, String> {
    let cell = input.validate(cell)?;
    let grid = Grid::new(cell, input.positions, input.cutoff);
    let table = mixed_potentials(input.types, input.cutoff, input.modifier, comb_rule);
    evaluate_grid_parallel_or_simd(cell, input, &grid, &table, None)
}

pub fn evaluate_with_pair_matrix(
    cell: Cell,
    input: &Input<'_>,
    pair_c6_c12: &[[f64; 2]],
    special_c6_c12: &[[f64; 2]],
) -> Result<Output, String> {
    let cell = input.validate(cell)?;
    let nt = input.types.len();
    if pair_c6_c12.len() != nt * nt || special_c6_c12.len() != input.pairs.len() {
        return Err("invalid LJ pair matrix dimensions".into());
    }
    for &[c6, c12] in pair_c6_c12.iter().chain(special_c6_c12.iter()) {
        if !c6.is_finite() || c6 < 0.0 || !c12.is_finite() || c12 < 0.0 {
            return Err("invalid C6/C12 LJ pair coefficients".into());
        }
    }
    let grid = Grid::new(cell, input.positions, input.cutoff);
    let table: Vec<Potential> = pair_c6_c12
        .iter()
        .map(|&[c6, c12]| Potential::from_c6_c12(c6, c12, input.cutoff, input.modifier))
        .collect();
    let special_table: Vec<Potential> = special_c6_c12
        .iter()
        .map(|&[c6, c12]| Potential::from_c6_c12(c6, c12, input.cutoff, Modifier::Plain))
        .collect();
    evaluate_grid_parallel_or_simd(cell, input, &grid, &table, Some(&special_table))
}

/// Displacement-checked candidate rows for one fixed box and cutoff.
/// Keep the entire grid halo at build time. The force loop applies the current
/// minimum image and physical cutoff, including after a periodic crossing.
pub struct VerletList {
    cell: Cell,
    cutoff: f64,
    modifier: Modifier,
    radius: f64,
    types: Vec<AtomType>,
    atom_types: Vec<usize>,
    exclusions: Vec<Vec<usize>>,
    pairs: Vec<Pair>,
    table: Vec<Potential>,
    special_table: Vec<Potential>,
    anchors: Vec<Vec3>,
    offsets: Vec<usize>,
    atoms: Vec<usize>,
}

impl VerletList {
    pub fn new(cell: Cell, input: &Input<'_>) -> Result<Self, String> {
        Self::new_with_comb_rule(cell, input, 2)
    }

    pub fn new_with_comb_rule(cell: Cell, input: &Input<'_>, comb_rule: u8) -> Result<Self, String> {
        let cell = input.validate(cell)?;
        let radius = super::nve::buffered_radius(cell, input.cutoff);
        let types = input.types.to_vec();
        let atom_types = input.atom_types.to_vec();
        let exclusions = input.exclusions.to_vec();
        let pairs = input.pairs.to_vec();
        let table = mixed_potentials(&types, input.cutoff, input.modifier, comb_rule);
        let special_table = pairs
            .iter()
            .map(|pair| {
                Potential::new(Lj {
                    sigma: pair.parameters.sigma,
                    epsilon: pair.parameters.epsilon,
                    cutoff: input.cutoff,
                    modifier: Modifier::Plain,
                })
            })
            .collect();
        Ok(Self {
            cell,
            cutoff: input.cutoff,
            modifier: input.modifier,
            radius,
            types,
            atom_types,
            exclusions,
            pairs,
            table,
            special_table,
            anchors: Vec::new(),
            offsets: Vec::new(),
            atoms: Vec::new(),
        })
    }

    pub fn evaluate(&mut self, positions: &[Vec3]) -> Result<Output, String> {
        dynamol_core::nonbonded::validate_positions(self.cell, positions)?;
        if positions.len() != self.atom_types.len() {
            return Err("molecular neighbor list atom count changed".into());
        }
        if !super::nve::anchors_cover(&self.anchors, positions, self.radius - self.cutoff) {
            self.rebuild(positions);
        }
        let cached = Input {
            positions,
            types: &self.types,
            atom_types: &self.atom_types,
            exclusions: &self.exclusions,
            pairs: &self.pairs,
            cutoff: self.cutoff,
            modifier: self.modifier,
        };
        evaluate_candidates(
            self.cell,
            &cached,
            &self.table,
            |i, row| {
                row.clear();
                row.extend_from_slice(&self.atoms[self.offsets[i]..self.offsets[i + 1]]);
            },
            Some(&self.special_table),
        )
    }

    fn rebuild(&mut self, positions: &[Vec3]) {
        let grid = Grid::new(self.cell, positions, self.radius);
        self.atoms.clear();
        self.offsets.clear();
        self.offsets.push(0);
        let mut row = Vec::new();
        for i in 0..positions.len() {
            grid.neighbors(i, &mut row);
            self.atoms.extend_from_slice(&row);
            self.offsets.push(self.atoms.len());
        }
        self.anchors.clear();
        self.anchors.extend_from_slice(positions);
    }
}

fn evaluate_special_pairs(
    cell: Cell,
    input: &Input<'_>,
    special_table: Option<&[Potential]>,
) -> Result<SinglePoint, String> {
    let mut special = SinglePoint::zeros(input.positions.len());
    let limit = cell.diagonal.into_iter().fold(f64::INFINITY, f64::min) / 2.0;
    for (index, pair) in input.pairs.iter().enumerate() {
        let [i, j] = pair.atoms;
        let d = image(
            cell,
            std::array::from_fn(|k| input.positions[i][k] - input.positions[j][k]),
        );
        if d.iter().map(|v| v * v).sum::<f64>() >= limit * limit {
            return Err(format!(
                "special pair {i} {j} outside unique short-image range"
            ));
        }
        let owned;
        let p = if let Some(table) = special_table {
            &table[index]
        } else {
            owned = Potential::new(Lj {
                sigma: pair.parameters.sigma,
                epsilon: pair.parameters.epsilon,
                cutoff: input.cutoff,
                modifier: Modifier::Plain,
            });
            &owned
        };
        add(&mut special, i, j, d, p)?;
    }
    special.checked()
}

fn evaluate_grid_parallel_or_simd(
    cell: Cell,
    input: &Input<'_>,
    grid: &Grid,
    table: &[Potential],
    special_table: Option<&[Potential]>,
) -> Result<Output, String> {
    let n = input.positions.len();
    let count = input.types.len();
    let rc2 = input.cutoff * input.cutoff;

    let rows: Result<Vec<simd_lj::RowContribution>, String> = if n >= 64 && rayon::current_num_threads() > 1 {
        (0..n)
            .into_par_iter()
            .map(|i| {
                let mut candidates = Vec::new();
                grid.neighbors(i, &mut candidates);
                simd_lj::eval_row_pairs(
                    i,
                    input.positions[i],
                    cell,
                    input.positions,
                    rc2,
                    &candidates,
                    |j| {
                        if input.exclusions[i].binary_search(&j).is_ok() {
                            None
                        } else {
                            Some(&table[input.atom_types[i] * count + input.atom_types[j]])
                        }
                    },
                )
            })
            .collect()
    } else {
        let mut candidates = Vec::new();
        let mut acc = Vec::with_capacity(n);
        for i in 0..n {
            grid.neighbors(i, &mut candidates);
            acc.push(simd_lj::eval_row_pairs(
                i,
                input.positions[i],
                cell,
                input.positions,
                rc2,
                &candidates,
                |j| {
                    if input.exclusions[i].binary_search(&j).is_ok() {
                        None
                    } else {
                        Some(&table[input.atom_types[i] * count + input.atom_types[j]])
                    }
                },
            )?);
        }
        Ok(acc)
    };
    let rows = rows?;

    let mut regular = SinglePoint::zeros(n);
    let mut e_corr = 0.0f64;
    for (i, row) in rows.into_iter().enumerate() {
        let next = regular.energy + row.energy;
        e_corr += if regular.energy.abs() >= row.energy.abs() {
            (regular.energy - next) + row.energy
        } else {
            (row.energy - next) + regular.energy
        };
        regular.energy = next;
        let _ = &row.fi;
        for k in 0..3 {
            for r in 0..3 {
                regular.virial[r][k] += row.virial[r][k];
            }
        }
        for (j, fj) in row.j_forces {
            for k in 0..3 {
                regular.forces[i][k] += fj[k];
                regular.forces[j][k] -= fj[k];
            }
        }
    }
    regular.energy += e_corr;

    Ok(Output {
        regular: regular.checked()?,
        special: evaluate_special_pairs(cell, input, special_table)?,
    })
}

fn evaluate_candidates(
    cell: Cell,
    input: &Input<'_>,
    table: &[Potential],
    mut neighbors: impl FnMut(usize, &mut Vec<usize>),
    special_table: Option<&[Potential]>,
) -> Result<Output, String> {
    let n = input.positions.len();
    let count = input.types.len();
    let mut regular = SinglePoint::zeros(n);
    let mut candidates = Vec::new();
    for (i, ri) in input.positions.iter().enumerate() {
        neighbors(i, &mut candidates);
        for &j in &candidates {
            if input.exclusions[i].binary_search(&j).is_ok() {
                continue;
            }
            let d = image(cell, std::array::from_fn(|k| ri[k] - input.positions[j][k]));
            if d.iter().map(|v| v * v).sum::<f64>() >= input.cutoff * input.cutoff {
                continue;
            }
            let p = &table[input.atom_types[i] * count + input.atom_types[j]];
            add(&mut regular, i, j, d, p)?;
        }
    }
    Ok(Output {
        regular: regular.checked()?,
        special: evaluate_special_pairs(cell, input, special_table)?,
    })
}

fn mixed_potentials(
    types: &[AtomType],
    cutoff: f64,
    modifier: Modifier,
    comb_rule: u8,
) -> Vec<Potential> {
    let mut table = Vec::with_capacity(types.len() * types.len());
    for a in types {
        for b in types {
            let sigma = if comb_rule == 3 {
                (a.sigma * b.sigma).sqrt()
            } else {
                a.sigma / 2.0 + b.sigma / 2.0
            };
            table.push(Potential::new(Lj {
                sigma,
                epsilon: a.epsilon.sqrt() * b.epsilon.sqrt(),
                cutoff,
                modifier,
            }));
        }
    }
    table
}
