//! Typed LJ with production grid traversal and molecular exclusion data.
use super::{Grid, Potential, image};
use dynamol_core::{
    Cell, Lj, Modifier, SinglePoint, Vec3,
    nonbonded::{Input, Output},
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
    let cell = input.validate(cell)?;
    let n = input.positions.len();
    let count = input.types.len();
    let mut table = Vec::with_capacity(count * count);
    for a in input.types {
        for b in input.types {
            table.push(Potential::new(Lj {
                sigma: a.sigma / 2.0 + b.sigma / 2.0,
                epsilon: a.epsilon.sqrt() * b.epsilon.sqrt(),
                cutoff: input.cutoff,
                modifier: input.modifier,
            }));
        }
    }
    let mut regular = SinglePoint::zeros(n);
    let grid = Grid::new(cell, input.positions, input.cutoff);
    let mut candidates = Vec::new();
    for (i, ri) in input.positions.iter().enumerate() {
        grid.neighbors(i, &mut candidates);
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
    let mut special = SinglePoint::zeros(n);
    let limit = cell.diagonal.into_iter().fold(f64::INFINITY, f64::min) / 2.0;
    for pair in input.pairs {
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
        let p = Potential::new(Lj {
            sigma: pair.parameters.sigma,
            epsilon: pair.parameters.epsilon,
            cutoff: input.cutoff,
            modifier: Modifier::Plain,
        });
        add(&mut special, i, j, d, &p)?;
    }
    Ok(Output {
        regular: regular.checked()?,
        special: special.checked()?,
    })
}
