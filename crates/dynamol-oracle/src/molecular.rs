//! Independent direct all-pairs reference for molecular LJ inputs.
use super::{candidate, power_term};
use dynamol_core::{
    Cell, Modifier, SinglePoint, Vec3,
    nonbonded::{Input, Output},
};

fn add(
    out: &mut SinglePoint,
    sites: [usize; 2],
    d: Vec3,
    sigma: f64,
    epsilon: f64,
    cutoff: f64,
    modifier: Modifier,
) -> Result<(), String> {
    let r2 = d.iter().map(|v| v * v).sum::<f64>();
    let r = r2.sqrt();
    if r == 0.0 {
        return Err(format!("oracle overlapping molecular atoms {sites:?}"));
    }
    let c6 = 4.0 * epsilon * sigma.powi(6);
    let c12 = 4.0 * epsilon * sigma.powi(12);
    let (u6, f6) = power_term(6, r, cutoff, modifier);
    let (u12, f12) = power_term(12, r, cutoff, modifier);
    out.energy += c12 * u12 - c6 * u6;
    let q = (sigma * sigma / r2).powi(3);
    let attraction = 4.0 * epsilon * q;
    let factor = 6.0 * attraction * (2.0 * q - 1.0) / r2 + (c12 * f12 - c6 * f6) / r;
    for axis in 0..3 {
        let force = factor * d[axis];
        out.forces[sites[0]][axis] += force;
        out.forces[sites[1]][axis] -= force;
        for (row, x) in out.virial.iter_mut().zip(d) {
            row[axis] -= 0.5 * x * force;
        }
    }
    Ok(())
}

pub fn evaluate(cell: Cell, input: &Input<'_>) -> Result<Output, String> {
    let cell = input.validate(cell)?;
    let mut regular = SinglePoint::zeros(input.positions.len());
    for i in 0..input.positions.len() {
        for j in i + 1..input.positions.len() {
            // The reference deliberately scans the exclusion row without production lookup.
            if input.exclusions[i].contains(&j) {
                continue;
            }
            let d = candidate(
                cell,
                std::array::from_fn(|k| input.positions[i][k] - input.positions[j][k]),
            );
            let r = d.iter().map(|v| v * v).sum::<f64>().sqrt();
            if r >= input.cutoff {
                continue;
            }
            let a = input.types[input.atom_types[i]];
            let b = input.types[input.atom_types[j]];
            add(
                &mut regular,
                [i, j],
                d,
                (a.sigma + b.sigma) / 2.0,
                a.epsilon.sqrt() * b.epsilon.sqrt(),
                input.cutoff,
                input.modifier,
            )?;
        }
    }
    let mut special = SinglePoint::zeros(input.positions.len());
    let limit = cell.diagonal.into_iter().fold(f64::INFINITY, f64::min) / 2.0;
    for pair in input.pairs {
        let [i, j] = pair.atoms;
        let d = candidate(
            cell,
            std::array::from_fn(|k| input.positions[i][k] - input.positions[j][k]),
        );
        if d.iter().map(|v| v * v).sum::<f64>().sqrt() >= limit {
            return Err(format!(
                "oracle special pair {i} {j} outside unique short-image range"
            ));
        }
        add(
            &mut special,
            [i, j],
            d,
            pair.parameters.sigma,
            pair.parameters.epsilon,
            input.cutoff,
            Modifier::Plain,
        )?;
    }
    Ok(Output {
        regular: regular.checked()?,
        special: special.checked()?,
    })
}
