//! Literal G1 central differences using the production f64 TOTAL energy.
use dynamol_core::{Cell, Vec3};
use std::{env, path::Path};

fn relative(value: f64, reference: f64) -> f64 {
    (value - reference).abs() / reference.abs().max(1e-12)
}

fn main() -> Result<(), String> {
    let path = env::args_os().nth(1).ok_or("expected path to input.lj")?;
    let (cell, positions, lj) = dynamol_cli::load(Path::new(&path))?;
    let state = dynamol_cpu::evaluate(cell, &positions, lj)?;
    let h = 1e-6;
    let mut worst_force = (0.0, 0, 0);
    let mut quantization_floor = (0.0, 0, 0);
    let mut worst_virial = (0.0, 0, 0);
    for i in 0..positions.len() {
        for k in 0..3 {
            let energy = |step: f64| -> Result<f64, String> {
                let mut changed = positions.clone();
                changed[i][k] += step;
                Ok(dynamol_cpu::evaluate(cell, &changed, lj)?.energy)
            };
            let (plus, minus) = (energy(h)?, energy(-h)?);
            let fd = -(plus - minus) / (2.0 * h);
            // Both stored total energies are integer multiples of the finer ULP.
            // Hence even ideal rounding can only return slopes on this lattice.
            let smaller = plus.abs().min(minus.abs());
            let spacing = (smaller.next_up() - smaller) / (2.0 * h);
            let force = state.forces[i][k];
            let index = force / spacing;
            let floor = relative(force, index.floor() * spacing)
                .min(relative(force, index.ceil() * spacing));
            if floor > quantization_floor.0 {
                quantization_floor = (floor, i, k);
            }
            let error = relative(state.forces[i][k], fd);
            if error > worst_force.0 {
                worst_force = (error, i, k);
            }
        }
    }
    for k in 0..3 {
        for l in k..3 {
            let energy = |step: f64| -> Result<f64, String> {
                let strain = |mut r: Vec3| {
                    r[k] += step * r[l];
                    r
                };
                let [a, b, c] =
                    [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]].map(|e| strain(cell.cartesian(e)));
                let changed_cell = Cell {
                    diagonal: [a[0], b[1], c[2]],
                    tilt: [b[0], c[0], c[1]],
                };
                let changed: Vec<_> = positions.iter().copied().map(strain).collect();
                Ok(dynamol_cpu::evaluate(changed_cell, &changed, lj)?.energy)
            };
            let fd = (energy(h)? - energy(-h)?) / (4.0 * h);
            let error = relative(state.virial[k][l], fd);
            if error > worst_virial.0 {
                worst_virial = (error, k, l);
            }
        }
    }
    println!(
        "{} {} {} {} {} {} {} {} {}",
        worst_force.0,
        worst_force.1,
        worst_force.2,
        worst_virial.0,
        worst_virial.1,
        worst_virial.2,
        quantization_floor.0,
        quantization_floor.1,
        quantization_floor.2
    );
    Ok(())
}
