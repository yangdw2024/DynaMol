use dynamol_core::{SinglePoint, Vec3, verlet::Motion};
use serde::Serialize;
use std::io::{self, Write};

#[derive(Serialize)]
struct Frame<'a> {
    step: usize,
    time_ps: f64,
    positions_nm: &'a [Vec3],
    velocities_nm_ps: &'a [Vec3],
    potential_kj_mol: f64,
    kinetic_kj_mol: f64,
    total_kj_mol: f64,
    momentum_amu_nm_ps: Vec3,
}

pub(super) fn run(
    positions: Vec<Vec3>,
    velocities: Vec<Vec3>,
    masses: Vec<f64>,
    dt: f64,
    steps: usize,
    stride: usize,
    mut evaluate: impl FnMut(&[Vec3]) -> Result<SinglePoint, String>,
) -> Result<(), String> {
    if !dt.is_finite() || dt <= 0. || stride == 0 || !(dt * steps as f64).is_finite() {
        return Err("expected positive finite dt, finite duration and nonzero stride".into());
    }
    let mut state = Motion::new(positions, masses, velocities)?;
    let mut point =
        evaluate(state.positions()).map_err(|error| format!("initial frame: {error}"))?;
    let mut output = io::BufWriter::new(io::stdout().lock());
    for step in 0..=steps {
        if step != 0 {
            let mut advance = || -> Result<SinglePoint, String> {
                state.drift(dt, &point.forces)?;
                let next = evaluate(state.positions())?;
                state.half_kick(dt, &next.forces)?;
                Ok(next)
            };
            point = advance().map_err(|error| format!("step {step}: {error}"))?;
        }
        let sample = state
            .sample(point.energy)
            .map_err(|e| format!("step {step}: {e}"))?;
        if step % stride == 0 || step == steps {
            let frame = Frame {
                step,
                time_ps: step as f64 * dt,
                positions_nm: state.positions(),
                velocities_nm_ps: state.velocities(),
                potential_kj_mol: sample.potential,
                kinetic_kj_mol: sample.kinetic,
                total_kj_mol: sample.kinetic + sample.potential,
                momentum_amu_nm_ps: sample.momentum,
            };
            serde_json::to_writer(&mut output, &frame).map_err(|error| error.to_string())?;
            writeln!(output).map_err(|error| error.to_string())?;
        }
    }
    output.flush().map_err(|error| error.to_string())
}
