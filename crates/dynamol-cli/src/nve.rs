use dynamol_cpu::nve::Nve;
use std::{
    fs,
    io::{BufWriter, Write},
    path::Path,
};

fn frames(w: &mut impl Write, step: usize, time: f64, system: &Nve) -> std::io::Result<()> {
    let cell = system.cell();
    for (i, (r, v)) in system
        .positions()
        .iter()
        .zip(system.velocities())
        .enumerate()
    {
        let s = cell.fractional(*r);
        let n = s.map(|x| x.floor() as i64);
        let wrapped = cell.cartesian(std::array::from_fn(|k| s[k] - n[k] as f64));
        write!(w, "{step}\t{time:.17e}\t{i}")?;
        for x in wrapped {
            write!(w, "\t{x:.17e}")?
        }
        for x in n {
            write!(w, "\t{x}")?
        }
        for x in v {
            write!(w, "\t{x:.17e}")?
        }
        writeln!(w)?;
    }
    Ok(())
}

pub fn run(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let [geom, vel, dt, steps, output] = args else {
        return Err(
            "usage: dynamol nve <geometry.lj> <mass-velocities> <dt_ps> <steps> <new-output-dir>"
                .into(),
        );
    };
    let dt: f64 = dt.parse()?;
    let steps: usize = steps.parse()?;
    if !(dt > 0. && dt.is_finite() && (steps as f64 * dt).is_finite()) {
        return Err("invalid integration interval".into());
    }
    let (cell, positions, lj) = dynamol_cli::load(Path::new(geom))?;
    let mut masses = Vec::new();
    let mut velocities = Vec::new();
    for (i, line) in fs::read_to_string(vel)?.lines().enumerate() {
        let line = line.split('#').next().unwrap().trim();
        if line.is_empty() {
            continue;
        }
        let values = line
            .split_whitespace()
            .map(str::parse::<f64>)
            .collect::<Result<Vec<_>, _>>()?;
        let [mass, x, y, z] = values.as_slice() else {
            return Err(format!("expected mass vx vy vz on line {}", i + 1).into());
        };
        masses.push(*mass);
        velocities.push([*x, *y, *z]);
    }
    let mut system = Nve::new(cell, lj, positions, masses, velocities)?;
    let root = Path::new(output);
    fs::create_dir(root)?;
    let mut thermo = BufWriter::new(fs::File::create(root.join("thermo.tsv"))?);
    let mut trajectory = BufWriter::new(fs::File::create(root.join("frames.tsv"))?);
    writeln!(thermo, "step\ttime_ps\tU\tK\tE\tPx\tPy\tPz")?;
    writeln!(
        trajectory,
        "step\ttime_ps\tatom\tx_nm\ty_nm\tz_nm\tnx\tny\tnz\tvx\tvy\tvz"
    )?;
    for step in 0..=steps {
        if step > 0 {
            system
                .advance(dt)
                .map_err(|e| format!("step {step}: {e}"))?;
        }
        let s = system.sample()?;
        let time = step as f64 * dt;
        let [x, y, z] = s.momentum;
        writeln!(
            thermo,
            "{step}\t{time:.17e}\t{:.17e}\t{:.17e}\t{:.17e}\t{x:.17e}\t{y:.17e}\t{z:.17e}",
            s.potential,
            s.kinetic,
            s.potential + s.kinetic
        )?;
        if step % ((steps / 10).max(1)) == 0 || step == steps {
            frames(&mut trajectory, step, time, &system)?
        }
    }
    trajectory.flush()?;
    thermo.flush()?;
    fs::write(
        root.join("complete.txt"),
        format!("steps={steps}\ndt_ps={dt:.17e}\n"),
    )?;
    Ok(())
}
