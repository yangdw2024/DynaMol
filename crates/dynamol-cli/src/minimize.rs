use dynamol_core::{Cell, Lj, Modifier, Vec3, validate};
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
};

const MOVE_CAP_NM: f64 = 0.01;
const HARD_FORCE_TARGET: f64 = 1000.0;

fn norm([x, y, z]: Vec3) -> f64 {
    x.hypot(y).hypot(z)
}

fn max_force(forces: &[Vec3]) -> Result<f64, String> {
    let maximum = forces.iter().copied().map(norm).fold(0.0, f64::max);
    if maximum.is_finite() {
        Ok(maximum)
    } else {
        Err("nonfinite force norm in minimization".into())
    }
}

fn write_geometry(path: &Path, cell: Cell, positions: &[Vec3], lj: Lj) -> std::io::Result<()> {
    let mut file = BufWriter::new(File::create(path)?);
    let [a, b, c] = cell.diagonal;
    let [bx, cx, cy] = cell.tilt;
    writeln!(
        file,
        "{a:.17e} {b:.17e} {c:.17e} {bx:.17e} {cx:.17e} {cy:.17e}"
    )?;
    writeln!(
        file,
        "{:.17e} {:.17e} {:.17e}",
        lj.sigma, lj.epsilon, lj.cutoff
    )?;
    match lj.modifier {
        Modifier::Plain => writeln!(file, "plain")?,
        Modifier::PotentialShift => writeln!(file, "shift")?,
        Modifier::ForceSwitch { start } => writeln!(file, "switch {start:.17e}")?,
    }
    for [x, y, z] in positions {
        writeln!(file, "{x:.17e} {y:.17e} {z:.17e}")?;
    }
    file.flush()
}

pub fn run(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let usage = "usage: dynamol minimize --softcore <input.lj> <max-attempts> <new-output-dir> [alpha lambda]";
    if args
        .first()
        .is_some_and(|s| matches!(s.as_str(), "-h" | "--help" | "help"))
    {
        println!("{usage}");
        return Ok(());
    }
    let [mode, input, budget, destination, settings @ ..] = args else {
        return Err(usage.into());
    };
    if mode != "--softcore" {
        return Err("expected minimize --softcore".into());
    }
    let (alpha, lambda): (f64, f64) = match settings {
        [] => (0.5, 0.95),
        [alpha, lambda] => (alpha.parse()?, lambda.parse()?),
        _ => return Err("supply both soft-core alpha and lambda".into()),
    };
    if !(0.0 < alpha
        && alpha <= 1.0
        && 0.0 < lambda
        && lambda < 1.0
        && alpha * (1.0 - lambda) > 0.0)
    {
        return Err("minimization requires a positive softening offset and 0 < lambda < 1".into());
    }
    let budget: usize = budget.parse()?;
    if budget == 0 {
        return Err("minimization budget must be positive".into());
    }

    let (cell, mut positions, lj) = dynamol_cli::load(Path::new(input))?;
    let cell = validate(cell, &positions, lj)?;
    let root = Path::new(destination);
    fs::create_dir(root)?;
    let mut trace = BufWriter::new(File::create(root.join("minimization.tsv"))?);
    writeln!(
        trace,
        "attempt\tstatus\tmax_displacement_nm\tsoft_energy\ttrial_soft_energy\tsoft_max_force\tstandard_max_force"
    )?;
    let mut soft = dynamol_cuda::evaluate_softcore(cell, &positions, lj, alpha, lambda)?;
    let mut standard = max_force(&dynamol_cpu::evaluate(cell, &positions, lj)?.forces)?;
    let initial = standard;
    writeln!(
        trace,
        "0\tinitial\t0\t{:.17e}\t\t{:.17e}\t{standard:.17e}",
        soft.energy,
        max_force(&soft.forces)?
    )?;

    // Backtracking counts every attempted update. Leave room for coordinate
    // rounding, then verify the actual displacement before accepting a move.
    let maximum_step = MOVE_CAP_NM * (1.0 - 1.0e-12);
    let mut step_size = maximum_step;
    let mut attempts = 0;
    let mut accepted = 0;
    while standard >= HARD_FORCE_TARGET && attempts < budget {
        let maximum = max_force(&soft.forces)?;
        if maximum == 0.0 {
            return Err(
                "soft-core forces vanished before reaching the standard-force target".into(),
            );
        }
        let candidate: Vec<Vec3> = positions
            .iter()
            .zip(&soft.forces)
            .map(|(r, f)| std::array::from_fn(|k| r[k] + step_size * (f[k] / maximum)))
            .collect();
        let movement = candidate
            .iter()
            .zip(&positions)
            .map(|(a, b)| norm(std::array::from_fn(|k| a[k] - b[k])))
            .fold(0.0, f64::max);
        attempts += 1;
        if movement == 0.0 {
            return Err("soft-core line search reached coordinate resolution".into());
        }
        if movement > MOVE_CAP_NM {
            writeln!(
                trace,
                "{attempts}\trejected-cap\t{movement:.17e}\t{:.17e}\t\t{maximum:.17e}\t{standard:.17e}",
                soft.energy
            )?;
            step_size *= 0.5;
            continue;
        }
        let trial = dynamol_cuda::evaluate_softcore(cell, &candidate, lj, alpha, lambda)
            .map_err(|err| format!("soft-core attempt {attempts}: {err}"))?;
        let trial_energy = trial.energy;
        let status = if trial_energy < soft.energy {
            standard = max_force(&dynamol_cpu::evaluate(cell, &candidate, lj)?.forces)?;
            positions = candidate;
            soft = trial;
            accepted += 1;
            step_size = (step_size * 1.2).min(maximum_step);
            "accepted"
        } else {
            step_size *= 0.5;
            "rejected-energy"
        };
        writeln!(
            trace,
            "{attempts}\t{status}\t{movement:.17e}\t{:.17e}\t{trial_energy:.17e}\t{:.17e}\t{standard:.17e}",
            soft.energy,
            max_force(&soft.forces)?
        )?;
    }
    trace.flush()?;
    if standard >= HARD_FORCE_TARGET {
        return Err(format!(
            "soft-core did not reach the standard-force target after {attempts} attempts: {standard:.17e}"
        ).into());
    }
    let mixed = max_force(&dynamol_cuda::evaluate_tiled_mixed(cell, &positions, lj)?.forces)?;
    if mixed >= HARD_FORCE_TARGET {
        return Err(format!("CUDA standard force exceeds the target: {mixed:.17e}").into());
    }
    write_geometry(&root.join("minimized.lj"), cell, &positions, lj)?;
    let summary = format!(
        "alpha={alpha:.17e}\nlambda={lambda:.17e}\natoms={}\nattempts={attempts}\naccepted={accepted}\ninitial_standard_max_force={initial:.17e}\nfinal_cpu_max_force={standard:.17e}\nfinal_cuda_max_force={mixed:.17e}\n",
        positions.len()
    );
    fs::write(root.join("complete.txt"), &summary)?;
    print!("{summary}");
    Ok(())
}
