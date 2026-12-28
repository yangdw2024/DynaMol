use dynamol_core::Vec3;
use dynamol_cpu::nve::Nve;
use std::{
    fs,
    io::{BufWriter, Write},
    num::NonZeroUsize,
    path::Path,
};

fn frame_row(
    w: &mut impl Write,
    step: usize,
    time: f64,
    i: usize,
    position: Vec3,
    image: [i64; 3],
    velocity: Vec3,
) -> std::io::Result<()> {
    write!(w, "{step}\t{time:.17e}\t{i}")?;
    for x in position {
        write!(w, "\t{x:.17e}")?;
    }
    for x in image {
        write!(w, "\t{x}")?;
    }
    for x in velocity {
        write!(w, "\t{x:.17e}")?;
    }
    writeln!(w)
}

fn cpu_frames(w: &mut impl Write, step: usize, time: f64, system: &Nve) -> std::io::Result<()> {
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
        frame_row(w, step, time, i, wrapped, n, *v)?;
    }
    Ok(())
}

struct Schedule {
    steps: usize,
    frames: usize,
    thermo: usize,
}

impl Schedule {
    fn sampled(&self, step: usize) -> bool {
        step.is_multiple_of(self.thermo) || step == self.steps
    }
}

struct Outputs<'a> {
    root: &'a Path,
    thermo: BufWriter<fs::File>,
    trajectory: BufWriter<fs::File>,
}

impl<'a> Outputs<'a> {
    fn open(root: &'a Path) -> std::io::Result<Self> {
        fs::create_dir(root)?;
        let mut thermo = BufWriter::new(fs::File::create(root.join("thermo.tsv"))?);
        let mut trajectory = BufWriter::new(fs::File::create(root.join("frames.tsv"))?);
        writeln!(thermo, "step\ttime_ps\tU\tK\tE\tPx\tPy\tPz")?;
        writeln!(
            trajectory,
            "step\ttime_ps\tatom\tx_nm\ty_nm\tz_nm\tnx\tny\tnz\tvx\tvy\tvz"
        )?;
        Ok(Self {
            root,
            thermo,
            trajectory,
        })
    }

    fn record(
        &mut self,
        step: usize,
        time: f64,
        u: f64,
        k: f64,
        [px, py, pz]: Vec3,
    ) -> std::io::Result<()> {
        let e = u + k;
        writeln!(
            self.thermo,
            "{step}\t{time:.17e}\t{u:.17e}\t{k:.17e}\t{e:.17e}\t{px:.17e}\t{py:.17e}\t{pz:.17e}"
        )
    }

    fn complete(mut self, dt: f64, steps: usize) -> std::io::Result<()> {
        self.trajectory.flush()?;
        self.thermo.flush()?;
        fs::write(
            self.root.join("complete.txt"),
            format!("steps={steps}\ndt_ps={dt:.17e}\n"),
        )
    }
}

pub fn run(mut args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let usage = "usage: dynamol nve [--deterministic|--cuda-f64|--fast] [--clusters 4x4|8x4|8x8] [--rebuild-every N] [--frames-every N] [--thermo-every N] <geometry.lj> <mass-velocities> <dt_ps> <steps> <new-output-dir>";
    if args
        .first()
        .is_some_and(|s| matches!(s.as_str(), "-h" | "--help" | "help"))
    {
        println!("{usage}");
        return Ok(());
    }
    let mut mode = "";
    let mut clusters = None;
    let mut frames = None;
    let mut thermo = NonZeroUsize::MIN;
    let mut rebuild = None;
    while let [flag, rest @ ..] = args {
        match flag.as_str() {
            "--deterministic" | "--cuda-f64" | "--fast" if mode.is_empty() => {
                mode = flag;
                args = rest;
                continue;
            }
            "--frames-every" | "--thermo-every" | "--rebuild-every" | "--clusters" => {}
            value if value.starts_with("--") => {
                return Err(format!("unknown or repeated NVE option {value}").into());
            }
            _ => break,
        }
        let [value, rest @ ..] = rest else {
            return Err(format!("missing value for {flag}").into());
        };
        match flag.as_str() {
            "--frames-every" => frames = Some(value.parse::<NonZeroUsize>()?),
            "--thermo-every" => thermo = value.parse()?,
            "--rebuild-every" => rebuild = Some(value.parse::<NonZeroUsize>()?),
            _ if matches!(value.as_str(), "4x4" | "8x4" | "8x8") => clusters = Some(value.as_str()),
            _ => return Err("expected cluster shape 4x4, 8x4 or 8x8".into()),
        }
        args = rest;
    }
    if clusters.is_some() && mode != "--fast" {
        return Err("--clusters requires --fast".into());
    }
    if rebuild.is_some() && mode.is_empty() {
        return Err("--rebuild-every requires a CUDA backend".into());
    }
    #[cfg(not(feature = "cuda"))]
    if !mode.is_empty() {
        return Err("CUDA NVE requires building with --features cuda".into());
    }
    let [geom, vel, dt, steps, output] = args else {
        return Err(
            "usage: dynamol nve [--deterministic|--cuda-f64|--fast] [--clusters 4x4|8x4|8x8] [--rebuild-every N] [--frames-every N] [--thermo-every N] <geometry.lj> <mass-velocities> <dt_ps> <steps> <new-output-dir>"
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
        let line = line.split('#').next().unwrap_or("").trim();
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
    let root = Path::new(output);
    let schedule = Schedule {
        steps,
        frames: frames.map_or((steps / 10).max(1), NonZeroUsize::get),
        thermo: thermo.get(),
    };
    #[cfg(feature = "cuda")]
    if !mode.is_empty() {
        use dynamol_cuda::nve::{ClusterShape, Precision};
        let precision = match mode {
            "--cuda-f64" => Precision::F64,
            "--deterministic" => Precision::Mixed,
            _ => Precision::Fast(match clusters {
                Some("4x4") => ClusterShape::FourByFour,
                Some("8x4") => ClusterShape::EightByFour,
                Some("8x8") => ClusterShape::EightByEight,
                _ => ClusterShape::default(),
            }),
        };
        let mut gpu =
            dynamol_cuda::nve::Nve::new(cell, lj, &positions, &masses, &velocities, precision)?;
        if let Some(period) = rebuild {
            gpu = gpu.with_rebuild_period(period);
        }
        return run_cuda(gpu, root, dt, schedule);
    }
    let mut system = Nve::new(cell, lj, positions, masses, velocities)?;
    let mut outputs = Outputs::open(root)?;
    for step in 0..=steps {
        if step > 0 {
            system
                .advance(dt)
                .map_err(|e| format!("step {step}: {e}"))?;
        }
        let time = step as f64 * dt;
        if schedule.sampled(step) {
            let sample = system.sample()?;
            outputs.record(
                step,
                time,
                sample.potential,
                sample.kinetic,
                sample.momentum,
            )?;
        }
        if step.is_multiple_of(schedule.frames) || step == steps {
            cpu_frames(&mut outputs.trajectory, step, time, &system)?;
        }
    }
    outputs.complete(dt, steps)?;
    Ok(())
}

#[cfg(feature = "cuda")]
fn run_cuda(
    mut system: dynamol_cuda::nve::Nve,
    root: &Path,
    dt: f64,
    schedule: Schedule,
) -> Result<(), Box<dyn std::error::Error>> {
    use dynamol_cuda::nve::{BATCH_STEPS, Snapshot};

    fn write_snapshot(
        w: &mut impl Write,
        step: usize,
        dt: f64,
        frame: &Snapshot,
    ) -> std::io::Result<()> {
        let atoms = frame
            .positions
            .iter()
            .zip(frame.images.iter().zip(&frame.velocities));
        for (i, (&r, (&n, &v))) in atoms.enumerate() {
            frame_row(w, step, step as f64 * dt, i, r, n, v)?;
        }
        Ok(())
    }

    let mut outputs = Outputs::open(root)?;
    let initial = system.sample()?;
    let mut frame = system.snapshot()?;
    outputs.record(0, 0.0, initial.potential, initial.kinetic, initial.momentum)?;
    write_snapshot(&mut outputs.trajectory, 0, dt, &frame)?;
    let mut step = 0;
    let steps = schedule.steps;
    let stride = schedule.frames;
    let start = std::time::Instant::now();
    while step < steps {
        let count = BATCH_STEPS.min(steps - step).min(stride - step % stride);
        let mask = (0..count)
            .filter(|i| schedule.sampled(step + i + 1))
            .fold(0_u32, |mask, i| mask | (1 << i));
        for (index, sample) in system.advance_sampled(dt, count, mask)? {
            outputs.record(
                index,
                index as f64 * dt,
                sample.potential,
                sample.kinetic,
                sample.momentum,
            )?;
        }
        step += count;
        if step % stride == 0 || step == steps {
            frame = system.snapshot()?;
            write_snapshot(&mut outputs.trajectory, step, dt, &frame)?;
        }
    }
    let elapsed = start.elapsed().as_nanos();
    let last = system.sample()?;
    let storage = system.residency();
    let cell = system.cell();
    let mut state = BufWriter::new(fs::File::create(root.join("final-state.bin"))?);
    state.write_all(b"DYNANVE1")?;
    state.write_all(&(frame.positions.len() as u64).to_le_bytes())?;
    state.write_all(&(steps as u64).to_le_bytes())?;
    for value in [dt]
        .into_iter()
        .chain(cell.diagonal)
        .chain(cell.tilt)
        .chain([last.potential, last.kinetic, last.potential + last.kinetic])
    {
        state.write_all(&value.to_le_bytes())?;
    }
    for (r, (n, v)) in frame
        .positions
        .into_iter()
        .zip(frame.images.into_iter().zip(frame.velocities))
    {
        for x in r {
            state.write_all(&x.to_le_bytes())?;
        }
        for x in n {
            state.write_all(&x.to_le_bytes())?;
        }
        for x in v {
            state.write_all(&x.to_le_bytes())?;
        }
    }
    state.flush()?;
    fs::write(
        root.join("gpu-residency.txt"),
        format!(
            "list_radius_nm={:.17e}\ncoordinate_readbacks={}\ndevice_rebuilds={}\nframe_readbacks={}\nstep_batches={}\nscheduled_rebuilds={}\nrebuild_ns={}\npeak_neighbor_entries={}\nintegration_ns={}\n",
            system.list_radius(),
            storage.coordinate_readbacks,
            storage.device_rebuilds,
            storage.frame_readbacks,
            storage.batches,
            storage.scheduled_rebuilds,
            storage.rebuild_ns,
            storage.peak_neighbor_entries,
            elapsed,
        ),
    )?;
    outputs.complete(dt, steps)?;
    Ok(())
}
