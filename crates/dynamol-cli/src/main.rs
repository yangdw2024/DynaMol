#![recursion_limit = "256"]
mod analyze;
mod bonded;
mod ecosystem;
mod export;
mod inspect;
pub use dynamol_sampling::mbar;
#[cfg(feature = "cuda")]
mod minimize;
mod molecular;
mod molecular_nve;
pub use dynamol_transport as morphology;
mod nve;
mod remd;
mod rerun;
mod run;
pub use dynamol_sampling::wham;
mod workflow;
use std::{env, path::Path, process::ExitCode};

fn print_usage() {
    println!(
        "DynaMol — Clean-room Rust + CUDA Molecular Dynamics Engine for OPV Films & Blends

USAGE:
  dynamol <SUBCOMMAND> [OPTIONS]

CORE SUBCOMMANDS:
  run             Run full-force-field MD on CPU (f64) or CUDA (--device cuda --fast|--deterministic)
  resume          Resume MD bit-exactly from a checksummed atomic checkpoint (--checkpoint-in)
  rerun           Recompute frame-by-frame energies, forces, and virials on .xtc or .dmtj trajectories
  workflow        Execute declarative multi-stage MD plan (minimize -> NVT -> NPT -> evaporation -> annealing)
  run-bundle      Execute portable OPV ecosystem bundle (dynamol.run_bundle.v1 -> telemetry.jsonl + .xvg + molnova.scene.v1)
  inspect-bundle  Validate dynamol.run_bundle.v1 manifest, zero-drive-path #include rules, and SHA-256 provenance chain
  analyze         Compute OPV observables from .dmtj or .xtc (IE, FVR, rho(z), selective pi-pi RDF, MSD/D, P2)
  transport       Compute OPV 3D domain purity, pi-pi percolation & Marcus kMC mobility (--morphology-adv --transport)
  wham            Reconstruct PMF free energy profiles with bootstrap error bars from Umbrella Sampling windows
  mbar            Multi-state MBAR / BAR / TI free energy estimator with overlap matrix & bootstrap errors
  remd            Native Replica Exchange MD (T-REMD & alchemical lambda-HREX with u_nk export for MBAR)
  export          Export .dmtj or GROMACS .xtc trajectories to .gro / .pdb / .xtc for GROMACS / MolNova / VMD
  inspect         Validate and summarize GROMACS .gro + .top/.itp molecular topologies

DIAGNOSTIC & BENCHMARK SUBCOMMANDS:
  point           Single-point LJ evaluation (cpu | oracle | cuda-f64 | cuda-tiled-f64 | cuda-tiled-mixed)
  bonded-point    Single-point bonded force field evaluation
  molecular-point Single-point molecular nonbonded evaluation
  molecular-nve   Short molecular NVE trajectory check
  nve             Single-component LJ NVE benchmark
  minimize        CUDA soft-core energy minimization (requires --features cuda)

Run `dynamol <subcommand>` without arguments for subcommand-specific flags."
    );
}

fn run() -> Result<(), String> {
    let args: Vec<_> = env::args().skip(1).collect();
    if args.is_empty()
        || args
            .first()
            .is_some_and(|s| matches!(s.as_str(), "-h" | "--help" | "help"))
    {
        print_usage();
        return Ok(());
    }
    if args.first().is_some_and(|s| s == "--version" || s == "-V") {
        println!("dynamol {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    if args.first().is_some_and(|s| s == "workflow") {
        return workflow::run(&args[1..]);
    }
    if args.first().is_some_and(|s| s == "run-bundle") {
        return ecosystem::run_bundle_cli(&args[1..]);
    }
    if args.first().is_some_and(|s| s == "inspect-bundle") {
        return ecosystem::run_inspect_bundle_cli(&args[1..]);
    }
    if args.first().is_some_and(|s| s == "wham") {
        return wham::run(&args[1..]);
    }
    if args.first().is_some_and(|s| s == "mbar") {
        return mbar::run(&args[1..]);
    }
    if args.first().is_some_and(|s| s == "remd") {
        return remd::run(&args[1..]);
    }
    if args.first().is_some_and(|s| s == "analyze") {
        return analyze::run(&args[1..]);
    }
    if args.first().is_some_and(|s| s == "transport") {
        let usage = "usage: dynamol transport <traj.dmtj|traj.xtc> --top <system.top> [--kmc-mode single|multi|exciton|bipolar|all] [--dynamic-disorder] [--vib-spectrum] [--tlt-kpm-threshold 1200] [--tlt-kpm-order 256] [--tlt-kpm-vectors 16] [--polarizable] [--dynamic-coulomb] [--voxel-nm 0.5] [--perc-cutoff 0.7] [--lambda-hole 0.20] [--lambda-elec 0.25] [--v0 0.05] [--beta 5.0] [--coupling-json <file.json>] [--csv-dir <dir>]";
        if args.get(1).is_some_and(|s| matches!(s.as_str(), "-h" | "--help" | "help")) {
            println!("{usage}");
            return Ok(());
        }
        if args.len() < 2 {
            return Err(usage.into());
        }
        let mut fwd: Vec<String> = args[1..].to_vec();
        fwd.push("--morphology-adv".to_string());
        fwd.push("--transport".to_string());
        return analyze::run(&fwd);
    }
    if args.first().is_some_and(|s| s == "export") {
        return export::run(&args[1..]);
    }
    if args.first().is_some_and(|s| s == "run") {
        return run::run_cli(false, &args[1..]);
    }
    if args.first().is_some_and(|s| s == "resume") {
        return run::run_cli(true, &args[1..]);
    }
    if args.first().is_some_and(|s| s == "rerun") {
        return rerun::run(&args[1..]);
    }
    if args.first().is_some_and(|s| s == "molecular-point") {
        return molecular::run(molecular::Operation::Point, &args[1..]);
    }
    if args.first().is_some_and(|s| s == "molecular-nve") {
        return molecular::run(molecular::Operation::Nve, &args[1..]);
    }
    if args.first().is_some_and(|s| s == "bonded-point") {
        return bonded::run(&args[1..]);
    }
    if args.first().is_some_and(|s| s == "inspect") {
        return inspect::run(&args[1..]);
    }
    if args.first().is_some_and(|s| s == "nve") {
        return nve::run(&args[1..]).map_err(|e| e.to_string());
    }
    if args.first().is_some_and(|s| s == "minimize") {
        #[cfg(feature = "cuda")]
        return minimize::run(&args[1..]).map_err(|e| e.to_string());
        #[cfg(not(feature = "cuda"))]
        return Err("CUDA soft-core minimization requires building with --features cuda".into());
    }
    let [op, backend, path, options @ ..] = args.as_slice() else {
        return Err(
            "usage: dynamol point <cpu|oracle|cuda-f64|cuda-tiled-f64|cuda-tiled-mixed> <input.lj> | molecular-point ... | molecular-nve ... | bonded-point ... | nve ... | minimize ... | inspect --gro FRAME --top SYSTEM [--atom N] [--details]"
                .into(),
        );
    };
    if op != "point" {
        return Err(format!("unknown operation {op}"));
    }
    let (cell, positions, lj) = dynamol_cli::load(Path::new(path))?;
    let out = match (backend.as_str(), options) {
        ("cpu", []) => dynamol_cpu::evaluate(cell, &positions, lj),
        ("oracle", []) => dynamol_oracle::evaluate(cell, &positions, lj),
        #[cfg(feature = "cuda")]
        ("cuda-f64", []) => dynamol_cuda::evaluate_f64(cell, &positions, lj),
        #[cfg(feature = "cuda")]
        ("cuda-tiled-f64", []) => dynamol_cuda::evaluate_tiled_f64(cell, &positions, lj),
        #[cfg(feature = "cuda")]
        ("cuda-tiled-mixed", []) => dynamol_cuda::evaluate_tiled_mixed(cell, &positions, lj),
        #[cfg(feature = "cuda")]
        ("cuda-softcore", [alpha, lambda]) => dynamol_cuda::evaluate_softcore(
            cell, &positions, lj, alpha.parse().map_err(|_| "invalid soft-core alpha")?,
            lambda.parse().map_err(|_| "invalid soft-core lambda")?,
        ),
        ("cuda-softcore", _) => return Err("usage: dynamol point cuda-softcore <input.lj> <alpha> <lambda> (requires --features cuda)".into()),
        _ => {
            return Err(format!(
                "unknown point backend or arguments: {backend}; CUDA backends require --features cuda"
            ));
        }
    }?;
    println!("energy {:.17e}", out.energy);
    for (i, [x, y, z]) in out.forces.iter().enumerate() {
        println!("force {i} {x:.17e} {y:.17e} {z:.17e}");
    }
    for (i, [x, y, z]) in out.virial.iter().enumerate() {
        println!("virial {i} {x:.17e} {y:.17e} {z:.17e}");
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
