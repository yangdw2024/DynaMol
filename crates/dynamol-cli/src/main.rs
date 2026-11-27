mod nve;
use std::{env, path::Path, process::ExitCode};

fn run() -> Result<(), String> {
    let args: Vec<_> = env::args().skip(1).collect();
    if args.first().is_some_and(|s| s == "nve") {
        return nve::run(&args[1..]).map_err(|e| e.to_string());
    }
    let [op, backend, path] = args.as_slice() else {
        return Err(
            "usage: dynamol point <cpu|oracle|cuda-f64|cuda-tiled-f64|cuda-tiled-mixed> <input.lj>"
                .into(),
        );
    };
    if op != "point" {
        return Err(format!("unknown operation {op}"));
    }
    let (cell, positions, lj) = dynamol_cli::load(Path::new(path))?;
    let evaluate = match backend.as_str() {
        "cpu" => dynamol_cpu::evaluate,
        "oracle" => dynamol_oracle::evaluate,
        #[cfg(feature = "cuda")]
        "cuda-f64" => dynamol_cuda::evaluate_f64,
        #[cfg(feature = "cuda")]
        "cuda-tiled-f64" => dynamol_cuda::evaluate_tiled_f64,
        #[cfg(feature = "cuda")]
        "cuda-tiled-mixed" => dynamol_cuda::evaluate_tiled_mixed,
        _ => {
            return Err(format!(
                "unknown point backend {backend}; CUDA backends require --features cuda"
            ));
        }
    };
    let out = evaluate(cell, &positions, lj)?;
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
