//! CLI entry point and output writers for `dynamol mbar`.

use super::{FreeEnergyMethod, MbarConfig, load_dhdl_csvs, load_unk_json, solve_free_energy};
use serde_json::json;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;

pub fn run(args: &[String]) -> Result<(), String> {
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        println!(
            "Usage: dynamol mbar --inputs <win0.csv,win1.csv,...|u_nk.json> [OPTIONS]

Multi-state Bennett Acceptance Ratio (MBAR), BAR, and TI free energy estimator.

OPTIONS:
  --inputs <paths>        Comma-separated dhdl/u_nk CSV files or a single u_nk.json file
  --input <path>          Add a single input file (repeatable)
  --method <mbar|bar|ti>  Free energy estimator (default: mbar)
  --temp <K>              Temperature in Kelvin (default: 300.0)
  --tol <float>           Convergence tolerance in dimensionless units (default: 1e-10)
  --max-iter <N>          Maximum self-consistent iterations (default: 100000)
  --boot <N>              Bootstrap resamples for total dG uncertainty (default: 50, 0 disables)
  --seed <u64>            Deterministic PRNG seed for bootstrap (default: 20261111)
  --discard-frac <f>      Fraction of initial samples to discard per window (default: 0.0)
  --overlap-warn <f>      Adjacent overlap warning threshold (default: 0.03)
  --out-csv <path>        Write per-state free energy profile CSV
  --out-json <path>       Write full JSON summary (including dG matrix & overlap matrix)"
        );
        return Ok(());
    }

    let mut inputs: Vec<PathBuf> = Vec::new();
    let mut cfg = MbarConfig::default();
    let mut temp_explicit = false;
    let mut out_csv: Option<PathBuf> = None;
    let mut out_json: Option<PathBuf> = None;

    let mut i = 0usize;
    let next = |idx: usize| -> Result<&str, String> {
        args.get(idx + 1)
            .map(String::as_str)
            .ok_or_else(|| format!("missing value after {}", args[idx]))
    };
    while i < args.len() {
        match args[i].as_str() {
            "--inputs" => {
                for p in next(i)?.split(',') {
                    let s = p.trim();
                    if !s.is_empty() {
                        inputs.push(PathBuf::from(s));
                    }
                }
                i += 2;
            }
            "--input" => {
                inputs.push(PathBuf::from(next(i)?));
                i += 2;
            }
            "--method" => {
                cfg.method = match next(i)?.to_ascii_lowercase().as_str() {
                    "mbar" => FreeEnergyMethod::Mbar,
                    "bar" => FreeEnergyMethod::Bar,
                    "ti" => FreeEnergyMethod::Ti,
                    other => return Err(format!("unknown --method '{other}' (expected mbar|bar|ti)")),
                };
                i += 2;
            }
            "--temp" => {
                cfg.temperature_k = next(i)?.parse().map_err(|_| "bad --temp")?;
                temp_explicit = true;
                i += 2;
            }
            "--tol" => {
                cfg.tol = next(i)?.parse().map_err(|_| "bad --tol")?;
                i += 2;
            }
            "--max-iter" => {
                cfg.max_iter = next(i)?.parse().map_err(|_| "bad --max-iter")?;
                i += 2;
            }
            "--boot" => {
                cfg.boot_samples = next(i)?.parse().map_err(|_| "bad --boot")?;
                i += 2;
            }
            "--seed" => {
                cfg.seed = next(i)?.parse().map_err(|_| "bad --seed")?;
                i += 2;
            }
            "--discard-frac" => {
                cfg.discard_frac = next(i)?.parse().map_err(|_| "bad --discard-frac")?;
                i += 2;
            }
            "--overlap-warn" => {
                cfg.overlap_warn_threshold = next(i)?.parse().map_err(|_| "bad --overlap-warn")?;
                i += 2;
            }
            "--out-csv" => {
                out_csv = Some(PathBuf::from(next(i)?));
                i += 2;
            }
            "--out-json" => {
                out_json = Some(PathBuf::from(next(i)?));
                i += 2;
            }
            other => return Err(format!("unknown option '{other}' for dynamol mbar")),
        }
    }

    if inputs.is_empty() {
        return Err("dynamol mbar requires --inputs <paths> or --input <path>".into());
    }
    if !(cfg.temperature_k.is_finite() && cfg.temperature_k > 0.0) {
        return Err("dynamol mbar: --temp must be finite and > 0".into());
    }
    if !(cfg.tol.is_finite() && cfg.tol > 0.0) {
        return Err("dynamol mbar: --tol must be finite and > 0".into());
    }
    if cfg.max_iter == 0 {
        return Err("dynamol mbar: --max-iter must be >= 1".into());
    }
    if !(cfg.discard_frac.is_finite() && (0.0..1.0).contains(&cfg.discard_frac)) {
        return Err("dynamol mbar: --discard-frac must be finite and in [0.0, 1.0)".into());
    }
    if !(cfg.overlap_warn_threshold.is_finite()
        && (0.0..=1.0).contains(&cfg.overlap_warn_threshold))
    {
        return Err("dynamol mbar: --overlap-warn must be finite and in [0.0, 1.0]".into());
    }

    let ds = if inputs.len() == 1
        && inputs[0]
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("json"))
    {
        load_unk_json(&inputs[0], cfg.temperature_k, cfg.discard_frac)?
    } else {
        load_dhdl_csvs(&inputs, cfg.temperature_k, cfg.discard_frac)?
    };
    if !temp_explicit {
        cfg.temperature_k = ds.temperature_k;
    }

    if matches!(cfg.method, FreeEnergyMethod::Mbar | FreeEnergyMethod::Bar) && ds.u_nk.is_empty() {
        return Err(
            "MBAR/BAR requires cross-state potential energies `u_nk` (run `dynamol run` with `--fep-eval-lambdas`, or use `--method ti`)".into(),
        );
    }

    let res = solve_free_energy(&ds, &cfg)?;

    if let Some(ref csv_path) = out_csv {
        if let Some(parent) = csv_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create dir {} failed: {e}", parent.display()))?;
        }
        let mut w = BufWriter::new(
            File::create(csv_path)
                .map_err(|e| format!("create {} failed: {e}", csv_path.display()))?,
        );
        writeln!(w, "state,label,lambda_vdw,lambda_coul,n_samples,dg_from_0_kj_mol,dg_err_kj_mol")
            .map_err(|e| e.to_string())?;
        for (k, st) in ds.states.iter().enumerate() {
            writeln!(
                w,
                "{},{},{:.6},{:.6},{},{:.10},{:.10}",
                k,
                st.label,
                st.lambda_vdw,
                st.lambda_coul,
                res.n_k[k],
                res.dg_from_0_kj_mol[k],
                res.dg_from_0_err_kj_mol[k],
            )
            .map_err(|e| e.to_string())?;
        }
        w.flush().map_err(|e| e.to_string())?;
    }

    let out_val = json!({
        "method": res.method.as_str(),
        "temperature_k": res.temperature_k,
        "n_states": res.n_states,
        "n_k": res.n_k,
        "f_k_reduced": res.f_k,
        "converged": res.converged,
        "iterations": res.iterations,
        "max_delta": res.max_delta,
        "total_dg_kj_mol": res.total_dg_kj_mol,
        "total_dg_err_kj_mol": res.total_dg_err_kj_mol,
        "total_dg_boot_err_kj_mol": res.dg_boot_err_total_kj_mol,
        "dg_from_0_kj_mol": res.dg_from_0_kj_mol,
        "dg_from_0_err_kj_mol": res.dg_from_0_err_kj_mol,
        "adjacent_dg_kj_mol": res.adjacent_dg_kj_mol,
        "adjacent_err_kj_mol": res.adjacent_err_kj_mol,
        "dg_matrix_kj_mol": res.dg_matrix_kj_mol,
        "dg_err_matrix_kj_mol": res.dg_err_matrix_kj_mol,
        "overlap_matrix": res.overlap_matrix,
        "overlap_warnings": res.overlap_warnings,
    });

    if let Some(ref json_path) = out_json {
        if let Some(parent) = json_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create dir {} failed: {e}", parent.display()))?;
        }
        fs::write(
            json_path,
            serde_json::to_string_pretty(&out_val).map_err(|e| e.to_string())?,
        )
        .map_err(|e| format!("write {} failed: {e}", json_path.display()))?;
    }

    println!(
        "{}",
        serde_json::to_string_pretty(&out_val).map_err(|e| e.to_string())?
    );
    Ok(())
}

