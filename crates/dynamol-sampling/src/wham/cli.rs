//! CLI entry point and output writers for `dynamol wham`.

use super::io::{expand_input_spec, load_pmf_csv, load_windows_json};
use super::{WhamConfig, solve_wham};
use serde_json::{Value, json};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;

pub fn run(args: &[String]) -> Result<(), String> {
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        println!(
            "usage: dynamol wham --inputs <windows.json|pmf_*.csv> [--temp 300] [--bins 60] [--boot 50] [--periodic <period>] [--min <val>] [--max <val>] [--tol 1e-8] [--max-iter 100000] [--discard 0.0] [--k <default_k>] [--seed 20261110] [--out <pmf.csv>]"
        );
        return Ok(());
    }

    let mut input_specs: Vec<String> = Vec::new();
    let mut cfg = WhamConfig::default();
    let mut out_csv: Option<PathBuf> = None;
    let mut default_k: Option<f64> = None;
    let mut temp_explicit = false;

    let next = |i: usize| -> Result<&str, String> {
        args.get(i + 1)
            .map(String::as_str)
            .ok_or_else(|| format!("missing value for {}", args[i]))
    };

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--inputs" | "-i" => {
                input_specs.push(next(i)?.to_string());
                i += 2;
            }
            "--temp" | "-T" => {
                cfg.temperature_k = next(i)?.parse().map_err(|_| "bad --temp")?;
                temp_explicit = true;
                i += 2;
            }
            "--bins" => {
                cfg.bins = next(i)?.parse().map_err(|_| "bad --bins")?;
                i += 2;
            }
            "--boot" => {
                cfg.boot_samples = next(i)?.parse().map_err(|_| "bad --boot")?;
                i += 2;
            }
            "--periodic" => {
                cfg.periodic = Some(next(i)?.parse().map_err(|_| "bad --periodic")?);
                i += 2;
            }
            "--min" => {
                cfg.min_val = Some(next(i)?.parse().map_err(|_| "bad --min")?);
                i += 2;
            }
            "--max" => {
                cfg.max_val = Some(next(i)?.parse().map_err(|_| "bad --max")?);
                i += 2;
            }
            "--tol" => {
                cfg.tol_kj_mol = next(i)?.parse().map_err(|_| "bad --tol")?;
                i += 2;
            }
            "--max-iter" => {
                cfg.max_iter = next(i)?.parse().map_err(|_| "bad --max-iter")?;
                i += 2;
            }
            "--discard" => {
                cfg.discard_frac = next(i)?.parse().map_err(|_| "bad --discard")?;
                i += 2;
            }
            "--seed" => {
                cfg.seed = next(i)?.parse().map_err(|_| "bad --seed")?;
                i += 2;
            }
            "--k" => {
                default_k = Some(next(i)?.parse().map_err(|_| "bad --k")?);
                i += 2;
            }
            "--out" | "-o" => {
                out_csv = Some(PathBuf::from(next(i)?));
                i += 2;
            }
            other if !other.starts_with('-') => {
                input_specs.push(other.to_string());
                i += 1;
            }
            other => return Err(format!("unknown flag for `dynamol wham`: {other}")),
        }
    }

    if input_specs.is_empty() {
        return Err("missing --inputs <windows.json|pmf_*.csv>".into());
    }
    if let Some(k) = default_k
        && !(k.is_finite() && k >= 0.0)
    {
        return Err("WHAM --k must be finite and >= 0".into());
    }

    let mut windows = Vec::new();
    for spec in &input_specs {
        let paths = expand_input_spec(spec)?;
        for path in paths {
            let is_json = path
                .extension()
                .and_then(|s| s.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("json"));
            if is_json {
                let t_mut = if temp_explicit { None } else { Some(&mut cfg.temperature_k) };
                let mut w = load_windows_json(&path, &mut cfg.periodic, t_mut)?;
                windows.append(&mut w);
            } else {
                windows.push(load_pmf_csv(&path, default_k)?);
            }
        }
    }

    let res = solve_wham(&windows, &cfg)?;

    if let Some(ref csv_path) = out_csv {
        if let Some(parent) = csv_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create dir {}: {e}", parent.display()))?;
        }
        let f = File::create(csv_path)
            .map_err(|e| format!("failed to create {}: {e}", csv_path.display()))?;
        let mut w = BufWriter::new(f);
        writeln!(w, "bin_center,pmf_kj_mol,pmf_err_kj_mol,prob,count")
            .map_err(|e| format!("write error: {e}"))?;
        for b in &res.bins {
            let pmf_str = b
                .pmf_kj_mol
                .map(|v| format!("{v:.8}"))
                .unwrap_or_else(|| "NaN".to_string());
            let err_str = b
                .pmf_err_kj_mol
                .map(|v| format!("{v:.8}"))
                .unwrap_or_else(|| "0.0".to_string());
            writeln!(w, "{:.8},{},{},{:.10e},{}", b.center, pmf_str, err_str, b.prob, b.count)
                .map_err(|e| format!("write error: {e}"))?;
        }
        w.flush().map_err(|e| format!("write error: {e}"))?;
    }

    let bins_json: Vec<Value> = res
        .bins
        .iter()
        .map(|b| {
            json!({
                "center": b.center,
                "pmf_kj_mol": b.pmf_kj_mol,
                "pmf_err_kj_mol": b.pmf_err_kj_mol,
                "prob": b.prob,
                "count": b.count,
            })
        })
        .collect();

    let payload = json!({
        "temperature_k": cfg.temperature_k,
        "periodic": cfg.periodic,
        "num_windows": windows.len(),
        "total_samples": res.total_samples,
        "num_bins": res.bins.len(),
        "min_val": res.min_val,
        "max_val": res.max_val,
        "iterations": res.iterations,
        "converged": res.converged,
        "max_delta_kj_mol": res.max_delta_kj_mol,
        "boot_samples": cfg.boot_samples,
        "window_free_energies_kj_mol": res.window_free_energies_kj_mol,
        "pmf_csv": out_csv.as_ref().map(|p| p.display().to_string()),
        "bins": bins_json,
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?
    );
    Ok(())
}
