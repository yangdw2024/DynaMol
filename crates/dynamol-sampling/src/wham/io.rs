//! Input parsers and glob expansion for WHAM `windows.json` and `pmf_*.csv` datasets.

use super::UmbrellaWindow;
use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};

fn simple_glob_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star_p, mut star_t) = (None, 0usize);
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_p = Some(pi);
            pi += 1;
            star_t = ti;
        } else if let Some(sp) = star_p {
            pi = sp + 1;
            star_t += 1;
            ti = star_t;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

pub(super) fn expand_input_spec(spec: &str) -> Result<Vec<PathBuf>, String> {
    let mut out = Vec::new();
    for token in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        if token.contains('*') || token.contains('?') {
            let p = Path::new(token);
            let dir = p
                .parent()
                .filter(|d| !d.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            let pat = p
                .file_name()
                .and_then(|s| s.to_str())
                .ok_or_else(|| format!("invalid glob pattern '{token}'"))?;
            let entries = fs::read_dir(dir)
                .map_err(|e| format!("failed to read directory {}: {e}", dir.display()))?;
            let mut matched = Vec::new();
            for entry in entries.flatten() {
                if let Some(name) = entry.file_name().to_str()
                    && simple_glob_match(pat, name)
                {
                    matched.push(entry.path());
                }
            }
            matched.sort();
            if matched.is_empty() {
                return Err(format!("glob '{token}' matched 0 files"));
            }
            out.extend(matched);
        } else {
            out.push(PathBuf::from(token));
        }
    }
    Ok(out)
}

pub(super) fn load_pmf_csv(path: &Path, default_k: Option<f64>) -> Result<UmbrellaWindow, String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    let mut samples = Vec::new();
    let mut z0_opt: Option<f64> = None;
    let mut k_sum = 0.0f64;
    let mut k_cnt = 0usize;
    let mut header_k: Option<f64> = None;

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('#') || line.starts_with('@') {
            for tok in line.split_whitespace() {
                if let Some(v) = tok.strip_prefix("z0=").or_else(|| tok.strip_prefix("x0="))
                    && let Ok(parsed) = v.parse::<f64>()
                {
                    z0_opt = Some(parsed);
                } else if let Some(v) = tok.strip_prefix("k=")
                    && let Ok(parsed) = v.parse::<f64>()
                {
                    header_k = Some(parsed);
                }
            }
            continue;
        }
        if line.starts_with("step,") || line.starts_with("time") {
            continue;
        }
        let cols: Vec<&str> = if line.contains(',') {
            line.split(',').map(str::trim).collect()
        } else {
            line.split_whitespace().collect()
        };
        if cols.len() >= 6 {
            // DynaMol --pmf-out format: step,time_ps,z_com_nm,z0_nm,u_umbrella_kj,force_z_kj_mol_nm
            let z: f64 = cols[2]
                .parse()
                .map_err(|_| format!("bad z_com_nm in {}: '{line}'", path.display()))?;
            let z0: f64 = cols[3]
                .parse()
                .map_err(|_| format!("bad z0_nm in {}: '{line}'", path.display()))?;
            let u: f64 = cols[4]
                .parse()
                .map_err(|_| format!("bad u_umbrella_kj in {}: '{line}'", path.display()))?;
            samples.push(z);
            z0_opt = Some(z0);
            let dz = z - z0;
            if dz.abs() > 1e-7 && u >= 0.0 {
                k_sum += 2.0 * u / (dz * dz);
                k_cnt += 1;
            }
        } else if cols.len() == 2 {
            // Generic 2-column: time, coord
            let x: f64 = cols[1]
                .parse()
                .map_err(|_| format!("bad coord in {}: '{line}'", path.display()))?;
            samples.push(x);
        } else if cols.len() == 1 {
            let x: f64 = cols[0]
                .parse()
                .map_err(|_| format!("bad coord in {}: '{line}'", path.display()))?;
            samples.push(x);
        }
    }

    let center = z0_opt.ok_or_else(|| {
        format!(
            "could not infer umbrella center z0 from {} (use windows.json or # z0=... header)",
            path.display()
        )
    })?;
    let k = if let Some(hk) = header_k {
        hk
    } else if k_cnt > 0 {
        k_sum / (k_cnt as f64)
    } else if let Some(dk) = default_k {
        dk
    } else {
        return Err(format!(
            "could not infer force constant k from {} (pass --k or use windows.json)",
            path.display()
        ));
    };

    Ok(UmbrellaWindow {
        center,
        k,
        samples,
        label: path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("window")
            .to_string(),
    })
}

pub(super) fn load_windows_json(
    path: &Path,
    periodic_override: &mut Option<f64>,
    temp_override: Option<&mut f64>,
) -> Result<Vec<UmbrellaWindow>, String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    let val: Value = serde_json::from_str(&text)
        .map_err(|e| format!("invalid JSON in {}: {e}", path.display()))?;
    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));

    let arr = if let Some(a) = val.as_array() {
        a
    } else if let Some(obj) = val.as_object() {
        if periodic_override.is_none()
            && let Some(p) = obj.get("periodic").and_then(Value::as_f64)
        {
            *periodic_override = Some(p);
        }
        if let Some(t_out) = temp_override
            && let Some(tk) = obj.get("temperature_k").and_then(Value::as_f64)
            && tk.is_finite()
            && tk > 0.0
        {
            *t_out = tk;
        }
        obj.get("windows")
            .and_then(Value::as_array)
            .ok_or_else(|| format!("{} missing 'windows' array", path.display()))?
    } else {
        return Err(format!("{} must be a JSON object or array", path.display()));
    };

    let mut windows = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let obj = item
            .as_object()
            .ok_or_else(|| format!("window[{idx}] must be a JSON object"))?;
        let center = obj
            .get("z0")
            .or_else(|| obj.get("x0"))
            .or_else(|| obj.get("center"))
            .and_then(Value::as_f64);
        let k = obj
            .get("k")
            .or_else(|| obj.get("force_constant"))
            .and_then(Value::as_f64);
        let label = obj
            .get("label")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| format!("win_{idx}"));

        if let Some(samples_arr) = obj.get("samples").and_then(Value::as_array) {
            let mut samples = Vec::with_capacity(samples_arr.len());
            for v in samples_arr {
                samples.push(
                    v.as_f64()
                        .ok_or_else(|| format!("non-numeric sample in window[{idx}]"))?,
                );
            }
            windows.push(UmbrellaWindow {
                center: center.ok_or_else(|| format!("window[{idx}] missing z0/x0/center"))?,
                k: k.ok_or_else(|| format!("window[{idx}] missing k"))?,
                samples,
                label,
            });
        } else if let Some(csv_rel) = obj
            .get("csv")
            .or_else(|| obj.get("file"))
            .or_else(|| obj.get("path"))
            .and_then(Value::as_str)
        {
            let csv_path = {
                let p = PathBuf::from(csv_rel);
                if p.is_absolute() { p } else { base_dir.join(p) }
            };
            let mut w = load_pmf_csv(&csv_path, k)?;
            if let Some(c) = center {
                w.center = c;
            }
            if let Some(kv) = k {
                w.k = kv;
            }
            w.label = label;
            windows.push(w);
        } else {
            return Err(format!(
                "window[{idx}] must specify either 'samples' array or 'csv'/'file'/'path'"
            ));
        }
    }
    Ok(windows)
}
