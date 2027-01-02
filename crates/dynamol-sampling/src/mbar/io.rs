//! Input parsers for `u_nk.json` and `dhdl_*.csv` free-energy datasets.

use super::{MultiStateDataset, StateMetadata};
use crate::KB;
use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};

/// Load a `MultiStateDataset` from a `u_nk.json` file.
pub fn load_unk_json(path: &Path, default_temp_k: f64, discard_frac: f64) -> Result<MultiStateDataset, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    let val: Value = serde_json::from_str(&raw)
        .map_err(|e| format!("invalid JSON in {}: {e}", path.display()))?;
    let temp_k = val
        .get("temperature_k")
        .and_then(|v| v.as_f64())
        .unwrap_or(default_temp_k);
    if !(temp_k.is_finite() && temp_k > 0.0) {
        return Err(format!("{}: temperature_k must be finite and > 0", path.display()));
    }
    if !(discard_frac.is_finite() && (0.0..1.0).contains(&discard_frac)) {
        return Err("discard_frac must be finite and in [0.0, 1.0)".into());
    }
    let beta = 1.0 / (KB * temp_k);

    let n_k: Vec<usize> = val
        .get("n_k")
        .and_then(|v| v.as_array())
        .ok_or_else(|| format!("{}: missing integer array `n_k`", path.display()))?
        .iter()
        .map(|v| {
            v.as_u64()
                .map(|u| u as usize)
                .ok_or_else(|| "invalid entry in n_k".to_string())
        })
        .collect::<Result<Vec<_>, _>>()?;
    let k_states = n_k.len();

    let states: Vec<StateMetadata> = if let Some(arr) = val.get("states").and_then(|v| v.as_array()) {
        arr.iter()
            .enumerate()
            .map(|(i, s)| StateMetadata {
                index: i,
                lambda_vdw: s.get("lambda_vdw").and_then(|v| v.as_f64()).unwrap_or(0.0),
                lambda_coul: s.get("lambda_coul").and_then(|v| v.as_f64()).unwrap_or(0.0),
                label: s
                    .get("label")
                    .and_then(|v| v.as_str())
                    .map(String::from)
                    .unwrap_or_else(|| format!("state_{i}")),
            })
            .collect()
    } else {
        (0..k_states)
            .map(|i| StateMetadata {
                index: i,
                lambda_vdw: (i as f64) / ((k_states.saturating_sub(1)).max(1) as f64),
                lambda_coul: 0.0,
                label: format!("state_{i}"),
            })
            .collect()
    };

    let (raw_mat, scale) = if let Some(arr) = val.get("u_nk").and_then(|v| v.as_array()) {
        (arr, 1.0)
    } else if let Some(arr) = val.get("u_kj_mol").and_then(|v| v.as_array()) {
        (arr, beta)
    } else {
        return Err(format!("{}: missing `u_nk` (reduced) or `u_kj_mol` matrix", path.display()));
    };

    let mut all_rows = Vec::with_capacity(raw_mat.len());
    for (r_idx, r) in raw_mat.iter().enumerate() {
        let cols = r
            .as_array()
            .ok_or_else(|| format!("row {r_idx} is not an array"))?;
        if cols.len() != k_states {
            return Err(format!("row {r_idx} len {} != {k_states}", cols.len()));
        }
        let mut row = Vec::with_capacity(k_states);
        for c in cols {
            let v = c
                .as_f64()
                .ok_or_else(|| format!("non-numeric entry in row {r_idx}"))?;
            row.push(v * scale);
        }
        all_rows.push(row);
    }
    let expected_n: usize = n_k.iter().sum();
    if all_rows.len() != expected_n {
        return Err(format!(
            "sum(n_k) = {expected_n} does not match u_nk row count {}",
            all_rows.len()
        ));
    }

    // Apply per-state equilibration discard_frac
    let mut kept_n_k = Vec::with_capacity(k_states);
    let mut kept_u_nk = Vec::new();
    let mut offset = 0usize;
    for &nk in &n_k {
        let drop_n = ((nk as f64) * discard_frac.clamp(0.0, 0.9)).floor() as usize;
        let keep = nk.saturating_sub(drop_n);
        kept_n_k.push(keep);
        for row in &all_rows[(offset + drop_n)..(offset + nk)] {
            kept_u_nk.push(row.clone());
        }
        offset += nk;
    }

    if states.len() != k_states {
        return Err(format!(
            "{}: states length ({}) != n_k length ({k_states})",
            path.display(),
            states.len()
        ));
    }

    Ok(MultiStateDataset {
        temperature_k: temp_k,
        states,
        n_k: kept_n_k,
        u_nk: kept_u_nk,
        dhdl_vdw_per_state: Vec::new(),
        dhdl_coul_per_state: Vec::new(),
    })
}

/// Load a `MultiStateDataset` from per-window `dhdl_*.csv` files produced by `dynamol run`.
pub fn load_dhdl_csvs(
    paths: &[PathBuf],
    temperature_k: f64,
    discard_frac: f64,
) -> Result<MultiStateDataset, String> {
    if paths.len() < 2 {
        return Err("at least 2 window CSV files are required".into());
    }
    if !(temperature_k.is_finite() && temperature_k > 0.0) {
        return Err("temperature_k must be finite and > 0".into());
    }
    if !(discard_frac.is_finite() && (0.0..1.0).contains(&discard_frac)) {
        return Err("discard_frac must be finite and in [0.0, 1.0)".into());
    }
    let beta = 1.0 / (KB * temperature_k);
    let mut states = Vec::with_capacity(paths.len());
    let mut n_k = Vec::with_capacity(paths.len());
    let mut u_nk = Vec::new();
    let mut dhdl_vdw_per_state = Vec::with_capacity(paths.len());
    let mut dhdl_coul_per_state = Vec::with_capacity(paths.len());
    let mut expected_u_cols: Option<usize> = None;

    for (win_idx, path) in paths.iter().enumerate() {
        let text = fs::read_to_string(path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        let mut header_cols: Vec<String> = Vec::new();
        let mut rows: Vec<Vec<f64>> = Vec::new();
        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            if header_cols.is_empty() {
                header_cols = trimmed.split(',').map(|s| s.trim().to_string()).collect();
                continue;
            }
            let vals: Result<Vec<f64>, _> = trimmed
                .split(',')
                .map(|s| s.trim().parse::<f64>())
                .collect();
            if let Ok(v) = vals
                && v.len() == header_cols.len()
            {
                rows.push(v);
            }
        }
        if rows.is_empty() {
            return Err(format!("{}: no numeric data rows found", path.display()));
        }
        let col_lv = header_cols.iter().position(|c| c == "lambda_vdw");
        let col_lc = header_cols.iter().position(|c| c == "lambda_coul");
        let col_dhdl_vdw = header_cols.iter().position(|c| c == "dhdl_vdw_kj_mol");
        let col_dhdl_coul = header_cols.iter().position(|c| c == "dhdl_coul_kj_mol");
        let col_dhdl_tot = header_cols.iter().position(|c| c == "dhdl_total_kj_mol");
        let mut u_cols_indexed: Vec<(usize, usize)> = header_cols
            .iter()
            .enumerate()
            .filter_map(|(i, c)| {
                let mid = c.strip_prefix("u_state_")?.strip_suffix("_kj_mol")?;
                let k = mid.parse::<usize>().ok()?;
                Some((k, i))
            })
            .collect();
        u_cols_indexed.sort_by_key(|&(k, _)| k);
        let u_cols: Vec<usize> = u_cols_indexed.into_iter().map(|(_, i)| i).collect();

        if let Some(prev) = expected_u_cols {
            if prev != u_cols.len() {
                return Err(format!(
                    "{}: inconsistent u_state_* column count ({} vs {prev})",
                    path.display(),
                    u_cols.len()
                ));
            }
        } else {
            expected_u_cols = Some(u_cols.len());
        }

        let lv = col_lv.map_or(0.0, |c| rows[0][c]);
        let lc = col_lc.map_or(0.0, |c| rows[0][c]);
        states.push(StateMetadata {
            index: win_idx,
            lambda_vdw: lv,
            lambda_coul: lc,
            label: path
                .file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| format!("win_{win_idx}")),
        });

        let drop_n = ((rows.len() as f64) * discard_frac.clamp(0.0, 0.9)).floor() as usize;
        let kept = &rows[drop_n..];
        n_k.push(kept.len());

        let mut dhdl_v_vals = Vec::with_capacity(kept.len());
        let mut dhdl_c_vals = Vec::with_capacity(kept.len());
        for r in kept {
            if let Some(cv) = col_dhdl_vdw {
                dhdl_v_vals.push(r[cv]);
            } else if let Some(ct) = col_dhdl_tot {
                dhdl_v_vals.push(r[ct]);
            }
            if let Some(cc) = col_dhdl_coul {
                dhdl_c_vals.push(r[cc]);
            }
            if !u_cols.is_empty() {
                let mut u_row = Vec::with_capacity(u_cols.len());
                for &uc in &u_cols {
                    u_row.push(r[uc] * beta);
                }
                u_nk.push(u_row);
            }
        }
        dhdl_vdw_per_state.push(dhdl_v_vals);
        dhdl_coul_per_state.push(dhdl_c_vals);
    }

    Ok(MultiStateDataset {
        temperature_k,
        states,
        n_k,
        u_nk,
        dhdl_vdw_per_state,
        dhdl_coul_per_state,
    })
}

