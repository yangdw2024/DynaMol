//! Optional thermodynamic/pressure sidecar loading and block-statistics aggregation.

use super::outputs::InteractionEnergyRow;
use super::stats::BlockStats;
use serde_json::json;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

pub(crate) struct ThermoBlockSummary {
    pub(crate) mass_rho_blk: BlockStats,
    pub(crate) num_rho_blk: BlockStats,
    pub(crate) gamma_blk: BlockStats,
    pub(crate) temp_blk: BlockStats,
    pub(crate) press_blk: BlockStats,
    pub(crate) pzz_blk: BlockStats,
    pub(crate) epot_blk: BlockStats,
    pub(crate) p2_blk_map: serde_json::Map<String, serde_json::Value>,
    pub(crate) ie_blk_map: serde_json::Map<String, serde_json::Value>,
    pub(crate) block_rows: Vec<(String, String, BlockStats)>,
}

pub(crate) struct ThermoInputs<'a> {
    pub(crate) path: &'a Path,
    pub(crate) thermo_path: Option<PathBuf>,
    pub(crate) frame_meta: &'a [(u64, f64, u64, usize)],
    pub(crate) eq_skip: f64,
    pub(crate) n_interfaces: usize,
    pub(crate) req_blocks: Option<usize>,
    pub(crate) mass_density_series: &'a [f64],
    pub(crate) num_density_series: &'a [f64],
    pub(crate) fvr_pct_blk: &'a BlockStats,
    pub(crate) orient_series: &'a BTreeMap<String, Vec<(f64, f64, f64, f64)>>,
    pub(crate) ie_rows: &'a [InteractionEnergyRow],
    pub(crate) ie_series: &'a BTreeMap<String, Vec<(f64, f64, f64, f64)>>,
}

pub(crate) fn compute_thermo_and_blocks(
    inputs: ThermoInputs<'_>,
) -> Result<ThermoBlockSummary, String> {
    let ThermoInputs {
        path,
        thermo_path,
        frame_meta,
        eq_skip,
        n_interfaces,
        req_blocks,
        mass_density_series,
        num_density_series,
        fvr_pct_blk,
        orient_series,
        ie_rows,
        ie_series,
    } = inputs;

// Optional thermodynamic/pressure sidecar or --thermo JSON for interfacial tension & thermodynamic block stats
let effective_thermo = thermo_path.or_else(|| {
    let sidecar = PathBuf::from(format!("{}.thermo.json", path.display()));
    sidecar.is_file().then_some(sidecar)
});
let mut gamma_series = Vec::new();
let mut temp_series = Vec::new();
let mut press_series = Vec::new();
let mut pxx_series = Vec::new();
let mut pyy_series = Vec::new();
let mut pzz_series = Vec::new();
let mut epot_series = Vec::new();
let mut thermo_eq_skip = eq_skip;
if let Some(ref tp) = effective_thermo {
    let raw = fs::read_to_string(tp).map_err(|e| format!("read {}: {e}", tp.display()))?;
    let val: serde_json::Value =
        serde_json::from_str(&raw).map_err(|e| format!("parse {}: {e}", tp.display()))?;
    if let Some(arr) = val.get("trajectory").and_then(|v| v.as_array()) {
        let mut by_step: BTreeMap<u64, &serde_json::Value> = BTreeMap::new();
        let mut fallback_recs: Vec<&serde_json::Value> = Vec::with_capacity(arr.len());
        for rec in arr {
            if let Some(st) = rec.get("step").and_then(|v| v.as_u64()) {
                by_step.insert(st, rec);
            } else {
                fallback_recs.push(rec);
            }
        }
        if !by_step.is_empty() && fallback_recs.is_empty() {
            fallback_recs.extend(by_step.values().copied());
        }
        let matched: Vec<&serde_json::Value> = frame_meta
            .iter()
            .filter_map(|&(f_step, f_time_ps, _, _)| {
                by_step.get(&f_step).copied().filter(|rec| {
                    rec.get("time_ps")
                        .and_then(|v| v.as_f64())
                        .is_none_or(|t| (t - f_time_ps).abs() <= 1e-2)
                })
            })
            .collect();
        let selected = if matched.len() >= 2 {
            thermo_eq_skip = 0.0;
            matched
        } else {
            fallback_recs
        };
        for rec in selected {
            let p_diag = rec.get("pressure_diag_bar").and_then(|v| v.as_array());
            let box_d = rec.get("box_diag").and_then(|v| v.as_array());
            if let (Some(pd), Some(bd)) = (p_diag, box_d)
                && pd.len() == 3
                && bd.len() == 3
                && let (Some(pxx), Some(pyy), Some(pzz), Some(lz)) = (
                    pd[0].as_f64(),
                    pd[1].as_f64(),
                    pd[2].as_f64(),
                    bd[2].as_f64(),
                )
            {
                pxx_series.push(pxx);
                pyy_series.push(pyy);
                pzz_series.push(pzz);
                // Planar Kirkwood-Buff surface tension: gamma = (Lz / n_iface) * (Pzz - 0.5*(Pxx+Pyy)) * 0.1 mN/m
                let gamma = (lz / (n_interfaces as f64)) * (pzz - 0.5 * (pxx + pyy)) * 0.1;
                gamma_series.push(gamma);
            }
            if let Some(t) = rec.get("temperature_k").and_then(|v| v.as_f64()) {
                temp_series.push(t);
            }
            if let Some(p) = rec.get("pressure_bar").and_then(|v| v.as_f64()) {
                press_series.push(p);
            }
            if let Some(u) = rec.get("potential_kj").and_then(|v| v.as_f64()) {
                epot_series.push(u);
            }
        }
    }
}

let mass_rho_blk = BlockStats::from_series(mass_density_series, req_blocks, 0.0);
let num_rho_blk = BlockStats::from_series(num_density_series, req_blocks, 0.0);
let gamma_blk = BlockStats::from_series(&gamma_series, req_blocks, thermo_eq_skip);
let temp_blk = BlockStats::from_series(&temp_series, req_blocks, thermo_eq_skip);
let press_blk = BlockStats::from_series(&press_series, req_blocks, thermo_eq_skip);
let pxx_blk = BlockStats::from_series(&pxx_series, req_blocks, thermo_eq_skip);
let pyy_blk = BlockStats::from_series(&pyy_series, req_blocks, thermo_eq_skip);
let pzz_blk = BlockStats::from_series(&pzz_series, req_blocks, thermo_eq_skip);
let epot_blk = BlockStats::from_series(&epot_series, req_blocks, thermo_eq_skip);

let mut block_rows: Vec<(String, String, BlockStats)> = Vec::new();
if mass_rho_blk.n_samples > 0 {
    block_rows.push(("mass_density".into(), "g/cm^3".into(), mass_rho_blk.clone()));
}
if num_rho_blk.n_samples > 0 {
    block_rows.push(("number_density".into(), "atoms/nm^3".into(), num_rho_blk.clone()));
}
if fvr_pct_blk.n_samples > 0 {
    block_rows.push(("fvr_pct".into(), "%".into(), fvr_pct_blk.clone()));
}
let mut p2_blk_map = serde_json::Map::new();
for (tname, vec_o) in orient_series {
    let p2s: Vec<f64> = vec_o.iter().map(|x| x.3).collect();
    let blk = BlockStats::from_series(&p2s, req_blocks, 0.0);
    p2_blk_map.insert(tname.clone(), blk.to_json());
    block_rows.push((format!("hermans_p2_{tname}"), "dimensionless".into(), blk));
}
let mut ie_blk_map = serde_json::Map::new();
for row in ie_rows {
    let pkey = &row.pair;
    if let Some(series) = ie_series.get(pkey) {
        let lj_s: Vec<f64> = series.iter().map(|x| x.0).collect();
        let c_s: Vec<f64> = series.iter().map(|x| x.1).collect();
        let t_s: Vec<f64> = series.iter().map(|x| x.2).collect();
        let blk_t = BlockStats::from_series(&t_s, req_blocks, 0.0);
        let blk_lj = BlockStats::from_series(&lj_s, req_blocks, 0.0);
        let blk_c = BlockStats::from_series(&c_s, req_blocks, 0.0);
        ie_blk_map.insert(
            pkey.clone(),
            json!({
                "lj_sr": blk_lj.to_json(),
                "coul_sr": blk_c.to_json(),
                "total_sr": blk_t.to_json(),
            }),
        );
        block_rows.push((format!("e_int_total_{pkey}"), "kJ/mol".into(), blk_t));
        block_rows.push((format!("e_int_lj_{pkey}"), "kJ/mol".into(), blk_lj));
        block_rows.push((format!("e_int_coul_{pkey}"), "kJ/mol".into(), blk_c));
    }
}
if gamma_blk.n_samples > 0 {
    block_rows.push(("surface_tension_gamma".into(), "mN/m".into(), gamma_blk.clone()));
    block_rows.push(("pressure_xx".into(), "bar".into(), pxx_blk.clone()));
    block_rows.push(("pressure_yy".into(), "bar".into(), pyy_blk.clone()));
    block_rows.push(("pressure_zz".into(), "bar".into(), pzz_blk.clone()));
}
if press_blk.n_samples > 0 {
    block_rows.push(("pressure_iso".into(), "bar".into(), press_blk.clone()));
}
if temp_blk.n_samples > 0 {
    block_rows.push(("temperature".into(), "K".into(), temp_blk.clone()));
}
if epot_blk.n_samples > 0 {
    block_rows.push(("potential_energy".into(), "kJ/mol".into(), epot_blk.clone()));
}

    Ok(ThermoBlockSummary {
        mass_rho_blk,
        num_rho_blk,
        gamma_blk,
        temp_blk,
        press_blk,
        pzz_blk,
        epot_blk,
        p2_blk_map,
        ie_blk_map,
        block_rows,
    })
}
