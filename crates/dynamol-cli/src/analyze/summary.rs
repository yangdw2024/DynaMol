//! Post-loop trajectory aggregation and JSON summary builders for `dynamol analyze`.

use super::fvr::linear_slope;
use super::outputs::InteractionEnergyRow;
use super::stats::BlockStats;
use serde_json::json;
use std::collections::BTreeMap;
use std::f64::consts::PI;

pub(crate) struct AnalyzeSummary {
    pub(crate) dz: f64,
    pub(crate) nf: f64,
    pub(crate) z_sem_vec: Vec<f64>,
    pub(crate) z_profile: Vec<serde_json::Value>,
    pub(crate) pi_pi_peak_r: f64,
    pub(crate) pi_pi_peak_g: f64,
    pub(crate) rdf: Vec<serde_json::Value>,
    pub(crate) sel_g_all: Vec<f64>,
    pub(crate) sel_g_pairs: BTreeMap<String, Vec<f64>>,
    pub(crate) sel_peaks_json: serde_json::Map<String, serde_json::Value>,
    pub(crate) ie_json: serde_json::Map<String, serde_json::Value>,
    pub(crate) ie_rows: Vec<InteractionEnergyRow>,
    pub(crate) fvr_pct_blk: BlockStats,
    pub(crate) fvr_json: serde_json::Value,
    pub(crate) msd_dt: Vec<f64>,
    pub(crate) msd_by_tmpl: BTreeMap<String, Vec<f64>>,
    pub(crate) msd_summary_json: serde_json::Map<String, serde_json::Value>,
    pub(crate) z_by_tmpl_json: serde_json::Map<String, serde_json::Value>,
    pub(crate) inter_contacts_json: serde_json::Map<String, serde_json::Value>,
    pub(crate) orientation_json: serde_json::Map<String, serde_json::Value>,
    pub(crate) component_dist_json: serde_json::Map<String, serde_json::Value>,
}

pub(crate) type MsdTrackEntry = (String, [f64; 3], [f64; 3], Vec<[f64; 3]>);

pub(crate) struct SummaryInputs<'a> {
    pub(crate) last_lz: f64,
    pub(crate) z_bins: usize,
    pub(crate) processed_frames: usize,
    pub(crate) z_frame_profiles: &'a [Vec<f64>],
    pub(crate) z_counts: &'a [f64],
    pub(crate) req_blocks: Option<usize>,
    pub(crate) dr: f64,
    pub(crate) rdf_counts: &'a [f64],
    pub(crate) all_rdf_norm_sum: f64,
    pub(crate) rdf_bins: usize,
    pub(crate) tmpl_frames: usize,
    pub(crate) sel_all_norm_sum: f64,
    pub(crate) sel_rdf_all: &'a [f64],
    pub(crate) sel_rdf_pairs: &'a BTreeMap<String, Vec<f64>>,
    pub(crate) sel_pair_norm_sum: &'a BTreeMap<String, f64>,
    pub(crate) ie_acc: &'a BTreeMap<String, (f64, f64)>,
    pub(crate) ie_min_mol_sum: &'a BTreeMap<String, f64>,
    pub(crate) ie_series: &'a BTreeMap<String, Vec<(f64, f64, f64, f64)>>,
    pub(crate) fvr_records: &'a [(u64, f64, f64, f64, f64)],
    pub(crate) fvr_spacing: f64,
    pub(crate) fvr_probe_nm: f64,
    pub(crate) msd_times: &'a [f64],
    pub(crate) msd_tracks: &'a BTreeMap<u64, MsdTrackEntry>,
    pub(crate) z_by_tmpl: &'a BTreeMap<String, Vec<f64>>,
    pub(crate) inter_contacts: &'a BTreeMap<String, u64>,
    pub(crate) orient_acc: &'a BTreeMap<String, (u64, u64, u64, f64, u64)>,
    pub(crate) orient_series: &'a BTreeMap<String, Vec<(f64, f64, f64, f64)>>,
    pub(crate) z_stats_by_tmpl: &'a BTreeMap<String, (f64, f64, u64, [u64; 3])>,
}

pub(crate) fn build_analyze_summary(inputs: SummaryInputs<'_>) -> AnalyzeSummary {
    let SummaryInputs {
        last_lz,
        z_bins,
        processed_frames,
        z_frame_profiles,
        z_counts,
        req_blocks,
        dr,
        rdf_counts,
        all_rdf_norm_sum,
        rdf_bins,
        tmpl_frames,
        sel_all_norm_sum,
        sel_rdf_all,
        sel_rdf_pairs,
        sel_pair_norm_sum,
        ie_acc,
        ie_min_mol_sum,
        ie_series,
        fvr_records,
        fvr_spacing,
        fvr_probe_nm,
        msd_times,
        msd_tracks,
        z_by_tmpl,
        inter_contacts,
        orient_acc,
        orient_series,
        z_stats_by_tmpl,
    } = inputs;

let dz = last_lz / (z_bins as f64);
let nf = processed_frames as f64;
let z_sem_vec: Vec<f64> = (0..z_bins)
    .map(|k| {
        let col: Vec<f64> = z_frame_profiles.iter().map(|r| r[k]).collect();
        BlockStats::from_series(&col, req_blocks, 0.0).sem
    })
    .collect();
let z_profile: Vec<_> = z_counts
    .iter()
    .enumerate()
    .map(|(k, &c)| {
        json!({
            "z_center_nm": (k as f64 + 0.5) * dz,
            "density_nm3": c / nf,
            "density_sem_nm3": z_sem_vec[k],
        })
    })
    .collect();

let mut pi_pi_peak_r = 0.0f64;
let mut pi_pi_peak_g = 0.0f64;
let rdf: Vec<_> = rdf_counts
    .iter()
    .enumerate()
    .map(|(k, &c)| {
        let r_lo = (k as f64) * dr;
        let r_hi = ((k + 1) as f64) * dr;
        let r_mid = 0.5 * (r_lo + r_hi);
        let shell_vol = (4.0 / 3.0) * PI * (r_hi.powi(3) - r_lo.powi(3));
        let g_r = if all_rdf_norm_sum > 0.0 {
            c / (all_rdf_norm_sum * shell_vol)
        } else {
            0.0
        };
        if (0.30..=0.45).contains(&r_mid) && g_r > pi_pi_peak_g {
            pi_pi_peak_g = g_r;
            pi_pi_peak_r = r_mid;
        }
        json!({
            "r_center_nm": r_mid,
            "g_r": g_r,
        })
    })
    .collect();

// Normalize selective intermolecular pi-pi stacking RDFs
let mut sel_g_all = vec![0.0f64; rdf_bins];
let mut sel_g_pairs: BTreeMap<String, Vec<f64>> = BTreeMap::new();
let mut sel_peaks_json = serde_json::Map::new();

if tmpl_frames > 0 && sel_all_norm_sum > 0.0 {
    let mut pk_r = 0.0;
    let mut pk_g = 0.0;
    for (k, &c) in sel_rdf_all.iter().enumerate() {
        let r_lo = (k as f64) * dr;
        let r_hi = ((k + 1) as f64) * dr;
        let r_mid = 0.5 * (r_lo + r_hi);
        let shell_vol = (4.0 / 3.0) * PI * (r_hi.powi(3) - r_lo.powi(3));
        let g = c / (sel_all_norm_sum * shell_vol);
        sel_g_all[k] = g;
        if (0.30..=0.45).contains(&r_mid) && g > pk_g {
            pk_g = g;
            pk_r = r_mid;
        }
    }
    sel_peaks_json.insert(
        "all_selected".into(),
        json!({"r_peak_nm": pk_r, "g_r_peak": pk_g}),
    );

    for (pkey, counts) in sel_rdf_pairs {
        let norm_sum = *sel_pair_norm_sum.get(pkey).unwrap_or(&0.0);
        if norm_sum <= 0.0 {
            continue;
        }
        let mut gvec = vec![0.0f64; rdf_bins];
        let mut pr = 0.0;
        let mut pg = 0.0;
        for (k, &c) in counts.iter().enumerate() {
            let r_lo = (k as f64) * dr;
            let r_hi = ((k + 1) as f64) * dr;
            let r_mid = 0.5 * (r_lo + r_hi);
            let shell_vol = (4.0 / 3.0) * PI * (r_hi.powi(3) - r_lo.powi(3));
            let g = c / (norm_sum * shell_vol);
            gvec[k] = g;
            if (0.30..=0.45).contains(&r_mid) && g > pg {
                pg = g;
                pr = r_mid;
            }
        }
        sel_peaks_json.insert(pkey.clone(), json!({"r_peak_nm": pr, "g_r_peak": pg}));
        sel_g_pairs.insert(pkey.clone(), gvec);
    }
}


// Interaction energy summary & block statistics per template pair
let mut ie_json = serde_json::Map::new();
let mut ie_rows: Vec<InteractionEnergyRow> = Vec::new();
if tmpl_frames > 0 {
    let tf = tmpl_frames as f64;
    for (pkey, &(sum_lj, sum_coul)) in ie_acc {
        let e_lj = sum_lj / tf;
        let e_coul = sum_coul / tf;
        let e_tot = e_lj + e_coul;
        let min_mol_sum = *ie_min_mol_sum.get(pkey).unwrap_or(&0.0);
        let per_mol_min = if min_mol_sum > 0.0 {
            (sum_lj + sum_coul) / min_mol_sum
        } else {
            0.0
        };
        let (st_lj, st_coul, st_tot, st_pm) = if let Some(series) = ie_series.get(pkey) {
            let lj_v: Vec<f64> = series.iter().map(|x| x.0).collect();
            let c_v: Vec<f64> = series.iter().map(|x| x.1).collect();
            let t_v: Vec<f64> = series.iter().map(|x| x.2).collect();
            let p_v: Vec<f64> = series.iter().map(|x| x.3).collect();
            (
                BlockStats::from_series(&lj_v, req_blocks, 0.0),
                BlockStats::from_series(&c_v, req_blocks, 0.0),
                BlockStats::from_series(&t_v, req_blocks, 0.0),
                BlockStats::from_series(&p_v, req_blocks, 0.0),
            )
        } else {
            (
                BlockStats::default(),
                BlockStats::default(),
                BlockStats::default(),
                BlockStats::default(),
            )
        };
        ie_json.insert(
            pkey.clone(),
            json!({
                "e_lj_sr_kj_mol": e_lj,
                "e_lj_sr_sem_kj_mol": st_lj.sem,
                "e_coul_sr_kj_mol": e_coul,
                "e_coul_sr_sem_kj_mol": st_coul.sem,
                "e_total_sr_kj_mol": e_tot,
                "e_total_sr_sem_kj_mol": st_tot.sem,
                "e_per_minority_mol_kj_mol": per_mol_min,
                "e_per_minority_mol_sem_kj_mol": st_pm.sem,
            }),
        );
        ie_rows.push(InteractionEnergyRow {
            pair: pkey.clone(),
            e_lj,
            e_coul,
            e_tot,
            e_per_min: per_mol_min,
            sem_lj: st_lj.sem,
            sem_coul: st_coul.sem,
            sem_tot: st_tot.sem,
            sem_per_min: st_pm.sem,
        });
    }
}

// FVR summary + Block Averaging
let fvr_pct_series: Vec<f64> = fvr_records.iter().map(|r| 100.0 * r.4).collect();
let fvr_pct_blk = BlockStats::from_series(&fvr_pct_series, req_blocks, 0.0);
let fvr_json = if !fvr_records.is_empty() {
    let m = fvr_records.len() as f64;
    let mean_fvr = fvr_records.iter().map(|r| r.4).sum::<f64>() / m;
    let var_fvr = fvr_records
        .iter()
        .map(|r| (r.4 - mean_fvr).powi(2))
        .sum::<f64>()
        / m;
    let mean_vol = fvr_records.iter().map(|r| r.2).sum::<f64>() / m;
    let mean_free = fvr_records.iter().map(|r| r.3).sum::<f64>() / m;
    json!({
        "spacing_nm": fvr_spacing,
        "probe_radius_nm": fvr_probe_nm,
        "fvr_mean": mean_fvr,
        "fvr_std": var_fvr.sqrt(),
        "fvr_sem": fvr_pct_blk.sem / 100.0,
        "fvr_pct_mean": fvr_pct_blk.mean,
        "fvr_pct_sem": fvr_pct_blk.sem,
        "mean_box_vol_nm3": mean_vol,
        "mean_free_vol_nm3": mean_free,
    })
} else {
    json!(null)
};

// Per-component MSD(dt) and Einstein self-diffusion D = slope / 6
// Tracks all surviving molecules across M4 evaporation events via stable molecule IDs.
let mut msd_dt: Vec<f64> = Vec::new();
let mut msd_by_tmpl: BTreeMap<String, Vec<f64>> = BTreeMap::new();
let mut msd_summary_json = serde_json::Map::new();
if msd_times.len() >= 2 {
    let nf_m = msd_times.len();
    let t0 = msd_times[0];
    let uniform = if nf_m >= 3 {
        let dt0 = msd_times[1] - msd_times[0];
        dt0 > 0.0
            && (2..nf_m).all(|k| {
                ((msd_times[k] - msd_times[k - 1]) - dt0).abs() <= 1e-4 * dt0 + 1e-9
            })
    } else {
        true
    };
    let mut tracks_by_tmpl: BTreeMap<String, Vec<&Vec<[f64; 3]>>> = BTreeMap::new();
    for (tname, _, _, hist) in msd_tracks.values() {
        if hist.len() == nf_m {
            tracks_by_tmpl.entry(tname.clone()).or_default().push(hist);
        }
    }
    let max_lag = nf_m - 1;
    for &tm in msd_times {
        msd_dt.push(tm - t0);
    }
    for (tname, hists) in &tracks_by_tmpl {
        if hists.is_empty() {
            continue;
        }
        let mut curve = vec![0.0f64; max_lag + 1];
        for (lag, c_val) in curve.iter_mut().enumerate().skip(1) {
            let mut sum_r2 = 0.0;
            let n_origins = if uniform { nf_m - lag } else { 1 };
            for orig in 0..n_origins {
                for hist in hists {
                    let c0 = hist[orig];
                    let c1 = hist[orig + lag];
                    let dx = c1[0] - c0[0];
                    let dy = c1[1] - c0[1];
                    let dz_m = c1[2] - c0[2];
                    sum_r2 += dx * dx + dy * dy + dz_m * dz_m;
                }
            }
            *c_val = sum_r2 / ((n_origins * hists.len()) as f64);
        }
        let fit_start = if curve.len() >= 5 { curve.len() / 5 } else { 0 };
        let slope = linear_slope(&msd_dt[fit_start..], &curve[fit_start..]);
        let d_nm2_ps = (slope / 6.0).max(0.0);
        let d_cm2_s = d_nm2_ps * 1.0e-2;
        msd_summary_json.insert(
            tname.clone(),
            json!({
                "n_molecules": hists.len(),
                "final_dt_ps": msd_dt.last().copied().unwrap_or(0.0),
                "final_msd_nm2": curve.last().copied().unwrap_or(0.0),
                "d_nm2_per_ps": d_nm2_ps,
                "d_cm2_per_s": d_cm2_s,
                "multi_origin_averaged": uniform,
            }),
        );
        msd_by_tmpl.insert(tname.clone(), curve);
    }
}

let mut z_by_tmpl_json = serde_json::Map::new();
let mut inter_contacts_json = serde_json::Map::new();
let mut orientation_json = serde_json::Map::new();
let mut component_dist_json = serde_json::Map::new();

if tmpl_frames > 0 {
    let tf = tmpl_frames as f64;
    for (tname, bins) in z_by_tmpl {
        let prof: Vec<_> = bins
            .iter()
            .enumerate()
            .map(|(k, &c)| {
                json!({
                    "z_center_nm": (k as f64 + 0.5) * dz,
                    "density_nm3": c / tf,
                })
            })
            .collect();
        z_by_tmpl_json.insert(tname.clone(), json!(prof));
    }
    for (pair_key, &cnt) in inter_contacts {
        inter_contacts_json.insert(pair_key.clone(), json!((cnt as f64) / tf));
    }
        for (tname, &(face, tilt, edge, sum_c2, cnt)) in orient_acc {
        if cnt > 0 {
            let cf = cnt as f64;
            let mean_c2 = sum_c2 / cf;
            let p2_blk = orient_series
                .get(tname)
                .map(|v| {
                    let p2s: Vec<f64> = v.iter().map(|x| x.3).collect();
                    BlockStats::from_series(&p2s, req_blocks, 0.0)
                })
                .unwrap_or_default();
            orientation_json.insert(
                tname.clone(),
                json!({
                    "samples": cnt,
                    "face_on_fraction_0_30deg": (face as f64) / cf,
                    "tilted_fraction_30_60deg": (tilt as f64) / cf,
                    "edge_on_fraction_60_90deg": (edge as f64) / cf,
                    "hermans_p2": 0.5 * (3.0 * mean_c2 - 1.0),
                    "hermans_p2_sem": p2_blk.sem,
                }),
            );
        }
    }
    for (tname, &(sum_z, sum_z2, cnt, regions)) in z_stats_by_tmpl {
        if cnt > 0 {
            let cf = cnt as f64;
            let mean_z = sum_z / cf;
            let std_z = ((sum_z2 / cf) - mean_z * mean_z).max(0.0).sqrt();
            let mut partner_contacts = serde_json::Map::new();
            let mut total_partner = 0.0;
            for (pkey, &pcnt) in inter_contacts {
                let parts: Vec<&str> = pkey.split("--").collect();
                if parts.len() == 2 && (parts[0] == tname || parts[1] == tname) {
                    let partner = if parts[0] == tname { parts[1] } else { parts[0] };
                    let val = (pcnt as f64) / tf;
                    partner_contacts.insert(partner.to_string(), json!(val));
                    total_partner += val;
                }
            }
            let mut partner_share = serde_json::Map::new();
            if total_partner > 0.0 {
                for (partner, val) in &partner_contacts {
                    if let Some(v) = val.as_f64() {
                        partner_share.insert(partner.clone(), json!(v / total_partner));
                    }
                }
            }
            component_dist_json.insert(
                tname.clone(),
                json!({
                    "mean_z_nm": mean_z,
                    "std_z_nm": std_z,
                    "bottom_third_fraction": (regions[0] as f64) / cf,
                    "core_third_fraction": (regions[1] as f64) / cf,
                    "top_third_fraction": (regions[2] as f64) / cf,
                    "partner_contacts_lt_0_4nm": partner_contacts,
                    "interface_partner_share": partner_share,
                }),
            );
        }
    }
}

    AnalyzeSummary {
        dz,
        nf,
        z_sem_vec,
        z_profile,
        pi_pi_peak_r,
        pi_pi_peak_g,
        rdf,
        sel_g_all,
        sel_g_pairs,
        sel_peaks_json,
        ie_json,
        ie_rows,
        fvr_pct_blk,
        fvr_json,
        msd_dt,
        msd_by_tmpl,
        msd_summary_json,
        z_by_tmpl_json,
        inter_contacts_json,
        orientation_json,
        component_dist_json,
    }
}
