//! CSV export writers for `dynamol analyze --csv-dir`.

use super::stats::BlockStats;
use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

pub(crate) struct InteractionEnergyRow {
    pub(crate) pair: String,
    pub(crate) e_lj: f64,
    pub(crate) e_coul: f64,
    pub(crate) e_tot: f64,
    pub(crate) e_per_min: f64,
    pub(crate) sem_lj: f64,
    pub(crate) sem_coul: f64,
    pub(crate) sem_tot: f64,
    pub(crate) sem_per_min: f64,
}

pub(crate) struct CsvExportContext<'a> {
    pub(crate) z_counts: &'a [f64],
    pub(crate) z_sem_vec: &'a [f64],
    pub(crate) z_by_tmpl: &'a BTreeMap<String, Vec<f64>>,
    pub(crate) dz: f64,
    pub(crate) dr: f64,
    pub(crate) nf: f64,
    pub(crate) tmpl_frames: usize,
    pub(crate) total_sel_atoms: usize,
    pub(crate) rdf_counts: &'a [f64],
    pub(crate) all_rdf_norm_sum: f64,
    pub(crate) sel_g_all: &'a [f64],
    pub(crate) sel_g_pairs: &'a BTreeMap<String, Vec<f64>>,
    pub(crate) ie_rows: &'a [InteractionEnergyRow],
    pub(crate) fvr_records: &'a [(u64, f64, f64, f64, f64)],
    pub(crate) msd_dt: &'a [f64],
    pub(crate) msd_by_tmpl: &'a BTreeMap<String, Vec<f64>>,
    pub(crate) orient_acc: &'a BTreeMap<String, (u64, u64, u64, f64, u64)>,
    pub(crate) orient_series: &'a BTreeMap<String, Vec<(f64, f64, f64, f64)>>,
    pub(crate) z_stats_by_tmpl: &'a BTreeMap<String, (f64, f64, u64, [u64; 3])>,
    pub(crate) req_blocks: Option<usize>,
    pub(crate) block_rows: &'a [(String, String, BlockStats)],
    pub(crate) inter_contacts: &'a BTreeMap<String, u64>,
    pub(crate) time_series: &'a [serde_json::Value],
}

pub(crate) fn write_csv_exports(cdir: &Path, ctx: &CsvExportContext<'_>) -> Result<(), String> {
    let CsvExportContext {
        z_counts,
        z_sem_vec,
        z_by_tmpl,
        dz,
        dr,
        nf,
        tmpl_frames,
        total_sel_atoms,
        rdf_counts,
        all_rdf_norm_sum,
        sel_g_all,
        sel_g_pairs,
        ie_rows,
        fvr_records,
        msd_dt,
        msd_by_tmpl,
        orient_acc,
        orient_series,
        z_stats_by_tmpl,
        req_blocks,
        block_rows,
        inter_contacts,
        time_series,
    } = *ctx;

    fs::create_dir_all(cdir).map_err(|e| format!("create {}: {e}", cdir.display()))?;
    let tmpl_names: Vec<String> = z_by_tmpl.keys().cloned().collect();

    // 1. rho_z.csv
    {
        let mut w = BufWriter::new(
            File::create(cdir.join("rho_z.csv")).map_err(|e| e.to_string())?,
        );
        write!(w, "z_center_nm,total_density_nm3,total_density_sem_nm3").map_err(|e| e.to_string())?;
        for tn in &tmpl_names {
            write!(w, ",{tn}_density_nm3").map_err(|e| e.to_string())?;
        }
        writeln!(w).map_err(|e| e.to_string())?;
        let tf = tmpl_frames.max(1) as f64;
        for (k, &c) in z_counts.iter().enumerate() {
            write!(
                w,
                "{:.6},{:.8},{:.8}",
                (k as f64 + 0.5) * dz,
                c / nf,
                z_sem_vec[k]
            )
            .map_err(|e| e.to_string())?;
            for tn in &tmpl_names {
                let v = z_by_tmpl.get(tn).map_or(0.0, |b| b[k] / tf);
                write!(w, ",{v:.8}").map_err(|e| e.to_string())?;
            }
            writeln!(w).map_err(|e| e.to_string())?;
        }
        w.flush().map_err(|e| e.to_string())?;
    }

    // 2. rdf.csv
    {
        let mut w =
            BufWriter::new(File::create(cdir.join("rdf.csv")).map_err(|e| e.to_string())?);
        writeln!(w, "r_center_nm,g_r").map_err(|e| e.to_string())?;
        for (k, &c) in rdf_counts.iter().enumerate() {
            let r_lo = (k as f64) * dr;
            let r_hi = ((k + 1) as f64) * dr;
            let r_mid = 0.5 * (r_lo + r_hi);
            let shell_vol = (4.0 / 3.0) * PI * (r_hi.powi(3) - r_lo.powi(3));
            let g_r = if all_rdf_norm_sum > 0.0 {
                c / (all_rdf_norm_sum * shell_vol)
            } else {
                0.0
            };
            writeln!(w, "{r_mid:.6},{g_r:.8}").map_err(|e| e.to_string())?;
        }
        w.flush().map_err(|e| e.to_string())?;
    }

    // 3. rdf_selective.csv
    if tmpl_frames > 0 && total_sel_atoms > 0 {
        let mut w = BufWriter::new(
            File::create(cdir.join("rdf_selective.csv")).map_err(|e| e.to_string())?,
        );
        let sel_keys: Vec<String> = sel_g_pairs.keys().cloned().collect();
        write!(w, "r_center_nm,g_all_selected").map_err(|e| e.to_string())?;
        for sk in &sel_keys {
            write!(w, ",g_{sk}").map_err(|e| e.to_string())?;
        }
        writeln!(w).map_err(|e| e.to_string())?;
        for (k, &ga) in sel_g_all.iter().enumerate() {
            let r_mid = (k as f64 + 0.5) * dr;
            write!(w, "{r_mid:.6},{ga:.8}").map_err(|e| e.to_string())?;
            for sk in &sel_keys {
                let v = sel_g_pairs[sk][k];
                write!(w, ",{v:.8}").map_err(|e| e.to_string())?;
            }
            writeln!(w).map_err(|e| e.to_string())?;
        }
        w.flush().map_err(|e| e.to_string())?;
    }

    // 4. interaction_energy.csv (PLY Chapter 4 LJ-SR + Coul-SR + Total + Block SEM by template pair)
    if !ie_rows.is_empty() {
        let mut w = BufWriter::new(
            File::create(cdir.join("interaction_energy.csv")).map_err(|e| e.to_string())?,
        );
        writeln!(
            w,
            "pair,e_lj_sr_kj_mol,e_coul_sr_kj_mol,e_total_sr_kj_mol,e_per_minority_mol_kj_mol,e_lj_sr_sem_kj_mol,e_coul_sr_sem_kj_mol,e_total_sr_sem_kj_mol,e_per_minority_mol_sem_kj_mol"
        )
        .map_err(|e| e.to_string())?;
        for row in ie_rows {
            writeln!(
                w,
                "{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6}",
                row.pair,
                row.e_lj,
                row.e_coul,
                row.e_tot,
                row.e_per_min,
                row.sem_lj,
                row.sem_coul,
                row.sem_tot,
                row.sem_per_min
            )
            .map_err(|e| e.to_string())?;
        }
        w.flush().map_err(|e| e.to_string())?;
    }

    // 5. fvr.csv (Free Volume Fraction evolution)
    if !fvr_records.is_empty() {
        let mut w =
            BufWriter::new(File::create(cdir.join("fvr.csv")).map_err(|e| e.to_string())?);
        writeln!(w, "step,time_ps,box_vol_nm3,free_vol_nm3,fvr")
            .map_err(|e| e.to_string())?;
        for &(st, tm, bvol, fvol, fv) in fvr_records {
            writeln!(w, "{st},{tm:.6},{bvol:.6},{fvol:.6},{fv:.6}")
                .map_err(|e| e.to_string())?;
        }
        w.flush().map_err(|e| e.to_string())?;
    }

    // 6. msd.csv
    if !msd_dt.is_empty() && !msd_by_tmpl.is_empty() {
        let mut w =
            BufWriter::new(File::create(cdir.join("msd.csv")).map_err(|e| e.to_string())?);
        let m_keys: Vec<String> = msd_by_tmpl.keys().cloned().collect();
        write!(w, "dt_ps").map_err(|e| e.to_string())?;
        for mk in &m_keys {
            write!(w, ",{mk}_msd_nm2").map_err(|e| e.to_string())?;
        }
        writeln!(w).map_err(|e| e.to_string())?;
        for (k, &dt_val) in msd_dt.iter().enumerate() {
            write!(w, "{dt_val:.6}").map_err(|e| e.to_string())?;
            for mk in &m_keys {
                let v = msd_by_tmpl[mk][k];
                write!(w, ",{v:.8}").map_err(|e| e.to_string())?;
            }
            writeln!(w).map_err(|e| e.to_string())?;
        }
        w.flush().map_err(|e| e.to_string())?;
    }

    // 7. orientation_p2.csv
    {
        let mut w = BufWriter::new(
            File::create(cdir.join("orientation_p2.csv")).map_err(|e| e.to_string())?,
        );
        writeln!(
            w,
            "template,samples,face_on_frac,tilted_frac,edge_on_frac,hermans_p2,hermans_p2_sem,mean_z_nm,std_z_nm"
        )
        .map_err(|e| e.to_string())?;
        for (tname, &(face, tilt, edge, sum_c2, cnt)) in orient_acc {
            let cf = cnt.max(1) as f64;
            let p2 = 0.5 * (3.0 * (sum_c2 / cf) - 1.0);
            let p2_sem = orient_series
                .get(tname)
                .map_or(0.0, |v| {
                    let p2s: Vec<f64> = v.iter().map(|x| x.3).collect();
                    BlockStats::from_series(&p2s, req_blocks, 0.0).sem
                });
            let (mz, sz) =
                z_stats_by_tmpl
                    .get(tname)
                    .map_or((0.0, 0.0), |&(s1, s2, n_z, _)| {
                        let nf_z = n_z.max(1) as f64;
                        let m = s1 / nf_z;
                        (m, ((s2 / nf_z) - m * m).max(0.0).sqrt())
                    });
            writeln!(
                w,
                "{tname},{cnt},{:.6},{:.6},{:.6},{p2:.6},{p2_sem:.6},{mz:.6},{sz:.6}",
                (face as f64) / cf,
                (tilt as f64) / cf,
                (edge as f64) / cf
            )
            .map_err(|e| e.to_string())?;
        }
        w.flush().map_err(|e| e.to_string())?;
    }

    // 9. block_statistics.csv (L3 Block Averaging summary: mean +/- SEM)
    {
        let mut w = BufWriter::new(
            File::create(cdir.join("block_statistics.csv")).map_err(|e| e.to_string())?,
        );
        writeln!(
            w,
            "metric,unit,n_samples,n_blocks,block_size,mean,std,sem,fp_max_sem"
        )
        .map_err(|e| e.to_string())?;
        for (metric, unit, blk) in block_rows {
            writeln!(
                w,
                "{metric},{unit},{},{},{},{:.8},{:.8},{:.8},{:.8}",
                blk.n_samples,
                blk.n_blocks,
                blk.block_size,
                blk.mean,
                blk.std,
                blk.sem,
                blk.fp_max_sem
            )
            .map_err(|e| e.to_string())?;
        }
        w.flush().map_err(|e| e.to_string())?;
    }

    // 8. time_series.csv
    {
        let mut w = BufWriter::new(
            File::create(cdir.join("time_series.csv")).map_err(|e| e.to_string())?,
        );
        let pair_keys: Vec<String> = inter_contacts.keys().cloned().collect();
        write!(
            w,
            "step,time_ps,topology_version,atoms,box_x_nm,box_y_nm,box_z_nm,fvr"
        )
        .map_err(|e| e.to_string())?;
        for pk in &pair_keys {
            write!(w, ",contacts_{pk}").map_err(|e| e.to_string())?;
        }
        for tn in &tmpl_names {
            write!(w, ",atom_iface_frac_{tn},atom_bulk_frac_{tn},mol_iface_frac_{tn}")
                .map_err(|e| e.to_string())?;
        }
        writeln!(w).map_err(|e| e.to_string())?;
        for ts in time_series {
            let step = ts["step"].as_u64().unwrap_or(0);
            let time_ps = ts["time_ps"].as_f64().unwrap_or(0.0);
            let tv = ts["topology_version"].as_u64().unwrap_or(0);
            let atoms = ts["atoms"].as_u64().unwrap_or(0);
            let bx = ts["box_diag_nm"][0].as_f64().unwrap_or(0.0);
            let by = ts["box_diag_nm"][1].as_f64().unwrap_or(0.0);
            let bz = ts["box_diag_nm"][2].as_f64().unwrap_or(0.0);
            let fv = ts["fvr"].as_f64().unwrap_or(0.0);
            write!(
                w,
                "{step},{time_ps:.6},{tv},{atoms},{bx:.6},{by:.6},{bz:.6},{fv:.6}"
            )
            .map_err(|e| e.to_string())?;
            for pk in &pair_keys {
                let v = ts["inter_template_contacts"][pk].as_u64().unwrap_or(0);
                write!(w, ",{v}").map_err(|e| e.to_string())?;
            }
            for tn in &tmpl_names {
                let ai = ts["atom_interface_fraction_by_template"][tn]
                    .as_f64()
                    .unwrap_or(0.0);
                let ab = ts["atom_bulk_fraction_by_template"][tn]
                    .as_f64()
                    .unwrap_or(1.0);
                let mi = ts["mol_interface_fraction_by_template"][tn]
                    .as_f64()
                    .unwrap_or(0.0);
                write!(w, ",{ai:.6},{ab:.6},{mi:.6}").map_err(|e| e.to_string())?;
            }
            writeln!(w).map_err(|e| e.to_string())?;
        }
        w.flush().map_err(|e| e.to_string())?;
    }
    Ok(())
}
