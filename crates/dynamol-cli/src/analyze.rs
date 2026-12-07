//! Built-in OPV scientific trajectory analyzer (`dynamol analyze`).
//! Generic for arbitrary binary, ternary, or multi-component OPV thin films:
//! - Total & per-molecule-template vertical number density profile rho(z)
//! - Radial distribution function g(r) & pi-pi stacking peak in [0.30, 0.45] nm
//! - Inter-template interface contact counts (< 0.40 nm) & ternary interface enrichment
//! - Conjugated molecular plane normal orientation (face-on / tilted / edge-on & Herman's P2)
//! - Multi-frame morphological evolution time series

use dynamol_io::traj::read_trajectory;
use serde_json::json;
use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;

struct MolSpan {
    template: String,
    start: usize,
    heavy_offsets: Vec<usize>,
}

/// Exact 3x3 symmetric Jacobi eigensolver returning the eigenvector of the smallest eigenvalue
/// (the plane normal vector of a planar/conjugated molecular fragment).
fn smallest_eigenvector_3x3(mut a: [[f64; 3]; 3]) -> [f64; 3] {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..32 {
        let mut p = 0usize;
        let mut q = 1usize;
        let mut max_off = a[0][1].abs();
        if a[0][2].abs() > max_off {
            max_off = a[0][2].abs();
            p = 0;
            q = 2;
        }
        if a[1][2].abs() > max_off {
            max_off = a[1][2].abs();
            p = 1;
            q = 2;
        }
        if max_off < 1e-15 {
            break;
        }
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        let r = 3 - p - q;
        let arp = a[r][p];
        let arq = a[r][q];
        a[r][p] = c * arp - s * arq;
        a[p][r] = a[r][p];
        a[r][q] = s * arp + c * arq;
        a[q][r] = a[r][q];
        for row in &mut v {
            let vrp = row[p];
            let vrq = row[q];
            row[p] = c * vrp - s * vrq;
            row[q] = s * vrp + c * vrq;
        }
    }
    let mut min_idx = 0usize;
    if a[1][1] < a[min_idx][min_idx] {
        min_idx = 1;
    }
    if a[2][2] < a[min_idx][min_idx] {
        min_idx = 2;
    }
    let n = [v[0][min_idx], v[1][min_idx], v[2][min_idx]];
    let norm = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-30);
    [n[0] / norm, n[1] / norm, n[2] / norm]
}

fn mol_plane_normal_cos_theta(positions: &[[f64; 3]], span: &MolSpan, box_diag: [f64; 3]) -> f64 {
    let ref_p = positions[span.start + span.heavy_offsets[0]];
    let mut unwrapped = Vec::with_capacity(span.heavy_offsets.len());
    let mut com = [0.0; 3];
    for &off in &span.heavy_offsets {
        let p = positions[span.start + off];
        let mut u = [0.0; 3];
        for a in 0..3 {
            let mut d = p[a] - ref_p[a];
            d -= box_diag[a] * (d / box_diag[a]).round();
            u[a] = ref_p[a] + d;
            com[a] += u[a];
        }
        unwrapped.push(u);
    }
    let inv_m = 1.0 / (unwrapped.len() as f64);
    for c in &mut com {
        *c *= inv_m;
    }
    let mut cov = [[0.0; 3]; 3];
    for u in &unwrapped {
        let d = [u[0] - com[0], u[1] - com[1], u[2] - com[2]];
        for a in 0..3 {
            for b in 0..3 {
                cov[a][b] += d[a] * d[b] * inv_m;
            }
        }
    }
    let normal = smallest_eigenvector_3x3(cov);
    normal[2].abs().clamp(0.0, 1.0)
}

pub fn run(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err(
            "usage: dynamol analyze <traj.dmtj> [--z-bins 20] [--rdf-rmax 1.2] [--rdf-bins 60] [--top <system.top>] [--csv-dir <dir>]"
                .into(),
        );
    }
    let path = PathBuf::from(&args[0]);
    let mut z_bins = 20usize;
    let mut rdf_rmax = 1.2f64;
    let mut rdf_bins = 60usize;
    let mut top_path: Option<PathBuf> = None;
    let mut csv_dir: Option<PathBuf> = None;
    let mut i = 1;
    while i < args.len() {
        let next = |idx: usize| -> Result<&str, String> {
            args.get(idx + 1)
                .map(String::as_str)
                .ok_or_else(|| format!("missing value for {}", args[idx]))
        };
        match args[i].as_str() {
            "--z-bins" => {
                z_bins = next(i)?.parse().map_err(|_| "bad --z-bins")?;
                i += 2;
            }
            "--rdf-rmax" => {
                rdf_rmax = next(i)?.parse().map_err(|_| "bad --rdf-rmax")?;
                i += 2;
            }
            "--rdf-bins" => {
                rdf_bins = next(i)?.parse().map_err(|_| "bad --rdf-bins")?;
                i += 2;
            }
            "--top" => {
                top_path = Some(PathBuf::from(next(i)?));
                i += 2;
            }
            "--csv-dir" => {
                csv_dir = Some(PathBuf::from(next(i)?));
                i += 2;
            }
            other => return Err(format!("unknown flag {other}")),
        }
    }

    let frames = read_trajectory(&path)?;
    if frames.is_empty() {
        return Err("trajectory contains zero frames".into());
    }

    let mut atom_templates = Vec::<String>::new();
    let mut mol_spans = Vec::<MolSpan>::new();
    if let Some(ref tp) = top_path {
        let top = dynamol_io::top::read_top(tp)?;
        let mut off = 0usize;
        for block in &top.blocks {
            let tmpl = &top.templates[&block.name];
            let n_m = tmpl.atoms.len();
            let heavy_offsets: Vec<usize> = tmpl
                .atoms
                .iter()
                .enumerate()
                .filter_map(|(idx, a)| (a.mass > 2.0).then_some(idx))
                .collect();
            for _ in 0..block.count {
                for _ in 0..n_m {
                    atom_templates.push(block.name.clone());
                }
                if heavy_offsets.len() >= 10 {
                    mol_spans.push(MolSpan {
                        template: block.name.clone(),
                        start: off,
                        heavy_offsets: heavy_offsets.clone(),
                    });
                }
                off += n_m;
            }
        }
    }

    let mut z_counts = vec![0.0f64; z_bins];
    let mut z_by_tmpl: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut z_stats_by_tmpl: BTreeMap<String, (f64, f64, u64, [u64; 3])> = BTreeMap::new();
    let mut inter_contacts: BTreeMap<String, u64> = BTreeMap::new();
    let mut orient_acc: BTreeMap<String, (u64, u64, u64, f64, u64)> = BTreeMap::new(); // (face_on, tilted, edge_on, sum_cos2, n)
    let mut tmpl_frames = 0usize;
    let mut time_series = Vec::with_capacity(frames.len());

    let mut rdf_counts = vec![0.0f64; rdf_bins];
    let mut close_contacts_04nm = 0u64;
    let mut total_vol = 0.0;
    let mut total_atoms = 0.0;
    let dr = rdf_rmax / (rdf_bins as f64);

    let last_lz = frames.last().unwrap().cell.diagonal[2];
    let dz = last_lz / (z_bins as f64);

    for f in &frames {
        let [lx, ly, lz] = f.cell.diagonal;
        let vol = lx * ly * lz;
        let n = f.positions.len();
        total_vol += vol;
        total_atoms += n as f64;
        let slab_vol = lx * ly * (lz / (z_bins as f64));
        let has_tmpl = !atom_templates.is_empty() && atom_templates.len() == n;
        if has_tmpl {
            tmpl_frames += 1;
        }

        let mut frame_inter: BTreeMap<String, u64> = BTreeMap::new();
        for (idx, p) in f.positions.iter().enumerate() {
            let z_wrap = p[2].rem_euclid(lz);
            let zb = ((z_wrap / lz) * (z_bins as f64))
                .floor()
                .clamp(0.0, (z_bins - 1) as f64) as usize;
            z_counts[zb] += 1.0 / slab_vol;
            if has_tmpl {
                let tname = &atom_templates[idx];
                let entry = z_by_tmpl
                    .entry(tname.clone())
                    .or_insert_with(|| vec![0.0f64; z_bins]);
                entry[zb] += 1.0 / slab_vol;
                let st = z_stats_by_tmpl
                    .entry(tname.clone())
                    .or_insert((0.0, 0.0, 0, [0; 3]));
                st.0 += z_wrap;
                st.1 += z_wrap * z_wrap;
                st.2 += 1;
                let region = if z_wrap < lz / 3.0 {
                    0
                } else if z_wrap < 2.0 * lz / 3.0 {
                    1
                } else {
                    2
                };
                st.3[region] += 1;
            }
        }

        for a in 0..n {
            for b in (a + 1)..n {
                let mut dx = f.positions[a][0] - f.positions[b][0];
                let mut dy = f.positions[a][1] - f.positions[b][1];
                let mut dz_p = f.positions[a][2] - f.positions[b][2];
                dx -= lx * (dx / lx).round();
                dy -= ly * (dy / ly).round();
                dz_p -= lz * (dz_p / lz).round();
                let r = (dx * dx + dy * dy + dz_p * dz_p).sqrt();
                if r < 0.40 {
                    close_contacts_04nm += 1;
                    if has_tmpl && atom_templates[a] != atom_templates[b] {
                        let (t1, t2) = if atom_templates[a] < atom_templates[b] {
                            (&atom_templates[a], &atom_templates[b])
                        } else {
                            (&atom_templates[b], &atom_templates[a])
                        };
                        let key = format!("{t1}--{t2}");
                        *inter_contacts.entry(key.clone()).or_insert(0) += 1;
                        *frame_inter.entry(key).or_insert(0) += 1;
                    }
                }
                if r < rdf_rmax {
                    let bin = ((r / dr).floor() as usize).min(rdf_bins - 1);
                    rdf_counts[bin] += 2.0;
                }
            }
        }

        let mut frame_orient: BTreeMap<String, (u64, f64, u64)> = BTreeMap::new();
        if has_tmpl {
            for sp in &mol_spans {
                let cos_t = mol_plane_normal_cos_theta(&f.positions, sp, f.cell.diagonal);
                let angle_deg = cos_t.acos().to_degrees();
                let oa = orient_acc
                    .entry(sp.template.clone())
                    .or_insert((0, 0, 0, 0.0, 0));
                let fo = frame_orient
                    .entry(sp.template.clone())
                    .or_insert((0, 0.0, 0));
                if angle_deg <= 30.0 {
                    oa.0 += 1;
                    fo.0 += 1;
                } else if angle_deg < 60.0 {
                    oa.1 += 1;
                } else {
                    oa.2 += 1;
                }
                oa.3 += cos_t * cos_t;
                oa.4 += 1;
                fo.1 += cos_t * cos_t;
                fo.2 += 1;
            }
        }

        let mut fo_json = serde_json::Map::new();
        let mut p2_json = serde_json::Map::new();
        for (tname, (face_cnt, sum_c2, cnt)) in &frame_orient {
            if *cnt > 0 {
                fo_json.insert(tname.clone(), json!((*face_cnt as f64) / (*cnt as f64)));
                p2_json.insert(
                    tname.clone(),
                    json!(0.5 * (3.0 * (sum_c2 / (*cnt as f64)) - 1.0)),
                );
            }
        }
        time_series.push(json!({
            "step": f.step,
            "time_ps": f.time_ps,
            "topology_version": f.topology_version,
            "atoms": n,
            "box_diag_nm": f.cell.diagonal,
            "inter_template_contacts": frame_inter,
            "face_on_fraction_by_template": fo_json,
            "p2_orientation_by_template": p2_json,
        }));
    }

    let nf = frames.len() as f64;
    let z_profile: Vec<_> = z_counts
        .iter()
        .enumerate()
        .map(|(k, &c)| {
            json!({
                "z_center_nm": (k as f64 + 0.5) * dz,
                "density_nm3": c / nf,
            })
        })
        .collect();

    let mean_rho = (total_atoms / nf) / (total_vol / nf);
    let mean_n = total_atoms / nf;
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
            let g_r = if mean_n > 0.0 && mean_rho > 0.0 {
                (c / nf) / (mean_n * mean_rho * shell_vol)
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

    let mut z_by_tmpl_json = serde_json::Map::new();
    let mut inter_contacts_json = serde_json::Map::new();
    let mut orientation_json = serde_json::Map::new();
    let mut component_dist_json = serde_json::Map::new();

    if tmpl_frames > 0 {
        let tf = tmpl_frames as f64;
        for (tname, bins) in &z_by_tmpl {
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
        for (pair_key, &cnt) in &inter_contacts {
            inter_contacts_json.insert(pair_key.clone(), json!((cnt as f64) / tf));
        }
        for (tname, &(face, tilt, edge, sum_c2, cnt)) in &orient_acc {
            if cnt > 0 {
                let cf = cnt as f64;
                let mean_c2 = sum_c2 / cf;
                orientation_json.insert(
                    tname.clone(),
                    json!({
                        "samples": cnt,
                        "face_on_fraction_0_30deg": (face as f64) / cf,
                        "tilted_fraction_30_60deg": (tilt as f64) / cf,
                        "edge_on_fraction_60_90deg": (edge as f64) / cf,
                        "hermans_p2": 0.5 * (3.0 * mean_c2 - 1.0),
                    }),
                );
            }
        }
        // Per-component vertical domain distribution & inter-component interface preference (binary/ternary)
        for (tname, &(sum_z, sum_z2, cnt, regions)) in &z_stats_by_tmpl {
            if cnt > 0 {
                let cf = cnt as f64;
                let mean_z = sum_z / cf;
                let std_z = ((sum_z2 / cf) - mean_z * mean_z).max(0.0).sqrt();
                let mut partner_contacts = serde_json::Map::new();
                let mut total_partner = 0.0;
                for (pkey, &pcnt) in &inter_contacts {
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

    if let Some(ref cdir) = csv_dir {
        fs::create_dir_all(cdir).map_err(|e| format!("create {}: {e}", cdir.display()))?;
        let tmpl_names: Vec<String> = z_by_tmpl.keys().cloned().collect();

        // 1. rho_z.csv (Origin / DoubaoPlot friendly columns: z_center_nm, total_nm3, <tmpl>_nm3...)
        {
            let mut w = BufWriter::new(
                File::create(cdir.join("rho_z.csv")).map_err(|e| e.to_string())?,
            );
            write!(w, "z_center_nm,total_density_nm3").map_err(|e| e.to_string())?;
            for tn in &tmpl_names {
                write!(w, ",{tn}_density_nm3").map_err(|e| e.to_string())?;
            }
            writeln!(w).map_err(|e| e.to_string())?;
            let tf = tmpl_frames.max(1) as f64;
            for (k, &c) in z_counts.iter().enumerate() {
                write!(w, "{:.6},{:.8}", (k as f64 + 0.5) * dz, c / nf)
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
                let g_r = if mean_n > 0.0 && mean_rho > 0.0 {
                    (c / nf) / (mean_n * mean_rho * shell_vol)
                } else {
                    0.0
                };
                writeln!(w, "{r_mid:.6},{g_r:.8}").map_err(|e| e.to_string())?;
            }
            w.flush().map_err(|e| e.to_string())?;
        }

        // 3. orientation_p2.csv
        {
            let mut w = BufWriter::new(
                File::create(cdir.join("orientation_p2.csv")).map_err(|e| e.to_string())?,
            );
            writeln!(
                w,
                "template,samples,face_on_frac,tilted_frac,edge_on_frac,hermans_p2,mean_z_nm,std_z_nm"
            )
            .map_err(|e| e.to_string())?;
            for (tname, &(face, tilt, edge, sum_c2, cnt)) in &orient_acc {
                let cf = cnt.max(1) as f64;
                let p2 = 0.5 * (3.0 * (sum_c2 / cf) - 1.0);
                let (mz, sz) = z_stats_by_tmpl.get(tname).map_or((0.0, 0.0), |&(s1, s2, n_z, _)| {
                    let nf_z = n_z.max(1) as f64;
                    let m = s1 / nf_z;
                    (m, ((s2 / nf_z) - m * m).max(0.0).sqrt())
                });
                writeln!(
                    w,
                    "{tname},{cnt},{:.6},{:.6},{:.6},{p2:.6},{mz:.6},{sz:.6}",
                    (face as f64) / cf,
                    (tilt as f64) / cf,
                    (edge as f64) / cf
                )
                .map_err(|e| e.to_string())?;
            }
            w.flush().map_err(|e| e.to_string())?;
        }

        // 4. time_series.csv
        {
            let mut w = BufWriter::new(
                File::create(cdir.join("time_series.csv")).map_err(|e| e.to_string())?,
            );
            let pair_keys: Vec<String> = inter_contacts.keys().cloned().collect();
            write!(w, "step,time_ps,topology_version,atoms,box_x_nm,box_y_nm,box_z_nm")
                .map_err(|e| e.to_string())?;
            for pk in &pair_keys {
                write!(w, ",contacts_{pk}").map_err(|e| e.to_string())?;
            }
            writeln!(w).map_err(|e| e.to_string())?;
            for ts in &time_series {
                let step = ts["step"].as_u64().unwrap_or(0);
                let time_ps = ts["time_ps"].as_f64().unwrap_or(0.0);
                let tv = ts["topology_version"].as_u64().unwrap_or(0);
                let atoms = ts["atoms"].as_u64().unwrap_or(0);
                let bx = ts["box_diag_nm"][0].as_f64().unwrap_or(0.0);
                let by = ts["box_diag_nm"][1].as_f64().unwrap_or(0.0);
                let bz = ts["box_diag_nm"][2].as_f64().unwrap_or(0.0);
                write!(w, "{step},{time_ps:.6},{tv},{atoms},{bx:.6},{by:.6},{bz:.6}")
                    .map_err(|e| e.to_string())?;
                for pk in &pair_keys {
                    let v = ts["inter_template_contacts"][pk].as_u64().unwrap_or(0);
                    write!(w, ",{v}").map_err(|e| e.to_string())?;
                }
                writeln!(w).map_err(|e| e.to_string())?;
            }
            w.flush().map_err(|e| e.to_string())?;
        }
    }

    let topo_versions: Vec<u64> = frames.iter().map(|f| f.topology_version).collect();
    let atom_counts: Vec<usize> = frames.iter().map(|f| f.positions.len()).collect();
    let out = json!({
        "frames": frames.len(),
        "csv_dir": csv_dir.as_ref().map(|p| p.display().to_string()),
        "topology_versions": topo_versions,
        "atom_counts_per_frame": atom_counts,
        "mean_close_contacts_lt_0_4nm": (close_contacts_04nm as f64) / nf,
        "pi_pi_stacking_peak": {
            "window_nm": [0.30, 0.45],
            "r_peak_nm": pi_pi_peak_r,
            "g_r_peak": pi_pi_peak_g,
        },
        "inter_template_contacts_lt_0_4nm": inter_contacts_json,
        "orientation_by_template": orientation_json,
        "component_distribution": component_dist_json,
        "z_density_profile": z_profile,
        "z_density_by_template": z_by_tmpl_json,
        "rdf": rdf,
        "time_series": time_series,
    });
    println!("{}", serde_json::to_string_pretty(&out).unwrap());
    Ok(())
}
