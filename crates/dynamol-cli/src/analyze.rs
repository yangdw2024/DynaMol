//! Built-in OPV scientific trajectory analyzer (`dynamol analyze`).
//! Computes Z-axis number density profile rho(z) (total and per-molecule-template),
//! radial distribution function g(r), pi-pi stacking RDF peak in [0.30, 0.45] nm,
//! and inter-template donor-acceptor interface contact statistics (< 0.40 nm).

use dynamol_io::traj::read_trajectory;
use serde_json::json;
use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::path::PathBuf;

pub fn run(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err(
            "usage: dynamol analyze <traj.dmtj> [--z-bins 20] [--rdf-rmax 1.2] [--rdf-bins 60] [--top <system.top>]"
                .into(),
        );
    }
    let path = PathBuf::from(&args[0]);
    let mut z_bins = 20usize;
    let mut rdf_rmax = 1.2f64;
    let mut rdf_bins = 60usize;
    let mut top_path: Option<PathBuf> = None;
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
            other => return Err(format!("unknown flag {other}")),
        }
    }

    let frames = read_trajectory(&path)?;
    if frames.is_empty() {
        return Err("trajectory contains zero frames".into());
    }

    // Optional per-atom molecule-template labels from --top (for frames matching initial atom count)
    let atom_templates: Vec<String> = if let Some(ref tp) = top_path {
        let top = dynamol_io::top::read_top(tp)?;
        let mut labels = Vec::new();
        for block in &top.blocks {
            let n_m = top.templates[&block.name].atoms.len();
            for _ in 0..(block.count * n_m) {
                labels.push(block.name.clone());
            }
        }
        labels
    } else {
        Vec::new()
    };

    let mut z_counts = vec![0.0f64; z_bins];
    let mut z_by_tmpl: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut inter_contacts: BTreeMap<String, u64> = BTreeMap::new();
    let mut tmpl_frames = 0usize;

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
        for (idx, p) in f.positions.iter().enumerate() {
            let zb = ((p[2].rem_euclid(lz) / lz) * (z_bins as f64))
                .floor()
                .clamp(0.0, (z_bins - 1) as f64) as usize;
            z_counts[zb] += 1.0 / slab_vol;
            if has_tmpl {
                let entry = z_by_tmpl
                    .entry(atom_templates[idx].clone())
                    .or_insert_with(|| vec![0.0f64; z_bins]);
                entry[zb] += 1.0 / slab_vol;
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
                        *inter_contacts.entry(format!("{t1}--{t2}")).or_insert(0) += 1;
                    }
                }
                if r < rdf_rmax {
                    let bin = ((r / dr).floor() as usize).min(rdf_bins - 1);
                    rdf_counts[bin] += 2.0;
                }
            }
        }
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
    }

    let topo_versions: Vec<u64> = frames.iter().map(|f| f.topology_version).collect();
    let atom_counts: Vec<usize> = frames.iter().map(|f| f.positions.len()).collect();
    let out = json!({
        "frames": frames.len(),
        "topology_versions": topo_versions,
        "atom_counts_per_frame": atom_counts,
        "mean_close_contacts_lt_0_4nm": (close_contacts_04nm as f64) / nf,
        "pi_pi_stacking_peak": {
            "window_nm": [0.30, 0.45],
            "r_peak_nm": pi_pi_peak_r,
            "g_r_peak": pi_pi_peak_g,
        },
        "inter_template_contacts_lt_0_4nm": inter_contacts_json,
        "z_density_profile": z_profile,
        "z_density_by_template": z_by_tmpl_json,
        "rdf": rdf,
    });
    println!("{}", serde_json::to_string_pretty(&out).unwrap());
    Ok(())
}
