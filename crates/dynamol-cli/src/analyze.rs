//! Built-in OPV scientific trajectory analyzer (`dynamol analyze`).
//! Computes Z-axis number density profile rho(z), radial distribution function g(r),
//! and close-contact (pi-pi / packing) statistics from binary `.dmtj` trajectories.

use dynamol_io::traj::read_trajectory;
use serde_json::json;
use std::f64::consts::PI;
use std::path::PathBuf;

pub fn run(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err(
            "usage: dynamol analyze <traj.dmtj> [--z-bins 20] [--rdf-rmax 1.2] [--rdf-bins 60]"
                .into(),
        );
    }
    let path = PathBuf::from(&args[0]);
    let mut z_bins = 20usize;
    let mut rdf_rmax = 1.2f64;
    let mut rdf_bins = 60usize;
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
            other => return Err(format!("unknown flag {other}")),
        }
    }

    let frames = read_trajectory(&path)?;
    if frames.is_empty() {
        return Err("trajectory contains zero frames".into());
    }

    let mut z_counts = vec![0.0f64; z_bins];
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
        for p in &f.positions {
            let zb = ((p[2].rem_euclid(lz) / lz) * (z_bins as f64))
                .floor()
                .clamp(0.0, (z_bins - 1) as f64) as usize;
            z_counts[zb] += 1.0 / slab_vol;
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
    let rdf: Vec<_> = rdf_counts
        .iter()
        .enumerate()
        .map(|(k, &c)| {
            let r_lo = (k as f64) * dr;
            let r_hi = ((k + 1) as f64) * dr;
            let shell_vol = (4.0 / 3.0) * PI * (r_hi.powi(3) - r_lo.powi(3));
            let g_r = if mean_n > 0.0 && mean_rho > 0.0 {
                (c / nf) / (mean_n * mean_rho * shell_vol)
            } else {
                0.0
            };
            json!({
                "r_center_nm": 0.5 * (r_lo + r_hi),
                "g_r": g_r,
            })
        })
        .collect();

    let topo_versions: Vec<u64> = frames.iter().map(|f| f.topology_version).collect();
    let atom_counts: Vec<usize> = frames.iter().map(|f| f.positions.len()).collect();
    let out = json!({
        "frames": frames.len(),
        "topology_versions": topo_versions,
        "atom_counts_per_frame": atom_counts,
        "mean_close_contacts_lt_0_4nm": (close_contacts_04nm as f64) / nf,
        "z_density_profile": z_profile,
        "rdf": rdf,
    });
    println!("{}", serde_json::to_string_pretty(&out).unwrap());
    Ok(())
}
