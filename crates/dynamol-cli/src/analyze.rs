//! Built-in OPV scientific trajectory analyzer (`dynamol analyze`).
//! Generic for arbitrary binary, ternary, or multi-component OPV thin films & bulk blends:
//! - Total & per-molecule-template vertical number density profile rho(z)
//! - All-atom & atom-type / residue selective intermolecular pi-pi stacking RDF g(r)
//! - Per-template-pair selective RDFs & pi-pi peak detection in [0.30, 0.45] nm
//! - Inter-template nonbonded Interaction Energy decomposition (LJ-SR, Coul-SR, Total)
//! - Free Volume Fraction (FVR) via 3D Bondi van der Waals grid rasterization
//! - Inter-template interface contact counts (< 0.40 nm), atom/molecule interface vs bulk fractions,
//!   and ternary third-component interface partner share time series
//! - Conjugated molecular plane normal orientation (face-on / tilted / edge-on & Herman's P2)
//! - Per-component unwrapped COM Mean Square Displacement MSD(t) & Einstein self-diffusion D
//! - Origin / DoubaoPlot / Matplotlib ready CSV export via `--csv-dir`

use dynamol_cpu::spme::{SpmeParams, erfc_f64};
use dynamol_io::traj::read_trajectory_strided;
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;

const K_FELEC: f64 = 138.935457644382;

struct MolSpan {
    template: String,
    start: usize,
    len: usize,
    masses: Vec<f64>,
    total_mass: f64,
    heavy_offsets: Vec<usize>,
}

/// Standard Bondi van der Waals radius (nm) inferred from atomic mass (amu),
/// falling back to `0.5 * 2^(1/6) * sigma` for non-standard masses.
fn bondi_radius_nm(mass: f64, sigma_nm: f64) -> f64 {
    if mass < 2.0 {
        0.120 // H
    } else if (11.5..13.0).contains(&mass) {
        0.170 // C
    } else if (13.5..15.0).contains(&mass) {
        0.155 // N
    } else if (15.0..17.0).contains(&mass) {
        0.152 // O
    } else if (18.0..20.0).contains(&mass) {
        0.147 // F
    } else if (30.0..33.5).contains(&mass) {
        0.180 // P/S
    } else if (34.5..36.5).contains(&mass) {
        0.175 // Cl
    } else if (78.0..81.5).contains(&mass) {
        0.185 // Br
    } else if (125.0..129.0).contains(&mass) {
        0.198 // I
    } else if sigma_nm > 0.0 {
        0.5 * 1.122462048309373 * sigma_nm
    } else {
        0.170
    }
}

/// Fast O(N * (R/h)^3) 3D periodic grid rasterization for Free Volume Fraction (FVR).
fn compute_fvr_frame(
    positions: &[[f64; 3]],
    radii_nm: &[f64],
    box_diag: [f64; 3],
    spacing_nm: f64,
    probe_nm: f64,
) -> (f64, f64, f64) {
    let [lx, ly, lz] = box_diag;
    let vol = lx * ly * lz;
    if positions.is_empty() || vol <= 0.0 || spacing_nm <= 0.0 {
        return (vol, vol, 1.0);
    }
    let nx = ((lx / spacing_nm).round() as usize).clamp(8, 256);
    let ny = ((ly / spacing_nm).round() as usize).clamp(8, 256);
    let nz = ((lz / spacing_nm).round() as usize).clamp(8, 256);
    let hx = lx / (nx as f64);
    let hy = ly / (ny as f64);
    let hz = lz / (nz as f64);
    let total_voxels = nx * ny * nz;
    let mut occ = vec![0u8; total_voxels];

    for (p, &r_vdw) in positions.iter().zip(radii_nm.iter()) {
        let r = r_vdw + probe_nm;
        let r2 = r * r;
        let px = p[0].rem_euclid(lx);
        let py = p[1].rem_euclid(ly);
        let pz = p[2].rem_euclid(lz);
        let ix0 = (px / hx).floor() as isize;
        let iy0 = (py / hy).floor() as isize;
        let iz0 = (pz / hz).floor() as isize;
        let rx = (r / hx).ceil() as isize;
        let ry = (r / hy).ceil() as isize;
        let rz = (r / hz).ceil() as isize;
        let nxi = nx as isize;
        let nyi = ny as isize;
        let nzi = nz as isize;

        for dx_i in -rx..=rx {
            let gx = (ix0 + dx_i).rem_euclid(nxi) as usize;
            let mut dx = ((gx as f64 + 0.5) * hx) - px;
            dx -= lx * (dx / lx).round();
            let dx2 = dx * dx;
            if dx2 > r2 {
                continue;
            }
            let xbase = gx * ny;
            for dy_i in -ry..=ry {
                let gy = (iy0 + dy_i).rem_euclid(nyi) as usize;
                let mut dy = ((gy as f64 + 0.5) * hy) - py;
                dy -= ly * (dy / ly).round();
                let dxy2 = dx2 + dy * dy;
                if dxy2 > r2 {
                    continue;
                }
                let row = (xbase + gy) * nz;
                for dz_i in -rz..=rz {
                    let gz = (iz0 + dz_i).rem_euclid(nzi) as usize;
                    let mut dz = ((gz as f64 + 0.5) * hz) - pz;
                    dz -= lz * (dz / lz).round();
                    if dxy2 + dz * dz <= r2 {
                        occ[row + gz] = 1;
                    }
                }
            }
        }
    }

    let occupied_cnt: usize = occ.iter().map(|&v| v as usize).sum();
    let fvr = 1.0 - (occupied_cnt as f64) / (total_voxels as f64);
    (vol, vol * fvr, fvr)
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

fn mol_com_mic(positions: &[[f64; 3]], span: &MolSpan, box_diag: [f64; 3]) -> [f64; 3] {
    let ref_p = positions[span.start];
    let mut com = [0.0; 3];
    for off in 0..span.len {
        let p = positions[span.start + off];
        let m = span.masses[off];
        for a in 0..3 {
            let mut d = p[a] - ref_p[a];
            d -= box_diag[a] * (d / box_diag[a]).round();
            com[a] += m * (ref_p[a] + d);
        }
    }
    let inv_m = 1.0 / span.total_mass.max(1e-30);
    [com[0] * inv_m, com[1] * inv_m, com[2] * inv_m]
}

fn ordered_pair_key(a: &str, b: &str) -> String {
    if a <= b {
        format!("{a}--{b}")
    } else {
        format!("{b}--{a}")
    }
}

/// Ordinary least squares slope of y(x) over the given slice.
fn linear_slope(xs: &[f64], ys: &[f64]) -> f64 {
    let n = xs.len();
    if n < 2 {
        return 0.0;
    }
    let nf = n as f64;
    let mx = xs.iter().sum::<f64>() / nf;
    let my = ys.iter().sum::<f64>() / nf;
    let mut num = 0.0;
    let mut den = 0.0;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let dx = x - mx;
        num += dx * (y - my);
        den += dx * dx;
    }
    if den > 1e-30 { num / den } else { 0.0 }
}

/// Iterates over all unordered atom pairs (a < b) within `rmax` using an O(N) spatial cell list
/// when the box accommodates >= 3 cells per axis and N > 400; otherwise exact O(N^2).
fn for_each_pair_within<F: FnMut(usize, usize, f64)>(
    positions: &[[f64; 3]],
    box_diag: [f64; 3],
    rmax: f64,
    mut f: F,
) {
    let n = positions.len();
    let [lx, ly, lz] = box_diag;
    let rmax2 = rmax * rmax;
    let cx = (lx / rmax).floor() as usize;
    let cy = (ly / rmax).floor() as usize;
    let cz = (lz / rmax).floor() as usize;
    if n <= 400 || cx < 3 || cy < 3 || cz < 3 {
        for a in 0..n {
            let pa = positions[a];
            for (b, pb) in positions.iter().enumerate().skip(a + 1) {
                let mut dx = pa[0] - pb[0];
                let mut dy = pa[1] - pb[1];
                let mut dz = pa[2] - pb[2];
                dx -= lx * (dx / lx).round();
                dy -= ly * (dy / ly).round();
                dz -= lz * (dz / lz).round();
                let r2 = dx * dx + dy * dy + dz * dz;
                if r2 < rmax2 {
                    f(a, b, r2.sqrt());
                }
            }
        }
        return;
    }

    let n_cells = cx * cy * cz;
    let mut cells: Vec<Vec<usize>> = vec![Vec::new(); n_cells];
    let inv_wx = (cx as f64) / lx;
    let inv_wy = (cy as f64) / ly;
    let inv_wz = (cz as f64) / lz;
    for (idx, p) in positions.iter().enumerate() {
        let ix = ((p[0].rem_euclid(lx) * inv_wx).floor() as usize).min(cx - 1);
        let iy = ((p[1].rem_euclid(ly) * inv_wy).floor() as usize).min(cy - 1);
        let iz = ((p[2].rem_euclid(lz) * inv_wz).floor() as usize).min(cz - 1);
        cells[(ix * cy + iy) * cz + iz].push(idx);
    }

    for ix in 0..cx {
        for iy in 0..cy {
            for iz in 0..cz {
                let cid = (ix * cy + iy) * cz + iz;
                let list_a = &cells[cid];
                if list_a.is_empty() {
                    continue;
                }
                for dx_c in [-1isize, 0, 1] {
                    let nx = ((ix as isize + dx_c).rem_euclid(cx as isize)) as usize;
                    for dy_c in [-1isize, 0, 1] {
                        let ny = ((iy as isize + dy_c).rem_euclid(cy as isize)) as usize;
                        for dz_c in [-1isize, 0, 1] {
                            let nz = ((iz as isize + dz_c).rem_euclid(cz as isize)) as usize;
                            let ncid = (nx * cy + ny) * cz + nz;
                            if ncid < cid {
                                continue;
                            }
                            let list_b = &cells[ncid];
                            if list_b.is_empty() {
                                continue;
                            }
                            if ncid == cid {
                                for i in 0..list_a.len() {
                                    let a = list_a[i];
                                    let pa = positions[a];
                                    for &b in &list_a[(i + 1)..] {
                                        let pb = positions[b];
                                        let mut dx = pa[0] - pb[0];
                                        let mut dy = pa[1] - pb[1];
                                        let mut dz = pa[2] - pb[2];
                                        dx -= lx * (dx / lx).round();
                                        dy -= ly * (dy / ly).round();
                                        dz -= lz * (dz / lz).round();
                                        let r2 = dx * dx + dy * dy + dz * dz;
                                        if r2 < rmax2 {
                                            if a < b {
                                                f(a, b, r2.sqrt());
                                            } else {
                                                f(b, a, r2.sqrt());
                                            }
                                        }
                                    }
                                }
                            } else {
                                for &a in list_a {
                                    let pa = positions[a];
                                    for &b in list_b {
                                        let pb = positions[b];
                                        let mut dx = pa[0] - pb[0];
                                        let mut dy = pa[1] - pb[1];
                                        let mut dz = pa[2] - pb[2];
                                        dx -= lx * (dx / lx).round();
                                        dy -= ly * (dy / ly).round();
                                        dz -= lz * (dz / lz).round();
                                        let r2 = dx * dx + dy * dy + dz * dz;
                                        if r2 < rmax2 {
                                            if a < b {
                                                f(a, b, r2.sqrt());
                                            } else {
                                                f(b, a, r2.sqrt());
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

pub fn run(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err(
            "usage: dynamol analyze <traj.dmtj|traj.xtc> [--z-bins 20] [--rdf-rmax 1.2] [--rdf-bins 60] [--rdf-atom-types ca,cc,cd] [--rdf-residues R1,R2] [--ie-cutoff 1.0] [--fvr-spacing 0.10] [--fvr-probe-nm 0.0] [--frame-stride 1] [--max-frames N] [--top <system.top>] [--csv-dir <dir>]"
                .into(),
        );
    }
    let path = PathBuf::from(&args[0]);
    let mut z_bins = 20usize;
    let mut rdf_rmax = 1.2f64;
    let mut rdf_bins = 60usize;
    let mut rdf_atom_types_arg: Option<String> = None;
    let mut rdf_residues_arg: Option<String> = None;
    let mut ie_cutoff = 1.0f64;
    let mut fvr_spacing = 0.10f64;
    let mut fvr_probe_nm = 0.0f64;
    let mut frame_stride = 1usize;
    let mut max_frames: Option<usize> = None;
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
            "--rdf-atom-types" => {
                rdf_atom_types_arg = Some(next(i)?.to_string());
                i += 2;
            }
            "--rdf-residues" => {
                rdf_residues_arg = Some(next(i)?.to_string());
                i += 2;
            }
            "--ie-cutoff" => {
                ie_cutoff = next(i)?.parse().map_err(|_| "bad --ie-cutoff")?;
                i += 2;
            }
            "--fvr-spacing" => {
                fvr_spacing = next(i)?.parse().map_err(|_| "bad --fvr-spacing")?;
                i += 2;
            }
            "--fvr-probe-nm" => {
                fvr_probe_nm = next(i)?.parse().map_err(|_| "bad --fvr-probe-nm")?;
                i += 2;
            }
            "--frame-stride" => {
                frame_stride = next(i)?.parse().map_err(|_| "bad --frame-stride")?;
                i += 2;
            }
            "--max-frames" => {
                max_frames = Some(next(i)?.parse().map_err(|_| "bad --max-frames")?);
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

    let frames = read_trajectory_strided(&path, frame_stride, max_frames)?;
    if frames.is_empty() {
        return Err("trajectory contains zero frames".into());
    }

    let sel_type_set: BTreeSet<String> = rdf_atom_types_arg
        .as_deref()
        .unwrap_or("ca,cc,cd")
        .split(',')
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    let sel_res_set: BTreeSet<String> = rdf_residues_arg
        .as_deref()
        .unwrap_or("")
        .split(',')
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();

    let mut atom_templates = Vec::<String>::new();
    let mut atom_mol_id = Vec::<usize>::new();
    let mut atom_is_heavy = Vec::<bool>::new();
    let mut atom_is_selected = Vec::<bool>::new();
    let mut atom_charges = Vec::<f64>::new();
    let mut atom_sigmas = Vec::<f64>::new();
    let mut atom_epsilons = Vec::<f64>::new();
    let mut atom_vdw_radii = Vec::<f64>::new();
    let mut mol_spans = Vec::<MolSpan>::new();
    let mut orient_spans = Vec::<usize>::new();
    let mut sel_counts_by_tmpl: BTreeMap<String, usize> = BTreeMap::new();
    let mut heavy_counts_by_tmpl: BTreeMap<String, usize> = BTreeMap::new();
    let mut mol_counts_by_tmpl: BTreeMap<String, usize> = BTreeMap::new();
    let mut total_sel_atoms = 0usize;
    let mut used_fallback_heavy_sel = false;

    if let Some(ref tp) = top_path {
        let top = dynamol_io::top::read_top(tp)?;
        let mut off = 0usize;
        let mut mol_idx = 0usize;
        for block in &top.blocks {
            let tmpl = &top.templates[&block.name];
            let n_m = tmpl.atoms.len();
            let masses: Vec<f64> = tmpl.atoms.iter().map(|a| a.mass).collect();
            let total_mass: f64 = masses.iter().sum();
            let heavy_offsets: Vec<usize> = tmpl
                .atoms
                .iter()
                .enumerate()
                .filter_map(|(idx, a)| (a.mass > 2.0).then_some(idx))
                .collect();
            for _ in 0..block.count {
                for a in &tmpl.atoms {
                    let is_h = a.mass > 2.0;
                    let type_ok = sel_type_set.contains(&a.atom_type.to_ascii_lowercase());
                    let res_ok = sel_res_set.is_empty()
                        || sel_res_set.contains(&a.residue.to_ascii_lowercase());
                    let is_sel = type_ok && res_ok;
                    let (sig, eps) = top
                        .atom_types
                        .get(&a.atom_type)
                        .map_or((0.0, 0.0), |at| (at.sigma, at.epsilon));
                    atom_templates.push(block.name.clone());
                    atom_mol_id.push(mol_idx);
                    atom_is_heavy.push(is_h);
                    atom_is_selected.push(is_sel);
                    atom_charges.push(a.charge);
                    atom_sigmas.push(sig);
                    atom_epsilons.push(eps);
                    atom_vdw_radii.push(bondi_radius_nm(a.mass, sig));
                    if is_h {
                        *heavy_counts_by_tmpl.entry(block.name.clone()).or_insert(0) += 1;
                    }
                    if is_sel {
                        *sel_counts_by_tmpl.entry(block.name.clone()).or_insert(0) += 1;
                        total_sel_atoms += 1;
                    }
                }
                if heavy_offsets.len() >= 10 {
                    orient_spans.push(mol_idx);
                }
                mol_spans.push(MolSpan {
                    template: block.name.clone(),
                    start: off,
                    len: n_m,
                    masses: masses.clone(),
                    total_mass,
                    heavy_offsets: heavy_offsets.clone(),
                });
                *mol_counts_by_tmpl.entry(block.name.clone()).or_insert(0) += 1;
                off += n_m;
                mol_idx += 1;
            }
        }
        if total_sel_atoms == 0 && !atom_is_heavy.is_empty() {
            used_fallback_heavy_sel = true;
            for idx in 0..atom_is_heavy.len() {
                if atom_is_heavy[idx] {
                    atom_is_selected[idx] = true;
                    *sel_counts_by_tmpl
                        .entry(atom_templates[idx].clone())
                        .or_insert(0) += 1;
                    total_sel_atoms += 1;
                }
            }
        }
    }

    // Ewald screening beta for GROMACS-aligned Coul-SR interaction energy at ie_cutoff
    let ie_beta = SpmeParams {
        cutoff: ie_cutoff,
        ewald_rtol: 1e-5,
        grid: [32, 32, 32],
        order: 4,
        shift: true,
    }
    .beta()
    .unwrap_or(3.12341327);
    let ie_coul_shift = erfc_f64(ie_beta * ie_cutoff) / ie_cutoff;

    let mut z_counts = vec![0.0f64; z_bins];
    let mut z_by_tmpl: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut z_stats_by_tmpl: BTreeMap<String, (f64, f64, u64, [u64; 3])> = BTreeMap::new();
    let mut inter_contacts: BTreeMap<String, u64> = BTreeMap::new();
    // Interaction Energy accumulator: pair_key -> (sum_lj_sr, sum_coul_sr)
    let mut ie_acc: BTreeMap<String, (f64, f64)> = BTreeMap::new();
    // FVR records: (step, time_ps, box_vol_nm3, free_vol_nm3, fvr)
    let mut fvr_records: Vec<(u64, f64, f64, f64, f64)> = Vec::new();
    let mut orient_acc: BTreeMap<String, (u64, u64, u64, f64, u64)> = BTreeMap::new();
    let mut tmpl_frames = 0usize;
    let mut tmpl_vol_sum = 0.0f64;
    let mut time_series = Vec::with_capacity(frames.len());

    let mut rdf_counts = vec![0.0f64; rdf_bins];
    let mut sel_rdf_all = vec![0.0f64; rdf_bins];
    let mut sel_rdf_pairs: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut close_contacts_04nm = 0u64;
    let mut total_vol = 0.0;
    let mut total_atoms = 0.0;
    let dr = rdf_rmax / (rdf_bins as f64);
    let pair_cutoff = rdf_rmax.max(0.40).max(ie_cutoff);

    let mut msd_times: Vec<f64> = Vec::new();
    let mut msd_unwrapped_coms: Vec<Vec<[f64; 3]>> = Vec::new();
    let mut prev_raw_coms: Option<Vec<[f64; 3]>> = None;
    let mut cur_unwrap_coms: Vec<[f64; 3]> = Vec::new();

    let last_lz = frames.last().unwrap().cell.diagonal[2];
    let dz = last_lz / (z_bins as f64);

    for f in &frames {
        if f.cell.tilt.iter().any(|&v| v.abs() > 1e-6) {
            return Err(format!(
                "dynamol analyze currently requires orthogonal cells (non-zero triclinic tilt {:?} at step {})",
                f.cell.tilt, f.step
            ));
        }
        let [lx, ly, lz] = f.cell.diagonal;
        let vol = lx * ly * lz;
        let n = f.positions.len();
        total_vol += vol;
        total_atoms += n as f64;
        let slab_vol = lx * ly * (lz / (z_bins as f64));
        let has_tmpl = !atom_templates.is_empty() && atom_templates.len() == n;
        if has_tmpl {
            tmpl_frames += 1;
            tmpl_vol_sum += vol;
        }

        let mut frame_inter: BTreeMap<String, u64> = BTreeMap::new();
        let mut atom_hetero_hit = if has_tmpl { vec![false; n] } else { Vec::new() };
        let mut mol_hetero_hit = if has_tmpl {
            vec![false; mol_spans.len()]
        } else {
            Vec::new()
        };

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

        for_each_pair_within(&f.positions, f.cell.diagonal, pair_cutoff, |a, b, r| {
            if r < 0.40 {
                close_contacts_04nm += 1;
                if has_tmpl && atom_templates[a] != atom_templates[b] {
                    let key = ordered_pair_key(&atom_templates[a], &atom_templates[b]);
                    *inter_contacts.entry(key.clone()).or_insert(0) += 1;
                    *frame_inter.entry(key).or_insert(0) += 1;
                    if atom_is_heavy[a] && atom_is_heavy[b] {
                        atom_hetero_hit[a] = true;
                        atom_hetero_hit[b] = true;
                        mol_hetero_hit[atom_mol_id[a]] = true;
                        mol_hetero_hit[atom_mol_id[b]] = true;
                    }
                }
            }
            if has_tmpl && r < ie_cutoff && r > 1e-6 && atom_mol_id[a] != atom_mol_id[b] {
                let key = ordered_pair_key(&atom_templates[a], &atom_templates[b]);
                let sig = 0.5 * (atom_sigmas[a] + atom_sigmas[b]);
                let eps = (atom_epsilons[a] * atom_epsilons[b]).sqrt();
                let mut e_lj = 0.0;
                if eps > 0.0 && sig > 0.0 {
                    let sr = sig / r;
                    let sr6 = sr.powi(6);
                    let src = sig / ie_cutoff;
                    let src6 = src.powi(6);
                    e_lj = 4.0 * eps * (sr6 * (sr6 - 1.0) - src6 * (src6 - 1.0));
                }
                let qq = K_FELEC * atom_charges[a] * atom_charges[b];
                let e_coul = if qq != 0.0 {
                    qq * (erfc_f64(ie_beta * r) / r - ie_coul_shift)
                } else {
                    0.0
                };
                let entry = ie_acc.entry(key).or_insert((0.0, 0.0));
                entry.0 += e_lj;
                entry.1 += e_coul;
            }
            if r < rdf_rmax {
                let bin = ((r / dr).floor() as usize).min(rdf_bins - 1);
                rdf_counts[bin] += 2.0;
                if has_tmpl
                    && atom_is_selected[a]
                    && atom_is_selected[b]
                    && atom_mol_id[a] != atom_mol_id[b]
                {
                    sel_rdf_all[bin] += 2.0;
                    let key = ordered_pair_key(&atom_templates[a], &atom_templates[b]);
                    let w = if atom_templates[a] == atom_templates[b] {
                        2.0
                    } else {
                        1.0
                    };
                    sel_rdf_pairs
                        .entry(key)
                        .or_insert_with(|| vec![0.0f64; rdf_bins])[bin] += w;
                }
            }
        });

        let mut frame_orient: BTreeMap<String, (u64, f64, u64)> = BTreeMap::new();
        let mut frame_atom_iface = serde_json::Map::new();
        let mut frame_atom_bulk = serde_json::Map::new();
        let mut frame_mol_iface = serde_json::Map::new();
        let mut frame_mol_bulk = serde_json::Map::new();
        let mut frame_partner_share = serde_json::Map::new();
        let mut frame_fvr = None;

        if has_tmpl {
            let (bvol, fvol, fvr_val) = compute_fvr_frame(
                &f.positions,
                &atom_vdw_radii,
                f.cell.diagonal,
                fvr_spacing,
                fvr_probe_nm,
            );
            fvr_records.push((f.step, f.time_ps, bvol, fvol, fvr_val));
            frame_fvr = Some(fvr_val);

            for &midx in &orient_spans {
                let sp = &mol_spans[midx];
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

            let mut heavy_hit_by_tmpl: BTreeMap<String, usize> = BTreeMap::new();
            for idx in 0..n {
                if atom_hetero_hit[idx] {
                    *heavy_hit_by_tmpl
                        .entry(atom_templates[idx].clone())
                        .or_insert(0) += 1;
                }
            }
            let mut mol_hit_by_tmpl: BTreeMap<String, usize> = BTreeMap::new();
            for (midx, sp) in mol_spans.iter().enumerate() {
                if mol_hetero_hit[midx] {
                    *mol_hit_by_tmpl.entry(sp.template.clone()).or_insert(0) += 1;
                }
            }
            for (tname, &h_tot) in &heavy_counts_by_tmpl {
                let h_hit = *heavy_hit_by_tmpl.get(tname).unwrap_or(&0);
                let frac = (h_hit as f64) / (h_tot.max(1) as f64);
                frame_atom_iface.insert(tname.clone(), json!(frac));
                frame_atom_bulk.insert(tname.clone(), json!(1.0 - frac));
            }
            for (tname, &m_tot) in &mol_counts_by_tmpl {
                let m_hit = *mol_hit_by_tmpl.get(tname).unwrap_or(&0);
                let frac = (m_hit as f64) / (m_tot.max(1) as f64);
                frame_mol_iface.insert(tname.clone(), json!(frac));
                frame_mol_bulk.insert(tname.clone(), json!(1.0 - frac));
            }
            for tname in mol_counts_by_tmpl.keys() {
                let mut total_c = 0.0f64;
                let mut per_p = Vec::<(String, f64)>::new();
                for (pkey, &pcnt) in &frame_inter {
                    let parts: Vec<&str> = pkey.split("--").collect();
                    if parts.len() == 2 && (parts[0] == tname || parts[1] == tname) {
                        let partner = if parts[0] == tname { parts[1] } else { parts[0] };
                        let v = pcnt as f64;
                        per_p.push((partner.to_string(), v));
                        total_c += v;
                    }
                }
                let mut pm = serde_json::Map::new();
                if total_c > 0.0 {
                    for (p, v) in per_p {
                        pm.insert(p, json!(v / total_c));
                    }
                }
                frame_partner_share.insert(tname.clone(), json!(pm));
            }

            let raw_coms: Vec<[f64; 3]> = mol_spans
                .iter()
                .map(|sp| mol_com_mic(&f.positions, sp, f.cell.diagonal))
                .collect();
            if let Some(ref prev) = prev_raw_coms {
                for (m_i, (r_cur, r_prev)) in raw_coms.iter().zip(prev.iter()).enumerate() {
                    for a in 0..3 {
                        let mut d = r_cur[a] - r_prev[a];
                        d -= f.cell.diagonal[a] * (d / f.cell.diagonal[a]).round();
                        cur_unwrap_coms[m_i][a] += d;
                    }
                }
            } else {
                cur_unwrap_coms = raw_coms.clone();
            }
            prev_raw_coms = Some(raw_coms);
            msd_times.push(f.time_ps);
            msd_unwrapped_coms.push(cur_unwrap_coms.clone());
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
            "fvr": frame_fvr,
            "inter_template_contacts": frame_inter,
            "atom_interface_fraction_by_template": frame_atom_iface,
            "atom_bulk_fraction_by_template": frame_atom_bulk,
            "mol_interface_fraction_by_template": frame_mol_iface,
            "mol_bulk_fraction_by_template": frame_mol_bulk,
            "interface_partner_share_by_template": frame_partner_share,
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

    // Normalize selective intermolecular pi-pi stacking RDFs
    let mut sel_g_all = vec![0.0f64; rdf_bins];
    let mut sel_g_pairs: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut sel_peaks_json = serde_json::Map::new();

    if tmpl_frames > 0 && total_sel_atoms > 0 {
        let tf = tmpl_frames as f64;
        let mean_tvol = tmpl_vol_sum / tf;
        let n_sel_f = total_sel_atoms as f64;
        let rho_sel = n_sel_f / mean_tvol;
        let mut pk_r = 0.0;
        let mut pk_g = 0.0;
        for (k, &c) in sel_rdf_all.iter().enumerate() {
            let r_lo = (k as f64) * dr;
            let r_hi = ((k + 1) as f64) * dr;
            let r_mid = 0.5 * (r_lo + r_hi);
            let shell_vol = (4.0 / 3.0) * PI * (r_hi.powi(3) - r_lo.powi(3));
            let g = (c / tf) / (n_sel_f * rho_sel * shell_vol);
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

        for (pkey, counts) in &sel_rdf_pairs {
            let parts: Vec<&str> = pkey.split("--").collect();
            if parts.len() != 2 {
                continue;
            }
            let na = *sel_counts_by_tmpl.get(parts[0]).unwrap_or(&0) as f64;
            let nb = *sel_counts_by_tmpl.get(parts[1]).unwrap_or(&0) as f64;
            if na == 0.0 || nb == 0.0 {
                continue;
            }
            let norm_base = na * (nb / mean_tvol);
            let mut gvec = vec![0.0f64; rdf_bins];
            let mut pr = 0.0;
            let mut pg = 0.0;
            for (k, &c) in counts.iter().enumerate() {
                let r_lo = (k as f64) * dr;
                let r_hi = ((k + 1) as f64) * dr;
                let r_mid = 0.5 * (r_lo + r_hi);
                let shell_vol = (4.0 / 3.0) * PI * (r_hi.powi(3) - r_lo.powi(3));
                let g = (c / tf) / (norm_base * shell_vol);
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

    // Interaction energy summary per template pair
    let mut ie_json = serde_json::Map::new();
    let mut ie_rows: Vec<(String, f64, f64, f64, f64)> = Vec::new();
    if tmpl_frames > 0 {
        let tf = tmpl_frames as f64;
        for (pkey, &(sum_lj, sum_coul)) in &ie_acc {
            let e_lj = sum_lj / tf;
            let e_coul = sum_coul / tf;
            let e_tot = e_lj + e_coul;
            let parts: Vec<&str> = pkey.split("--").collect();
            let min_mols = if parts.len() == 2 {
                let ma = *mol_counts_by_tmpl.get(parts[0]).unwrap_or(&1);
                let mb = *mol_counts_by_tmpl.get(parts[1]).unwrap_or(&1);
                ma.min(mb).max(1) as f64
            } else {
                1.0
            };
            let per_mol_min = e_tot / min_mols;
            ie_json.insert(
                pkey.clone(),
                json!({
                    "e_lj_sr_kj_mol": e_lj,
                    "e_coul_sr_kj_mol": e_coul,
                    "e_total_sr_kj_mol": e_tot,
                    "e_per_minority_mol_kj_mol": per_mol_min,
                }),
            );
            ie_rows.push((pkey.clone(), e_lj, e_coul, e_tot, per_mol_min));
        }
    }

    // FVR summary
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
            "mean_box_vol_nm3": mean_vol,
            "mean_free_vol_nm3": mean_free,
        })
    } else {
        json!(null)
    };

    // Per-component MSD(dt) and Einstein self-diffusion D = slope / 6
    let mut msd_dt: Vec<f64> = Vec::new();
    let mut msd_by_tmpl: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut msd_summary_json = serde_json::Map::new();
    if msd_unwrapped_coms.len() >= 2 {
        let nf_m = msd_unwrapped_coms.len();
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
        let mut mols_by_tmpl: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for (midx, sp) in mol_spans.iter().enumerate() {
            mols_by_tmpl
                .entry(sp.template.clone())
                .or_default()
                .push(midx);
        }
        let max_lag = nf_m - 1;
        for &tm in &msd_times {
            msd_dt.push(tm - t0);
        }
        for (tname, mlist) in &mols_by_tmpl {
            let mut curve = vec![0.0f64; max_lag + 1];
            for (lag, c_val) in curve.iter_mut().enumerate().skip(1) {
                let mut sum_r2 = 0.0;
                let n_origins = if uniform { nf_m - lag } else { 1 };
                for orig in 0..n_origins {
                    let c0 = &msd_unwrapped_coms[orig];
                    let c1 = &msd_unwrapped_coms[orig + lag];
                    for &midx in mlist {
                        let dx = c1[midx][0] - c0[midx][0];
                        let dy = c1[midx][1] - c0[midx][1];
                        let dz_m = c1[midx][2] - c0[midx][2];
                        sum_r2 += dx * dx + dy * dy + dz_m * dz_m;
                    }
                }
                *c_val = sum_r2 / ((n_origins * mlist.len()) as f64);
            }
            let fit_start = if curve.len() >= 5 { curve.len() / 5 } else { 0 };
            let slope = linear_slope(&msd_dt[fit_start..], &curve[fit_start..]);
            let d_nm2_ps = (slope / 6.0).max(0.0);
            let d_cm2_s = d_nm2_ps * 1.0e-2;
            msd_summary_json.insert(
                tname.clone(),
                json!({
                    "n_molecules": mlist.len(),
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

        // 1. rho_z.csv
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

        // 4. interaction_energy.csv (PLY Chapter 4 LJ-SR + Coul-SR + Total by template pair)
        if !ie_rows.is_empty() {
            let mut w = BufWriter::new(
                File::create(cdir.join("interaction_energy.csv")).map_err(|e| e.to_string())?,
            );
            writeln!(
                w,
                "pair,e_lj_sr_kj_mol,e_coul_sr_kj_mol,e_total_sr_kj_mol,e_per_minority_mol_kj_mol"
            )
            .map_err(|e| e.to_string())?;
            for (pkey, elj, ec, etot, epm) in &ie_rows {
                writeln!(w, "{pkey},{elj:.6},{ec:.6},{etot:.6},{epm:.6}")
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
            for &(st, tm, bvol, fvol, fv) in &fvr_records {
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
                "template,samples,face_on_frac,tilted_frac,edge_on_frac,hermans_p2,mean_z_nm,std_z_nm"
            )
            .map_err(|e| e.to_string())?;
            for (tname, &(face, tilt, edge, sum_c2, cnt)) in &orient_acc {
                let cf = cnt.max(1) as f64;
                let p2 = 0.5 * (3.0 * (sum_c2 / cf) - 1.0);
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
                    "{tname},{cnt},{:.6},{:.6},{:.6},{p2:.6},{mz:.6},{sz:.6}",
                    (face as f64) / cf,
                    (tilt as f64) / cf,
                    (edge as f64) / cf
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
            for ts in &time_series {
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
        "selective_pi_pi_rdf": {
            "atom_types": sel_type_set.into_iter().collect::<Vec<_>>(),
            "residues": sel_res_set.into_iter().collect::<Vec<_>>(),
            "fallback_all_heavy": used_fallback_heavy_sel,
            "selected_atom_count": total_sel_atoms,
            "intermolecular_only": true,
            "peaks_0_30_to_0_45_nm": sel_peaks_json,
        },
        "interaction_energy_kj_mol": {
            "cutoff_nm": ie_cutoff,
            "pairs": ie_json,
        },
        "free_volume_fraction": fvr_json,
        "msd_diffusion_by_template": msd_summary_json,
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
