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

use dynamol_core::Cell;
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

struct FrameTopology {
    atom_templates: Vec<String>,
    atom_mol_id: Vec<usize>,
    atom_is_heavy: Vec<bool>,
    atom_is_selected: Vec<bool>,
    atom_charges: Vec<f64>,
    atom_sigmas: Vec<f64>,
    atom_epsilons: Vec<f64>,
    atom_vdw_radii: Vec<f64>,
    mol_spans: Vec<MolSpan>,
    orient_spans: Vec<usize>,
    sel_counts_by_tmpl: BTreeMap<String, usize>,
    heavy_counts_by_tmpl: BTreeMap<String, usize>,
    mol_counts_by_tmpl: BTreeMap<String, usize>,
    total_sel_atoms: usize,
    used_fallback_heavy_sel: bool,
    comb_rule: u8,
}

impl FrameTopology {
    fn from_blocks(
        top: &dynamol_io::top::Topology,
        blocks: &[(String, usize)],
        sel_type_set: &BTreeSet<String>,
        sel_res_set: &BTreeSet<String>,
    ) -> Self {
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

        let mut off = 0usize;
        let mut mol_idx = 0usize;
        for (bname, bcount) in blocks {
            let Some(tmpl) = top.templates.get(bname) else {
                continue;
            };
            let n_m = tmpl.atoms.len();
            let masses: Vec<f64> = tmpl.atoms.iter().map(|a| a.mass).collect();
            let total_mass: f64 = masses.iter().sum();
            let heavy_offsets: Vec<usize> = tmpl
                .atoms
                .iter()
                .enumerate()
                .filter_map(|(idx, a)| (a.mass > 2.0).then_some(idx))
                .collect();
            for _ in 0..*bcount {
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
                    atom_templates.push(bname.clone());
                    atom_mol_id.push(mol_idx);
                    atom_is_heavy.push(is_h);
                    atom_is_selected.push(is_sel);
                    atom_charges.push(a.charge);
                    atom_sigmas.push(sig);
                    atom_epsilons.push(eps);
                    atom_vdw_radii.push(bondi_radius_nm(a.mass, sig));
                    if is_h {
                        *heavy_counts_by_tmpl.entry(bname.clone()).or_insert(0) += 1;
                    }
                    if is_sel {
                        *sel_counts_by_tmpl.entry(bname.clone()).or_insert(0) += 1;
                        total_sel_atoms += 1;
                    }
                }
                if heavy_offsets.len() >= 10 {
                    orient_spans.push(mol_idx);
                }
                mol_spans.push(MolSpan {
                    template: bname.clone(),
                    start: off,
                    len: n_m,
                    masses: masses.clone(),
                    total_mass,
                    heavy_offsets: heavy_offsets.clone(),
                });
                *mol_counts_by_tmpl.entry(bname.clone()).or_insert(0) += 1;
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
        Self {
            atom_templates,
            atom_mol_id,
            atom_is_heavy,
            atom_is_selected,
            atom_charges,
            atom_sigmas,
            atom_epsilons,
            atom_vdw_radii,
            mol_spans,
            orient_spans,
            sel_counts_by_tmpl,
            heavy_counts_by_tmpl,
            mol_counts_by_tmpl,
            total_sel_atoms,
            used_fallback_heavy_sel,
            comb_rule: top.defaults.comb_rule as u8,
        }
    }
}

type TopoSidecar = (
    BTreeMap<u64, Vec<(String, usize)>>,
    BTreeMap<u64, Vec<u64>>,
);

fn load_topo_sidecar(traj_path: &std::path::Path) -> TopoSidecar {
    let sidecar = PathBuf::from(format!("{}.topo.json", traj_path.display()));
    let Ok(txt) = fs::read_to_string(&sidecar) else {
        return (BTreeMap::new(), BTreeMap::new());
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&txt) else {
        return (BTreeMap::new(), BTreeMap::new());
    };
    let mut out = BTreeMap::new();
    let mut mol_ids = BTreeMap::new();
    if let Some(obj) = val.get("versions").and_then(|v| v.as_object()) {
        for (k, arr) in obj {
            let Ok(ver) = k.parse::<u64>() else { continue };
            let Some(items) = arr.as_array() else { continue };
            let mut blocks = Vec::new();
            for item in items {
                if let Some(pair) = item.as_array()
                    && pair.len() == 2
                    && let (Some(name), Some(cnt)) = (pair[0].as_str(), pair[1].as_u64())
                {
                    blocks.push((name.to_string(), cnt as usize));
                }
            }
            if !blocks.is_empty() {
                out.insert(ver, blocks);
            }
        }
    }
    if let Some(obj) = val.get("surviving_mol_ids").and_then(|v| v.as_object()) {
        for (k, arr) in obj {
            let Ok(ver) = k.parse::<u64>() else { continue };
            let Some(items) = arr.as_array() else { continue };
            let ids: Vec<u64> = items.iter().filter_map(|v| v.as_u64()).collect();
            if !ids.is_empty() {
                mol_ids.insert(ver, ids);
            }
        }
    }
    (out, mol_ids)
}

fn infer_evaporated_blocks(
    top: &dynamol_io::top::Topology,
    base_blocks: &[(String, usize)],
    target_atoms: usize,
) -> Option<Vec<(String, usize)>> {
    let base_atoms: usize = base_blocks
        .iter()
        .map(|(name, cnt)| top.templates.get(name).map_or(0, |t| t.atoms.len()) * (*cnt))
        .sum();
    if target_atoms == base_atoms {
        return Some(base_blocks.to_vec());
    }
    if target_atoms > base_atoms {
        return None;
    }
    let missing = base_atoms - target_atoms;
    // Scan in reverse so trailing solvent blocks match first when no sidecar is present.
    for idx in (0..base_blocks.len()).rev() {
        let (ref name, cnt) = base_blocks[idx];
        let nat = top.templates.get(name).map_or(0, |t| t.atoms.len());
        if nat > 0 && missing.is_multiple_of(nat) {
            let removed = missing / nat;
            if removed <= cnt {
                let mut inferred = base_blocks.to_vec();
                inferred[idx].1 -= removed;
                return Some(inferred);
            }
        }
    }
    None
}

/// Standard Bondi van der Waals radius (nm) inferred from atomic mass (amu),
/// falling back to `0.5 * 2^(1/6) * sigma` for non-standard masses.
fn bondi_radius_nm(mass: f64, sigma_nm: f64) -> f64 {
    if mass <= 0.0 {
        if sigma_nm > 0.0 {
            0.5 * 1.122462048309373 * sigma_nm
        } else {
            0.0 // Massless virtual site without LJ radius
        }
    } else if mass < 2.0 {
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

/// Perpendicular heights `(h_x, h_y, h_z)` between opposite faces of an upper-triangular cell `H`.
fn cell_perp_heights(cell: Cell) -> [f64; 3] {
    let [ax, by, cz] = cell.diagonal;
    let [bx, cx, cy] = cell.tilt;
    let h00 = 1.0 / ax;
    let h11 = 1.0 / by;
    let h01 = -bx / (ax * by);
    let h12 = -cy / (by * cz);
    let h02 = (bx * cy - by * cx) / (ax * by * cz);
    [
        1.0 / (h00 * h00 + h01 * h01 + h02 * h02).sqrt(),
        1.0 / (h11 * h11 + h12 * h12).sqrt(),
        cz,
    ]
}

/// Exact minimum-image displacement vector for arbitrary orthogonal or triclinic cells.
#[inline]
fn mic_cell(cell: Cell, d: [f64; 3]) -> [f64; 3] {
    let [ax, by, cz] = cell.diagonal;
    let [bx, cx, cy] = cell.tilt;
    let nz = (d[2] / cz).round();
    let mut tx = d[0] - cx * nz;
    let mut ty = d[1] - cy * nz;
    let mut tz = d[2] - cz * nz;
    let ny = (ty / by).round();
    tx -= bx * ny;
    ty -= by * ny;
    let nx = (tx / ax).round();
    tx -= ax * nx;
    if bx.abs() > 1e-12 || cx.abs() > 1e-12 || cy.abs() > 1e-12 {
        let min_l = ax.min(by).min(cz);
        let mut best_sq = tx * tx + ty * ty + tz * tz;
        if best_sq >= 0.25 * min_l * min_l {
            let (mut bx0, mut by0, mut bz0) = (tx, ty, tz);
            for ix in -1..=1 {
                let fx = ix as f64;
                for iy in -1..=1 {
                    let fy = iy as f64;
                    for iz in -1..=1 {
                        let fz = iz as f64;
                        let vx = tx - (ax * fx + bx * fy + cx * fz);
                        let vy = ty - (by * fy + cy * fz);
                        let vz = tz - (cz * fz);
                        let sq = vx * vx + vy * vy + vz * vz;
                        if sq < best_sq {
                            best_sq = sq;
                            bx0 = vx;
                            by0 = vy;
                            bz0 = vz;
                        }
                    }
                }
            }
            tx = bx0;
            ty = by0;
            tz = bz0;
        }
    }
    [tx, ty, tz]
}

/// Fast O(N * (R/h)^3) 3D periodic grid rasterization for Free Volume Fraction (FVR)
/// supporting arbitrary orthogonal and triclinic boxes via equal-volume fractional voxels.
fn compute_fvr_frame(
    positions: &[[f64; 3]],
    radii_nm: &[f64],
    cell: Cell,
    spacing_nm: f64,
    probe_nm: f64,
) -> (f64, f64, f64) {
    let [lx, ly, lz] = cell.diagonal;
    let vol = lx * ly * lz;
    if positions.is_empty() || vol <= 0.0 || spacing_nm <= 0.0 {
        return (vol, vol, 1.0);
    }
    let [hx_box, hy_box, hz_box] = cell_perp_heights(cell);
    let nx = ((hx_box / spacing_nm).round() as usize).clamp(8, 256);
    let ny = ((hy_box / spacing_nm).round() as usize).clamp(8, 256);
    let nz = ((hz_box / spacing_nm).round() as usize).clamp(8, 256);
    let hx = hx_box / (nx as f64);
    let hy = hy_box / (ny as f64);
    let hz = hz_box / (nz as f64);
    let is_ortho = cell.tilt.iter().all(|&t| t.abs() <= 1e-12);
    let total_voxels = nx * ny * nz;
    let mut occ = vec![0u8; total_voxels];

    for (p, &r_vdw) in positions.iter().zip(radii_nm.iter()) {
        let r = r_vdw + probe_nm;
        let r2 = r * r;
        let s = cell.fractional(*p);
        let sx = s[0] - s[0].floor();
        let sy = s[1] - s[1].floor();
        let sz = s[2] - s[2].floor();
        let ix0 = (sx * (nx as f64)).floor() as isize;
        let iy0 = (sy * (ny as f64)).floor() as isize;
        let iz0 = (sz * (nz as f64)).floor() as isize;
        let rx = (r / hx).ceil() as isize;
        let ry = (r / hy).ceil() as isize;
        let rz = (r / hz).ceil() as isize;
        let nxi = nx as isize;
        let nyi = ny as isize;
        let nzi = nz as isize;

        if is_ortho {
            let px = sx * lx;
            let py = sy * ly;
            let pz = sz * lz;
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
        } else {
            let inv_nx = 1.0 / (nx as f64);
            let inv_ny = 1.0 / (ny as f64);
            let inv_nz = 1.0 / (nz as f64);
            for dx_i in -rx..=rx {
                let gx = (ix0 + dx_i).rem_euclid(nxi) as usize;
                let fsx = (gx as f64 + 0.5) * inv_nx;
                let xbase = gx * ny;
                for dy_i in -ry..=ry {
                    let gy = (iy0 + dy_i).rem_euclid(nyi) as usize;
                    let fsy = (gy as f64 + 0.5) * inv_ny;
                    let row = (xbase + gy) * nz;
                    for dz_i in -rz..=rz {
                        let gz = (iz0 + dz_i).rem_euclid(nzi) as usize;
                        let fsz = (gz as f64 + 0.5) * inv_nz;
                        let vpos = cell.cartesian([fsx, fsy, fsz]);
                        let d = mic_cell(cell, [vpos[0] - p[0], vpos[1] - p[1], vpos[2] - p[2]]);
                        if d[0] * d[0] + d[1] * d[1] + d[2] * d[2] <= r2 {
                            occ[row + gz] = 1;
                        }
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

fn mol_plane_normal_cos_theta(positions: &[[f64; 3]], span: &MolSpan, cell: Cell) -> f64 {
    let ref_p = positions[span.start + span.heavy_offsets[0]];
    let mut unwrapped = Vec::with_capacity(span.heavy_offsets.len());
    let mut com = [0.0; 3];
    for &off in &span.heavy_offsets {
        let p = positions[span.start + off];
        let d = mic_cell(cell, [p[0] - ref_p[0], p[1] - ref_p[1], p[2] - ref_p[2]]);
        let u = [ref_p[0] + d[0], ref_p[1] + d[1], ref_p[2] + d[2]];
        com[0] += u[0];
        com[1] += u[1];
        com[2] += u[2];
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

fn mol_com_mic(positions: &[[f64; 3]], span: &MolSpan, cell: Cell) -> [f64; 3] {
    let ref_p = positions[span.start];
    let mut com = [0.0; 3];
    for off in 0..span.len {
        let p = positions[span.start + off];
        let m = span.masses[off];
        let d = mic_cell(cell, [p[0] - ref_p[0], p[1] - ref_p[1], p[2] - ref_p[2]]);
        com[0] += m * (ref_p[0] + d[0]);
        com[1] += m * (ref_p[1] + d[1]);
        com[2] += m * (ref_p[2] + d[2]);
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

/// Iterates over all unordered atom pairs (a < b) within `rmax` using an O(N) fractional-space
/// cell list (supporting arbitrary orthogonal and triclinic boxes) when each perpendicular height
/// accommodates >= 3 cells and N > 400; otherwise exact O(N^2).
fn for_each_pair_within<F: FnMut(usize, usize, f64)>(
    positions: &[[f64; 3]],
    cell: Cell,
    rmax: f64,
    mut f: F,
) {
    let n = positions.len();
    let [hx, hy, hz] = cell_perp_heights(cell);
    let rmax2 = rmax * rmax;
    let cx = (hx / rmax).floor() as usize;
    let cy = (hy / rmax).floor() as usize;
    let cz = (hz / rmax).floor() as usize;
    if n <= 400 || cx < 3 || cy < 3 || cz < 3 {
        for a in 0..n {
            let pa = positions[a];
            for (b, pb) in positions.iter().enumerate().skip(a + 1) {
                let d = mic_cell(cell, [pa[0] - pb[0], pa[1] - pb[1], pa[2] - pb[2]]);
                let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                if r2 < rmax2 {
                    f(a, b, r2.sqrt());
                }
            }
        }
        return;
    }

    let n_cells = cx * cy * cz;
    let mut cells: Vec<Vec<usize>> = vec![Vec::new(); n_cells];
    let cxf = cx as f64;
    let cyf = cy as f64;
    let czf = cz as f64;
    for (idx, p) in positions.iter().enumerate() {
        let s = cell.fractional(*p);
        let ix = (((s[0] - s[0].floor()) * cxf).floor() as usize).min(cx - 1);
        let iy = (((s[1] - s[1].floor()) * cyf).floor() as usize).min(cy - 1);
        let iz = (((s[2] - s[2].floor()) * czf).floor() as usize).min(cz - 1);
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
                                        let d = mic_cell(
                                            cell,
                                            [pa[0] - pb[0], pa[1] - pb[1], pa[2] - pb[2]],
                                        );
                                        let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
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
                                        let d = mic_cell(
                                            cell,
                                            [pa[0] - pb[0], pa[1] - pb[1], pa[2] - pb[2]],
                                        );
                                        let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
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

#[derive(Debug, Clone, Default)]
struct BlockStats {
    n_samples: usize,
    mean: f64,
    std: f64,
    n_blocks: usize,
    block_size: usize,
    sem: f64,
    fp_max_sem: f64,
}

impl BlockStats {
    fn from_series(raw: &[f64], req_blocks: Option<usize>, eq_skip: f64) -> Self {
        let start = ((raw.len() as f64) * eq_skip).floor() as usize;
        let vals: Vec<f64> = raw
            .get(start.min(raw.len())..)
            .unwrap_or(&[])
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .collect();
        let m = vals.len();
        if m == 0 {
            return Self::default();
        }
        let mean = vals.iter().sum::<f64>() / (m as f64);
        let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (m as f64);
        let std = var.sqrt();
        if m < 2 {
            return Self {
                n_samples: m,
                mean,
                std,
                n_blocks: m,
                block_size: m,
                sem: 0.0,
                fp_max_sem: 0.0,
            };
        }
        let sem_for = |slice: &[f64], bs: usize| -> (usize, f64) {
            let nb = slice.len() / bs;
            if nb < 2 {
                return (nb, 0.0);
            }
            let used = nb * bs;
            let s = &slice[(slice.len() - used)..];
            let mut bmeans = Vec::with_capacity(nb);
            for k in 0..nb {
                let bsum: f64 = s[(k * bs)..((k + 1) * bs)].iter().sum();
                bmeans.push(bsum / (bs as f64));
            }
            let bmu = bmeans.iter().sum::<f64>() / (nb as f64);
            let bvar = bmeans.iter().map(|v| (v - bmu).powi(2)).sum::<f64>() / ((nb - 1) as f64);
            (nb, (bvar / (nb as f64)).sqrt())
        };

        let nb_target = req_blocks.unwrap_or(5).max(2);
        let block_size = if m >= 2 * nb_target {
            (m / nb_target).max(1)
        } else {
            1
        };
        let (n_blocks, sem) = sem_for(&vals, block_size);
        let mut fp_max_sem = sem;
        let mut bs = 1usize;
        while m / bs >= 4 {
            let (_, s_bs) = sem_for(&vals, bs);
            if s_bs > fp_max_sem {
                fp_max_sem = s_bs;
            }
            bs *= 2;
        }
        Self {
            n_samples: m,
            mean,
            std,
            n_blocks,
            block_size,
            sem,
            fp_max_sem,
        }
    }

    fn to_json(&self) -> serde_json::Value {
        json!({
            "n_samples": self.n_samples,
            "mean": self.mean,
            "std": self.std,
            "n_blocks": self.n_blocks,
            "block_size": self.block_size,
            "sem": self.sem,
            "fp_max_sem": self.fp_max_sem,
        })
    }
}

pub fn run(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err(
            "usage: dynamol analyze <traj.dmtj|traj.xtc> [--z-bins 20] [--rdf-rmax 1.2] [--rdf-bins 60] [--rdf-atom-types ca,cc,cd] [--rdf-residues R1,R2] [--ie-cutoff 1.0] [--fvr-spacing 0.10] [--fvr-probe-nm 0.0] [--frame-stride 1] [--max-frames N] [--blocks 5] [--eq-skip 0.0] [--n-interfaces 2] [--thermo <run.json>] [--top <system.top>] [--csv-dir <dir>]"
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
    let mut req_blocks: Option<usize> = None;
    let mut eq_skip = 0.0f64;
    let mut n_interfaces = 2usize;
    let mut thermo_path: Option<PathBuf> = None;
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
            "--blocks" => {
                req_blocks = Some(next(i)?.parse().map_err(|_| "bad --blocks")?);
                i += 2;
            }
            "--eq-skip" => {
                eq_skip = next(i)?.parse().map_err(|_| "bad --eq-skip")?;
                if !eq_skip.is_finite() || !(0.0..0.95).contains(&eq_skip) {
                    return Err("--eq-skip must be in [0.0, 0.95)".into());
                }
                i += 2;
            }
            "--n-interfaces" => {
                n_interfaces = next(i)?.parse::<usize>().map_err(|_| "bad --n-interfaces")?.max(1);
                i += 2;
            }
            "--thermo" => {
                thermo_path = Some(PathBuf::from(next(i)?));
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

    let all_frames = read_trajectory_strided(&path, frame_stride, max_frames)?;
    if all_frames.is_empty() {
        return Err("trajectory contains zero frames".into());
    }
    let prod_start = ((all_frames.len() as f64) * eq_skip)
        .floor()
        .clamp(0.0, all_frames.len().saturating_sub(1) as f64) as usize;
    let frames = &all_frames[prod_start..];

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

    let top_opt = match top_path {
        Some(ref tp) => Some(dynamol_io::top::read_top(tp)?),
        None => None,
    };
    let (version_blocks, version_mol_ids) = load_topo_sidecar(&path);
    let base_blocks: Vec<(String, usize)> = top_opt
        .as_ref()
        .map(|t| t.blocks.iter().map(|b| (b.name.clone(), b.count)).collect())
        .unwrap_or_default();
    let mut ft_cache: BTreeMap<(u64, usize), Option<FrameTopology>> = BTreeMap::new();
    let mut total_sel_atoms = 0usize;
    let mut used_fallback_heavy_sel = false;
    if let Some(ref top) = top_opt {
        let base_ft = FrameTopology::from_blocks(top, &base_blocks, &sel_type_set, &sel_res_set);
        total_sel_atoms = base_ft.total_sel_atoms;
        used_fallback_heavy_sel = base_ft.used_fallback_heavy_sel;
        let base_n = base_ft.atom_templates.len();
        ft_cache.insert((0, base_n), Some(base_ft));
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
    let mut z_frame_profiles: Vec<Vec<f64>> = Vec::with_capacity(frames.len());
    let mut z_by_tmpl: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut z_stats_by_tmpl: BTreeMap<String, (f64, f64, u64, [u64; 3])> = BTreeMap::new();
    let mut inter_contacts: BTreeMap<String, u64> = BTreeMap::new();
    // Interaction Energy accumulator: pair_key -> (sum_lj_sr, sum_coul_sr)
    let mut ie_acc: BTreeMap<String, (f64, f64)> = BTreeMap::new();
    // Per-frame Interaction Energy series: pair_key -> Vec<(e_lj, e_coul, e_tot, e_per_min)>
    let mut ie_series: BTreeMap<String, Vec<(f64, f64, f64, f64)>> = BTreeMap::new();
    // FVR records: (step, time_ps, box_vol_nm3, free_vol_nm3, fvr)
    let mut fvr_records: Vec<(u64, f64, f64, f64, f64)> = Vec::new();
    let mut orient_acc: BTreeMap<String, (u64, u64, u64, f64, u64)> = BTreeMap::new();
    let mut orient_series: BTreeMap<String, Vec<(f64, f64, f64, f64)>> = BTreeMap::new();
    let mut mass_density_series: Vec<f64> = Vec::with_capacity(frames.len());
    let mut num_density_series: Vec<f64> = Vec::with_capacity(frames.len());
    let mut tmpl_frames = 0usize;
    let mut sel_all_norm_sum = 0.0f64;
    let mut sel_pair_norm_sum: BTreeMap<String, f64> = BTreeMap::new();
    let mut ie_min_mol_sum: BTreeMap<String, f64> = BTreeMap::new();
    let mut time_series = Vec::with_capacity(frames.len());

    let mut rdf_counts = vec![0.0f64; rdf_bins];
    let mut sel_rdf_all = vec![0.0f64; rdf_bins];
    let mut sel_rdf_pairs: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut close_contacts_04nm = 0u64;
    let mut all_rdf_norm_sum = 0.0f64;
    let dr = rdf_rmax / (rdf_bins as f64);
    let pair_cutoff = rdf_rmax.max(0.40).max(ie_cutoff);

    let mut msd_times: Vec<f64> = Vec::new();
    // Cross-version continuous MSD tracking by stable molecule ID:
    // mol_id -> (template, prev_raw_com, cur_unwrapped_com, per-frame unwrapped positions indexed by msd_times slot)
    type MsdTrack = (String, [f64; 3], [f64; 3], Vec<[f64; 3]>);
    let mut msd_tracks: BTreeMap<u64, MsdTrack> = BTreeMap::new();
    let mut msd_first_ver: Option<u64> = None;

    let last_lz = frames.last().unwrap().cell.diagonal[2];
    let dz = last_lz / (z_bins as f64);

    for f in frames {
        let [lx, ly, lz] = f.cell.diagonal;
        let vol = lx * ly * lz;
        let n = f.positions.len();
        if vol > 0.0 && n > 0 {
            all_rdf_norm_sum += (n as f64) * ((n as f64) / vol);
        }
        let slab_vol = lx * ly * (lz / (z_bins as f64));

        // Resolve per-frame topology (supports M4 multi-version evaporation trajectories!)
        let cache_key = (f.topology_version, n);
        if let Some(ref top) = top_opt
            && !ft_cache.contains_key(&cache_key)
        {
            let resolved_blocks = version_blocks
                .get(&f.topology_version)
                .cloned()
                .filter(|blks| {
                    let nat: usize = blks
                        .iter()
                        .map(|(nm, cnt)| top.templates.get(nm).map_or(0, |t| t.atoms.len()) * (*cnt))
                        .sum();
                    nat == n
                })
                .or_else(|| infer_evaporated_blocks(top, &base_blocks, n));
            let ft_val = resolved_blocks.map(|blks| {
                FrameTopology::from_blocks(top, &blks, &sel_type_set, &sel_res_set)
            });
            ft_cache.insert(cache_key, ft_val);
        }
        let ft_opt: Option<&FrameTopology> = ft_cache.get(&cache_key).and_then(|v| v.as_ref());
        let has_tmpl = ft_opt.is_some();
        if let Some(ft) = ft_opt {
            tmpl_frames += 1;
            let n_sel_f = ft.total_sel_atoms as f64;
            if n_sel_f > 0.0 {
                sel_all_norm_sum += n_sel_f * (n_sel_f / vol);
            }
            let tnames: Vec<&String> = ft.sel_counts_by_tmpl.keys().collect();
            for i_t in 0..tnames.len() {
                for j_t in i_t..tnames.len() {
                    let a = tnames[i_t];
                    let b = tnames[j_t];
                    let na = *ft.sel_counts_by_tmpl.get(a).unwrap_or(&0) as f64;
                    let nb = *ft.sel_counts_by_tmpl.get(b).unwrap_or(&0) as f64;
                    if na > 0.0 && nb > 0.0 {
                        let pkey = ordered_pair_key(a, b);
                        *sel_pair_norm_sum.entry(pkey).or_insert(0.0) += na * (nb / vol);
                    }
                }
            }
            let mnames: Vec<&String> = ft.mol_counts_by_tmpl.keys().collect();
            for i_m in 0..mnames.len() {
                for j_m in i_m..mnames.len() {
                    let a = mnames[i_m];
                    let b = mnames[j_m];
                    let ma = *ft.mol_counts_by_tmpl.get(a).unwrap_or(&0);
                    let mb = *ft.mol_counts_by_tmpl.get(b).unwrap_or(&0);
                    if ma > 0 && mb > 0 {
                        let pkey = ordered_pair_key(a, b);
                        *ie_min_mol_sum.entry(pkey).or_insert(0.0) += ma.min(mb) as f64;
                    }
                }
            }
        }

        let mut frame_inter: BTreeMap<String, u64> = BTreeMap::new();
        let mut frame_ie: BTreeMap<String, (f64, f64)> = BTreeMap::new();
        let mut frame_z_prof = vec![0.0f64; z_bins];
        if vol > 0.0 {
            num_density_series.push((n as f64) / vol);
            if let Some(ft) = ft_opt {
                let tot_mass_amu: f64 = ft.mol_spans.iter().map(|sp| sp.total_mass).sum();
                mass_density_series.push((tot_mass_amu / vol) * 1.660_539_066_60e-3);
            }
        }
        let mut atom_hetero_hit = if has_tmpl { vec![false; n] } else { Vec::new() };
        let mut mol_hetero_hit = match ft_opt {
            Some(ft) => vec![false; ft.mol_spans.len()],
            None => Vec::new(),
        };

        for (idx, p) in f.positions.iter().enumerate() {
            let z_wrap = p[2].rem_euclid(lz);
            let zb = ((z_wrap / lz) * (z_bins as f64))
                .floor()
                .clamp(0.0, (z_bins - 1) as f64) as usize;
            z_counts[zb] += 1.0 / slab_vol;
            frame_z_prof[zb] += 1.0 / slab_vol;
            if let Some(ft) = ft_opt {
                let tname = &ft.atom_templates[idx];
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

        for_each_pair_within(&f.positions, f.cell, pair_cutoff, |a, b, r| {
            if r < 0.40 {
                close_contacts_04nm += 1;
                if let Some(ft) = ft_opt
                    && ft.atom_templates[a] != ft.atom_templates[b]
                {
                    let key = ordered_pair_key(&ft.atom_templates[a], &ft.atom_templates[b]);
                    *inter_contacts.entry(key.clone()).or_insert(0) += 1;
                    *frame_inter.entry(key).or_insert(0) += 1;
                    if ft.atom_is_heavy[a] && ft.atom_is_heavy[b] {
                        atom_hetero_hit[a] = true;
                        atom_hetero_hit[b] = true;
                        mol_hetero_hit[ft.atom_mol_id[a]] = true;
                        mol_hetero_hit[ft.atom_mol_id[b]] = true;
                    }
                }
            }
            if let Some(ft) = ft_opt
                && r < ie_cutoff
                && r > 1e-6
                && ft.atom_mol_id[a] != ft.atom_mol_id[b]
            {
                let key = ordered_pair_key(&ft.atom_templates[a], &ft.atom_templates[b]);
                let sig = if ft.comb_rule == 3 {
                    (ft.atom_sigmas[a] * ft.atom_sigmas[b]).sqrt()
                } else {
                    0.5 * (ft.atom_sigmas[a] + ft.atom_sigmas[b])
                };
                let eps = (ft.atom_epsilons[a] * ft.atom_epsilons[b]).sqrt();
                let mut e_lj = 0.0;
                if eps > 0.0 && sig > 0.0 {
                    let sr = sig / r;
                    let sr6 = sr.powi(6);
                    let src = sig / ie_cutoff;
                    let src6 = src.powi(6);
                    e_lj = 4.0 * eps * (sr6 * (sr6 - 1.0) - src6 * (src6 - 1.0));
                }
                let qq = K_FELEC * ft.atom_charges[a] * ft.atom_charges[b];
                let e_coul = if qq != 0.0 {
                    qq * (erfc_f64(ie_beta * r) / r - ie_coul_shift)
                } else {
                    0.0
                };
                let entry = ie_acc.entry(key.clone()).or_insert((0.0, 0.0));
                entry.0 += e_lj;
                entry.1 += e_coul;
                let fe = frame_ie.entry(key).or_insert((0.0, 0.0));
                fe.0 += e_lj;
                fe.1 += e_coul;
            }
            if r < rdf_rmax {
                let bin = ((r / dr).floor() as usize).min(rdf_bins - 1);
                rdf_counts[bin] += 2.0;
                if let Some(ft) = ft_opt
                    && ft.atom_is_selected[a]
                    && ft.atom_is_selected[b]
                    && ft.atom_mol_id[a] != ft.atom_mol_id[b]
                {
                    sel_rdf_all[bin] += 2.0;
                    let key = ordered_pair_key(&ft.atom_templates[a], &ft.atom_templates[b]);
                    let w = if ft.atom_templates[a] == ft.atom_templates[b] {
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

        let mut frame_orient: BTreeMap<String, (u64, u64, u64, f64, u64)> = BTreeMap::new();
        let mut frame_atom_iface = serde_json::Map::new();
        let mut frame_atom_bulk = serde_json::Map::new();
        let mut frame_mol_iface = serde_json::Map::new();
        let mut frame_mol_bulk = serde_json::Map::new();
        let mut frame_partner_share = serde_json::Map::new();
        let mut frame_mol_counts = serde_json::Map::new();
        let mut frame_fvr = None;

        if let Some(ft) = ft_opt {
            for (tname, &mc) in &ft.mol_counts_by_tmpl {
                frame_mol_counts.insert(tname.clone(), json!(mc));
            }
            let (bvol, fvol, fvr_val) = compute_fvr_frame(
                &f.positions,
                &ft.atom_vdw_radii,
                f.cell,
                fvr_spacing,
                fvr_probe_nm,
            );
            fvr_records.push((f.step, f.time_ps, bvol, fvol, fvr_val));
            frame_fvr = Some(fvr_val);

            for &midx in &ft.orient_spans {
                let sp = &ft.mol_spans[midx];
                let cos_t = mol_plane_normal_cos_theta(&f.positions, sp, f.cell);
                let angle_deg = cos_t.acos().to_degrees();
                let oa = orient_acc
                    .entry(sp.template.clone())
                    .or_insert((0, 0, 0, 0.0, 0));
                let fo = frame_orient
                    .entry(sp.template.clone())
                    .or_insert((0, 0, 0, 0.0, 0));
                if angle_deg <= 30.0 {
                    oa.0 += 1;
                    fo.0 += 1;
                } else if angle_deg < 60.0 {
                    oa.1 += 1;
                    fo.1 += 1;
                } else {
                    oa.2 += 1;
                    fo.2 += 1;
                }
                oa.3 += cos_t * cos_t;
                oa.4 += 1;
                fo.3 += cos_t * cos_t;
                fo.4 += 1;
            }
            for (tname, &(ff, tf, ef, sc2, cnt)) in &frame_orient {
                if cnt > 0 {
                    let cf = cnt as f64;
                    let p2 = 0.5 * (3.0 * (sc2 / cf) - 1.0);
                    orient_series
                        .entry(tname.clone())
                        .or_default()
                        .push(((ff as f64) / cf, (tf as f64) / cf, (ef as f64) / cf, p2));
                }
            }
            let mnames: Vec<&String> = ft.mol_counts_by_tmpl.keys().collect();
            for i_m in 0..mnames.len() {
                for j_m in i_m..mnames.len() {
                    let a = mnames[i_m];
                    let b = mnames[j_m];
                    let ma = *ft.mol_counts_by_tmpl.get(a).unwrap_or(&0);
                    let mb = *ft.mol_counts_by_tmpl.get(b).unwrap_or(&0);
                    if ma > 0 && mb > 0 {
                        let pkey = ordered_pair_key(a, b);
                        let (elj, ec) = frame_ie.get(&pkey).copied().unwrap_or((0.0, 0.0));
                        let etot = elj + ec;
                        let epm = etot / (ma.min(mb) as f64);
                        ie_series.entry(pkey).or_default().push((elj, ec, etot, epm));
                    }
                }
            }

            let mut heavy_hit_by_tmpl: BTreeMap<String, usize> = BTreeMap::new();
            for (idx, &hit) in atom_hetero_hit.iter().enumerate() {
                if hit {
                    *heavy_hit_by_tmpl
                        .entry(ft.atom_templates[idx].clone())
                        .or_insert(0) += 1;
                }
            }
            let mut mol_hit_by_tmpl: BTreeMap<String, usize> = BTreeMap::new();
            for (midx, sp) in ft.mol_spans.iter().enumerate() {
                if mol_hetero_hit[midx] {
                    *mol_hit_by_tmpl.entry(sp.template.clone()).or_insert(0) += 1;
                }
            }
            for (tname, &h_tot) in &ft.heavy_counts_by_tmpl {
                let h_hit = *heavy_hit_by_tmpl.get(tname).unwrap_or(&0);
                let frac = (h_hit as f64) / (h_tot.max(1) as f64);
                frame_atom_iface.insert(tname.clone(), json!(frac));
                frame_atom_bulk.insert(tname.clone(), json!(1.0 - frac));
            }
            for (tname, &m_tot) in &ft.mol_counts_by_tmpl {
                let m_hit = *mol_hit_by_tmpl.get(tname).unwrap_or(&0);
                let frac = (m_hit as f64) / (m_tot.max(1) as f64);
                frame_mol_iface.insert(tname.clone(), json!(frac));
                frame_mol_bulk.insert(tname.clone(), json!(1.0 - frac));
            }
            for tname in ft.mol_counts_by_tmpl.keys() {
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

            let first_v = *msd_first_ver.get_or_insert(f.topology_version);
            let frame_mol_ids: Option<Vec<u64>> = version_mol_ids
                .get(&f.topology_version)
                .filter(|ids| ids.len() == ft.mol_spans.len())
                .cloned()
                .or_else(|| {
                    (f.topology_version == first_v).then(|| (0..ft.mol_spans.len() as u64).collect())
                });
            if let Some(mids) = frame_mol_ids {
                let raw_coms: Vec<[f64; 3]> = ft
                    .mol_spans
                    .iter()
                    .map(|sp| mol_com_mic(&f.positions, sp, f.cell))
                    .collect();
                let is_first_msd_frame = msd_times.is_empty();
                msd_times.push(f.time_ps);
                for (m_i, &mid) in mids.iter().enumerate() {
                    let r_cur = raw_coms[m_i];
                    if is_first_msd_frame {
                        msd_tracks.insert(
                            mid,
                            (
                                ft.mol_spans[m_i].template.clone(),
                                r_cur,
                                r_cur,
                                vec![r_cur],
                            ),
                        );
                    } else if let Some((_, prev_raw, cur_unwrap, hist)) = msd_tracks.get_mut(&mid) {
                        let d = mic_cell(
                            f.cell,
                            [
                                r_cur[0] - prev_raw[0],
                                r_cur[1] - prev_raw[1],
                                r_cur[2] - prev_raw[2],
                            ],
                        );
                        cur_unwrap[0] += d[0];
                        cur_unwrap[1] += d[1];
                        cur_unwrap[2] += d[2];
                        *prev_raw = r_cur;
                        hist.push(*cur_unwrap);
                    }
                }
            }
        }

        z_frame_profiles.push(frame_z_prof);
        let mut fo_json = serde_json::Map::new();
        let mut p2_json = serde_json::Map::new();
        for (tname, &(face_cnt, _, _, sum_c2, cnt)) in &frame_orient {
            if cnt > 0 {
                fo_json.insert(tname.clone(), json!((face_cnt as f64) / (cnt as f64)));
                p2_json.insert(
                    tname.clone(),
                    json!(0.5 * (3.0 * (sum_c2 / (cnt as f64)) - 1.0)),
                );
            }
        }
        let frame_mass_rho = if has_tmpl && vol > 0.0 {
            mass_density_series.last().copied()
        } else {
            None
        };
        time_series.push(json!({
            "step": f.step,
            "time_ps": f.time_ps,
            "topology_version": f.topology_version,
            "atoms": n,
            "molecule_counts_by_template": frame_mol_counts,
            "box_diag_nm": f.cell.diagonal,
            "mass_density_g_cm3": frame_mass_rho,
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

        for (pkey, counts) in &sel_rdf_pairs {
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

    struct InteractionEnergyRow {
        pair: String,
        e_lj: f64,
        e_coul: f64,
        e_tot: f64,
        e_per_min: f64,
        sem_lj: f64,
        sem_coul: f64,
        sem_tot: f64,
        sem_per_min: f64,
    }

    // Interaction energy summary & block statistics per template pair
    let mut ie_json = serde_json::Map::new();
    let mut ie_rows: Vec<InteractionEnergyRow> = Vec::new();
    if tmpl_frames > 0 {
        let tf = tmpl_frames as f64;
        for (pkey, &(sum_lj, sum_coul)) in &ie_acc {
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
        for &tm in &msd_times {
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
            let matched: Vec<&serde_json::Value> = frames
                .iter()
                .filter_map(|f| {
                    by_step.get(&f.step).copied().filter(|rec| {
                        rec.get("time_ps")
                            .and_then(|v| v.as_f64())
                            .is_none_or(|t| (t - f.time_ps).abs() <= 1e-2)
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

    let mass_rho_blk = BlockStats::from_series(&mass_density_series, req_blocks, 0.0);
    let num_rho_blk = BlockStats::from_series(&num_density_series, req_blocks, 0.0);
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
    for (tname, vec_o) in &orient_series {
        let p2s: Vec<f64> = vec_o.iter().map(|x| x.3).collect();
        let blk = BlockStats::from_series(&p2s, req_blocks, 0.0);
        p2_blk_map.insert(tname.clone(), blk.to_json());
        block_rows.push((format!("hermans_p2_{tname}"), "dimensionless".into(), blk));
    }
    let mut ie_blk_map = serde_json::Map::new();
    for row in &ie_rows {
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

    if let Some(ref cdir) = csv_dir {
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
            for row in &ie_rows {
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
                "template,samples,face_on_frac,tilted_frac,edge_on_frac,hermans_p2,hermans_p2_sem,mean_z_nm,std_z_nm"
            )
            .map_err(|e| e.to_string())?;
            for (tname, &(face, tilt, edge, sum_c2, cnt)) in &orient_acc {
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
            for (metric, unit, blk) in &block_rows {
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
        "block_statistics": {
            "eq_skip": eq_skip,
            "n_interfaces": n_interfaces,
            "mass_density_g_cm3": mass_rho_blk.to_json(),
            "number_density_nm3": num_rho_blk.to_json(),
            "fvr_pct": fvr_pct_blk.to_json(),
            "orientation_p2": p2_blk_map,
            "interaction_energy": ie_blk_map,
            "surface_tension_mn_m": if gamma_blk.n_samples > 0 { gamma_blk.to_json() } else { json!(null) },
            "temperature_k": if temp_blk.n_samples > 0 { temp_blk.to_json() } else { json!(null) },
            "pressure_bar": if press_blk.n_samples > 0 { press_blk.to_json() } else { json!(null) },
            "pressure_zz_bar": if pzz_blk.n_samples > 0 { pzz_blk.to_json() } else { json!(null) },
            "potential_kj_mol": if epot_blk.n_samples > 0 { epot_blk.to_json() } else { json!(null) },
        },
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

#[cfg(test)]
mod tests {
    use super::BlockStats;

    #[test]
    fn block_stats_handles_blocks_and_flyvbjerg_petersen_sem() {
        let data = vec![
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
        ];
        let bs = BlockStats::from_series(&data, Some(5), 0.0);
        assert_eq!(bs.n_samples, 15);
        assert_eq!(bs.n_blocks, 5);
        assert_eq!(bs.block_size, 3);
        assert!((bs.mean - 8.0).abs() < 1e-12);
        // Block means are [2, 5, 8, 11, 14]: sample var of 5 means = 22.5 => SEM = sqrt(22.5 / 5) = sqrt(4.5)
        assert!((bs.sem - 4.5_f64.sqrt()).abs() < 1e-12);
        assert!(bs.fp_max_sem >= bs.sem - 1e-12);

        let eq = BlockStats::from_series(&data, Some(5), 0.2);
        assert_eq!(eq.n_samples, 12);
        assert!((eq.mean - 9.5).abs() < 1e-12);
    }
}
