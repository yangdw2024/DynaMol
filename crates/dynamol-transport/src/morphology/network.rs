//! Conjugated-core pi-pi hopping network construction (molecular COM / normal /
//! transition-dipole geometry, heavy-atom contact search, FMO Slater-Koster unit
//! overlaps), 3D Z-spanning percolation analysis, and D/A interface detection.

use super::config::SpeciesRole;
use super::types::PercolationSpeciesResult;
use crate::fmo_coupling::{
    FrontierOrbitalKind, build_fmo_molecule, eval_fmo_slater_koster_unit_overlap,
};
use crate::topology::{
    MolSpan, TransportTopology, largest_eigenvector_3x3, mic_cell, smallest_eigenvector_3x3,
};
use dynamol_core::Cell;
use std::collections::VecDeque;

#[inline]
pub(super) fn mol_core_center_and_normal(
    positions: &[[f64; 3]],
    sp: &MolSpan,
    cell: Cell,
) -> ([f64; 3], [f64; 3], [f64; 3], f64) {
    let offsets = &sp.heavy_offsets;
    if offsets.is_empty() {
        return ([0.0; 3], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], 0.0);
    }
    let r0 = positions[sp.start + offsets[0]];
    let mut sum = [0.0f64; 3];
    let mut rel = Vec::with_capacity(offsets.len());
    for &off in offsets {
        let p = positions[sp.start + off];
        let d = mic_cell(cell, [p[0] - r0[0], p[1] - r0[1], p[2] - r0[2]]);
        let u = [r0[0] + d[0], r0[1] + d[1], r0[2] + d[2]];
        sum[0] += u[0];
        sum[1] += u[1];
        sum[2] += u[2];
        rel.push(u);
    }
    let nf = rel.len() as f64;
    let com = [sum[0] / nf, sum[1] / nf, sum[2] / nf];
    let mut r_bound2 = 0.0f64;
    let mut cov = [[0.0f64; 3]; 3];
    for u in &rel {
        let dx = u[0] - com[0];
        let dy = u[1] - com[1];
        let dz = u[2] - com[2];
        r_bound2 = r_bound2.max(dx * dx + dy * dy + dz * dz);
        cov[0][0] += dx * dx;
        cov[0][1] += dx * dy;
        cov[0][2] += dx * dz;
        cov[1][1] += dy * dy;
        cov[1][2] += dy * dz;
        cov[2][2] += dz * dz;
    }
    cov[1][0] = cov[0][1];
    cov[2][0] = cov[0][2];
    cov[2][1] = cov[1][2];
    let (normal, dipole) = if rel.len() >= 3 {
        (smallest_eigenvector_3x3(cov), largest_eigenvector_3x3(cov))
    } else {
        ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0])
    };
    let s = cell.fractional(com);
    let com_wrapped = cell.cartesian([s[0].rem_euclid(1.0), s[1].rem_euclid(1.0), s[2].rem_euclid(1.0)]);
    (com_wrapped, normal, dipole, r_bound2.sqrt())
}

#[derive(Clone, Debug)]
pub struct HopEdge {
    pub(crate) to: usize,
    pub(crate) dr: [f64; 3],
    pub(crate) d_nm: f64,
    pub(crate) abs_dot: f64,
    pub(crate) fmo_unit_overlap: f64,
    pub(crate) shift_z: i32,
}

pub struct SpeciesNetwork {
    pub(crate) centers: Vec<[f64; 3]>,
    pub(crate) dipoles: Vec<[f64; 3]>,
    pub(crate) mol_indices: Vec<usize>,
    pub(crate) adj: Vec<Vec<HopEdge>>,
    pub(crate) n_undirected_edges: usize,
}

pub(super) fn build_species_network(
    positions: &[[f64; 3]],
    cell: Cell,
    ft: &TransportTopology,
    roles: &[SpeciesRole],
    target_role: SpeciesRole,
    cutoff_nm: f64,
    cos_min: f64,
) -> SpeciesNetwork {
    let mut centers = Vec::new();
    let mut dipoles = Vec::new();
    let mut mol_indices = Vec::new();
    let mut normals = Vec::new();
    let mut r_bounds = Vec::new();
    let mut fmo_mols = Vec::new();
    let orb_kind = match target_role {
        SpeciesRole::Acceptor => FrontierOrbitalKind::Lumo,
        _ => FrontierOrbitalKind::Homo,
    };
    for (midx, sp) in ft.mol_spans.iter().enumerate() {
        if roles[ft.mol_tmpl_id[midx]] == target_role {
            let (c, n, dip, rb) = mol_core_center_and_normal(positions, sp, cell);
            fmo_mols.push(build_fmo_molecule(positions, sp, cell, n, c, orb_kind));
            centers.push(c);
            dipoles.push(dip);
            mol_indices.push(midx);
            normals.push(n);
            r_bounds.push(rb);
        }
    }
    let m = centers.len();
    let mut adj = vec![Vec::new(); m];
    let mut n_undirected_edges = 0usize;
    let lz = cell.diagonal[2];
    let rc2 = cutoff_nm * cutoff_nm;

    for i in 0..m {
        let sp_i = &ft.mol_spans[mol_indices[i]];
        for j in (i + 1)..m {
            let d_raw = [
                centers[j][0] - centers[i][0],
                centers[j][1] - centers[i][1],
                centers[j][2] - centers[i][2],
            ];
            let d_mic = mic_cell(cell, d_raw);
            let sz = if lz > 0.0 {
                ((d_raw[2] - d_mic[2]) / lz).round() as i32
            } else {
                0
            };
            let r_com2 = d_mic[0] * d_mic[0] + d_mic[1] * d_mic[1] + d_mic[2] * d_mic[2];
            let bound_lim = r_bounds[i] + r_bounds[j] + cutoff_nm;
            if r_com2 > bound_lim * bound_lim {
                continue;
            }
            let sp_j = &ft.mol_spans[mol_indices[j]];
            let mut min_d2 = f64::INFINITY;
            'atom_scan: for &oi in &sp_i.heavy_offsets {
                let pi = positions[sp_i.start + oi];
                for &oj in &sp_j.heavy_offsets {
                    let pj = positions[sp_j.start + oj];
                    let ad = mic_cell(cell, [pj[0] - pi[0], pj[1] - pi[1], pj[2] - pi[2]]);
                    let d2 = ad[0] * ad[0] + ad[1] * ad[1] + ad[2] * ad[2];
                    if d2 < min_d2 {
                        min_d2 = d2;
                        if min_d2 <= 0.09 {
                            break 'atom_scan;
                        }
                    }
                }
            }
            if min_d2 <= rc2 {
                let abs_dot = (normals[i][0] * normals[j][0]
                    + normals[i][1] * normals[j][1]
                    + normals[i][2] * normals[j][2])
                    .abs();
                if abs_dot >= cos_min {
                    let d_nm = min_d2.sqrt();
                    let fmo_ov = eval_fmo_slater_koster_unit_overlap(cell, &fmo_mols[i], &fmo_mols[j]);
                    adj[i].push(HopEdge {
                        to: j,
                        dr: d_mic,
                        d_nm,
                        abs_dot,
                        fmo_unit_overlap: fmo_ov,
                        shift_z: -sz,
                    });
                    adj[j].push(HopEdge {
                        to: i,
                        dr: [-d_mic[0], -d_mic[1], -d_mic[2]],
                        d_nm,
                        abs_dot,
                        fmo_unit_overlap: fmo_ov,
                        shift_z: sz,
                    });
                    n_undirected_edges += 1;
                }
            }
        }
    }

    SpeciesNetwork {
        centers,
        dipoles,
        mol_indices,
        adj,
        n_undirected_edges,
    }
}

pub(super) fn analyze_percolation(net: &SpeciesNetwork, lz: f64, film_z_span: f64) -> PercolationSpeciesResult {
    let m = net.centers.len();
    if m == 0 {
        return PercolationSpeciesResult {
            n_mols: 0,
            n_edges: 0,
            eff_coord_num: 0.0,
            largest_cluster_frac: 0.0,
            spanning_mol_frac: 0.0,
            z_percolating: false,
        };
    }

    let is_thin_film = lz > 0.0 && film_z_span > 0.0 && film_z_span < 0.85 * lz;
    let mut visited = vec![false; m];
    let mut img_z = vec![0i32; m];
    let mut max_comp = 0usize;
    let mut spanning_mols = 0usize;
    let mut any_perc = false;

    for start in 0..m {
        if visited[start] {
            continue;
        }
        let mut q = VecDeque::new();
        let mut comp_nodes = Vec::new();
        visited[start] = true;
        img_z[start] = 0;
        q.push_back(start);
        let mut z_cycle_wrap = false;
        let mut z_min = net.centers[start][2];
        let mut z_max = z_min;

        while let Some(u) = q.pop_front() {
            comp_nodes.push(u);
            let zu = net.centers[u][2] + (img_z[u] as f64) * lz;
            z_min = z_min.min(zu);
            z_max = z_max.max(zu);
            for e in &net.adj[u] {
                let v = e.to;
                let expected_img = img_z[u] + e.shift_z;
                if !visited[v] {
                    visited[v] = true;
                    img_z[v] = expected_img;
                    q.push_back(v);
                } else if img_z[v] != expected_img {
                    z_cycle_wrap = true;
                }
            }
        }

        let csize = comp_nodes.len();
        max_comp = max_comp.max(csize);
        let z_span_ok = is_thin_film && csize >= 2 && (z_max - z_min) >= 0.75 * film_z_span;
        if z_cycle_wrap || z_span_ok {
            any_perc = true;
            spanning_mols += csize;
        }
    }

    PercolationSpeciesResult {
        n_mols: m,
        n_edges: net.n_undirected_edges,
        eff_coord_num: (2.0 * net.n_undirected_edges as f64) / (m as f64),
        largest_cluster_frac: (max_comp as f64) / (m as f64),
        spanning_mol_frac: (spanning_mols as f64) / (m as f64),
        z_percolating: any_perc,
    }
}

/// Identify D/A interface molecules (heavy-atom min distance <= perc_cutoff_nm) and return
/// `(is_iface_combined, da_iface_pairs)` where `da_iface_pairs` are `(donor_local_idx, acceptor_local_idx, min_dist_nm)`.
pub(super) fn find_da_interface(
    positions: &[[f64; 3]],
    cell: Cell,
    ft: &TransportTopology,
    d_net: &SpeciesNetwork,
    a_net: &SpeciesNetwork,
    cutoff_nm: f64,
) -> (Vec<bool>, Vec<(usize, usize, f64)>) {
    let nd = d_net.centers.len();
    let na = a_net.centers.len();
    let rc2 = cutoff_nm * cutoff_nm;
    let mut is_iface = vec![false; nd + na];
    let mut da_pairs = Vec::new();
    for i in 0..nd {
        let sp_i = &ft.mol_spans[d_net.mol_indices[i]];
        for j in 0..na {
            let d_com = mic_cell(
                cell,
                [
                    a_net.centers[j][0] - d_net.centers[i][0],
                    a_net.centers[j][1] - d_net.centers[i][1],
                    a_net.centers[j][2] - d_net.centers[i][2],
                ],
            );
            let r_com2 = d_com[0] * d_com[0] + d_com[1] * d_com[1] + d_com[2] * d_com[2];
            if r_com2 > (cutoff_nm + 3.5).powi(2) {
                continue;
            }
            let sp_j = &ft.mol_spans[a_net.mol_indices[j]];
            let mut min_d2 = f64::INFINITY;
            'scan: for &oi in &sp_i.heavy_offsets {
                let pi = positions[sp_i.start + oi];
                for &oj in &sp_j.heavy_offsets {
                    let pj = positions[sp_j.start + oj];
                    let ad = mic_cell(cell, [pj[0] - pi[0], pj[1] - pi[1], pj[2] - pi[2]]);
                    let d2 = ad[0] * ad[0] + ad[1] * ad[1] + ad[2] * ad[2];
                    if d2 < min_d2 {
                        min_d2 = d2;
                        if min_d2 <= 0.09 {
                            break 'scan;
                        }
                    }
                }
            }
            if min_d2 <= rc2 {
                is_iface[i] = true;
                is_iface[nd + j] = true;
                da_pairs.push((i, j, min_d2.sqrt()));
            }
        }
    }
    (is_iface, da_pairs)
}
