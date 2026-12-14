//! OPV mesoscale morphology & Marcus kMC charge-transport module:
//! - 3D voxel Domain Purity & Donor/Acceptor interface area / S:V ratio
//! - Conjugated-core pi-pi / hopping network & 3D Z-spanning Percolation
//! - Marcus hopping rate k_ij & BKL Kinetic Monte Carlo (kMC) carrier mobility (mu_h, mu_e)

use crate::analyze::{FrameTopology, MolSpan, mic_cell, smallest_eigenvector_3x3};
use dynamol_core::Cell;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::f64::consts::PI;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

const HBAR_EV_S: f64 = 6.582_119_569e-16;
const KB_EV_K: f64 = 8.617_333_262e-5;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SpeciesRole {
    Donor,
    Acceptor,
    Other,
}

#[derive(Clone, Debug)]
pub struct MorphologyConfig {
    pub enabled: bool,
    pub transport: bool,
    pub voxel_nm: f64,
    pub perc_cutoff_nm: f64,
    pub perc_cos_min: f64,
    pub donor_templates: BTreeSet<String>,
    pub acceptor_templates: BTreeSet<String>,
    pub temp_k: f64,
    pub lambda_hole_ev: f64,
    pub lambda_elec_ev: f64,
    pub v0_ev: f64,
    pub beta_nm_inv: f64,
    pub e_field_v_cm: f64,
    pub kmc_steps: usize,
    pub kmc_carriers: usize,
    pub coupling_json: Option<PathBuf>,
    pub seed: u64,
}

impl Default for MorphologyConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            transport: false,
            voxel_nm: 0.50,
            perc_cutoff_nm: 0.70,
            perc_cos_min: 0.0,
            donor_templates: BTreeSet::new(),
            acceptor_templates: BTreeSet::new(),
            temp_k: 300.0,
            lambda_hole_ev: 0.20,
            lambda_elec_ev: 0.25,
            v0_ev: 0.05,
            beta_nm_inv: 5.0,
            e_field_v_cm: 1.0e5,
            kmc_steps: 400,
            kmc_carriers: 128,
            coupling_json: None,
            seed: 42,
        }
    }
}

#[derive(Default, Clone, Debug, Deserialize)]
pub struct ExternalCouplingTable {
    #[serde(default)]
    pub pair_couplings_ev: BTreeMap<String, f64>,
    #[serde(default)]
    pub template_v0_ev: BTreeMap<String, f64>,
}

impl ExternalCouplingTable {
    pub fn load(path: &Path) -> Result<Self, String> {
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("cannot read coupling json {}: {e}", path.display()))?;
        serde_json::from_str(&raw)
            .map_err(|e| format!("invalid coupling json {}: {e}", path.display()))
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct PurityFrameResult {
    pub step: u64,
    pub time_ps: f64,
    pub donor_rich_purity: f64,
    pub acceptor_rich_purity: f64,
    pub mean_domain_purity: f64,
    pub da_interface_area_nm2: f64,
    pub interface_sv_nm_inv: f64,
    pub mixed_voxel_frac: f64,
    pub occupied_voxels: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct PercolationSpeciesResult {
    pub n_mols: usize,
    pub n_edges: usize,
    pub eff_coord_num: f64,
    pub largest_cluster_frac: f64,
    pub spanning_mol_frac: f64,
    pub z_percolating: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct TransportSpeciesResult {
    pub mean_k_s_inv: f64,
    pub max_k_s_inv: f64,
    pub active_frac: f64,
    pub mu_iso_cm2_vs: f64,
    pub mu_z_cm2_vs: f64,
}

#[derive(Clone, Debug)]
pub struct FrameMorphologyOut {
    pub purity: PurityFrameResult,
    pub donor_perc: PercolationSpeciesResult,
    pub acceptor_perc: PercolationSpeciesResult,
    pub hole_transport: Option<TransportSpeciesResult>,
    pub elec_transport: Option<TransportSpeciesResult>,
}

struct SplitMix64(u64);

impl SplitMix64 {
    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

pub fn classify_templates(
    ft: &FrameTopology,
    cfg: &MorphologyConfig,
) -> Vec<SpeciesRole> {
    let mut roles = vec![SpeciesRole::Other; ft.n_tmpls];
    let has_explicit = !cfg.donor_templates.is_empty() || !cfg.acceptor_templates.is_empty();

    for (ti, name) in ft.tmpl_names.iter().enumerate() {
        let up = name.trim().to_ascii_uppercase();
        if has_explicit {
            if cfg.donor_templates.contains(&up) || cfg.donor_templates.contains(&name.to_ascii_lowercase()) {
                roles[ti] = SpeciesRole::Donor;
                continue;
            }
            if cfg.acceptor_templates.contains(&up) || cfg.acceptor_templates.contains(&name.to_ascii_lowercase()) {
                roles[ti] = SpeciesRole::Acceptor;
                continue;
            }
        }
        if matches!(
            up.as_str(),
            "CF" | "DIO" | "CN" | "TOL" | "CB" | "DCB" | "SOL" | "TIP3P" | "H2O" | "WAT" | "HOH"
        ) {
            roles[ti] = SpeciesRole::Other;
        } else if up == "DON"
            || up.starts_with("DONOR")
            || up.contains("PM6")
            || up.contains("PBDB")
            || up.contains("D18")
            || up.contains("PTB7")
            || up.contains("P3HT")
            || up.contains("J71")
            || up.contains("DONOR")
        {
            roles[ti] = SpeciesRole::Donor;
        } else if up == "ACC"
            || up.starts_with("ACCEPTOR")
            || up.starts_with("BT")
            || up.contains("Y6")
            || up.contains("BTP")
            || up.contains("ITIC")
            || up.contains("PCBM")
            || up.contains("CLFFCL")
            || up.contains("L8BO")
            || up.contains("ACCEPTOR")
        {
            roles[ti] = SpeciesRole::Acceptor;
        }
    }

    let has_d = roles.contains(&SpeciesRole::Donor);
    let has_a = roles.contains(&SpeciesRole::Acceptor);
    if !has_d || !has_a {
        // Fallback: rank templates by total atom count (excluding obvious small solvents)
        let mut atom_counts = vec![0usize; ft.n_tmpls];
        for &tid in &ft.atom_tmpl_id {
            atom_counts[tid] += 1;
        }
        let mut ranked: Vec<(usize, usize)> = (0..ft.n_tmpls)
            .filter(|&ti| roles[ti] == SpeciesRole::Other && atom_counts[ti] > 0)
            .map(|ti| (atom_counts[ti], ti))
            .collect();
        ranked.sort_by_key(|a| std::cmp::Reverse(a.0));
        if !has_d && let Some(&(_, ti)) = ranked.first() {
            roles[ti] = SpeciesRole::Donor;
        }
        if !has_a {
            for &(_, ti) in &ranked {
                if roles[ti] != SpeciesRole::Donor {
                    roles[ti] = SpeciesRole::Acceptor;
                    break;
                }
            }
        }
    }
    roles
}

fn compute_domain_purity(
    positions: &[[f64; 3]],
    cell: Cell,
    ft: &FrameTopology,
    roles: &[SpeciesRole],
    voxel_nm: f64,
    step: u64,
    time_ps: f64,
) -> PurityFrameResult {
    let [lx, ly, lz] = cell.diagonal;
    if lx <= 0.0 || ly <= 0.0 || lz <= 0.0 {
        return PurityFrameResult {
            step,
            time_ps,
            donor_rich_purity: 0.0,
            acceptor_rich_purity: 0.0,
            mean_domain_purity: 0.0,
            da_interface_area_nm2: 0.0,
            interface_sv_nm_inv: 0.0,
            mixed_voxel_frac: 0.0,
            occupied_voxels: 0,
        };
    }
    let v = voxel_nm.max(0.10);
    let nx = (lx / v).round().max(1.0) as usize;
    let ny = (ly / v).round().max(1.0) as usize;
    let nz = (lz / v).round().max(1.0) as usize;
    let n_vox = nx * ny * nz;
    let mut d_cnt = vec![0u32; n_vox];
    let mut a_cnt = vec![0u32; n_vox];

    for (idx, p) in positions.iter().enumerate() {
        if !ft.atom_is_heavy[idx] {
            continue;
        }
        let role = roles[ft.atom_tmpl_id[idx]];
        if role == SpeciesRole::Other {
            continue;
        }
        let s = cell.fractional(*p);
        let fx = s[0].rem_euclid(1.0);
        let fy = s[1].rem_euclid(1.0);
        let fz = s[2].rem_euclid(1.0);
        let ix = ((fx * nx as f64).floor() as usize).min(nx - 1);
        let iy = ((fy * ny as f64).floor() as usize).min(ny - 1);
        let iz = ((fz * nz as f64).floor() as usize).min(nz - 1);
        let vid = (ix * ny + iy) * nz + iz;
        match role {
            SpeciesRole::Donor => d_cnt[vid] += 1,
            SpeciesRole::Acceptor => a_cnt[vid] += 1,
            SpeciesRole::Other => {}
        }
    }

    let mut d_pur_sum = 0.0f64;
    let mut d_vox = 0usize;
    let mut a_pur_sum = 0.0f64;
    let mut a_vox = 0usize;
    let mut all_pur_sum = 0.0f64;
    let mut mixed_vox = 0usize;
    let mut occ_vox = 0usize;
    // 0 = empty, 1 = donor-rich, 2 = acceptor-rich
    let mut phase = vec![0u8; n_vox];

    for vid in 0..n_vox {
        let nd = d_cnt[vid] as f64;
        let na = a_cnt[vid] as f64;
        let tot = nd + na;
        if tot <= 0.0 {
            continue;
        }
        occ_vox += 1;
        let fd = nd / tot;
        let fa = na / tot;
        if (0.20..=0.80).contains(&fd) {
            mixed_vox += 1;
        }
        if nd > na {
            phase[vid] = 1;
            d_pur_sum += fd;
            d_vox += 1;
            all_pur_sum += fd;
        } else {
            phase[vid] = 2;
            a_pur_sum += fa;
            a_vox += 1;
            all_pur_sum += fa;
        }
    }

    let dx = lx / nx as f64;
    let dy = ly / ny as f64;
    let dz = lz / nz as f64;
    let area_yz = dy * dz;
    let area_xz = dx * dz;
    let area_xy = dx * dy;
    let mut iface_area = 0.0f64;

    for ix in 0..nx {
        let ix1 = (ix + 1) % nx;
        for iy in 0..ny {
            let iy1 = (iy + 1) % ny;
            for iz in 0..nz {
                let vid = (ix * ny + iy) * nz + iz;
                let p0 = phase[vid];
                if p0 == 0 {
                    continue;
                }
                let vx = (ix1 * ny + iy) * nz + iz;
                if phase[vx] != 0 && phase[vx] != p0 {
                    iface_area += area_yz;
                }
                let vy = (ix * ny + iy1) * nz + iz;
                if phase[vy] != 0 && phase[vy] != p0 {
                    iface_area += area_xz;
                }
                let iz1 = (iz + 1) % nz;
                let vz = (ix * ny + iy) * nz + iz1;
                if phase[vz] != 0 && phase[vz] != p0 {
                    iface_area += area_xy;
                }
            }
        }
    }

    let vol = lx * ly * lz;
    PurityFrameResult {
        step,
        time_ps,
        donor_rich_purity: if d_vox > 0 { d_pur_sum / d_vox as f64 } else { 0.0 },
        acceptor_rich_purity: if a_vox > 0 { a_pur_sum / a_vox as f64 } else { 0.0 },
        mean_domain_purity: if occ_vox > 0 { all_pur_sum / occ_vox as f64 } else { 0.0 },
        da_interface_area_nm2: iface_area,
        interface_sv_nm_inv: if vol > 0.0 { iface_area / vol } else { 0.0 },
        mixed_voxel_frac: if occ_vox > 0 {
            mixed_vox as f64 / occ_vox as f64
        } else {
            0.0
        },
        occupied_voxels: occ_vox,
    }
}

#[inline]
fn mol_core_center_and_normal(
    positions: &[[f64; 3]],
    sp: &MolSpan,
    cell: Cell,
) -> ([f64; 3], [f64; 3], f64) {
    let offsets = &sp.heavy_offsets;
    if offsets.is_empty() {
        return ([0.0; 3], [0.0, 0.0, 1.0], 0.0);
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
    let normal = if rel.len() >= 3 {
        smallest_eigenvector_3x3(cov)
    } else {
        [0.0, 0.0, 1.0]
    };
    let s = cell.fractional(com);
    let com_wrapped = cell.cartesian([s[0].rem_euclid(1.0), s[1].rem_euclid(1.0), s[2].rem_euclid(1.0)]);
    (com_wrapped, normal, r_bound2.sqrt())
}

#[derive(Clone, Debug)]
struct HopEdge {
    to: usize,
    dr: [f64; 3],
    d_nm: f64,
    abs_dot: f64,
    shift_z: i32,
}

struct SpeciesNetwork {
    centers: Vec<[f64; 3]>,
    mol_indices: Vec<usize>,
    adj: Vec<Vec<HopEdge>>,
    n_undirected_edges: usize,
}

fn build_species_network(
    positions: &[[f64; 3]],
    cell: Cell,
    ft: &FrameTopology,
    roles: &[SpeciesRole],
    target_role: SpeciesRole,
    cutoff_nm: f64,
    cos_min: f64,
) -> SpeciesNetwork {
    let mut centers = Vec::new();
    let mut mol_indices = Vec::new();
    let mut normals = Vec::new();
    let mut r_bounds = Vec::new();
    for (midx, sp) in ft.mol_spans.iter().enumerate() {
        if roles[ft.mol_tmpl_id[midx]] == target_role {
            let (c, n, rb) = mol_core_center_and_normal(positions, sp, cell);
            centers.push(c);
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
                    adj[i].push(HopEdge {
                        to: j,
                        dr: d_mic,
                        d_nm,
                        abs_dot,
                        shift_z: -sz,
                    });
                    adj[j].push(HopEdge {
                        to: i,
                        dr: [-d_mic[0], -d_mic[1], -d_mic[2]],
                        d_nm,
                        abs_dot,
                        shift_z: sz,
                    });
                    n_undirected_edges += 1;
                }
            }
        }
    }

    SpeciesNetwork {
        centers,
        mol_indices,
        adj,
        n_undirected_edges,
    }
}

fn analyze_percolation(net: &SpeciesNetwork, lz: f64, film_z_span: f64) -> PercolationSpeciesResult {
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

#[inline]
fn marcus_rate_s_inv(v_ev: f64, lambda_ev: f64, dg_ev: f64, temp_k: f64) -> f64 {
    let kbt = (KB_EV_K * temp_k).max(1e-6);
    let lam = lambda_ev.max(1e-4);
    let pref = (2.0 * PI / HBAR_EV_S) * (v_ev * v_ev) / (4.0 * PI * lam * kbt).sqrt();
    let arg = -((lam + dg_ev) * (lam + dg_ev)) / (4.0 * lam * kbt);
    pref * arg.exp()
}

fn run_marcus_kmc(
    net: &SpeciesNetwork,
    ft: &FrameTopology,
    lambda_ev: f64,
    cfg: &MorphologyConfig,
    ext_coupling: Option<&ExternalCouplingTable>,
    seed_offset: u64,
) -> TransportSpeciesResult {
    let m = net.centers.len();
    if m == 0 || net.n_undirected_edges == 0 {
        return TransportSpeciesResult {
            mean_k_s_inv: 0.0,
            max_k_s_inv: 0.0,
            active_frac: 0.0,
            mu_iso_cm2_vs: 0.0,
            mu_z_cm2_vs: 0.0,
        };
    }

    let e_v_nm = cfg.e_field_v_cm * 1.0e-7;
    let mut k0_adj: Vec<Vec<(usize, [f64; 3], f64)>> = vec![Vec::new(); m];
    let mut ke_adj: Vec<Vec<(usize, [f64; 3], f64)>> = vec![Vec::new(); m];
    let mut k0_sum_arr = vec![0.0f64; m];
    let mut ke_sum_arr = vec![0.0f64; m];

    let mut edge_k_sum = 0.0f64;
    let mut edge_k_max = 0.0f64;
    let mut edge_cnt = 0usize;

    for i in 0..m {
        let gi = net.mol_indices[i];
        let tname_i = &ft.tmpl_names[ft.mol_tmpl_id[gi]];
        let v0_i = ext_coupling
            .and_then(|ex| ex.template_v0_ev.get(tname_i).copied())
            .unwrap_or(cfg.v0_ev);
        for e in &net.adj[i] {
            let gj = net.mol_indices[e.to];
            let tname_j = &ft.tmpl_names[ft.mol_tmpl_id[gj]];
            let v0_j = ext_coupling
                .and_then(|ex| ex.template_v0_ev.get(tname_j).copied())
                .unwrap_or(cfg.v0_ev);
            let sym_v0 = (v0_i * v0_j).sqrt();
            let v_ij = ext_coupling
                .and_then(|ex| {
                    let k1 = format!("{gi}-{gj}");
                    let k2 = format!("{gj}-{gi}");
                    ex.pair_couplings_ev
                        .get(&k1)
                        .or_else(|| ex.pair_couplings_ev.get(&k2))
                        .copied()
                })
                .unwrap_or_else(|| {
                    sym_v0 * (-cfg.beta_nm_inv * e.d_nm).exp() * e.abs_dot.max(0.05)
                });
            let k0 = marcus_rate_s_inv(v_ij, lambda_ev, 0.0, cfg.temp_k);
            let dg_e = -e_v_nm * e.dr[2];
            let ke = marcus_rate_s_inv(v_ij, lambda_ev, dg_e, cfg.temp_k);
            if k0 > 0.0 {
                k0_adj[i].push((e.to, e.dr, k0));
                k0_sum_arr[i] += k0;
                edge_k_sum += k0;
                edge_k_max = edge_k_max.max(k0);
                edge_cnt += 1;
            }
            if ke > 0.0 {
                ke_adj[i].push((e.to, e.dr, ke));
                ke_sum_arr[i] += ke;
            }
        }
    }

    let active_sites: Vec<usize> = (0..m).filter(|&i| k0_sum_arr[i] > 0.0).collect();
    if active_sites.is_empty() {
        return TransportSpeciesResult {
            mean_k_s_inv: 0.0,
            max_k_s_inv: 0.0,
            active_frac: 0.0,
            mu_iso_cm2_vs: 0.0,
            mu_z_cm2_vs: 0.0,
        };
    }

    let mut rng = SplitMix64(cfg.seed ^ seed_offset);
    let mut total_r2_nm2 = 0.0f64;
    let mut total_t0_s = 0.0f64;
    let mut total_dz_nm = 0.0f64;
    let mut total_te_s = 0.0f64;

    for c in 0..cfg.kmc_carriers {
        let start = active_sites[c % active_sites.len()];
        // Zero-field Einstein kMC
        let mut cur = start;
        let mut disp = [0.0f64; 3];
        for _ in 0..cfg.kmc_steps {
            let ktot = k0_sum_arr[cur];
            if ktot <= 0.0 {
                break;
            }
            let u1 = rng.next_f64().max(1e-15);
            total_t0_s += -u1.ln() / ktot;
            let u2 = rng.next_f64() * ktot;
            let mut acc = 0.0;
            let mut chosen = k0_adj[cur].last().unwrap();
            for item in &k0_adj[cur] {
                acc += item.2;
                if acc >= u2 {
                    chosen = item;
                    break;
                }
            }
            disp[0] += chosen.1[0];
            disp[1] += chosen.1[1];
            disp[2] += chosen.1[2];
            cur = chosen.0;
        }
        total_r2_nm2 += disp[0] * disp[0] + disp[1] * disp[1] + disp[2] * disp[2];

        // Low-field Z-drift kMC
        let mut cur_e = start;
        let mut dz_acc = 0.0f64;
        for _ in 0..cfg.kmc_steps {
            let ktot = ke_sum_arr[cur_e];
            if ktot <= 0.0 {
                break;
            }
            let u1 = rng.next_f64().max(1e-15);
            total_te_s += -u1.ln() / ktot;
            let u2 = rng.next_f64() * ktot;
            let mut acc = 0.0;
            let mut chosen = ke_adj[cur_e].last().unwrap();
            for item in &ke_adj[cur_e] {
                acc += item.2;
                if acc >= u2 {
                    chosen = item;
                    break;
                }
            }
            dz_acc += chosen.1[2];
            cur_e = chosen.0;
        }
        total_dz_nm += dz_acc;
    }

    let d_cm2_s = if total_t0_s > 0.0 {
        (total_r2_nm2 * 1.0e-14) / (6.0 * total_t0_s)
    } else {
        0.0
    };
    let kbt_ev = (KB_EV_K * cfg.temp_k).max(1e-6);
    let mu_iso = d_cm2_s / kbt_ev;
    let mu_z = if total_te_s > 0.0 && cfg.e_field_v_cm > 0.0 {
        ((total_dz_nm * 1.0e-7) / total_te_s) / cfg.e_field_v_cm
    } else {
        0.0
    };

    TransportSpeciesResult {
        mean_k_s_inv: if edge_cnt > 0 {
            edge_k_sum / (edge_cnt as f64)
        } else {
            0.0
        },
        max_k_s_inv: edge_k_max,
        active_frac: (active_sites.len() as f64) / (m as f64),
        mu_iso_cm2_vs: mu_iso,
        mu_z_cm2_vs: mu_z,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn compute_frame_morphology(
    positions: &[[f64; 3]],
    cell: Cell,
    ft: &FrameTopology,
    cfg: &MorphologyConfig,
    ext_coupling: Option<&ExternalCouplingTable>,
    step: u64,
    time_ps: f64,
    frame_idx: usize,
) -> FrameMorphologyOut {
    let roles = classify_templates(ft, cfg);
    let purity = compute_domain_purity(positions, cell, ft, &roles, cfg.voxel_nm, step, time_ps);
    let d_net = build_species_network(
        positions,
        cell,
        ft,
        &roles,
        SpeciesRole::Donor,
        cfg.perc_cutoff_nm,
        cfg.perc_cos_min,
    );
    let a_net = build_species_network(
        positions,
        cell,
        ft,
        &roles,
        SpeciesRole::Acceptor,
        cfg.perc_cutoff_nm,
        cfg.perc_cos_min,
    );
    let lz = cell.diagonal[2];
    let mut z_lo = f64::INFINITY;
    let mut z_hi = f64::NEG_INFINITY;
    for (idx, p) in positions.iter().enumerate() {
        if ft.atom_is_heavy[idx] && roles[ft.atom_tmpl_id[idx]] != SpeciesRole::Other {
            let z = if lz > 0.0 { p[2].rem_euclid(lz) } else { p[2] };
            z_lo = z_lo.min(z);
            z_hi = z_hi.max(z);
        }
    }
    let film_z_span = if z_hi >= z_lo { z_hi - z_lo } else { 0.0 };
    let donor_perc = analyze_percolation(&d_net, lz, film_z_span);
    let acceptor_perc = analyze_percolation(&a_net, lz, film_z_span);

    let (hole_transport, elec_transport) = if cfg.transport {
        let h = run_marcus_kmc(
            &d_net,
            ft,
            cfg.lambda_hole_ev,
            cfg,
            ext_coupling,
            (frame_idx as u64).wrapping_mul(17) + 1,
        );
        let e = run_marcus_kmc(
            &a_net,
            ft,
            cfg.lambda_elec_ev,
            cfg,
            ext_coupling,
            (frame_idx as u64).wrapping_mul(31) + 7,
        );
        (Some(h), Some(e))
    } else {
        (None, None)
    };

    FrameMorphologyOut {
        purity,
        donor_perc,
        acceptor_perc,
        hole_transport,
        elec_transport,
    }
}

pub fn summarize_and_write_morphology(
    frames: &[FrameMorphologyOut],
    csv_dir: Option<&Path>,
) -> Result<serde_json::Value, String> {
    if frames.is_empty() {
        return Ok(json!({}));
    }
    let nf = frames.len() as f64;
    let mean_d_pur = frames.iter().map(|f| f.purity.donor_rich_purity).sum::<f64>() / nf;
    let mean_a_pur = frames.iter().map(|f| f.purity.acceptor_rich_purity).sum::<f64>() / nf;
    let mean_pur = frames.iter().map(|f| f.purity.mean_domain_purity).sum::<f64>() / nf;
    let mean_area = frames.iter().map(|f| f.purity.da_interface_area_nm2).sum::<f64>() / nf;
    let mean_sv = frames.iter().map(|f| f.purity.interface_sv_nm_inv).sum::<f64>() / nf;
    let mean_mix = frames.iter().map(|f| f.purity.mixed_voxel_frac).sum::<f64>() / nf;

    let d_p_perc = frames.iter().filter(|f| f.donor_perc.z_percolating).count() as f64 / nf;
    let a_p_perc = frames.iter().filter(|f| f.acceptor_perc.z_percolating).count() as f64 / nf;
    let d_lcc = frames.iter().map(|f| f.donor_perc.largest_cluster_frac).sum::<f64>() / nf;
    let a_lcc = frames.iter().map(|f| f.acceptor_perc.largest_cluster_frac).sum::<f64>() / nf;
    let d_coord = frames.iter().map(|f| f.donor_perc.eff_coord_num).sum::<f64>() / nf;
    let a_coord = frames.iter().map(|f| f.acceptor_perc.eff_coord_num).sum::<f64>() / nf;

    let mut summary = json!({
        "domain_purity": {
            "donor_rich_purity": mean_d_pur,
            "acceptor_rich_purity": mean_a_pur,
            "mean_domain_purity": mean_pur,
            "da_interface_area_nm2": mean_area,
            "interface_sv_nm_inv": mean_sv,
            "mixed_voxel_frac": mean_mix,
        },
        "percolation_3d": {
            "donor_z_perc_prob": d_p_perc,
            "donor_largest_cluster_frac": d_lcc,
            "donor_eff_coord_num": d_coord,
            "acceptor_z_perc_prob": a_p_perc,
            "acceptor_largest_cluster_frac": a_lcc,
            "acceptor_eff_coord_num": a_coord,
        }
    });

    if frames[0].hole_transport.is_some() {
        let h_k = frames.iter().filter_map(|f| f.hole_transport.as_ref()).map(|t| t.mean_k_s_inv).sum::<f64>() / nf;
        let h_mu_iso = frames.iter().filter_map(|f| f.hole_transport.as_ref()).map(|t| t.mu_iso_cm2_vs).sum::<f64>() / nf;
        let h_mu_z = frames.iter().filter_map(|f| f.hole_transport.as_ref()).map(|t| t.mu_z_cm2_vs).sum::<f64>() / nf;
        let e_k = frames.iter().filter_map(|f| f.elec_transport.as_ref()).map(|t| t.mean_k_s_inv).sum::<f64>() / nf;
        let e_mu_iso = frames.iter().filter_map(|f| f.elec_transport.as_ref()).map(|t| t.mu_iso_cm2_vs).sum::<f64>() / nf;
        let e_mu_z = frames.iter().filter_map(|f| f.elec_transport.as_ref()).map(|t| t.mu_z_cm2_vs).sum::<f64>() / nf;
        summary["marcus_kmc_transport"] = json!({
            "hole_mean_k_s_inv": h_k,
            "hole_mu_iso_cm2_vs": h_mu_iso,
            "hole_mu_z_cm2_vs": h_mu_z,
            "elec_mean_k_s_inv": e_k,
            "elec_mu_iso_cm2_vs": e_mu_iso,
            "elec_mu_z_cm2_vs": e_mu_z,
        });
    }

    if let Some(dir) = csv_dir {
        fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        {
            let mut w = BufWriter::new(File::create(dir.join("domain_purity.csv")).map_err(|e| e.to_string())?);
            writeln!(w, "step,time_ps,donor_rich_purity,acceptor_rich_purity,mean_domain_purity,da_interface_area_nm2,interface_sv_nm_inv,mixed_voxel_frac,occupied_voxels").map_err(|e| e.to_string())?;
            for f in frames {
                let p = &f.purity;
                writeln!(w, "{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{}", p.step, p.time_ps, p.donor_rich_purity, p.acceptor_rich_purity, p.mean_domain_purity, p.da_interface_area_nm2, p.interface_sv_nm_inv, p.mixed_voxel_frac, p.occupied_voxels).map_err(|e| e.to_string())?;
            }
            w.flush().map_err(|e| e.to_string())?;
        }
        {
            let mut w = BufWriter::new(File::create(dir.join("percolation_clusters.csv")).map_err(|e| e.to_string())?);
            writeln!(w, "step,time_ps,species,n_mols,n_edges,eff_coord_num,largest_cluster_frac,spanning_mol_frac,z_percolating").map_err(|e| e.to_string())?;
            for f in frames {
                let p = &f.purity;
                let d = &f.donor_perc;
                writeln!(w, "{},{:.6},donor,{},{},{:.6},{:.6},{:.6},{}", p.step, p.time_ps, d.n_mols, d.n_edges, d.eff_coord_num, d.largest_cluster_frac, d.spanning_mol_frac, usize::from(d.z_percolating)).map_err(|e| e.to_string())?;
                let a = &f.acceptor_perc;
                writeln!(w, "{},{:.6},acceptor,{},{},{:.6},{:.6},{:.6},{}", p.step, p.time_ps, a.n_mols, a.n_edges, a.eff_coord_num, a.largest_cluster_frac, a.spanning_mol_frac, usize::from(a.z_percolating)).map_err(|e| e.to_string())?;
            }
            w.flush().map_err(|e| e.to_string())?;
        }
        if frames[0].hole_transport.is_some() {
            let mut w = BufWriter::new(File::create(dir.join("marcus_kmc_transport.csv")).map_err(|e| e.to_string())?);
            writeln!(w, "step,time_ps,carrier,mean_k_s_inv,max_k_s_inv,active_frac,mu_iso_cm2_vs,mu_z_cm2_vs").map_err(|e| e.to_string())?;
            for f in frames {
                let p = &f.purity;
                if let Some(ref h) = f.hole_transport {
                    writeln!(w, "{},{:.6},hole,{:.6e},{:.6e},{:.6},{:.6e},{:.6e}", p.step, p.time_ps, h.mean_k_s_inv, h.max_k_s_inv, h.active_frac, h.mu_iso_cm2_vs, h.mu_z_cm2_vs).map_err(|e| e.to_string())?;
                }
                if let Some(ref e) = f.elec_transport {
                    writeln!(w, "{},{:.6},electron,{:.6e},{:.6e},{:.6},{:.6e},{:.6e}", p.step, p.time_ps, e.mean_k_s_inv, e.max_k_s_inv, e.active_frac, e.mu_iso_cm2_vs, e.mu_z_cm2_vs).map_err(|e| e.to_string())?;
                }
            }
            w.flush().map_err(|e| e.to_string())?;
        }
    }

    Ok(summary)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn z_percolation_handles_periodic_chain_and_thin_film_and_marcus_rate() {
        // 1. Bulk periodic Z-spanning chain of 3 nodes (lz = 3.0)
        let net_bulk = SpeciesNetwork {
            centers: vec![[0.0, 0.0, 0.5], [0.0, 0.0, 1.5], [0.0, 0.0, 2.5]],
            mol_indices: vec![0, 1, 2],
            adj: vec![
                vec![
                    HopEdge { to: 1, dr: [0.0, 0.0, 1.0], d_nm: 0.4, abs_dot: 1.0, shift_z: 0 },
                    HopEdge { to: 2, dr: [0.0, 0.0, -1.0], d_nm: 0.4, abs_dot: 1.0, shift_z: -1 },
                ],
                vec![
                    HopEdge { to: 0, dr: [0.0, 0.0, -1.0], d_nm: 0.4, abs_dot: 1.0, shift_z: 0 },
                    HopEdge { to: 2, dr: [0.0, 0.0, 1.0], d_nm: 0.4, abs_dot: 1.0, shift_z: 0 },
                ],
                vec![
                    HopEdge { to: 1, dr: [0.0, 0.0, -1.0], d_nm: 0.4, abs_dot: 1.0, shift_z: 0 },
                    HopEdge { to: 0, dr: [0.0, 0.0, 1.0], d_nm: 0.4, abs_dot: 1.0, shift_z: 1 },
                ],
            ],
            n_undirected_edges: 3,
        };
        let p_bulk = analyze_percolation(&net_bulk, 3.0, 2.9);
        assert!(p_bulk.z_percolating);
        assert!((p_bulk.spanning_mol_frac - 1.0).abs() < 1e-12);
        assert!((p_bulk.eff_coord_num - 2.0).abs() < 1e-12);

        // 2. Thin-film spanning (no PBC wrap across vacuum, spans >= 75% of film_z_span)
        let net_film = SpeciesNetwork {
            centers: vec![[0.0, 0.0, 1.0], [0.0, 0.0, 2.0], [0.0, 0.0, 3.0]],
            mol_indices: vec![0, 1, 2],
            adj: vec![
                vec![HopEdge { to: 1, dr: [0.0, 0.0, 1.0], d_nm: 0.4, abs_dot: 1.0, shift_z: 0 }],
                vec![
                    HopEdge { to: 0, dr: [0.0, 0.0, -1.0], d_nm: 0.4, abs_dot: 1.0, shift_z: 0 },
                    HopEdge { to: 2, dr: [0.0, 0.0, 1.0], d_nm: 0.4, abs_dot: 1.0, shift_z: 0 },
                ],
                vec![HopEdge { to: 1, dr: [0.0, 0.0, -1.0], d_nm: 0.4, abs_dot: 1.0, shift_z: 0 }],
            ],
            n_undirected_edges: 2,
        };
        let p_film = analyze_percolation(&net_film, 10.0, 2.2);
        assert!(p_film.z_percolating);
        assert!((p_film.spanning_mol_frac - 1.0).abs() < 1e-12);

        // 3. Marcus rate formula sanity & ExternalCouplingTable serde
        let k1 = marcus_rate_s_inv(0.05, 0.20, 0.0, 300.0);
        let k2 = marcus_rate_s_inv(0.10, 0.20, 0.0, 300.0);
        assert!(k1 > 1e11 && (k2 / k1 - 4.0).abs() < 1e-12);

        let tbl: ExternalCouplingTable = serde_json::from_str(
            r#"{"pair_couplings_ev":{"0-1":0.08},"template_v0_ev":{"PM6":0.06}}"#,
        )
        .unwrap();
        assert!((tbl.pair_couplings_ev["0-1"] - 0.08).abs() < 1e-12);
        assert!((tbl.template_v0_ev["PM6"] - 0.06).abs() < 1e-12);
    }
}
