//! Donor/acceptor template classification and 3D voxel domain-purity analysis
//! (donor/acceptor-rich purity, D/A interface area and S:V ratio).

use super::config::{MorphologyConfig, SpeciesRole};
use super::types::PurityFrameResult;
use crate::topology::TransportTopology;
use dynamol_core::Cell;

pub fn classify_templates(
    ft: &TransportTopology,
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

pub(super) fn compute_domain_purity(
    positions: &[[f64; 3]],
    cell: Cell,
    ft: &TransportTopology,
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
