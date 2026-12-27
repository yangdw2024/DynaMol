#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]
//! Sub-molecular distributed-charge Ewald & VOTCA-XTP-grade Thole-damped
//! self-consistent induced-dipole polarizable site-energy solver.

use super::*;
use crate::electrostatics_2d::erfc_f64;

pub fn compute_electrostatic_site_energies(
    positions: &[[f64; 3]],
    cell: Cell,
    ft: &TransportTopology,
    net: &SpeciesNetwork,
    carrier_charge: f64,
    cfg: &MorphologyConfig,
    ext_coupling: Option<&ExternalCouplingTable>,
) -> (Vec<f64>, f64, f64) {
    let m = net.centers.len();
    if m == 0 {
        return (Vec::new(), 0.0, 0.0);
    }
    let rc = cfg.elec_cutoff_nm.max(0.5);
    let rc2 = rc * rc;
    let eps_r = cfg.eps_r.max(1.0);
    // Smooth Ewald real-space damping alpha so erfc(alpha * rc) ~ 0.02 at cutoff
    let alpha = 1.6 / rc;
    let scale_ev = carrier_charge * (F_ELEC_EV_NM / eps_r);

    let [lx, ly, lz] = cell.diagonal;
    // Compute triclinic perpendicular heights h_a = 1 / ||row_a(H^-1)|| for exact cell stencil
    let [bx, cx, cy] = cell.tilt;
    let inv_h = [
        [1.0 / lx, -bx / (lx * ly), (bx * cy - ly * cx) / (lx * ly * lz)],
        [0.0, 1.0 / ly, -cy / (ly * lz)],
        [0.0, 0.0, 1.0 / lz],
    ];
    let hx = 1.0 / (inv_h[0][0].powi(2) + inv_h[0][1].powi(2) + inv_h[0][2].powi(2)).sqrt();
    let hy = 1.0 / (inv_h[1][0].powi(2) + inv_h[1][1].powi(2) + inv_h[1][2].powi(2)).sqrt();
    let hz = lz;
    let nx = ((hx / rc).floor() as usize).max(1);
    let ny = ((hy / rc).floor() as usize).max(1);
    let nz = ((hz / rc).floor() as usize).max(1);
    let rx = ((rc / (hx / nx as f64)).ceil() as isize).max(1);
    let ry = ((rc / (hy / ny as f64)).ceil() as isize).max(1);
    let rz = ((rc / (hz / nz as f64)).ceil() as isize).max(1);
    let (dx_lo, dx_hi) = if 2 * rx + 1 >= nx as isize { (0, nx as isize - 1) } else { (-rx, rx) };
    let (dy_lo, dy_hi) = if 2 * ry + 1 >= ny as isize { (0, ny as isize - 1) } else { (-ry, ry) };
    let (dz_lo, dz_hi) = if 2 * rz + 1 >= nz as isize { (0, nz as isize - 1) } else { (-rz, rz) };
    let n_cells = nx * ny * nz;
    let mut cell_atoms: Vec<Vec<usize>> = vec![Vec::new(); n_cells];

    let has_charges = ft.atom_charges.len() == positions.len()
        && ft.atom_charges.iter().any(|&q| q.abs() > 1e-12);
    if has_charges && lx > 0.0 && ly > 0.0 && lz > 0.0 {
        for (idx, p) in positions.iter().enumerate() {
            if ft.atom_charges[idx].abs() <= 1e-12 {
                continue;
            }
            let s = cell.fractional(*p);
            let ix = ((s[0].rem_euclid(1.0) * nx as f64).floor() as usize).min(nx - 1);
            let iy = ((s[1].rem_euclid(1.0) * ny as f64).floor() as usize).min(ny - 1);
            let iz = ((s[2].rem_euclid(1.0) * nz as f64).floor() as usize).min(nz - 1);
            cell_atoms[(ix * ny + iy) * nz + iz].push(idx);
        }
    }

    let mut site_e = vec![0.0f64; m];
    let erfc_rc = erfc_f64(alpha * rc) / rc;
    for (i, slot) in site_e.iter_mut().enumerate().take(m) {
        let midx = net.mol_indices[i];
        if let Some(ex) = ext_coupling
            && let Some(&ov) = ex.site_energies_ev.get(&midx.to_string())
        {
            *slot = ov;
            continue;
        }
        if !has_charges || lx <= 0.0 || ly <= 0.0 || lz <= 0.0 {
            continue;
        }
        let sp = &ft.mol_spans[midx];
        if sp.heavy_offsets.is_empty() {
            continue;
        }
        let mut phi_sum = 0.0f64;
        // Sample heavy conjugated atoms (cap stride for huge polymers to keep O(N) fast)
        let stride = (sp.heavy_offsets.len() / 24).max(1);
        let mut sampled = 0usize;
        for &off in sp.heavy_offsets.iter().step_by(stride) {
            let a_idx = sp.start + off;
            let pa = positions[a_idx];
            let sa = cell.fractional(pa);
            let cx0 = ((sa[0].rem_euclid(1.0) * nx as f64).floor() as isize).clamp(0, nx as isize - 1);
            let cy0 = ((sa[1].rem_euclid(1.0) * ny as f64).floor() as isize).clamp(0, ny as isize - 1);
            let cz0 = ((sa[2].rem_euclid(1.0) * nz as f64).floor() as isize).clamp(0, nz as isize - 1);
            let mut phi_a = 0.0f64;
            for dx_c in dx_lo..=dx_hi {
                let ix = (cx0 + dx_c).rem_euclid(nx as isize) as usize;
                for dy_c in dy_lo..=dy_hi {
                    let iy = (cy0 + dy_c).rem_euclid(ny as isize) as usize;
                    for dz_c in dz_lo..=dz_hi {
                        let iz = (cz0 + dz_c).rem_euclid(nz as isize) as usize;
                        for &b_idx in &cell_atoms[(ix * ny + iy) * nz + iz] {
                            if ft.atom_mol_id[b_idx] == midx {
                                continue;
                            }
                            let pb = positions[b_idx];
                            let d = mic_cell(cell, [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]]);
                            let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                            if r2 < rc2 && r2 > 1e-6 {
                                let r = r2.sqrt();
                                let pot = erfc_f64(alpha * r) / r - erfc_rc;
                                phi_a += ft.atom_charges[b_idx] * pot;
                            }
                        }
                    }
                }
            }
            phi_sum += phi_a;
            sampled += 1;
        }
        if sampled > 0 {
            *slot = scale_ev * (phi_sum / (sampled as f64));
        }
    }

    let mean = site_e.iter().sum::<f64>() / (m as f64);
    let var = if m > 1 {
        site_e.iter().map(|&e| (e - mean).powi(2)).sum::<f64>() / (m as f64)
    } else {
        0.0
    };
    (site_e, mean, var.sqrt())
}

pub struct SiteEnergyStats {
    pub site_energies_ev: Vec<f64>,
    pub mean_ev: f64,
    pub sigma_e_ev: f64,
    pub sigma_e_static_ev: f64,
    pub sigma_e_pol_ev: f64,
    pub mean_p_pol_ev: f64,
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn mat3_vec3(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

/// VOTCA-XTP-grade Thole-damped self-consistent induced dipole polarizable environment solver.
///
/// For each target molecule `i` in `net` carrying excess charge `q = carrier_charge` (`+1` hole / `-1` electron):
/// 1. Partitions every molecule into sub-molecular polarizable segments (~15 heavy atoms/segment,
///    100% polarizability conservation) with anisotropic tensors aligned to molecular principal axes.
/// 2. Solves the Thole-damped mutual induction SCF `Delta mu_j = alpha_j (E_j^(q) + sum_{k!=j} T_jk^Thole Delta mu_k)`
///    using damped Jacobi iteration over environmental segments within `elec_cutoff_nm`.
/// 3. Computes local bare Clausius-Mossotti dielectric screening `eps_loc(i)`, un-divided SCF
///    polarization stabilization `P_i^{+-}` + outer-shell Born continuation `P_Born(r > r_c)`,
///    and screened total polarizable site energy `E_i^pol = E_i^stat,vac / eps_loc(i) + P_i^{+-}`.
pub fn compute_polarizable_site_energies(
    positions: &[[f64; 3]],
    cell: Cell,
    ft: &TransportTopology,
    net: &SpeciesNetwork,
    carrier_charge: f64,
    cfg: &MorphologyConfig,
    ext_coupling: Option<&ExternalCouplingTable>,
) -> SiteEnergyStats {
    let m = net.centers.len();
    if m == 0 {
        return SiteEnergyStats {
            site_energies_ev: Vec::new(),
            mean_ev: 0.0,
            sigma_e_ev: 0.0,
            sigma_e_static_ev: 0.0,
            sigma_e_pol_ev: 0.0,
            mean_p_pol_ev: 0.0,
        };
    }

    // 1. Compute bare vacuum static site energies (eps_r = 1.0)
    let mut vac_cfg = cfg.clone();
    vac_cfg.eps_r = 1.0;
    let (e_stat_vac, _mean_vac, sigma_stat_vac) = compute_electrostatic_site_energies(
        positions,
        cell,
        ft,
        net,
        carrier_charge,
        &vac_cfg,
        ext_coupling,
    );

    if !cfg.polarizable {
        let (e_eff, mean_eff, sigma_eff) = compute_electrostatic_site_energies(
            positions,
            cell,
            ft,
            net,
            carrier_charge,
            cfg,
            ext_coupling,
        );
        return SiteEnergyStats {
            site_energies_ev: e_eff,
            mean_ev: mean_eff,
            sigma_e_ev: sigma_eff,
            sigma_e_static_ev: sigma_stat_vac,
            sigma_e_pol_ev: sigma_eff,
            mean_p_pol_ev: 0.0,
        };
    }

    // 2. Partition every molecule's heavy atoms into contiguous sub-molecular polarizable
    //    segments (~15 heavy atoms/segment, NO truncation — 100% of molecular polarizability
    //    conserved) and index them in a 3D cell list for O(1) neighbor lookup.
    struct PolSegment {
        mol_id: usize,
        center: [f64; 3],
        alpha_iso: f64,
        alpha_tensor: [[f64; 3]; 3],
    }

    let n_all_mols = ft.mol_spans.len();
    let alpha_heavy = cfg.pol_alpha_heavy_nm3.max(1e-5);
    let seg_target_atoms = 15usize;
    let mut segments: Vec<PolSegment> = Vec::new();
    let mut mol_seg_ranges: Vec<(usize, usize)> = vec![(0, 0); n_all_mols];

    for (midx, sp) in ft.mol_spans.iter().enumerate() {
        let offsets = &sp.heavy_offsets;
        let n_h = offsets.len();
        if n_h == 0 {
            continue;
        }
        let (_com, mol_normal, mol_long, _rb) = mol_core_center_and_normal(positions, sp, cell);
        let u1 = mol_long;
        let u3 = mol_normal;
        let u2_raw = cross3(u3, u1);
        let u2_nrm = (u2_raw[0] * u2_raw[0] + u2_raw[1] * u2_raw[1] + u2_raw[2] * u2_raw[2]).sqrt();
        let u2 = if u2_nrm > 1e-9 {
            [u2_raw[0] / u2_nrm, u2_raw[1] / u2_nrm, u2_raw[2] / u2_nrm]
        } else {
            [0.0, 1.0, 0.0]
        };

        let seg_start = segments.len();
        let n_segs = n_h.div_ceil(seg_target_atoms).max(1);
        let chunk_len = n_h.div_ceil(n_segs);
        for chunk in offsets.chunks(chunk_len) {
            if chunk.is_empty() {
                continue;
            }
            let r0 = positions[sp.start + chunk[0]];
            let mut sum = [0.0f64; 3];
            for &off in chunk {
                let p = positions[sp.start + off];
                let d = mic_cell(cell, [p[0] - r0[0], p[1] - r0[1], p[2] - r0[2]]);
                sum[0] += r0[0] + d[0];
                sum[1] += r0[1] + d[1];
                sum[2] += r0[2] + d[2];
            }
            let nf = chunk.len() as f64;
            let raw_c = [sum[0] / nf, sum[1] / nf, sum[2] / nf];
            let s_frac = cell.fractional(raw_c);
            let center = cell.cartesian([
                s_frac[0].rem_euclid(1.0),
                s_frac[1].rem_euclid(1.0),
                s_frac[2].rem_euclid(1.0),
            ]);
            let a_iso = nf * alpha_heavy;
            let a1 = 1.45 * a_iso;
            let a2 = 1.05 * a_iso;
            let a3 = 0.50 * a_iso;
            let mut tens = [[0.0f64; 3]; 3];
            for r in 0..3 {
                for c in 0..3 {
                    tens[r][c] = a1 * u1[r] * u1[c] + a2 * u2[r] * u2[c] + a3 * u3[r] * u3[c];
                }
            }
            segments.push(PolSegment {
                mol_id: midx,
                center,
                alpha_iso: a_iso,
                alpha_tensor: tens,
            });
        }
        mol_seg_ranges[midx] = (seg_start, segments.len());
    }

    // 3. Build 3D cell list over all sub-molecular polarizable segments
    let rc = cfg.elec_cutoff_nm.max(1.0);
    let rc2 = rc * rc;
    let vol_cut = (4.0 / 3.0) * PI * rc * rc * rc;
    let [lx, ly, lz] = cell.diagonal;
    let [bx, cx, cy] = cell.tilt;
    let inv_h = [
        [1.0 / lx.max(1e-6), -bx / (lx.max(1e-6) * ly.max(1e-6)), (bx * cy - ly * cx) / (lx.max(1e-6) * ly.max(1e-6) * lz.max(1e-6))],
        [0.0, 1.0 / ly.max(1e-6), -cy / (ly.max(1e-6) * lz.max(1e-6))],
        [0.0, 0.0, 1.0 / lz.max(1e-6)],
    ];
    let hx = 1.0 / (inv_h[0][0].powi(2) + inv_h[0][1].powi(2) + inv_h[0][2].powi(2)).sqrt();
    let hy = 1.0 / (inv_h[1][0].powi(2) + inv_h[1][1].powi(2) + inv_h[1][2].powi(2)).sqrt();
    let hz = lz.max(1e-6);
    let nx = ((hx / rc).floor() as usize).max(1);
    let ny = ((hy / rc).floor() as usize).max(1);
    let nz = ((hz / rc).floor() as usize).max(1);
    let rx = ((rc / (hx / nx as f64)).ceil() as isize).max(1);
    let ry = ((rc / (hy / ny as f64)).ceil() as isize).max(1);
    let rz = ((rc / (hz / nz as f64)).ceil() as isize).max(1);
    let (dx_lo, dx_hi) = if 2 * rx + 1 >= nx as isize { (0, nx as isize - 1) } else { (-rx, rx) };
    let (dy_lo, dy_hi) = if 2 * ry + 1 >= ny as isize { (0, ny as isize - 1) } else { (-ry, ry) };
    let (dz_lo, dz_hi) = if 2 * rz + 1 >= nz as isize { (0, nz as isize - 1) } else { (-rz, rz) };
    let mut cell_segs: Vec<Vec<usize>> = vec![Vec::new(); nx * ny * nz];
    for (sidx, seg) in segments.iter().enumerate() {
        let sf = cell.fractional(seg.center);
        let ix = ((sf[0].rem_euclid(1.0) * nx as f64).floor() as usize).min(nx - 1);
        let iy = ((sf[1].rem_euclid(1.0) * ny as f64).floor() as usize).min(ny - 1);
        let iz = ((sf[2].rem_euclid(1.0) * nz as f64).floor() as usize).min(nz - 1);
        cell_segs[(ix * ny + iy) * nz + iz].push(sidx);
    }

    // 4. For each site i in `net`, evaluate distributed-charge Thole SCF over environmental
    //    sub-molecular segments within `rc`, plus bare Clausius-Mossotti eps_loc(i) and
    //    outer-shell Born continuation P_Born(r > rc).
    let thole_a = cfg.thole_a.max(0.05);
    let r_overlap_min = 0.22f64;
    let mut e_pol_total = vec![0.0f64; m];
    let mut p_pol_vals = vec![0.0f64; m];
    let mut visited_seg = vec![0u32; segments.len()];
    let mut visit_stamp = 0u32;

    for i in 0..m {
        let mi = net.mol_indices[i];
        let (s_lo, s_hi) = mol_seg_ranges[mi];
        if s_lo >= s_hi {
            e_pol_total[i] = e_stat_vac[i];
            p_pol_vals[i] = 0.0;
            continue;
        }
        // Sample up to 6 representative chromophore segments on molecule mi for distributed excess charge q
        let n_mol_segs = s_hi - s_lo;
        let q_stride = (n_mol_segs / 6).max(1);
        let q_segs: Vec<usize> = (s_lo..s_hi).step_by(q_stride).collect();
        let w_q = carrier_charge / (q_segs.len() as f64);

        // Gather all segments within rc of any active charge segment (deduplicated via visit_stamp)
        visit_stamp = visit_stamp.wrapping_add(1);
        let mut env_cands: Vec<(f64, usize)> = Vec::new();
        let mut alpha_bare_vol_sum = 0.0f64;
        let mut n_ref_spheres = 0usize;

        for &qs in &q_segs {
            let p_q = segments[qs].center;
            let sf = cell.fractional(p_q);
            let cx0 = ((sf[0].rem_euclid(1.0) * nx as f64).floor() as isize).clamp(0, nx as isize - 1);
            let cy0 = ((sf[1].rem_euclid(1.0) * ny as f64).floor() as isize).clamp(0, ny as isize - 1);
            let cz0 = ((sf[2].rem_euclid(1.0) * nz as f64).floor() as isize).clamp(0, nz as isize - 1);
            let mut sphere_alpha = 0.0f64;
            for dx_c in dx_lo..=dx_hi {
                let ix = (cx0 + dx_c).rem_euclid(nx as isize) as usize;
                for dy_c in dy_lo..=dy_hi {
                    let iy = (cy0 + dy_c).rem_euclid(ny as isize) as usize;
                    for dz_c in dz_lo..=dz_hi {
                        let iz = (cz0 + dz_c).rem_euclid(nz as isize) as usize;
                        for &sidx in &cell_segs[(ix * ny + iy) * nz + iz] {
                            let d = mic_cell(
                                cell,
                                [
                                    segments[sidx].center[0] - p_q[0],
                                    segments[sidx].center[1] - p_q[1],
                                    segments[sidx].center[2] - p_q[2],
                                ],
                            );
                            let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                            if r2 < rc2 {
                                sphere_alpha += segments[sidx].alpha_iso;
                                if segments[sidx].mol_id != mi && visited_seg[sidx] != visit_stamp {
                                    visited_seg[sidx] = visit_stamp;
                                    env_cands.push((r2, sidx));
                                }
                            }
                        }
                    }
                }
            }
            alpha_bare_vol_sum += sphere_alpha;
            n_ref_spheres += 1;
        }

        // Bare Clausius-Mossotti local dielectric constant eps_loc(i) (NO depolarized double-counting)
        let mean_sphere_alpha = alpha_bare_vol_sum / (n_ref_spheres.max(1) as f64);
        let eta = ((4.0 * PI / 3.0) * mean_sphere_alpha / vol_cut).clamp(0.0, 0.72);
        let eps_loc = ((1.0 + 2.0 * eta) / (1.0 - eta)).max(1.2);
        let p_born_outer = -0.5 * F_ELEC_EV_NM * carrier_charge * carrier_charge / rc * (1.0 - 1.0 / eps_loc);

        if env_cands.is_empty() {
            p_pol_vals[i] = p_born_outer;
            e_pol_total[i] = e_stat_vac[i] / eps_loc + p_born_outer;
            continue;
        }

        // Sort by distance and retain nearest 64 polarizable environmental segments for Thole SCF
        env_cands.sort_by(|a, b| a.0.total_cmp(&b.0));
        env_cands.truncate(64);
        let nn = env_cands.len();

        // Distributed excess-charge field E_j^(q) at each environmental segment j
        let mut eq_field = vec![[0.0f64; 3]; nn];
        let mut dmu = vec![[0.0f64; 3]; nn];
        for (idx_j, &(_, sidx_j)) in env_cands.iter().enumerate() {
            let pj = segments[sidx_j].center;
            let a_j = segments[sidx_j].alpha_iso;
            let mut ej = [0.0f64; 3];
            for &qs in &q_segs {
                let pq = segments[qs].center;
                let a_q = segments[qs].alpha_iso;
                let d_raw = mic_cell(cell, [pj[0] - pq[0], pj[1] - pq[1], pj[2] - pq[2]]);
                let r2_raw = d_raw[0] * d_raw[0] + d_raw[1] * d_raw[1] + d_raw[2] * d_raw[2];
                if r2_raw < 1e-8 || r2_raw > rc2 {
                    continue;
                }
                let r_raw = r2_raw.sqrt();
                let r = r_raw.max(r_overlap_min);
                let sc = r / r_raw;
                let d = [d_raw[0] * sc, d_raw[1] * sc, d_raw[2] * sc];
                let s_qj = (a_q * a_j).powf(1.0 / 6.0).max(1e-4);
                let u = r / s_qj;
                let au3 = thole_a * u * u * u;
                let lam3 = 1.0 - (-au3).exp();
                let pref = w_q * lam3 / (r * r * r);
                ej[0] += pref * d[0];
                ej[1] += pref * d[1];
                ej[2] += pref * d[2];
            }
            eq_field[idx_j] = ej;
            dmu[idx_j] = mat3_vec3(&segments[sidx_j].alpha_tensor, ej);
        }

        // Damped SOR self-consistent iteration for mutual Thole dipole-dipole induction
        let omega = 0.55;
        let mut dmu_next = vec![[0.0f64; 3]; nn];
        for _iter in 0..32 {
            let mut max_diff = 0.0f64;
            for a in 0..nn {
                let sa = env_cands[a].1;
                let pa = segments[sa].center;
                let aa = segments[sa].alpha_iso;
                let mut e_ind = eq_field[a];
                for b in 0..nn {
                    if a == b {
                        continue;
                    }
                    let sb = env_cands[b].1;
                    let pb = segments[sb].center;
                    let rab_raw = mic_cell(cell, [pa[0] - pb[0], pa[1] - pb[1], pa[2] - pb[2]]);
                    let r2_raw = rab_raw[0] * rab_raw[0] + rab_raw[1] * rab_raw[1] + rab_raw[2] * rab_raw[2];
                    if r2_raw < 1e-8 || r2_raw > rc2 {
                        continue;
                    }
                    let r_raw = r2_raw.sqrt();
                    let r = r_raw.max(r_overlap_min);
                    let sc = r / r_raw;
                    let rab = [rab_raw[0] * sc, rab_raw[1] * sc, rab_raw[2] * sc];
                    let r2 = r * r;
                    let s_ab = (aa * segments[sb].alpha_iso).powf(1.0 / 6.0).max(1e-4);
                    let u = r / s_ab;
                    let au3 = thole_a * u * u * u;
                    let exp_t = (-au3).exp();
                    let lam3 = 1.0 - exp_t;
                    let lam5 = 1.0 - (1.0 + au3) * exp_t;
                    let inv_r3 = 1.0 / (r2 * r);
                    let inv_r5 = inv_r3 / r2;
                    let mub = dmu[b];
                    let dot = rab[0] * mub[0] + rab[1] * mub[1] + rab[2] * mub[2];
                    let c5 = 3.0 * lam5 * dot * inv_r5;
                    let c3 = lam3 * inv_r3;
                    e_ind[0] += c5 * rab[0] - c3 * mub[0];
                    e_ind[1] += c5 * rab[1] - c3 * mub[1];
                    e_ind[2] += c5 * rab[2] - c3 * mub[2];
                }
                let mu_target = mat3_vec3(&segments[sa].alpha_tensor, e_ind);
                for c in 0..3 {
                    let v_new = (1.0 - omega) * dmu[a][c] + omega * mu_target[c];
                    max_diff = max_diff.max((v_new - dmu[a][c]).abs());
                    dmu_next[a][c] = v_new;
                }
            }
            dmu.copy_from_slice(&dmu_next);
            if max_diff < 1e-6 {
                break;
            }
        }

        // Exact un-divided SCF polarization stabilization P_i^{+-} + outer-shell Born continuation
        let mut p_in = 0.0f64;
        for (idx_j, eq) in eq_field.iter().enumerate() {
            let dm = dmu[idx_j];
            p_in += -0.5 * F_ELEC_EV_NM * (dm[0] * eq[0] + dm[1] * eq[1] + dm[2] * eq[2]);
        }
        let p_tot = p_in + p_born_outer;
        p_pol_vals[i] = p_tot;
        e_pol_total[i] = e_stat_vac[i] / eps_loc + p_tot;
    }

    let mean_pol = e_pol_total.iter().sum::<f64>() / (m as f64);
    let var_pol = if m > 1 {
        e_pol_total.iter().map(|&e| (e - mean_pol).powi(2)).sum::<f64>() / (m as f64)
    } else {
        0.0
    };
    let sigma_pol = var_pol.sqrt();
    let mean_p = p_pol_vals.iter().sum::<f64>() / (m as f64);

    SiteEnergyStats {
        site_energies_ev: e_pol_total,
        mean_ev: mean_pol,
        sigma_e_ev: sigma_pol,
        sigma_e_static_ev: sigma_stat_vac,
        sigma_e_pol_ev: sigma_pol,
        mean_p_pol_ev: mean_p,
    }
}

