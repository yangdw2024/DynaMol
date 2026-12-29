#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]
//! Bipolar OPV Time-of-Flight (ToF) device kinetic Monte Carlo solver
//! with 2D XY-periodic Parry/Ewald + conducting-electrode mirror image electrostatics.

use super::*;
use crate::electrostatics_2d::{Parry2dLut, planar_electrode_self_image_ev};

#[derive(Clone, Copy)]
enum BipolarKmcAction {
    HoleHop {
        cid: usize,
        from: usize,
        to: usize,
        dr: [f64; 3],
        cum_k: f64,
    },
    InterfaceRecomb {
        h_cid: usize,
        h_site: usize,
        e_cid: usize,
        e_site: usize,
        cum_k: f64,
    },
    ElecHop {
        cid: usize,
        from: usize,
        to: usize,
        dr: [f64; 3],
        cum_k: f64,
    },
}

impl BipolarKmcAction {
    #[inline]
    fn cum_k(self) -> f64 {
        match self {
            Self::HoleHop { cum_k, .. }
            | Self::InterfaceRecomb { cum_k, .. }
            | Self::ElecHop { cum_k, .. } => cum_k,
        }
    }
}

/// First-principles Marcus-Levich-Jortner (MLJ) non-radiative interfacial CT -> S0 recombination rate (s^-1),
/// incorporating an effective high-frequency intramolecular C=C accepting mode (`hbar*omega = 0.18 eV`, `S = 1.0`)
/// to capture the OPV Marcus inverted-regime Energy-Gap Law accurately.
pub fn marcus_levich_jortner_recomb_s_inv(
    j_da_ev: f64,
    lambda_s_ev: f64,
    dg_ev: f64,
    temp_k: f64,
) -> f64 {
    let j = j_da_ev.abs();
    if j <= 1e-18 || lambda_s_ev <= 1e-9 || temp_k <= 1e-3 {
        return 0.0;
    }
    const HBAR_EV_S: f64 = 6.582_119_569e-16;
    const HBAR_OMEGA_CC_EV: f64 = 0.18;
    const HUANG_RHYS_S: f64 = 1.0;
    let kbt = (KB_EV_K * temp_k).max(1e-6);
    let pre = (2.0 * std::f64::consts::PI / HBAR_EV_S)
        * (j * j)
        / (4.0 * std::f64::consts::PI * lambda_s_ev * kbt).sqrt();
    let exp_neg_s = (-HUANG_RHYS_S).exp();
    let mut fact = 1.0f64;
    let mut s_pow = 1.0f64;
    let mut sum = 0.0f64;
    for n in 0..=14usize {
        if n > 0 {
            fact *= n as f64;
            s_pow *= HUANG_RHYS_S;
        }
        let fc = exp_neg_s * s_pow / fact;
        let de = dg_ev + lambda_s_ev + (n as f64) * HBAR_OMEGA_CC_EV;
        let boltz = (-(de * de) / (4.0 * lambda_s_ev * kbt)).exp();
        sum += fc * boltz;
    }
    (pre * sum).max(0.0)
}

pub(super) fn run_bipolar_device_kmc(
    cell: Cell,
    ft: &TransportTopology,
    d_net: &SpeciesNetwork,
    a_net: &SpeciesNetwork,
    da_pairs: &[(usize, usize, f64)],
    d_site_e: &[f64],
    a_site_e: &[f64],
    hole_res: &TransportSpeciesResult,
    elec_res: &TransportSpeciesResult,
    exciton_res: &ExcitonFrameResult,
    lam_h: f64,
    lam_e: f64,
    cfg: &MorphologyConfig,
    ext_coupling: Option<&ExternalCouplingTable>,
    seed_offset: u64,
) -> BipolarDeviceFrameResult {
    let nd = d_net.centers.len();
    let na = a_net.centers.len();
    let kbt_ev = (KB_EV_K * cfg.temp_k).max(1e-6);
    let eps_r = cfg.eps_r.max(1.0);
    // Coulomb capture (Onsager) radius r_C = e^2 / (4*pi*eps_0*eps_r*kBT) in nm
    let r_coulomb_nm = F_ELEC_EV_NM / (eps_r * kbt_ev);
    // Disorder-induced non-radiative voltage loss Delta V_nr = (sigma_D^2 + sigma_A^2) / (2 * e * kBT) in mV
    let delta_vnr_mv =
        ((hole_res.sigma_e_ev.powi(2) + elec_res.sigma_e_ev.powi(2)) / (2.0 * kbt_ev)) * 1000.0;
    let mu_h = hole_res.mu_iso_cm2_vs.max(0.0);
    let mu_e = elec_res.mu_iso_cm2_vs.max(0.0);
    let mu_ratio = if mu_e > 1e-30 {
        mu_h / mu_e
    } else if mu_h > 0.0 {
        f64::INFINITY
    } else {
        1.0
    };
    let mob_bal = if mu_h.max(mu_e) > 1e-30 {
        mu_h.min(mu_e) / mu_h.max(mu_e)
    } else {
        0.0
    };

    if nd == 0 || na == 0 || da_pairs.is_empty() {
        return BipolarDeviceFrameResult {
            iqe_proxy: 0.0,
            delta_vnr_disorder_mv: delta_vnr_mv,
            delta_v_disorder_mv: delta_vnr_mv,
            mu_ratio_h_over_e: if mu_ratio.is_finite() { mu_ratio } else { 0.0 },
            mobility_balance: mob_bal,
            collection_eff: 0.0,
            recombination_eff: 1.0,
            collected_frac: 0.0,
            recombined_frac: 0.0,
            trapped_unresolved_frac: 1.0,
            interface_recomb_events: 0,
            geminate_recomb_events: 0,
            bimolecular_recomb_events: 0,
            dynamic_coulomb: cfg.dynamic_coulomb,
            mu_tof_cm2_vs: 0.0,
            t_global_ns: 0.0,
            t_transit_ns: 0.0,
            coulomb_capture_radius_nm: r_coulomb_nm,
            mean_kappa2: exciton_res.mean_kappa2,
            tof_curve: Vec::new(),
        };
    }

    // Build Marcus hopping graphs under built-in field (+E_z for holes, -E_z for electrons).
    // Store `(to, dr, v_ij, base_dg, static_k)` so `--dynamic-coulomb` can recompute
    // exact Marcus rates with real-time screened Coulomb Delta U_Coul on every hop.
    let e_ev_nm = cfg.e_field_v_cm * 1.0e-7;
    type BipolarHopEdge = (usize, [f64; 3], f64, f64, f64);
    let build_rates = |net: &SpeciesNetwork,
                       site_e: &[f64],
                       lam: f64,
                       q_sign: f64|
     -> Vec<Vec<BipolarHopEdge>> {
        let m = net.centers.len();
        let mut adj = vec![Vec::new(); m];
        for i in 0..m {
            let mi = net.mol_indices[i];
            let tmpl_i = &ft.tmpl_names[ft.mol_tmpl_id[mi]];
            for e in &net.adj[i] {
                let mj = net.mol_indices[e.to];
                let tmpl_j = &ft.tmpl_names[ft.mol_tmpl_id[mj]];
                let key_a = format!("{mi}-{mj}");
                let key_b = format!("{mj}-{mi}");
                let _ = (tmpl_i, tmpl_j, key_a, key_b);
                let v_ij = pair_transfer_integral_ev(mi, mj, e, ft, cfg, ext_coupling);
                let de_dis = if cfg.use_disorder {
                    site_e[e.to] - site_e[i]
                } else {
                    0.0
                };
                let dg = de_dis - q_sign * e_ev_nm * e.dr[2];
                let k = marcus_rate_s_inv(v_ij, lam, dg, cfg.temp_k);
                if k > 0.0 || cfg.dynamic_coulomb {
                    adj[i].push((e.to, e.dr, v_ij, dg, k));
                }
            }
        }
        adj
    };
    let h_adj = build_rates(d_net, d_site_e, lam_h, 1.0);
    let e_adj = build_rates(a_net, a_site_e, lam_e, -1.0);
    let lz_collect = cell.diagonal[2].max(2.0);
    let use_img = cfg.electrode_images;
    let parry_lut = cfg.dynamic_coulomb.then(|| Parry2dLut::build(cell));
    let dyn_coul_u = |pos: [f64; 3],
                      q_self: f64,
                      self_is_hole: bool,
                      self_cid: usize,
                      h_sites: &[Option<usize>],
                      e_sites: &[Option<usize>]|
     -> f64 {
        let Some(lut) = parry_lut.as_ref() else {
            return 0.0;
        };
        let mut u = if use_img {
            planar_electrode_self_image_ev(pos[2], lz_collect, eps_r)
        } else {
            0.0
        };
        for (ocid, &hs) in h_sites.iter().enumerate() {
            if self_is_hole && ocid == self_cid {
                continue;
            }
            if let Some(os) = hs {
                let op = d_net.centers[os];
                u += lut.pair_potential_ev(pos, q_self, op, 1.0, eps_r, use_img);
            }
        }
        for (ocid, &es) in e_sites.iter().enumerate() {
            if !self_is_hole && ocid == self_cid {
                continue;
            }
            if let Some(os) = es {
                let op = a_net.centers[os];
                u += lut.pair_potential_ev(pos, q_self, op, -1.0, eps_r, use_img);
            }
        }
        u
    };

    // Build D->A interface recombination map:
    // - When `--bipolar-k-rec0` is explicitly supplied, honor the legacy override directly.
    // - Otherwise (default), compute first-principles Marcus-Levich-Jortner (MLJ) interfacial CT->S0 recombination
    //   modulated by contact-distance coupling decay `J_DA(d) = J_0 * exp(-beta_rec * max(d - 0.35, 0))`
    //   and non-Langevin reduction factor `langevin_zeta`.
    let zeta_red = cfg.langevin_zeta.clamp(1e-5, 1.0);
    let mut da_rec_adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); nd];
    for &(di, aj, d_min) in da_pairs {
        let k_rec = if let Some(k_rec_0) = cfg.bipolar_k_rec0 {
            zeta_red
                * k_rec_0.max(0.0)
                * (-d_min / 0.35).exp()
                * (r_coulomb_nm / 15.0).clamp(0.5, 2.0)
        } else {
            let j_da = cfg.bipolar_rec_j_ev.max(0.0)
                * (-0.5 * cfg.beta_nm_inv.max(1.0) * (d_min - 0.35).max(0.0)).exp();
            let k_mlj = marcus_levich_jortner_recomb_s_inv(
                j_da,
                cfg.bipolar_rec_lambda_ev.max(0.05),
                cfg.bipolar_rec_dg_ev,
                cfg.temp_k,
            );
            zeta_red * k_mlj
        };
        da_rec_adj[di].push((aj, k_rec));
    }

    // Unclamped active carrier pair count honoring user `cfg.kmc_carriers` up to interface capacity
    let n_pairs = (cfg.kmc_carriers / 2).max(4).min(da_pairs.len());
    let mut rng = SplitMix64(cfg.seed ^ seed_offset ^ 0xB190_1A4F);

    let mut occ_h: Vec<Option<usize>> = vec![None; nd];
    let mut occ_e: Vec<Option<usize>> = vec![None; na];
    let mut h_site: Vec<Option<usize>> = Vec::with_capacity(n_pairs);
    let mut e_site: Vec<Option<usize>> = Vec::with_capacity(n_pairs);
    let mut h_dz: Vec<f64> = Vec::with_capacity(n_pairs);
    let mut e_dz: Vec<f64> = Vec::with_capacity(n_pairs);

    // Seed initial dissociated electron-hole pairs at distinct D/A interface sites
    let stride = (da_pairs.len() / n_pairs).max(1);
    for p_idx in 0..da_pairs.len() {
        if h_site.len() >= n_pairs {
            break;
        }
        let (di, aj, _) = da_pairs[(p_idx * stride) % da_pairs.len()];
        if occ_h[di].is_none() && occ_e[aj].is_none() {
            let cid = h_site.len();
            occ_h[di] = Some(cid);
            occ_e[aj] = Some(cid);
            h_site.push(Some(di));
            e_site.push(Some(aj));
            h_dz.push(0.0);
            e_dz.push(0.0);
        }
    }

    let n_seeded = h_site.len();
    let total_carriers = 2 * n_seeded;
    let mut collected = 0usize;
    let mut recombined = 0usize;
    let mut interface_recomb_events = 0usize;
    let mut geminate_recomb_events = 0usize;
    let mut bimolecular_recomb_events = 0usize;
    let mut t_global_s = 0.0f64;
    let mut transit_times_ns: Vec<f64> = Vec::new();
    let mut total_q_dz_nm = 0.0f64;
    let mut active_time_sum_s = 0.0f64;
    // Event log for exact Ramo-Shockley ToF transient photocurrent I(t):
    // (t_ns, q_sign * dz_nm, collected_so_far, recombined_so_far)
    let mut tof_events: Vec<(f64, f64, usize, usize)> = Vec::new();
    let max_events = cfg.kmc_steps * n_seeded.max(1) * 4;
    let use_dyn_coul = cfg.dynamic_coulomb;

    let mut actions: Vec<BipolarKmcAction> = Vec::with_capacity(n_seeded.saturating_mul(16).max(32));
    let mut h_u0 = vec![0.0f64; n_seeded];
    let mut e_u0 = vec![0.0f64; n_seeded];

    for _ in 0..max_events {
        let mut k_sys = 0.0f64;
        let mut n_active_now = 0usize;
        actions.clear();
        // Precompute current Coulomb potential for each active carrier when --dynamic-coulomb is enabled
        if use_dyn_coul {
            for cid in 0..n_seeded {
                if let Some(s) = h_site[cid] {
                    h_u0[cid] = dyn_coul_u(d_net.centers[s], 1.0, true, cid, &h_site, &e_site);
                }
                if let Some(s) = e_site[cid] {
                    e_u0[cid] = dyn_coul_u(a_net.centers[s], -1.0, false, cid, &h_site, &e_site);
                }
            }
        }
        // Single-pass hole hops + bimolecular recombination (eliminates duplicate rate evaluation!)
        for (cid, &hs) in h_site.iter().enumerate() {
            if let Some(s) = hs {
                n_active_now += 1;
                for &(to, dr, v_ij, base_dg, k_stat) in &h_adj[s] {
                    if occ_h[to].is_none() {
                        let k = if use_dyn_coul {
                            let u1 = dyn_coul_u(d_net.centers[to], 1.0, true, cid, &h_site, &e_site);
                            marcus_rate_s_inv(v_ij, lam_h, base_dg + (u1 - h_u0[cid]), cfg.temp_k)
                        } else {
                            k_stat
                        };
                        if k > 0.0 {
                            k_sys += k;
                            actions.push(BipolarKmcAction::HoleHop {
                                cid,
                                from: s,
                                to,
                                dr,
                                cum_k: k_sys,
                            });
                        }
                    }
                }
                for &(aj, k_rec) in &da_rec_adj[s] {
                    if let Some(ecid) = occ_e[aj]
                        && k_rec > 0.0
                    {
                        k_sys += k_rec;
                        actions.push(BipolarKmcAction::InterfaceRecomb {
                            h_cid: cid,
                            h_site: s,
                            e_cid: ecid,
                            e_site: aj,
                            cum_k: k_sys,
                        });
                    }
                }
            }
        }
        // Single-pass electron hops
        for (cid, &es) in e_site.iter().enumerate() {
            if let Some(s) = es {
                n_active_now += 1;
                for &(to, dr, v_ij, base_dg, k_stat) in &e_adj[s] {
                    if occ_e[to].is_none() {
                        let k = if use_dyn_coul {
                            let u1 = dyn_coul_u(a_net.centers[to], -1.0, false, cid, &h_site, &e_site);
                            marcus_rate_s_inv(v_ij, lam_e, base_dg + (u1 - e_u0[cid]), cfg.temp_k)
                        } else {
                            k_stat
                        };
                        if k > 0.0 {
                            k_sys += k;
                            actions.push(BipolarKmcAction::ElecHop {
                                cid,
                                from: s,
                                to,
                                dr,
                                cum_k: k_sys,
                            });
                        }
                    }
                }
            }
        }
        if k_sys <= 0.0 || n_active_now == 0 || actions.is_empty() {
            break;
        }
        // Exact Gillespie physical waiting time dt = -ln(u1) / k_sys
        let u1 = rng.next_f64().max(1e-15);
        let dt_s = -u1.ln() / k_sys;
        t_global_s += dt_s;
        active_time_sum_s += (n_active_now as f64) * dt_s;
        let t_ns = t_global_s * 1.0e9;

        let u2 = rng.next_f64() * k_sys;
        let pick_idx = actions
            .partition_point(|a| a.cum_k() < u2)
            .min(actions.len() - 1);
        match actions[pick_idx] {
            BipolarKmcAction::HoleHop { cid, from, to, dr, .. } => {
                occ_h[from] = None;
                h_dz[cid] += dr[2];
                total_q_dz_nm += dr[2];
                if h_dz[cid].abs() >= lz_collect {
                    h_site[cid] = None;
                    collected += 1;
                    transit_times_ns.push(t_ns);
                } else {
                    occ_h[to] = Some(cid);
                    h_site[cid] = Some(to);
                }
                tof_events.push((t_ns, dr[2], collected, recombined));
            }
            BipolarKmcAction::InterfaceRecomb {
                h_cid,
                h_site: hs,
                e_cid,
                e_site: es,
                ..
            } => {
                occ_h[hs] = None;
                occ_e[es] = None;
                h_site[h_cid] = None;
                e_site[e_cid] = None;
                recombined += 2;
                interface_recomb_events += 1;
                if e_cid == h_cid {
                    geminate_recomb_events += 1;
                } else {
                    bimolecular_recomb_events += 1;
                }
                tof_events.push((t_ns, 0.0, collected, recombined));
            }
            BipolarKmcAction::ElecHop { cid, from, to, dr, .. } => {
                occ_e[from] = None;
                e_dz[cid] += dr[2];
                total_q_dz_nm -= dr[2];
                if e_dz[cid].abs() >= lz_collect {
                    e_site[cid] = None;
                    collected += 1;
                    transit_times_ns.push(t_ns);
                } else {
                    occ_e[to] = Some(cid);
                    e_site[cid] = Some(to);
                }
                // Electron charge q = -1 -> Ramo-Shockley contribution -dr[2]
                tof_events.push((t_ns, -dr[2], collected, recombined));
            }
        }
    }

    let t_global_ns = t_global_s * 1.0e9;
    let t_transit_ns = if !transit_times_ns.is_empty() {
        transit_times_ns.sort_by(|a, b| a.total_cmp(b));
        transit_times_ns[transit_times_ns.len() / 2]
    } else {
        t_global_ns
    };
    let mu_tof_cm2_vs = if active_time_sum_s > 0.0 && cfg.e_field_v_cm > 0.0 {
        ((total_q_dz_nm * 1.0e-7) / active_time_sum_s) / cfg.e_field_v_cm
    } else {
        0.0
    };

    // Exact carrier fate partitioning (no unresolved-carrier bias!)
    let (collected_frac, recombined_frac, trapped_unresolved_frac) = if total_carriers > 0 {
        let cf = (collected as f64) / (total_carriers as f64);
        let rf = (recombined as f64) / (total_carriers as f64);
        let tf = (total_carriers.saturating_sub(collected + recombined) as f64)
            / (total_carriers as f64);
        (cf, rf, tf)
    } else {
        (0.0, 0.0, 1.0)
    };
    let collection_eff = collected_frac;
    let recombination_eff = recombined_frac;
    // IQE_proxy = eta_CT_diss * collected_frac
    let iqe_proxy = (exciton_res.ct_dissociation_eff * collected_frac).clamp(0.0, 1.0);

    // Build 32-bin logarithmic Time-of-Flight (ToF) transient photocurrent curve I(t)
    let n_bins = 32usize;
    let mut tof_curve = Vec::with_capacity(n_bins);
    if !tof_events.is_empty() && t_global_ns > 0.0 && total_carriers > 0 {
        let t_min = tof_events
            .first()
            .map(|e| e.0)
            .unwrap_or(1e-6)
            .max(1e-6);
        let t_max = t_global_ns.max(t_min * 10.0);
        let log_min = t_min.ln();
        let log_max = t_max.ln();
        let mut bin_qdz = vec![0.0f64; n_bins];
        let mut bin_coll = vec![0usize; n_bins];
        let mut bin_rec = vec![0usize; n_bins];
        let mut last_c = 0usize;
        let mut last_r = 0usize;
        let mut ev_idx = 0usize;
        for b in 0..n_bins {
            let t_lo = (log_min + (log_max - log_min) * (b as f64) / (n_bins as f64)).exp();
            let t_hi = (log_min + (log_max - log_min) * ((b + 1) as f64) / (n_bins as f64)).exp();
            while ev_idx < tof_events.len() && (b + 1 == n_bins || tof_events[ev_idx].0 <= t_hi) {
                let (_, qdz, c_now, r_now) = tof_events[ev_idx];
                bin_qdz[b] += qdz;
                last_c = c_now;
                last_r = r_now;
                ev_idx += 1;
            }
            bin_coll[b] = last_c;
            bin_rec[b] = last_r;
            let dt_bin = (t_hi - t_lo).max(1e-12);
            let t_mid = (t_lo * t_hi).sqrt();
            let i_tof = bin_qdz[b] / ((total_carriers as f64) * lz_collect * dt_bin);
            let cf_b = (bin_coll[b] as f64) / (total_carriers as f64);
            let rf_b = (bin_rec[b] as f64) / (total_carriers as f64);
            let af_b = (1.0 - cf_b - rf_b).clamp(0.0, 1.0);
            tof_curve.push(TofBin {
                time_ns: t_mid,
                i_tof_ns_inv: i_tof,
                collected_frac: cf_b,
                recombined_frac: rf_b,
                active_frac: af_b,
            });
        }
    }

    BipolarDeviceFrameResult {
        iqe_proxy,
        delta_vnr_disorder_mv: delta_vnr_mv,
        delta_v_disorder_mv: delta_vnr_mv,
        mu_ratio_h_over_e: if mu_ratio.is_finite() { mu_ratio } else { 0.0 },
        mobility_balance: mob_bal,
        collection_eff,
        recombination_eff,
        collected_frac,
        recombined_frac,
        trapped_unresolved_frac,
        interface_recomb_events,
        geminate_recomb_events,
        bimolecular_recomb_events,
        dynamic_coulomb: cfg.dynamic_coulomb,
        mu_tof_cm2_vs,
        t_global_ns,
        t_transit_ns,
        coulomb_capture_radius_nm: r_coulomb_nm,
        mean_kappa2: exciton_res.mean_kappa2,
        tof_curve,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mlj_recombination_obeys_opv_energy_gap_law() {
        // Increasing CT energy |Delta G| in the Marcus inverted regime must suppress
        // non-radiative CT -> S0 recombination exponentially (OPV Energy-Gap Law).
        let k_low_gap = marcus_levich_jortner_recomb_s_inv(0.005, 0.30, -1.05, 300.0);
        let k_mid_gap = marcus_levich_jortner_recomb_s_inv(0.005, 0.30, -1.35, 300.0);
        let k_high_gap = marcus_levich_jortner_recomb_s_inv(0.005, 0.30, -1.65, 300.0);
        assert!(k_low_gap > k_mid_gap && k_mid_gap > k_high_gap && k_high_gap > 0.0);
        // Quadratic electronic coupling scaling k ~ J_DA^2
        let k_half_j = marcus_levich_jortner_recomb_s_inv(0.0025, 0.30, -1.35, 300.0);
        assert!((k_mid_gap / k_half_j - 4.0).abs() < 1e-9);
    }
}

