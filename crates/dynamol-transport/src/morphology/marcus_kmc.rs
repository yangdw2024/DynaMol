//! Marcus hopping rates, pair transfer integrals (phase-aware FMO Slater-Koster or
//! empirical distance decay, with optional external coupling-table overrides), and
//! BKL kinetic Monte Carlo carrier transport (single-carrier Einstein / low-field Z
//! drift and synchronous multi-carrier Pauli-exclusion modes).

use super::config::{ExternalCouplingTable, KmcMode, MorphologyConfig};
use super::network::{HopEdge, SpeciesNetwork};
use super::thole::SiteEnergyStats;
use super::types::TransportSpeciesResult;
use super::util::{HBAR_EV_S, KB_EV_K, SplitMix64};
use crate::fmo_coupling::CouplingModel;
use crate::topology::TransportTopology;
use std::f64::consts::PI;

#[inline]
pub(super) fn marcus_rate_s_inv(v_ev: f64, lambda_ev: f64, dg_ev: f64, temp_k: f64) -> f64 {
    let kbt = (KB_EV_K * temp_k).max(1e-6);
    let lam = lambda_ev.max(1e-4);
    let pref = (2.0 * PI / HBAR_EV_S) * (v_ev * v_ev) / (4.0 * PI * lam * kbt).sqrt();
    let arg = -((lam + dg_ev) * (lam + dg_ev)) / (4.0 * lam * kbt);
    pref * arg.exp()
}

pub(crate) fn pair_transfer_integral_ev(
    gi: usize,
    gj: usize,
    e: &HopEdge,
    ft: &TransportTopology,
    cfg: &MorphologyConfig,
    ext_coupling: Option<&ExternalCouplingTable>,
) -> f64 {
    let tname_i = &ft.tmpl_names[ft.mol_tmpl_id[gi]];
    let v0_i = ext_coupling
        .and_then(|ex| ex.template_v0_ev.get(tname_i).copied())
        .unwrap_or(cfg.v0_ev);
    let tname_j = &ft.tmpl_names[ft.mol_tmpl_id[gj]];
    let v0_j = ext_coupling
        .and_then(|ex| ex.template_v0_ev.get(tname_j).copied())
        .unwrap_or(cfg.v0_ev);
    let sym_v0 = (v0_i * v0_j).sqrt();
    if let Some(val) = ext_coupling.and_then(|ex| {
        let k1 = format!("{gi}-{gj}");
        let k2 = format!("{gj}-{gi}");
        ex.pair_couplings_ev
            .get(&k1)
            .or_else(|| ex.pair_couplings_ev.get(&k2))
            .copied()
    }) {
        return val;
    }
    match cfg.coupling_model {
        CouplingModel::FmoSlaterKoster => {
            let fmo_scale = if cfg.donor_templates.contains(tname_i)
                && cfg.donor_templates.contains(tname_j)
            {
                cfg.fmo_scale_hole
            } else if cfg.acceptor_templates.contains(tname_i)
                && cfg.acceptor_templates.contains(tname_j)
            {
                cfg.fmo_scale_elec
            } else {
                (cfg.fmo_scale_hole * cfg.fmo_scale_elec).sqrt()
            };
            sym_v0 * fmo_scale * e.fmo_unit_overlap
        }
        CouplingModel::EmpiricalExponential => {
            sym_v0 * (-cfg.beta_nm_inv * e.d_nm).exp() * e.abs_dot.max(0.05)
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_marcus_kmc(
    net: &SpeciesNetwork,
    ft: &TransportTopology,
    site_stats: &SiteEnergyStats,
    lambda_ev: f64,
    cfg: &MorphologyConfig,
    ext_coupling: Option<&ExternalCouplingTable>,
    seed_offset: u64,
) -> TransportSpeciesResult {
    let site_energies_ev = &site_stats.site_energies_ev;
    let mean_site_e_ev = site_stats.mean_ev;
    let sigma_e_ev = site_stats.sigma_e_ev;
    let m = net.centers.len();
    let mode_str = cfg.kmc_mode.as_str().to_string();
    if m == 0 || net.n_undirected_edges == 0 {
        return TransportSpeciesResult {
            mean_k_s_inv: 0.0,
            max_k_s_inv: 0.0,
            active_frac: 0.0,
            sigma_e_ev,
            sigma_e_static_ev: site_stats.sigma_e_static_ev,
            sigma_e_pol_ev: site_stats.sigma_e_pol_ev,
            mean_p_pol_ev: site_stats.mean_p_pol_ev,
            polarizable: cfg.polarizable,
            mean_site_e_ev,
            mu_iso_cm2_vs: 0.0,
            mu_z_cm2_vs: 0.0,
            kmc_mode: mode_str,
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
        let ei = if cfg.use_disorder { site_energies_ev[i] } else { 0.0 };
        for e in &net.adj[i] {
            let gj = net.mol_indices[e.to];
            let v_ij = pair_transfer_integral_ev(gi, gj, e, ft, cfg, ext_coupling);
            let ej = if cfg.use_disorder { site_energies_ev[e.to] } else { 0.0 };
            let dg0 = ej - ei;
            let k0 = marcus_rate_s_inv(v_ij, lambda_ev, dg0, cfg.temp_k);
            let dg_e = dg0 - e_v_nm * e.dr[2];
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
            sigma_e_ev,
            sigma_e_static_ev: site_stats.sigma_e_static_ev,
            sigma_e_pol_ev: site_stats.sigma_e_pol_ev,
            mean_p_pol_ev: site_stats.mean_p_pol_ev,
            polarizable: cfg.polarizable,
            mean_site_e_ev,
            mu_iso_cm2_vs: 0.0,
            mu_z_cm2_vs: 0.0,
            kmc_mode: mode_str,
        };
    }

    let mut rng = SplitMix64(cfg.seed ^ seed_offset);
    let mut total_r2_nm2 = 0.0f64;
    let mut total_t0_s = 0.0f64;
    let mut total_dz_nm = 0.0f64;
    let mut total_te_s = 0.0f64;

    let use_multi = matches!(cfg.kmc_mode, KmcMode::Multi | KmcMode::Bipolar | KmcMode::All) && active_sites.len() >= 2;

    if use_multi {
        // Synchronous multi-carrier Pauli-exclusion BKL kMC (at most 1 carrier per site)
        let n_car = cfg
            .kmc_carriers
            .min((active_sites.len() / 2).max(1))
            .max(1);
        let run_multi_sim = |adj: &[Vec<(usize, [f64; 3], f64)>],
                             rng_in: &mut SplitMix64|
         -> (f64, f64, f64) {
            let mut occupied = vec![false; m];
            let mut pos_site = Vec::with_capacity(n_car);
            // Spread initial carriers deterministically across distinct active sites
            let step_idx = (active_sites.len() / n_car).max(1);
            let mut idx_cursor = 0usize;
            while pos_site.len() < n_car {
                let s = active_sites[idx_cursor % active_sites.len()];
                if !occupied[s] {
                    occupied[s] = true;
                    pos_site.push(s);
                }
                idx_cursor += step_idx;
                if idx_cursor > active_sites.len() * 4 {
                    break;
                }
            }
            let nc = pos_site.len();
            let mut disps = vec![[0.0f64; 3]; nc];
            let mut t_global = 0.0f64;
            let total_events = cfg.kmc_steps * nc;
            for _ in 0..total_events {
                let mut k_sys = 0.0f64;
                for &s in &pos_site {
                    for &(to, _, k) in &adj[s] {
                        if !occupied[to] {
                            k_sys += k;
                        }
                    }
                }
                if k_sys <= 0.0 {
                    break;
                }
                let u1 = rng_in.next_f64().max(1e-15);
                t_global += -u1.ln() / k_sys;
                let u2 = rng_in.next_f64() * k_sys;
                let mut acc = 0.0f64;
                let mut chosen_ev: Option<(usize, usize, usize, [f64; 3])> = None;
                let mut last_ev: Option<(usize, usize, usize, [f64; 3])> = None;
                'pick: for (c_idx, &s) in pos_site.iter().enumerate().take(nc) {
                    for &(to, dr, k) in &adj[s] {
                        if !occupied[to] {
                            last_ev = Some((c_idx, s, to, dr));
                            acc += k;
                            if acc >= u2 {
                                chosen_ev = last_ev;
                                break 'pick;
                            }
                        }
                    }
                }
                if let Some((c_idx, s, to, dr)) = chosen_ev.or(last_ev) {
                    occupied[s] = false;
                    occupied[to] = true;
                    pos_site[c_idx] = to;
                    disps[c_idx][0] += dr[0];
                    disps[c_idx][1] += dr[1];
                    disps[c_idx][2] += dr[2];
                } else {
                    break;
                }
            }
            let r2_sum: f64 = disps
                .iter()
                .map(|d| d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
                .sum();
            let dz_sum: f64 = disps.iter().map(|d| d[2]).sum();
            // Total carrier-time = nc * t_global
            (r2_sum, dz_sum, t_global * (nc as f64))
        };
        let (r2_0, _, t0) = run_multi_sim(&k0_adj, &mut rng);
        let (_, dz_e, te) = run_multi_sim(&ke_adj, &mut rng);
        total_r2_nm2 = r2_0;
        total_t0_s = t0;
        total_dz_nm = dz_e;
        total_te_s = te;
    } else {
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
                let Some(mut chosen) = k0_adj[cur].last() else {
                    break;
                };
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
                let Some(mut chosen) = ke_adj[cur_e].last() else {
                    break;
                };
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
        sigma_e_ev,
        sigma_e_static_ev: site_stats.sigma_e_static_ev,
        sigma_e_pol_ev: site_stats.sigma_e_pol_ev,
        mean_p_pol_ev: site_stats.mean_p_pol_ev,
        polarizable: cfg.polarizable,
        mean_site_e_ev,
        mu_iso_cm2_vs: mu_iso,
        mu_z_cm2_vs: mu_z,
        kmc_mode: mode_str,
    }
}
