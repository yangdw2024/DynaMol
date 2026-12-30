//! Singlet exciton long-range kappa^2 Forster diffusion plus donor/acceptor
//! interface charge-transfer dissociation kinetic Monte Carlo.

use super::config::MorphologyConfig;
use super::network::SpeciesNetwork;
use super::onsager_braun::onsager_braun_dissociation;
use super::types::ExcitonFrameResult;
use super::util::{KB_EV_K, SplitMix64};
use crate::topology::mic_cell;
use dynamol_core::Cell;

/// Transition-dipole orientation factor kappa^2 = (mu_i . mu_j - 3 (mu_i . r_hat)(mu_j . r_hat))^2.
#[inline]
pub(super) fn forster_kappa2(mu_i: [f64; 3], mu_j: [f64; 3], r_hat: [f64; 3]) -> f64 {
    let dot_ij = mu_i[0] * mu_j[0] + mu_i[1] * mu_j[1] + mu_i[2] * mu_j[2];
    let dot_ir = mu_i[0] * r_hat[0] + mu_i[1] * r_hat[1] + mu_i[2] * r_hat[2];
    let dot_jr = mu_j[0] * r_hat[0] + mu_j[1] * r_hat[1] + mu_j[2] * r_hat[2];
    let k = dot_ij - 3.0 * dot_ir * dot_jr;
    k * k
}

/// Singlet exciton long-range kappa^2 Förster diffusion (COM cutoff 2*R0) + D/A interface CT dissociation kMC.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_exciton_kmc(
    cell: Cell,
    d_net: &SpeciesNetwork,
    a_net: &SpeciesNetwork,
    is_iface: &[bool],
    d_site_e: &[f64],
    a_site_e: &[f64],
    sum_mu_cm2_vs: f64,
    cfg: &MorphologyConfig,
    seed_offset: u64,
) -> ExcitonFrameResult {
    let nd = d_net.centers.len();
    let na = a_net.centers.len();
    let n_tot = nd + na;
    let k_rec_base = 2.0e9;
    let (ob_eta, ob_kdiss, ob_b, ob_eb, ob_rc) = onsager_braun_dissociation(
        cfg.temp_k,
        cfg.e_field_v_cm,
        cfg.eps_r,
        cfg.ct_sep_nm,
        sum_mu_cm2_vs,
        k_rec_base,
    );
    if n_tot == 0 {
        return ExcitonFrameResult {
            diffusion_length_nm: 0.0,
            quenching_eff: 0.0,
            ct_dissociation_eff: 0.0,
            onsager_braun_eta_diss: ob_eta,
            onsager_braun_k_diss_s_inv: ob_kdiss,
            onsager_braun_b_param: ob_b,
            onsager_braun_eb_ev: ob_eb,
            onsager_braun_rc_nm: ob_rc,
            mean_lifetime_ps: 0.0,
            da_interface_sites: 0,
            mean_kappa2: 0.0,
            mean_fret_neighbors: 0.0,
        };
    }

    let da_interface_sites = is_iface.iter().filter(|&&b| b).count();
    let tau_s = (cfg.exciton_tau_ps.max(1.0)) * 1.0e-12;
    let k_decay = 1.0 / tau_s;
    let r0 = cfg.forster_r0_nm.max(0.5);
    let r0_6 = r0.powi(6);
    let fret_rc = 2.0 * r0;
    let fret_rc2 = fret_rc * fret_rc;
    let kbt_ev = (KB_EV_K * cfg.temp_k).max(1e-6);
    // Ultrafast D/A interface charge transfer rate (~1 ps^-1 = 1e12 s^-1)
    let k_ct = 1.0e12;

    // Build long-range multi-image periodic COM Förster neighbor list up to 2*R0
    // Eliminates periodic boundary undercounting when 2*R0 > 0.5 * L_min.
    // k_FRET = (1/tau) * (3/2) * kappa^2 * (R0 / r)^6 * exp(-max(0, dE) / kBT)
    let nx_img = if cell.diagonal[0] > 1e-3 {
        ((fret_rc / cell.diagonal[0]).ceil() as i32).clamp(0, 3)
    } else {
        0
    };
    let ny_img = if cell.diagonal[1] > 1e-3 {
        ((fret_rc / cell.diagonal[1]).ceil() as i32).clamp(0, 3)
    } else {
        0
    };
    let nz_img = if cell.diagonal[2] > 1e-3 {
        ((fret_rc / cell.diagonal[2]).ceil() as i32).clamp(0, 3)
    } else {
        0
    };
    let mut shifts: Vec<(i32, i32, i32, [f64; 3])> = Vec::new();
    for ix in -nx_img..=nx_img {
        for iy in -ny_img..=ny_img {
            for iz in -nz_img..=nz_img {
                let sh = cell.cartesian([ix as f64, iy as f64, iz as f64]);
                shifts.push((ix, iy, iz, sh));
            }
        }
    }

    let mut fret_adj: Vec<Vec<(usize, [f64; 3], f64)>> = vec![Vec::new(); n_tot];
    let mut kappa2_sum = 0.0f64;
    let mut kappa2_cnt = 0usize;
    let mut build_fret = |net: &SpeciesNetwork,
                          site_e: &[f64],
                          offset: usize,
                          out: &mut [Vec<(usize, [f64; 3], f64)>]| {
        let m = net.centers.len();
        for i in 0..m {
            let ei = if cfg.use_disorder { 0.15 * site_e[i] } else { 0.0 };
            for j in i..m {
                let dr0 = if i == j {
                    [0.0, 0.0, 0.0]
                } else {
                    mic_cell(
                        cell,
                        [
                            net.centers[j][0] - net.centers[i][0],
                            net.centers[j][1] - net.centers[i][1],
                            net.centers[j][2] - net.centers[i][2],
                        ],
                    )
                };
                let ej = if cfg.use_disorder { 0.15 * site_e[j] } else { 0.0 };
                let boltz_ij = (-(ej - ei).max(0.0) / kbt_ev).exp();
                let boltz_ji = (-(ei - ej).max(0.0) / kbt_ev).exp();
                for &(ix, iy, iz, sh) in &shifts {
                    if i == j {
                        // Only half-space of non-zero self-images so +sh and -sh are added once
                        let pos_half = ix > 0 || (ix == 0 && iy > 0) || (ix == 0 && iy == 0 && iz > 0);
                        if !pos_half {
                            continue;
                        }
                    }
                    let dr = [dr0[0] + sh[0], dr0[1] + sh[1], dr0[2] + sh[2]];
                    let r2 = dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2];
                    if r2 > fret_rc2 || r2 <= 1e-12 {
                        continue;
                    }
                    let r_raw = r2.sqrt();
                    let r_hat = [dr[0] / r_raw, dr[1] / r_raw, dr[2] / r_raw];
                    let k2 = forster_kappa2(net.dipoles[i], net.dipoles[j], r_hat);
                    kappa2_sum += k2;
                    kappa2_cnt += 1;
                    let r_eff = r_raw.max(0.35);
                    let base_rate = k_decay * 1.5 * k2 * (r0_6 / r_eff.powi(6));
                    if base_rate <= 0.0 {
                        continue;
                    }
                    let k_ij = base_rate * boltz_ij;
                    let k_ji = base_rate * boltz_ji;
                    if k_ij > 0.0 {
                        out[offset + i].push((offset + j, dr, k_ij));
                    }
                    if k_ji > 0.0 {
                        out[offset + j].push((offset + i, [-dr[0], -dr[1], -dr[2]], k_ji));
                    }
                }
            }
        }
    };
    build_fret(d_net, d_site_e, 0, &mut fret_adj);
    build_fret(a_net, a_site_e, nd, &mut fret_adj);

    let mean_kappa2 = if kappa2_cnt > 0 {
        kappa2_sum / (kappa2_cnt as f64)
    } else {
        2.0 / 3.0
    };
    let mean_fret_neighbors =
        fret_adj.iter().map(|v| v.len() as f64).sum::<f64>() / (n_tot as f64);

    let n_ex = cfg.kmc_carriers.max(64) * 2;
    let mut rng = SplitMix64(cfg.seed ^ seed_offset ^ 0xE7C1_7041);
    let mut quenched = 0usize;
    let mut dissociated = 0usize;
    let mut r2_sum_nm2 = 0.0f64;
    let mut life_sum_ps = 0.0f64;

    for ex_i in 0..n_ex {
        let mut cur = ex_i % n_tot;
        let mut disp = [0.0f64; 3];
        let mut t_s = 0.0f64;
        for _ in 0..(cfg.kmc_steps * 20) {
            let mut k_hop_sum = 0.0f64;
            for &(_, _, k) in &fret_adj[cur] {
                k_hop_sum += k;
            }
            let k_if = if is_iface[cur] { k_ct } else { 0.0 };
            let k_tot = k_hop_sum + k_decay + k_if;
            let u1 = rng.next_f64().max(1e-15);
            t_s += -u1.ln() / k_tot;
            let u2 = rng.next_f64() * k_tot;
            if u2 < k_decay {
                break;
            } else if u2 < k_decay + k_if {
                quenched += 1;
                // Onsager-Braun CT dissociation probability modulated by local pi-pi delocalization
                let deg = if cur < nd {
                    (d_net.adj[cur].len() as f64).max(1.0)
                } else {
                    (a_net.adj[cur - nd].len() as f64).max(1.0)
                };
                let k_diss_loc = ob_kdiss * (1.0 + 0.15 * (deg - 1.0));
                let p_diss = k_diss_loc / (k_diss_loc + k_rec_base);
                if rng.next_f64() < p_diss {
                    dissociated += 1;
                }
                break;
            } else {
                let mut acc = k_decay + k_if;
                let Some(mut chosen) = fret_adj[cur].last() else {
                    break;
                };
                for item in &fret_adj[cur] {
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
        }
        r2_sum_nm2 += disp[0] * disp[0] + disp[1] * disp[1] + disp[2] * disp[2];
        life_sum_ps += t_s * 1.0e12;
    }

    ExcitonFrameResult {
        diffusion_length_nm: (r2_sum_nm2 / (n_ex as f64)).sqrt(),
        quenching_eff: (quenched as f64) / (n_ex as f64),
        ct_dissociation_eff: (dissociated as f64) / (n_ex as f64),
        onsager_braun_eta_diss: ob_eta,
        onsager_braun_k_diss_s_inv: ob_kdiss,
        onsager_braun_b_param: ob_b,
        onsager_braun_eb_ev: ob_eb,
        onsager_braun_rc_nm: ob_rc,
        mean_lifetime_ps: life_sum_ps / (n_ex as f64),
        da_interface_sites,
        mean_kappa2,
        mean_fret_neighbors,
    }
}
