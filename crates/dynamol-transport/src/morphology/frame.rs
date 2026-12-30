//! Per-frame orchestration: species classification -> voxel purity -> pi-pi networks ->
//! percolation -> Thole site energies -> Marcus kMC -> exciton / bipolar device kMC ->
//! tight-binding snapshots for KPM-TLT.

use super::bipolar_kmc::run_bipolar_device_kmc;
use super::config::{ExternalCouplingTable, KmcMode, MorphologyConfig, SpeciesRole};
use super::exciton_kmc::run_exciton_kmc;
use super::marcus_kmc::run_marcus_kmc;
use super::network::{analyze_percolation, build_species_network, find_da_interface};
use super::purity::{classify_templates, compute_domain_purity};
use super::thole::compute_polarizable_site_energies;
use super::types::FrameMorphologyOut;
use crate::kpm_tlt::build_tb_snapshot;
use crate::topology::TransportTopology;
use dynamol_core::Cell;

#[allow(clippy::too_many_arguments)]
pub fn compute_frame_morphology(
    positions: &[[f64; 3]],
    cell: Cell,
    ft: &TransportTopology,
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

    let (hole_transport, elec_transport, exciton, bipolar, donor_tb, acceptor_tb) = if cfg.transport {
        let d_stats = compute_polarizable_site_energies(
            positions,
            cell,
            ft,
            &d_net,
            1.0,
            cfg,
            ext_coupling,
        );
        let a_stats = compute_polarizable_site_energies(
            positions,
            cell,
            ft,
            &a_net,
            -1.0,
            cfg,
            ext_coupling,
        );
        let lam_h = ext_coupling
            .and_then(|ex| ex.lambda_hole_ev)
            .unwrap_or(cfg.lambda_hole_ev);
        let lam_e = ext_coupling
            .and_then(|ex| ex.lambda_elec_ev)
            .unwrap_or(cfg.lambda_elec_ev);

        let h = run_marcus_kmc(
            &d_net,
            ft,
            &d_stats,
            lam_h,
            cfg,
            ext_coupling,
            (frame_idx as u64).wrapping_mul(17) + 1,
        );
        let e = run_marcus_kmc(
            &a_net,
            ft,
            &a_stats,
            lam_e,
            cfg,
            ext_coupling,
            (frame_idx as u64).wrapping_mul(31) + 7,
        );
        let need_ex = matches!(cfg.kmc_mode, KmcMode::Exciton | KmcMode::Bipolar | KmcMode::All);
        let (ex_opt, bip_opt) = if need_ex {
            let (is_iface, da_pairs) =
                find_da_interface(positions, cell, ft, &d_net, &a_net, cfg.perc_cutoff_nm);
            let ex = run_exciton_kmc(
                cell,
                &d_net,
                &a_net,
                &is_iface,
                &d_stats.site_energies_ev,
                &a_stats.site_energies_ev,
                h.mu_iso_cm2_vs + e.mu_iso_cm2_vs,
                cfg,
                (frame_idx as u64).wrapping_mul(53) + 13,
            );
            let bip = if matches!(cfg.kmc_mode, KmcMode::Bipolar | KmcMode::All) {
                Some(run_bipolar_device_kmc(
                    cell,
                    ft,
                    &d_net,
                    &a_net,
                    &da_pairs,
                    &d_stats.site_energies_ev,
                    &a_stats.site_energies_ev,
                    &h,
                    &e,
                    &ex,
                    lam_h,
                    lam_e,
                    cfg,
                    ext_coupling,
                    (frame_idx as u64).wrapping_mul(71) + 29,
                ))
            } else {
                None
            };
            (Some(ex), bip)
        } else {
            (None, None)
        };
        let (d_tb, a_tb) = if cfg.dynamic_disorder {
            let cell_vol = (cell.diagonal[0] * cell.diagonal[1] * cell.diagonal[2]).max(1.0);
            (
                Some(build_tb_snapshot(
                    step,
                    time_ps,
                    cell_vol,
                    &d_net,
                    ft,
                    &d_stats,
                    &h,
                    cfg,
                    ext_coupling,
                )),
                Some(build_tb_snapshot(
                    step,
                    time_ps,
                    cell_vol,
                    &a_net,
                    ft,
                    &a_stats,
                    &e,
                    cfg,
                    ext_coupling,
                )),
            )
        } else {
            (None, None)
        };
        (Some(h), Some(e), ex_opt, bip_opt, d_tb, a_tb)
    } else {
        (None, None, None, None, None, None)
    };

    FrameMorphologyOut {
        purity,
        donor_perc,
        acceptor_perc,
        hole_transport,
        elec_transport,
        exciton,
        bipolar,
        donor_tb,
        acceptor_tb,
    }
}
