//! Multi-frame JSON/CSV reporting: domain purity, percolation, energetic disorder,
//! Marcus kMC transport, exciton dynamics, bipolar device proxy, KPM-TLT dynamic
//! disorder spectra, and the end-to-end OPV device-efficiency closed loop.

use super::config::MorphologyConfig;
use super::onsager_braun::onsager_braun_dissociation;
use super::types::{FrameMorphologyOut, TightBindingFrameSnapshot};
use crate::kpm_tlt::{analyze_dynamic_disorder_species_ex, dynamic_disorder_species_json};
use serde_json::json;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

#[allow(dead_code)]
pub fn summarize_and_write_morphology(
    frames: &[FrameMorphologyOut],
    csv_dir: Option<&Path>,
) -> Result<serde_json::Value, String> {
    summarize_and_write_morphology_with_config(frames, csv_dir, None)
}

pub fn summarize_and_write_morphology_with_config(
    frames: &[FrameMorphologyOut],
    csv_dir: Option<&Path>,
    cfg_opt: Option<&MorphologyConfig>,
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
        "coupling_model": cfg_opt.map_or("fmo_slater_koster", |c| c.coupling_model.as_str()),
        "electrode_images": cfg_opt.is_none_or(|c| c.electrode_images),
        "mode_specific_tlt": cfg_opt.is_none_or(|c| c.mode_specific_tlt),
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
        let h_sig = frames.iter().filter_map(|f| f.hole_transport.as_ref()).map(|t| t.sigma_e_ev).sum::<f64>() / nf;
        let h_sig_stat = frames.iter().filter_map(|f| f.hole_transport.as_ref()).map(|t| t.sigma_e_static_ev).sum::<f64>() / nf;
        let h_sig_pol = frames.iter().filter_map(|f| f.hole_transport.as_ref()).map(|t| t.sigma_e_pol_ev).sum::<f64>() / nf;
        let h_p_plus = frames.iter().filter_map(|f| f.hole_transport.as_ref()).map(|t| t.mean_p_pol_ev).sum::<f64>() / nf;
        let e_k = frames.iter().filter_map(|f| f.elec_transport.as_ref()).map(|t| t.mean_k_s_inv).sum::<f64>() / nf;
        let e_mu_iso = frames.iter().filter_map(|f| f.elec_transport.as_ref()).map(|t| t.mu_iso_cm2_vs).sum::<f64>() / nf;
        let e_mu_z = frames.iter().filter_map(|f| f.elec_transport.as_ref()).map(|t| t.mu_z_cm2_vs).sum::<f64>() / nf;
        let e_sig = frames.iter().filter_map(|f| f.elec_transport.as_ref()).map(|t| t.sigma_e_ev).sum::<f64>() / nf;
        let e_sig_stat = frames.iter().filter_map(|f| f.elec_transport.as_ref()).map(|t| t.sigma_e_static_ev).sum::<f64>() / nf;
        let e_sig_pol = frames.iter().filter_map(|f| f.elec_transport.as_ref()).map(|t| t.sigma_e_pol_ev).sum::<f64>() / nf;
        let e_p_minus = frames.iter().filter_map(|f| f.elec_transport.as_ref()).map(|t| t.mean_p_pol_ev).sum::<f64>() / nf;
        let is_pol = frames[0].hole_transport.as_ref().is_some_and(|t| t.polarizable);
        let mode_str = frames[0]
            .hole_transport
            .as_ref()
            .map(|t| t.kmc_mode.clone())
            .unwrap_or_else(|| "single".to_string());
        summary["energetic_disorder"] = json!({
            "polarizable": is_pol,
            "sigma_e_donor_ev": h_sig,
            "sigma_e_acceptor_ev": e_sig,
            "sigma_e_static_ev": 0.5 * (h_sig_stat + e_sig_stat),
            "sigma_e_pol_ev": 0.5 * (h_sig_pol + e_sig_pol),
            "donor_sigma_e_static_ev": h_sig_stat,
            "donor_sigma_e_pol_ev": h_sig_pol,
            "acceptor_sigma_e_static_ev": e_sig_stat,
            "acceptor_sigma_e_pol_ev": e_sig_pol,
            "mean_p_plus_ev": h_p_plus,
            "mean_p_minus_ev": e_p_minus,
        });
        summary["marcus_kmc_transport"] = json!({
            "kmc_mode": mode_str,
            "polarizable": is_pol,
            "hole_sigma_e_ev": h_sig,
            "elec_sigma_e_ev": e_sig,
            "hole_sigma_e_static_ev": h_sig_stat,
            "hole_sigma_e_pol_ev": h_sig_pol,
            "elec_sigma_e_static_ev": e_sig_stat,
            "elec_sigma_e_pol_ev": e_sig_pol,
            "mean_p_plus_ev": h_p_plus,
            "mean_p_minus_ev": e_p_minus,
            "hole_mean_k_s_inv": h_k,
            "hole_mu_iso_cm2_vs": h_mu_iso,
            "hole_mu_z_cm2_vs": h_mu_z,
            "elec_mean_k_s_inv": e_k,
            "elec_mu_iso_cm2_vs": e_mu_iso,
            "elec_mu_z_cm2_vs": e_mu_z,
        });
    }
    if frames[0].exciton.is_some() {
        let ld = frames.iter().filter_map(|f| f.exciton.as_ref()).map(|x| x.diffusion_length_nm).sum::<f64>() / nf;
        let eta_q = frames.iter().filter_map(|f| f.exciton.as_ref()).map(|x| x.quenching_eff).sum::<f64>() / nf;
        let eta_d = frames.iter().filter_map(|f| f.exciton.as_ref()).map(|x| x.ct_dissociation_eff).sum::<f64>() / nf;
        let ob_eta = frames.iter().filter_map(|f| f.exciton.as_ref()).map(|x| x.onsager_braun_eta_diss).sum::<f64>() / nf;
        let ob_kd = frames.iter().filter_map(|f| f.exciton.as_ref()).map(|x| x.onsager_braun_k_diss_s_inv).sum::<f64>() / nf;
        let ob_b = frames.iter().filter_map(|f| f.exciton.as_ref()).map(|x| x.onsager_braun_b_param).sum::<f64>() / nf;
        let ob_eb = frames.iter().filter_map(|f| f.exciton.as_ref()).map(|x| x.onsager_braun_eb_ev).sum::<f64>() / nf;
        let ob_rc = frames.iter().filter_map(|f| f.exciton.as_ref()).map(|x| x.onsager_braun_rc_nm).sum::<f64>() / nf;
        let tau_ps = frames.iter().filter_map(|f| f.exciton.as_ref()).map(|x| x.mean_lifetime_ps).sum::<f64>() / nf;
        let iface = frames.iter().filter_map(|f| f.exciton.as_ref()).map(|x| x.da_interface_sites as f64).sum::<f64>() / nf;
        let mk2 = frames.iter().filter_map(|f| f.exciton.as_ref()).map(|x| x.mean_kappa2).sum::<f64>() / nf;
        let mfn = frames.iter().filter_map(|f| f.exciton.as_ref()).map(|x| x.mean_fret_neighbors).sum::<f64>() / nf;
        summary["exciton_dynamics"] = json!({
            "diffusion_length_nm": ld,
            "quenching_eff": eta_q,
            "ct_dissociation_eff": eta_d,
            "onsager_braun_eta_diss": ob_eta,
            "onsager_braun_k_diss_s_inv": ob_kd,
            "onsager_braun_b_param": ob_b,
            "onsager_braun_eb_ev": ob_eb,
            "onsager_braun_rc_nm": ob_rc,
            "mean_lifetime_ps": tau_ps,
            "mean_da_interface_sites": iface,
            "mean_kappa2": mk2,
            "mean_fret_neighbors": mfn,
        });
    }
    if frames[0].bipolar.is_some() {
        let iqe = frames.iter().filter_map(|f| f.bipolar.as_ref()).map(|b| b.iqe_proxy).sum::<f64>() / nf;
        let dvnr = frames.iter().filter_map(|f| f.bipolar.as_ref()).map(|b| b.delta_v_disorder_mv).sum::<f64>() / nf;
        let mur = frames.iter().filter_map(|f| f.bipolar.as_ref()).map(|b| b.mu_ratio_h_over_e).sum::<f64>() / nf;
        let mbal = frames.iter().filter_map(|f| f.bipolar.as_ref()).map(|b| b.mobility_balance).sum::<f64>() / nf;
        let coll = frames.iter().filter_map(|f| f.bipolar.as_ref()).map(|b| b.collected_frac).sum::<f64>() / nf;
        let rec = frames.iter().filter_map(|f| f.bipolar.as_ref()).map(|b| b.recombined_frac).sum::<f64>() / nf;
        let trapped = frames.iter().filter_map(|f| f.bipolar.as_ref()).map(|b| b.trapped_unresolved_frac).sum::<f64>() / nf;
        let irec = frames.iter().filter_map(|f| f.bipolar.as_ref()).map(|b| b.interface_recomb_events as f64).sum::<f64>() / nf;
        let grec = frames.iter().filter_map(|f| f.bipolar.as_ref()).map(|b| b.geminate_recomb_events as f64).sum::<f64>() / nf;
        let brec = frames.iter().filter_map(|f| f.bipolar.as_ref()).map(|b| b.bimolecular_recomb_events as f64).sum::<f64>() / nf;
        let mu_tof = frames.iter().filter_map(|f| f.bipolar.as_ref()).map(|b| b.mu_tof_cm2_vs).sum::<f64>() / nf;
        let dyn_coul = frames[0].bipolar.as_ref().is_some_and(|b| b.dynamic_coulomb);
        let t_glob = frames.iter().filter_map(|f| f.bipolar.as_ref()).map(|b| b.t_global_ns).sum::<f64>() / nf;
        let t_tran = frames.iter().filter_map(|f| f.bipolar.as_ref()).map(|b| b.t_transit_ns).sum::<f64>() / nf;
        let rc_nm = frames.iter().filter_map(|f| f.bipolar.as_ref()).map(|b| b.coulomb_capture_radius_nm).sum::<f64>() / nf;
        let mk2 = frames.iter().filter_map(|f| f.bipolar.as_ref()).map(|b| b.mean_kappa2).sum::<f64>() / nf;
        summary["bipolar_device_proxy"] = json!({
            "dynamic_coulomb": dyn_coul,
            "iqe_proxy": iqe,
            "delta_vnr_disorder_mv": dvnr,
            "delta_v_disorder_mv": dvnr,
            "mu_ratio_h_over_e": mur,
            "mobility_balance": mbal,
            "mu_tof_cm2_vs": mu_tof,
            "collection_eff": coll,
            "recombination_eff": rec,
            "collected_frac": coll,
            "recombined_frac": rec,
            "trapped_unresolved_frac": trapped,
            "interface_recomb_events": irec,
            "geminate_recomb_events": grec,
            "bimolecular_recomb_events": brec,
            "t_global_ns": t_glob,
            "t_transit_ns": t_tran,
            "coulomb_capture_radius_nm": rc_nm,
            "mean_kappa2": mk2,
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
            writeln!(w, "step,time_ps,carrier,kmc_mode,sigma_e_ev,mean_k_s_inv,max_k_s_inv,active_frac,mu_iso_cm2_vs,mu_z_cm2_vs").map_err(|e| e.to_string())?;
            for f in frames {
                let p = &f.purity;
                if let Some(ref h) = f.hole_transport {
                    writeln!(w, "{},{:.6},hole,{},{:.6},{:.6e},{:.6e},{:.6},{:.6e},{:.6e}", p.step, p.time_ps, h.kmc_mode, h.sigma_e_ev, h.mean_k_s_inv, h.max_k_s_inv, h.active_frac, h.mu_iso_cm2_vs, h.mu_z_cm2_vs).map_err(|e| e.to_string())?;
                }
                if let Some(ref e) = f.elec_transport {
                    writeln!(w, "{},{:.6},electron,{},{:.6},{:.6e},{:.6e},{:.6},{:.6e},{:.6e}", p.step, p.time_ps, e.kmc_mode, e.sigma_e_ev, e.mean_k_s_inv, e.max_k_s_inv, e.active_frac, e.mu_iso_cm2_vs, e.mu_z_cm2_vs).map_err(|e| e.to_string())?;
                }
            }
            w.flush().map_err(|e| e.to_string())?;
        }
        if frames[0].exciton.is_some() {
            let mut w = BufWriter::new(File::create(dir.join("exciton_dynamics.csv")).map_err(|e| e.to_string())?);
            writeln!(w, "step,time_ps,diffusion_length_nm,quenching_eff,ct_dissociation_eff,onsager_braun_eta_diss,onsager_braun_k_diss_s_inv,onsager_braun_eb_ev,onsager_braun_b_param,mean_lifetime_ps,da_interface_sites,mean_kappa2,mean_fret_neighbors").map_err(|e| e.to_string())?;
            for f in frames {
                let p = &f.purity;
                if let Some(ref ex) = f.exciton {
                    writeln!(w, "{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6e},{:.6},{:.6},{:.6},{},{:.6},{:.4}", p.step, p.time_ps, ex.diffusion_length_nm, ex.quenching_eff, ex.ct_dissociation_eff, ex.onsager_braun_eta_diss, ex.onsager_braun_k_diss_s_inv, ex.onsager_braun_eb_ev, ex.onsager_braun_b_param, ex.mean_lifetime_ps, ex.da_interface_sites, ex.mean_kappa2, ex.mean_fret_neighbors).map_err(|e| e.to_string())?;
                }
            }
            w.flush().map_err(|e| e.to_string())?;
        }
        if frames[0].bipolar.is_some() {
            let mut w = BufWriter::new(File::create(dir.join("bipolar_device.csv")).map_err(|e| e.to_string())?);
            writeln!(w, "step,time_ps,iqe_proxy,delta_v_disorder_mv,mu_ratio_h_over_e,mobility_balance,collected_frac,recombined_frac,trapped_unresolved_frac,interface_recomb_events,t_global_ns,t_transit_ns,coulomb_capture_radius_nm,mean_kappa2").map_err(|e| e.to_string())?;
            for f in frames {
                let p = &f.purity;
                if let Some(ref b) = f.bipolar {
                    writeln!(w, "{},{:.6},{:.6},{:.4},{:.6e},{:.6},{:.6},{:.6},{:.6},{},{:.6e},{:.6e},{:.4},{:.6}", p.step, p.time_ps, b.iqe_proxy, b.delta_v_disorder_mv, b.mu_ratio_h_over_e, b.mobility_balance, b.collected_frac, b.recombined_frac, b.trapped_unresolved_frac, b.interface_recomb_events, b.t_global_ns, b.t_transit_ns, b.coulomb_capture_radius_nm, b.mean_kappa2).map_err(|e| e.to_string())?;
                }
            }
            w.flush().map_err(|e| e.to_string())?;

            // Export Time-of-Flight (ToF) transient photocurrent curve I(t)
            let mut w_tof = BufWriter::new(File::create(dir.join("bipolar_tof.csv")).map_err(|e| e.to_string())?);
            writeln!(w_tof, "frame,step,time_ns,i_tof_ns_inv,collected_frac,recombined_frac,active_frac").map_err(|e| e.to_string())?;
            for (fi, f) in frames.iter().enumerate() {
                if let Some(ref b) = f.bipolar {
                    for bin in &b.tof_curve {
                        writeln!(w_tof, "{},{},{:.6e},{:.6e},{:.6},{:.6},{:.6}", fi, f.purity.step, bin.time_ns, bin.i_tof_ns_inv, bin.collected_frac, bin.recombined_frac, bin.active_frac).map_err(|e| e.to_string())?;
                    }
                }
            }
            w_tof.flush().map_err(|e| e.to_string())?;
        }
    }

    if frames[0].donor_tb.is_some() && frames[0].acceptor_tb.is_some() {
        let default_cfg = MorphologyConfig::default();
        let mcfg = cfg_opt.unwrap_or(&default_cfg);
        let d_snaps: Vec<TightBindingFrameSnapshot> =
            frames.iter().filter_map(|f| f.donor_tb.clone()).collect();
        let a_snaps: Vec<TightBindingFrameSnapshot> =
            frames.iter().filter_map(|f| f.acceptor_tb.clone()).collect();
        let dd_hole = analyze_dynamic_disorder_species_ex("hole", &d_snaps, mcfg);
        let dd_elec = analyze_dynamic_disorder_species_ex("electron", &a_snaps, mcfg);
        summary["dynamic_disorder_tlt"] = json!({
            "hole": dynamic_disorder_species_json(&dd_hole),
            "electron": dynamic_disorder_species_json(&dd_elec),
            "hole_sigma_j_ev": dd_hole.sigma_j_ev,
            "elec_sigma_j_ev": dd_elec.sigma_j_ev,
            "hole_g_peierls": dd_hole.g_peierls,
            "elec_g_peierls": dd_elec.g_peierls,
            "hole_tau_vib_ps": dd_hole.tau_vib_ps,
            "elec_tau_vib_ps": dd_elec.tau_vib_ps,
            "hole_l_loc_nm": dd_hole.mean_l_loc_nm,
            "elec_l_loc_nm": dd_elec.mean_l_loc_nm,
            "hole_mu_tlt_iso_cm2_vs": dd_hole.mean_mu_tlt_iso_cm2_vs,
            "elec_mu_tlt_iso_cm2_vs": dd_elec.mean_mu_tlt_iso_cm2_vs,
            "hole_mu_tlt_z_cm2_vs": dd_hole.mean_mu_tlt_z_cm2_vs,
            "elec_mu_tlt_z_cm2_vs": dd_elec.mean_mu_tlt_z_cm2_vs,
            "hole_tlt_over_marcus_ratio": dd_hole.tlt_over_marcus_ratio,
            "elec_tlt_over_marcus_ratio": dd_elec.tlt_over_marcus_ratio,
        });

        if let Some(dir) = csv_dir {
            fs::create_dir_all(dir).map_err(|e| e.to_string())?;
            let mut w = BufWriter::new(
                File::create(dir.join("dynamic_disorder.csv")).map_err(|e| e.to_string())?,
            );
            writeln!(
                w,
                "step,time_ps,carrier,sigma_j_ev,mean_abs_j_ev,g_peierls,sigma_e_dyn_ev,peierls_reorg_ev,tau_vib_ps,l_loc_nm,l_loc_z_nm,mu_tlt_iso_cm2_vs,mu_tlt_z_cm2_vs,mu_marcus_iso_cm2_vs,mu_marcus_z_cm2_vs,tlt_over_marcus_ratio,ipr_avg"
            )
            .map_err(|e| e.to_string())?;
            for (species_dd, frame_list) in [(&dd_hole, &dd_hole.frames), (&dd_elec, &dd_elec.frames)] {
                for r in frame_list {
                    writeln!(
                        w,
                        "{},{:.6},{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6e},{:.6e},{:.6e},{:.6e},{:.6},{:.4}",
                        r.step,
                        r.time_ps,
                        r.carrier,
                        species_dd.sigma_j_ev,
                        r.mean_abs_j_ev,
                        species_dd.g_peierls,
                        species_dd.sigma_e_dyn_ev,
                        species_dd.peierls_reorg_ev,
                        species_dd.tau_vib_ps,
                        r.l_loc_nm,
                        r.l_loc_z_nm,
                        r.mu_tlt_iso_cm2_vs,
                        r.mu_tlt_z_cm2_vs,
                        r.mu_marcus_iso_cm2_vs,
                        r.mu_marcus_z_cm2_vs,
                        r.tlt_over_marcus_ratio,
                        r.ipr_avg
                    )
                    .map_err(|e| e.to_string())?;
                }
            }
            w.flush().map_err(|e| e.to_string())?;
            if (!dd_hole.vib_omega_rad_ps.is_empty() || !dd_elec.vib_omega_rad_ps.is_empty())
                && (mcfg.vib_spectrum || dd_hole.acf_dt_ps < 0.05)
            {
                let mut w_vib = BufWriter::new(
                    File::create(dir.join("peierls_spectrum.csv")).map_err(|e| e.to_string())?,
                );
                writeln!(
                    w_vib,
                    "carrier,omega_rad_ps,wavenumber_cm_inv,s_j_ev2_ps,j_peierls_ev"
                )
                .map_err(|e| e.to_string())?;
                for sp in [&dd_hole, &dd_elec] {
                    for idx in 0..sp.vib_omega_rad_ps.len() {
                        writeln!(
                            w_vib,
                            "{},{:.6},{:.4},{:.6e},{:.6e}",
                            sp.carrier,
                            sp.vib_omega_rad_ps[idx],
                            sp.vib_wavenumber_cm_inv[idx],
                            sp.vib_s_j_ev2_ps[idx],
                            sp.vib_j_peierls_ev[idx]
                        )
                        .map_err(|e| e.to_string())?;
                    }
                }
                w_vib.flush().map_err(|e| e.to_string())?;
            }
            if !dd_hole.optical_conductivity.is_empty() || !dd_elec.optical_conductivity.is_empty() {
                let mut w_cond = BufWriter::new(
                    File::create(dir.join("peierls_conductivity.csv")).map_err(|e| e.to_string())?,
                );
                writeln!(
                    w_cond,
                    "carrier,hbar_omega_ev,omega_rad_ps,wavenumber_cm_inv,mu1_iso_cm2_vs,mu1_z_cm2_vs,sigma1_iso_s_cm,sigma1_z_s_cm"
                )
                .map_err(|e| e.to_string())?;
                for sp in [&dd_hole, &dd_elec] {
                    for pt in &sp.optical_conductivity {
                        writeln!(
                            w_cond,
                            "{},{:.6},{:.6},{:.4},{:.6e},{:.6e},{:.6e},{:.6e}",
                            sp.carrier,
                            pt.hbar_omega_ev,
                            pt.omega_rad_ps,
                            pt.wavenumber_cm_inv,
                            pt.mu1_iso_cm2_vs,
                            pt.mu1_z_cm2_vs,
                            pt.sigma1_iso_s_cm,
                            pt.sigma1_z_s_cm
                        )
                        .map_err(|e| e.to_string())?;
                    }
                }
                w_cond.flush().map_err(|e| e.to_string())?;
            }
            if !dd_hole.tlt_temperature_scan.is_empty() || !dd_elec.tlt_temperature_scan.is_empty() {
                let mut w_t = BufWriter::new(
                    File::create(dir.join("tlt_temperature_dependence.csv")).map_err(|e| e.to_string())?,
                );
                writeln!(
                    w_t,
                    "carrier,temp_k,l_loc_nm,l_loc_z_nm,mu_tlt_iso_cm2_vs,mu_tlt_z_cm2_vs"
                )
                .map_err(|e| e.to_string())?;
                for sp in [&dd_hole, &dd_elec] {
                    for pt in &sp.tlt_temperature_scan {
                        writeln!(
                            w_t,
                            "{},{:.2},{:.6},{:.6},{:.6e},{:.6e}",
                            sp.carrier,
                            pt.temp_k,
                            pt.l_loc_nm,
                            pt.l_loc_z_nm,
                            pt.mu_tlt_iso_cm2_vs,
                            pt.mu_tlt_z_cm2_vs
                        )
                        .map_err(|e| e.to_string())?;
                    }
                }
                w_t.flush().map_err(|e| e.to_string())?;
            }
        }
    }

    // End-to-End OPV Device Efficiency Closed Loop integrating domain_purity, S/V,
    // 3D percolation, mu_h/mu_e, exciton diffusion length L_D, and Onsager-Braun eta_diss
    if frames[0].hole_transport.is_some() {
        let default_cfg = MorphologyConfig::default();
        let mcfg = cfg_opt.unwrap_or(&default_cfg);
        let h_mu_kmc = frames
            .iter()
            .filter_map(|f| f.hole_transport.as_ref())
            .map(|t| t.mu_iso_cm2_vs)
            .sum::<f64>()
            / nf;
        let e_mu_kmc = frames
            .iter()
            .filter_map(|f| f.elec_transport.as_ref())
            .map(|t| t.mu_iso_cm2_vs)
            .sum::<f64>()
            / nf;
        let mu_h = summary
            .get("dynamic_disorder_tlt")
            .and_then(|v| v.get("hole_mu_tlt_iso_cm2_vs"))
            .and_then(|v| v.as_f64())
            .filter(|&x| x > 0.0)
            .unwrap_or(h_mu_kmc);
        let mu_e = summary
            .get("dynamic_disorder_tlt")
            .and_then(|v| v.get("elec_mu_tlt_iso_cm2_vs"))
            .and_then(|v| v.as_f64())
            .filter(|&x| x > 0.0)
            .unwrap_or(e_mu_kmc);
        let mu_ratio = if mu_e > 1e-30 { mu_h / mu_e } else { 0.0 };
        let mu_balance = if mu_h > 0.0 && mu_e > 0.0 {
            mu_h.min(mu_e) / mu_h.max(mu_e)
        } else {
            0.0
        };
        let (ld_nm, eta_ct, ob_eta, ob_kd, ob_b, ob_eb, ob_rc) = if frames[0].exciton.is_some() {
            let ld = frames.iter().filter_map(|f| f.exciton.as_ref()).map(|x| x.diffusion_length_nm).sum::<f64>() / nf;
            let eq = frames.iter().filter_map(|f| f.exciton.as_ref()).map(|x| x.quenching_eff).sum::<f64>() / nf;
            let (e_d, kd, bp, eb, rc) = onsager_braun_dissociation(
                mcfg.temp_k,
                mcfg.e_field_v_cm,
                mcfg.eps_r,
                mcfg.ct_sep_nm,
                mu_h + mu_e,
                2.0e9,
            );
            (ld, eq, e_d, kd, bp, eb, rc)
        } else {
            let (e_d, kd, bp, eb, rc) = onsager_braun_dissociation(
                mcfg.temp_k,
                mcfg.e_field_v_cm,
                mcfg.eps_r,
                mcfg.ct_sep_nm,
                mu_h + mu_e,
                2.0e9,
            );
            let sv_eff = 1.0 - (-mean_sv * 3.5).exp();
            (0.0, sv_eff.clamp(0.0, 1.0), e_d, kd, bp, eb, rc)
        };
        let eta_coll = if let Some(bip_c) = summary
            .get("bipolar_device_proxy")
            .and_then(|v| v.get("collection_eff"))
            .and_then(|v| v.as_f64())
        {
            bip_c.clamp(0.0, 1.0)
        } else {
            let perc_prod = (d_p_perc * a_p_perc).sqrt().max(0.25 * (d_lcc * a_lcc).sqrt());
            (perc_prod * (0.4 + 0.6 * mu_balance.sqrt())).clamp(0.0, 1.0)
        };
        let estimated_iqe = (eta_ct * ob_eta * eta_coll).clamp(0.0, 1.0);
        summary["opv_device_efficiency"] = json!({
            "mean_domain_purity": mean_pur,
            "interface_sv_nm_inv": mean_sv,
            "donor_z_perc_prob": d_p_perc,
            "acceptor_z_perc_prob": a_p_perc,
            "donor_largest_cluster_frac": d_lcc,
            "acceptor_largest_cluster_frac": a_lcc,
            "mu_h_cm2_vs": mu_h,
            "mu_e_cm2_vs": mu_e,
            "mu_ratio_h_over_e": mu_ratio,
            "mobility_balance": mu_balance,
            "exciton_diffusion_length_nm": ld_nm,
            "eta_ct": eta_ct,
            "onsager_braun_eta_diss": ob_eta,
            "onsager_braun_k_diss_s_inv": ob_kd,
            "onsager_braun_b_param": ob_b,
            "onsager_braun_eb_ev": ob_eb,
            "onsager_braun_rc_nm": ob_rc,
            "eta_coll": eta_coll,
            "estimated_iqe": estimated_iqe,
            "temp_k": mcfg.temp_k,
            "e_field_v_cm": mcfg.e_field_v_cm,
            "eps_r": mcfg.eps_r,
            "ct_sep_nm": mcfg.ct_sep_nm,
        });
        if let Some(dir) = csv_dir {
            fs::create_dir_all(dir).map_err(|e| e.to_string())?;
            let mut w_opv = BufWriter::new(
                File::create(dir.join("opv_device_report.csv")).map_err(|e| e.to_string())?,
            );
            writeln!(
                w_opv,
                "mean_domain_purity,interface_sv_nm_inv,donor_z_perc_prob,acceptor_z_perc_prob,mu_h_cm2_vs,mu_e_cm2_vs,mu_ratio_h_over_e,exciton_diffusion_length_nm,eta_ct,onsager_braun_eta_diss,onsager_braun_k_diss_s_inv,onsager_braun_eb_ev,onsager_braun_b_param,eta_coll,estimated_iqe"
            )
            .map_err(|e| e.to_string())?;
            writeln!(
                w_opv,
                "{:.6},{:.6},{:.6},{:.6},{:.6e},{:.6e},{:.6},{:.6},{:.6},{:.6},{:.6e},{:.6},{:.6},{:.6},{:.6}",
                mean_pur, mean_sv, d_p_perc, a_p_perc, mu_h, mu_e, mu_ratio, ld_nm, eta_ct, ob_eta, ob_kd, ob_eb, ob_b, eta_coll, estimated_iqe
            )
            .map_err(|e| e.to_string())?;
            w_opv.flush().map_err(|e| e.to_string())?;
        }
    }

    Ok(summary)
}
