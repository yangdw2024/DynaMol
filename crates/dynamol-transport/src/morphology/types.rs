//! Plain data structures: per-frame results, tight-binding snapshots, and the
//! aggregate per-frame morphology output consumed by the CLI and reporting layer.

use serde::Serialize;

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
    pub sigma_e_ev: f64,
    pub sigma_e_static_ev: f64,
    pub sigma_e_pol_ev: f64,
    pub mean_p_pol_ev: f64,
    pub polarizable: bool,
    pub mean_site_e_ev: f64,
    pub mu_iso_cm2_vs: f64,
    pub mu_z_cm2_vs: f64,
    pub kmc_mode: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct ExcitonFrameResult {
    pub diffusion_length_nm: f64,
    pub quenching_eff: f64,
    pub ct_dissociation_eff: f64,
    pub onsager_braun_eta_diss: f64,
    pub onsager_braun_k_diss_s_inv: f64,
    pub onsager_braun_b_param: f64,
    pub onsager_braun_eb_ev: f64,
    pub onsager_braun_rc_nm: f64,
    pub mean_lifetime_ps: f64,
    pub da_interface_sites: usize,
    pub mean_kappa2: f64,
    pub mean_fret_neighbors: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct TofBin {
    pub time_ns: f64,
    pub i_tof_ns_inv: f64,
    pub collected_frac: f64,
    pub recombined_frac: f64,
    pub active_frac: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct BipolarDeviceFrameResult {
    pub iqe_proxy: f64,
    pub delta_vnr_disorder_mv: f64,
    pub delta_v_disorder_mv: f64,
    pub mu_ratio_h_over_e: f64,
    pub mobility_balance: f64,
    pub collection_eff: f64,
    pub recombination_eff: f64,
    pub collected_frac: f64,
    pub recombined_frac: f64,
    pub trapped_unresolved_frac: f64,
    pub interface_recomb_events: usize,
    pub geminate_recomb_events: usize,
    pub bimolecular_recomb_events: usize,
    pub dynamic_coulomb: bool,
    pub mu_tof_cm2_vs: f64,
    pub t_global_ns: f64,
    pub t_transit_ns: f64,
    pub coulomb_capture_radius_nm: f64,
    pub mean_kappa2: f64,
    pub tof_curve: Vec<TofBin>,
}

/// Undirected tight-binding hopping bond on a molecular π-π network.
#[derive(Clone, Debug)]
pub struct TbEdge {
    pub u: usize,
    pub v: usize,
    pub mol_u: usize,
    pub mol_v: usize,
    pub j_ev: f64,
    pub dr: [f64; 3],
}

/// Per-frame tight-binding snapshot for Peierls dynamic disorder and TLT analysis.
#[derive(Clone, Debug)]
pub struct TightBindingFrameSnapshot {
    pub step: u64,
    pub time_ps: f64,
    pub temp_k: f64,
    pub cell_vol_nm3: f64,
    pub mol_indices: Vec<usize>,
    pub site_energies_ev: Vec<f64>,
    pub edges: Vec<TbEdge>,
    pub mu_marcus_iso_cm2_vs: f64,
    pub mu_marcus_z_cm2_vs: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct TltConductivityPoint {
    pub hbar_omega_ev: f64,
    pub omega_rad_ps: f64,
    pub wavenumber_cm_inv: f64,
    pub mu1_iso_cm2_vs: f64,
    pub mu1_z_cm2_vs: f64,
    pub sigma1_iso_s_cm: f64,
    pub sigma1_z_s_cm: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct TltTempPoint {
    pub temp_k: f64,
    pub l_loc_nm: f64,
    pub l_loc_z_nm: f64,
    pub mu_tlt_iso_cm2_vs: f64,
    pub mu_tlt_z_cm2_vs: f64,
}

#[derive(Clone, Debug)]
pub struct DynamicDisorderFrameResult {
    pub step: u64,
    pub time_ps: f64,
    pub carrier: String,
    pub l_loc_nm: f64,
    pub l_loc_z_nm: f64,
    pub mu_tlt_iso_cm2_vs: f64,
    pub mu_tlt_z_cm2_vs: f64,
    pub mu_marcus_iso_cm2_vs: f64,
    pub mu_marcus_z_cm2_vs: f64,
    pub tlt_over_marcus_ratio: f64,
    pub mean_abs_j_ev: f64,
    pub ipr_avg: f64,
}

#[derive(Clone, Debug)]
pub struct DynamicDisorderSpeciesSummary {
    pub carrier: String,
    pub n_frames: usize,
    pub n_sites: usize,
    pub n_tracked_pairs: usize,
    pub mean_abs_j_ev: f64,
    pub sigma_j_ev: f64,
    pub relative_disorder_ratio: f64,
    pub sigma_e_dyn_ev: f64,
    pub peierls_reorg_ev: f64,
    pub g_peierls: f64,
    pub tau_vib_ps: f64,
    pub tau_vib_raw_ps: f64,
    pub tau_vib_clamped: bool,
    pub acf_dt_ps: f64,
    pub acf_lags_ps: Vec<f64>,
    pub acf_j: Vec<f64>,
    pub acf_e: Vec<f64>,
    pub mean_l_loc_nm: f64,
    pub mean_l_loc_z_nm: f64,
    pub mean_mu_tlt_iso_cm2_vs: f64,
    pub mean_mu_tlt_z_cm2_vs: f64,
    pub mean_mu_marcus_iso_cm2_vs: f64,
    pub mean_mu_marcus_z_cm2_vs: f64,
    pub tlt_over_marcus_ratio: f64,
    pub kpm_used_frames: usize,
    pub kpm_max_component_size: usize,
    pub dos_energies_ev: Vec<f64>,
    pub dos_values: Vec<f64>,
    pub optical_conductivity: Vec<TltConductivityPoint>,
    pub tlt_temperature_scan: Vec<TltTempPoint>,
    pub vib_omega_rad_ps: Vec<f64>,
    pub vib_wavenumber_cm_inv: Vec<f64>,
    pub vib_s_j_ev2_ps: Vec<f64>,
    pub vib_j_peierls_ev: Vec<f64>,
    pub vib_peak_wavenumber_cm_inv: f64,
    pub mode_specific_tlt: bool,
    pub g_hf_quantum: f64,
    pub polaron_band_narrowing: f64,
    pub sigma_j_lf_ev: f64,
    pub frames: Vec<DynamicDisorderFrameResult>,
}

#[derive(Clone, Debug)]
pub struct FrameMorphologyOut {
    pub purity: PurityFrameResult,
    pub donor_perc: PercolationSpeciesResult,
    pub acceptor_perc: PercolationSpeciesResult,
    pub hole_transport: Option<TransportSpeciesResult>,
    pub elec_transport: Option<TransportSpeciesResult>,
    pub exciton: Option<ExcitonFrameResult>,
    pub bipolar: Option<BipolarDeviceFrameResult>,
    pub donor_tb: Option<TightBindingFrameSnapshot>,
    pub acceptor_tb: Option<TightBindingFrameSnapshot>,
}
