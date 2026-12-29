//! OPV mesoscale morphology & Marcus kMC charge-transport module:
//! - 3D voxel Domain Purity & Donor/Acceptor interface area / S:V ratio
//! - Conjugated-core pi-pi / hopping network & 3D Z-spanning Percolation
//! - Marcus hopping rate k_ij & BKL Kinetic Monte Carlo (kMC) carrier mobility (mu_h, mu_e)

use crate::fmo_coupling::{
    CouplingModel, FrontierOrbitalKind, build_fmo_molecule, eval_fmo_slater_koster_unit_overlap,
};
use crate::kpm_tlt::{
    analyze_dynamic_disorder_species_ex, build_tb_snapshot, dynamic_disorder_species_json,
};
#[cfg(test)]
use crate::kpm_tlt::{HBAR_EV_PS, solve_frame_tlt_with_spectra};
pub use crate::kpm_tlt::{
    analyze_dynamic_disorder_species, symmetric_eigen_exact,
};
use crate::topology::{
    MolSpan, TransportTopology, largest_eigenvector_3x3, mic_cell, smallest_eigenvector_3x3,
};
use dynamol_core::Cell;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::f64::consts::PI;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

const HBAR_EV_S: f64 = 6.582_119_569e-16;
pub(crate) const KB_EV_K: f64 = 8.617_333_262e-5;
/// e^2 / (4 * pi * eps_0) in eV * nm (= 138.935457644382 / 96.48533212331002).
const F_ELEC_EV_NM: f64 = 1.439_964_547_842_567;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize)]
pub enum KmcMode {
    Single,
    Multi,
    Exciton,
    Bipolar,
    All,
}

impl KmcMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Single => "single",
            Self::Multi => "multi",
            Self::Exciton => "exciton",
            Self::Bipolar => "bipolar",
            Self::All => "all",
        }
    }
}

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
    pub kmc_mode: KmcMode,
    pub use_disorder: bool,
    pub polarizable: bool,
    pub pol_alpha_heavy_nm3: f64,
    pub thole_a: f64,
    pub dynamic_coulomb: bool,
    pub dynamic_disorder: bool,
    pub vib_spectrum: bool,
    pub tlt_kpm_threshold: usize,
    pub tlt_kpm_order: usize,
    pub tlt_kpm_vectors: usize,
    pub eps_r: f64,
    pub elec_cutoff_nm: f64,
    pub forster_r0_nm: f64,
    pub exciton_tau_ps: f64,
    pub ct_sep_nm: f64,
    pub tlt_temps_k: Vec<f64>,
    pub coupling_json: Option<PathBuf>,
    /// Electronic coupling model (`FmoSlaterKoster` phase-aware orbital overlap vs `EmpiricalExponential`).
    pub coupling_model: CouplingModel,
    /// Optional DFT-calibrated multiplicative scaling factor for donor-hole FMO couplings (default `1.0`).
    pub fmo_scale_hole: f64,
    /// Optional DFT-calibrated multiplicative scaling factor for acceptor-electron FMO couplings (default `1.0`).
    pub fmo_scale_elec: f64,
    /// Enable parallel-plate conducting-electrode image charges & 2D XY periodic screening in bipolar kMC.
    pub electrode_images: bool,
    /// Non-Langevin interfacial bimolecular recombination prefactor `zeta` (default `0.05`).
    pub langevin_zeta: f64,
    /// Optional legacy override for interfacial CT recombination attempt frequency `k_rec_0` (`s^-1`).
    /// When `None` (default), uses first-principles Marcus-Levich-Jortner (MLJ) inverted-regime recombination.
    pub bipolar_k_rec0: Option<f64>,
    /// Outer-sphere reorganization energy `lambda_s` (eV) for MLJ interfacial CT->S0 recombination (default `0.30`).
    pub bipolar_rec_lambda_ev: f64,
    /// Driving force `Delta G_rec` (eV, negative) for interfacial CT->S0 recombination (default `-1.35`).
    pub bipolar_rec_dg_ev: f64,
    /// Interfacial D/A CT->S0 electronic coupling `J_DA` at 0.35 nm contact (eV, default `0.005`).
    pub bipolar_rec_j_ev: f64,
    /// Enable mode-specific quantum Holstein-Peierls polaron band narrowing (`hbar*omega > 2*kB*T`) in KPM-TLT.
    pub mode_specific_tlt: bool,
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
            kmc_mode: KmcMode::Single,
            use_disorder: true,
            polarizable: false,
            pol_alpha_heavy_nm3: 0.0014,
            thole_a: 0.39,
            dynamic_coulomb: false,
            dynamic_disorder: false,
            vib_spectrum: false,
            tlt_kpm_threshold: 1200,
            tlt_kpm_order: 384,
            tlt_kpm_vectors: 32,
            eps_r: 3.0,
            elec_cutoff_nm: 1.5,
            forster_r0_nm: 2.5,
            exciton_tau_ps: 500.0,
            ct_sep_nm: 1.2,
            tlt_temps_k: vec![150.0, 200.0, 250.0, 300.0, 350.0, 400.0],
            coupling_json: None,
            coupling_model: CouplingModel::FmoSlaterKoster,
            fmo_scale_hole: 1.0,
            fmo_scale_elec: 1.0,
            electrode_images: true,
            langevin_zeta: 0.05,
            bipolar_k_rec0: None,
            bipolar_rec_lambda_ev: 0.30,
            bipolar_rec_dg_ev: -1.35,
            bipolar_rec_j_ev: 0.005,
            mode_specific_tlt: true,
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
    #[serde(default)]
    pub site_energies_ev: BTreeMap<String, f64>,
    #[serde(default)]
    pub lambda_hole_ev: Option<f64>,
    #[serde(default)]
    pub lambda_elec_ev: Option<f64>,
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

/// Onsager-Braun (1984) field- and temperature-assisted charge-transfer (CT) exciton
/// dissociation rate `k_d(F, T)` and efficiency `eta_diss = k_d / (k_d + k_rec)`.
/// Returns `(eta_diss, k_diss_s_inv, b_param, eb_ev, r_c_nm)`.
pub fn onsager_braun_dissociation(
    temp_k: f64,
    e_field_v_cm: f64,
    eps_r: f64,
    ct_sep_nm: f64,
    sum_mu_cm2_vs: f64,
    k_rec_s_inv: f64,
) -> (f64, f64, f64, f64, f64) {
    if !temp_k.is_finite()
        || !e_field_v_cm.is_finite()
        || !eps_r.is_finite()
        || !ct_sep_nm.is_finite()
        || !sum_mu_cm2_vs.is_finite()
        || !k_rec_s_inv.is_finite()
    {
        return (0.0, 0.0, 0.0, 0.0, 0.0);
    }
    let a_nm = ct_sep_nm.clamp(0.4, 5.0);
    let eps = eps_r.max(1.0);
    let kbt_ev = (KB_EV_K * temp_k.max(10.0)).max(1e-6);
    let eb_ev = F_ELEC_EV_NM / (eps * a_nm);
    let r_c_nm = F_ELEC_EV_NM / (eps * kbt_ev);
    let f_v_nm = e_field_v_cm.abs() * 1.0e-7;
    let b_raw = 0.5 * f_v_nm * r_c_nm / kbt_ev;
    let b = b_raw.min(1.0e12);
    let mu_eff = sum_mu_cm2_vs.max(0.0);
    if mu_eff <= 0.0 {
        return (0.0, 0.0, b, eb_ev, r_c_nm);
    }

    // f_OB(b) = J_1(2*sqrt(-2b)) / sqrt(-2b) = I_1(sqrt(8b)) / sqrt(2b) = sum_{k>=0} (2b)^k / (k! (k+1)!)
    let (log_f_ob, f_ob_small) = if b <= 25.0 {
        let two_b = 2.0 * b;
        let mut term = 1.0f64;
        let mut sum = 1.0f64;
        for k in 0..80 {
            term *= two_b / (((k + 1) * (k + 2)) as f64);
            sum += term;
            if term <= 1e-15 * sum {
                break;
            }
        }
        (sum.ln(), sum)
    } else {
        let z = (8.0 * b).sqrt();
        let asym = z - 0.5 * (2.0 * PI * z).ln() + (1.0 - 3.0 / (8.0 * z)).max(0.1).ln()
            - (2.0 * b).sqrt().ln();
        (asym, f64::INFINITY)
    };

    // k_{d,0} = 3 * <mu> * e / (4 * pi * eps_0 * eps_r * a^3)
    // With mu in cm^2/(V*s) = 1e-4 m^2/(V*s), e/(4*pi*eps_0) = F_ELEC_EV_NM * 1e-9 V*m, a = a_nm * 1e-9 m:
    let k_d0 = 3.0 * mu_eff * F_ELEC_EV_NM * 1.0e14 / (eps * a_nm * a_nm * a_nm);
    let log_kd = k_d0.max(1e-300).ln() - (eb_ev / kbt_ev) + log_f_ob;
    let k_diss = if log_kd > 60.0 {
        1.0e26
    } else if log_kd < -60.0 {
        0.0
    } else if f_ob_small.is_finite() {
        k_d0 * (-eb_ev / kbt_ev).exp() * f_ob_small
    } else {
        log_kd.exp()
    };
    let k_rec = k_rec_s_inv.max(1.0);
    let eta = (k_diss / (k_diss + k_rec)).clamp(0.0, 1.0);
    (eta, k_diss, b, eb_ev, r_c_nm)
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

pub(crate) struct SplitMix64(pub(crate) u64);

impl SplitMix64 {
    #[inline]
    pub(crate) fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub(crate) fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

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

fn compute_domain_purity(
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

#[inline]
fn mol_core_center_and_normal(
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

fn build_species_network(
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

/// Fast 3D cell-list computation of local electrostatic site energies `Delta E_i^elec` (in eV)
/// for every molecule in `net`, using damped Ewald real-space screened Coulomb (`erfc(alpha * r) / r`)
/// from all environmental atoms `b` belonging to *other* molecules within `elec_cutoff_nm`.
///
/// `carrier_charge`: `+1.0` for holes (Donor), `-1.0` for electrons (Acceptor).
/// Returns `(site_energies_ev, mean_ev, sigma_e_ev)`.
pub mod thole;
pub use self::thole::{SiteEnergyStats, compute_electrostatic_site_energies, compute_polarizable_site_energies};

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
fn run_marcus_kmc(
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

/// Transition-dipole orientation factor kappa^2 = (mu_i . mu_j - 3 (mu_i . r_hat)(mu_j . r_hat))^2.
#[inline]
fn forster_kappa2(mu_i: [f64; 3], mu_j: [f64; 3], r_hat: [f64; 3]) -> f64 {
    let dot_ij = mu_i[0] * mu_j[0] + mu_i[1] * mu_j[1] + mu_i[2] * mu_j[2];
    let dot_ir = mu_i[0] * r_hat[0] + mu_i[1] * r_hat[1] + mu_i[2] * r_hat[2];
    let dot_jr = mu_j[0] * r_hat[0] + mu_j[1] * r_hat[1] + mu_j[2] * r_hat[2];
    let k = dot_ij - 3.0 * dot_ir * dot_jr;
    k * k
}

/// Identify D/A interface molecules (heavy-atom min distance <= perc_cutoff_nm) and return
/// `(is_iface_combined, da_iface_pairs)` where `da_iface_pairs` are `(donor_local_idx, acceptor_local_idx, min_dist_nm)`.
fn find_da_interface(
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

/// Singlet exciton long-range kappa^2 Förster diffusion (COM cutoff 2*R0) + D/A interface CT dissociation kMC.
#[allow(clippy::too_many_arguments)]
fn run_exciton_kmc(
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

/// 3D Bipolar Device Proxy kMC: synchronous hole (Donor) + electron (Acceptor) Pauli-exclusion
/// transport with D/A interface bimolecular Coulomb-capture recombination (reduced Langevin factor),
/// coupled with exciton diffusion/dissociation to yield IQE_proxy, Delta V_nr(sigma_E), and mu_h/mu_e.
pub mod bipolar_kmc;
use self::bipolar_kmc::run_bipolar_device_kmc;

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kpm_tlt::{solve_frame_tlt, solve_frame_tlt_with_kpm};

    #[test]
    fn z_percolation_handles_periodic_chain_and_thin_film_and_marcus_rate() {
        // 1. Bulk periodic Z-spanning chain of 3 nodes (lz = 3.0)
        let net_bulk = SpeciesNetwork {
            centers: vec![[0.0, 0.0, 0.5], [0.0, 0.0, 1.5], [0.0, 0.0, 2.5]],
            dipoles: vec![[1.0, 0.0, 0.0]; 3],
            mol_indices: vec![0, 1, 2],
            adj: vec![
                vec![
                    HopEdge { to: 1, dr: [0.0, 0.0, 1.0], d_nm: 0.4, abs_dot: 1.0, fmo_unit_overlap: 1.0, shift_z: 0 },
                    HopEdge { to: 2, dr: [0.0, 0.0, -1.0], d_nm: 0.4, abs_dot: 1.0, fmo_unit_overlap: 1.0, shift_z: -1 },
                ],
                vec![
                    HopEdge { to: 0, dr: [0.0, 0.0, -1.0], d_nm: 0.4, abs_dot: 1.0, fmo_unit_overlap: 1.0, shift_z: 0 },
                    HopEdge { to: 2, dr: [0.0, 0.0, 1.0], d_nm: 0.4, abs_dot: 1.0, fmo_unit_overlap: 1.0, shift_z: 0 },
                ],
                vec![
                    HopEdge { to: 1, dr: [0.0, 0.0, -1.0], d_nm: 0.4, abs_dot: 1.0, fmo_unit_overlap: 1.0, shift_z: 0 },
                    HopEdge { to: 0, dr: [0.0, 0.0, 1.0], d_nm: 0.4, abs_dot: 1.0, fmo_unit_overlap: 1.0, shift_z: 1 },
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
            dipoles: vec![[1.0, 0.0, 0.0]; 3],
            mol_indices: vec![0, 1, 2],
            adj: vec![
                vec![HopEdge { to: 1, dr: [0.0, 0.0, 1.0], d_nm: 0.4, abs_dot: 1.0, fmo_unit_overlap: 1.0, shift_z: 0 }],
                vec![
                    HopEdge { to: 0, dr: [0.0, 0.0, -1.0], d_nm: 0.4, abs_dot: 1.0, fmo_unit_overlap: 1.0, shift_z: 0 },
                    HopEdge { to: 2, dr: [0.0, 0.0, 1.0], d_nm: 0.4, abs_dot: 1.0, fmo_unit_overlap: 1.0, shift_z: 0 },
                ],
                vec![HopEdge { to: 1, dr: [0.0, 0.0, -1.0], d_nm: 0.4, abs_dot: 1.0, fmo_unit_overlap: 1.0, shift_z: 0 }],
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
            r#"{"pair_couplings_ev":{"0-1":0.08},"template_v0_ev":{"PM6":0.06},"site_energies_ev":{"0":0.05,"1":-0.04},"lambda_hole_ev":0.18,"lambda_elec_ev":0.22}"#,
        )
        .unwrap();
        assert!((tbl.pair_couplings_ev["0-1"] - 0.08).abs() < 1e-12);
        assert!((tbl.template_v0_ev["PM6"] - 0.06).abs() < 1e-12);
        assert!((tbl.site_energies_ev["0"] - 0.05).abs() < 1e-12);
        assert_eq!(tbl.lambda_hole_ev, Some(0.18));
        assert_eq!(tbl.lambda_elec_ev, Some(0.22));

        // 4. Energetic disorder & multi-carrier Pauli-exclusion kMC check on periodic chain
        let k_zero = marcus_rate_s_inv(0.05, 0.20, 0.0, 300.0);
        let k_up = marcus_rate_s_inv(0.05, 0.20, 0.08, 300.0);
        let k_dn = marcus_rate_s_inv(0.05, 0.20, -0.08, 300.0);
        // Detailed balance: k_dn / k_up = exp(+0.08 / kBT)
        let db_ratio = k_dn / k_up;
        let exact_boltz = (0.08 / (KB_EV_K * 300.0)).exp();
        assert!(
            (db_ratio - exact_boltz).abs() / exact_boltz < 1e-12,
            "Marcus detailed balance violated: {db_ratio} vs {exact_boltz}"
        );
        assert!(k_up < k_zero);

        // 5. Forster transition dipole orientation factor kappa^2 exact values:
        // Parallel side-by-side (mu || x, r || z): kappa^2 = 1.0
        assert!((forster_kappa2([1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]) - 1.0).abs() < 1e-12);
        // Collinear head-to-tail (mu || x, r || x): kappa^2 = 4.0
        assert!((forster_kappa2([1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]) - 4.0).abs() < 1e-12);
        // Perpendicular (mu_i || x, mu_j || y, r || z): kappa^2 = 0.0
        assert!(forster_kappa2([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]).abs() < 1e-12);
    }

    #[test]
    fn symmetric_eigen_and_tlt_exact_dimer_and_peierls_acf() {
        // 1. Orthonormality & residual check on symmetric_eigen_exact (4x4 tridiagonal + off-diag)
        let a = vec![
            vec![0.02, -0.05, 0.0, 0.01],
            vec![-0.05, -0.03, -0.04, 0.0],
            vec![0.0, -0.04, 0.04, -0.06],
            vec![0.01, 0.0, -0.06, -0.01],
        ];
        let (evals, evecs) = symmetric_eigen_exact(a.clone());
        assert_eq!(evals.len(), 4);
        for k in 0..4 {
            for m in 0..4 {
                let dot: f64 = evecs[k].iter().zip(evecs[m].iter()).map(|(&x, &y)| x * y).sum();
                let target = if k == m { 1.0 } else { 0.0 };
                assert!((dot - target).abs() < 1e-11, "orthonormality failed: {dot} vs {target}");
            }
            for i in 0..4 {
                let av: f64 = a[i].iter().zip(evecs[k].iter()).map(|(&aij, &vj)| aij * vj).sum();
                assert!(
                    (av - evals[k] * evecs[k][i]).abs() < 1e-11,
                    "eigenresidual failed for state {k}, row {i}"
                );
            }
        }

        // 2. Exact 2-site TLT dimer formula: L_x^2(tau) = 2 * a^2 * J^2 / (4*J^2 + (hbar/tau)^2)
        let a_dist = 0.40;
        let j_ev = 0.05;
        let tau_ps = 0.50;
        let snap_dimer = TightBindingFrameSnapshot {
            step: 0,
            time_ps: 0.0,
            temp_k: 300.0,
            cell_vol_nm3: 1000.0,
            mol_indices: vec![0, 1],
            site_energies_ev: vec![0.0, 0.0],
            edges: vec![TbEdge {
                u: 0,
                v: 1,
                mol_u: 0,
                mol_v: 1,
                j_ev,
                dr: [a_dist, 0.0, 0.0],
            }],
            mu_marcus_iso_cm2_vs: 1e-2,
            mu_marcus_z_cm2_vs: 0.0,
        };
        let (l_loc_nm, l_loc_z_nm, mu_tlt_iso, mu_tlt_z, ipr) = solve_frame_tlt(&snap_dimer, tau_ps);
        let gamma = HBAR_EV_PS / tau_ps;
        let expected_l2_x = 2.0 * a_dist * a_dist * j_ev * j_ev / (4.0 * j_ev * j_ev + gamma * gamma);
        let expected_l_iso = (expected_l2_x / 3.0).sqrt();
        assert!(
            (l_loc_nm - expected_l_iso).abs() < 1e-11,
            "dimer L_loc mismatch: {l_loc_nm} vs {expected_l_iso}"
        );
        assert!(l_loc_z_nm.abs() < 1e-12 && mu_tlt_z.abs() < 1e-12);
        assert!((ipr - 2.0).abs() < 1e-12, "dimer IPR should be 2.0, got {ipr}");
        let kbt = KB_EV_K * 300.0;
        let expected_mu = (expected_l2_x / 3.0) * 1.0e-2 / (2.0 * tau_ps * kbt);
        assert!((mu_tlt_iso - expected_mu).abs() < 1e-12);

        // 3. Synthetic Peierls dynamic disorder time series on 3-site periodic chain
        let tau_true = 0.20f64;
        let dt = 0.05f64;
        let mut snaps = Vec::new();
        // Ornstein-Uhlenbeck modulated J(t) -> C_J(tau) ~ exp(-tau / tau_true)
        let rho = (-dt / tau_true).exp();
        let mut dj = 0.015f64;
        let mut state_rng = SplitMix64(12345);
        let innov_scale = 0.015 * (1.0 - rho * rho).sqrt();
        for fi in 0..64 {
            let u1 = state_rng.next_f64().clamp(1e-12, 1.0 - 1e-12);
            let u2 = state_rng.next_f64();
            let z = (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos();
            dj = rho * dj + innov_scale * z;
            let j01 = (0.05 + dj).clamp(0.005, 0.12);
            snaps.push(TightBindingFrameSnapshot {
                step: fi as u64,
                time_ps: (fi as f64) * dt,
                temp_k: 300.0,
                cell_vol_nm3: 1000.0,
                mol_indices: vec![10, 11, 12],
                site_energies_ev: vec![0.0, 0.01 * ((fi as f64) * 0.2).sin(), -0.01],
                edges: vec![
                    TbEdge { u: 0, v: 1, mol_u: 10, mol_v: 11, j_ev: j01, dr: [0.0, 0.0, 0.4] },
                    TbEdge { u: 1, v: 2, mol_u: 11, mol_v: 12, j_ev: 0.05 - 0.5 * dj, dr: [0.0, 0.0, 0.4] },
                    TbEdge { u: 2, v: 0, mol_u: 12, mol_v: 10, j_ev: 0.045 + 0.5 * dj, dr: [0.0, 0.0, 0.4] },
                ],
                mu_marcus_iso_cm2_vs: 1e-3,
                mu_marcus_z_cm2_vs: 2e-3,
            });
        }
        let dd = analyze_dynamic_disorder_species("hole", &snaps);
        assert!(dd.sigma_j_ev > 0.004 && dd.sigma_j_ev < 0.03);
        assert!(dd.g_peierls > 0.08 && dd.peierls_reorg_ev > 0.0);
        assert!(dd.tau_vib_ps > 0.08 && dd.tau_vib_ps < 0.60, "tau_vib={}", dd.tau_vib_ps);
        assert!(dd.mean_mu_tlt_z_cm2_vs > dd.mean_mu_tlt_iso_cm2_vs);

        // 4. Connected-component decomposition vs brute-force dense exact solve on M = 500 sites
        // Built from multiple disconnected oligomers (spanning M = 500 > 450 legacy threshold)
        let n_big = 500usize;
        let mut diag_big = vec![0.0f64; n_big];
        let mut edges_big = Vec::new();
        let mut a_dense = vec![vec![0.0f64; n_big]; n_big];
        for i in 0..n_big {
            let e_i = 0.02 * ((i as f64) * 0.73).sin();
            diag_big[i] = e_i;
            a_dense[i][i] = e_i;
            // Create 5-mer linear clusters
            if i % 5 < 4 {
                let j_ev = 0.045 + 0.005 * ((i as f64) * 0.31).cos();
                a_dense[i][i + 1] = -j_ev;
                a_dense[i + 1][i] = -j_ev;
                edges_big.push(TbEdge {
                    u: i,
                    v: i + 1,
                    mol_u: i,
                    mol_v: i + 1,
                    j_ev,
                    dr: [0.0, 0.0, 0.38],
                });
            }
        }
        let snap_big = TightBindingFrameSnapshot {
            step: 0,
            time_ps: 0.0,
            temp_k: 300.0,
            cell_vol_nm3: 1000.0,
            mol_indices: (0..n_big).collect(),
            site_energies_ev: diag_big,
            edges: edges_big,
            mu_marcus_iso_cm2_vs: 1e-2,
            mu_marcus_z_cm2_vs: 1e-2,
        };
        let (l_cc, _lz_cc, mu_cc, _muz_cc, ipr_cc) = solve_frame_tlt(&snap_big, 0.4);
        // Reference direct 500x500 dense solve
        let (ev_full, vec_full) = symmetric_eigen_exact(a_dense);
        let kbt = KB_EV_K * 300.0;
        let z_full: f64 = ev_full.iter().map(|&ev| (-(ev - ev_full[0]) / kbt).exp()).sum();
        let gamma = HBAR_EV_PS / 0.4;
        let mut l2_z_ref = 0.0f64;
        for (n_i, psi_n) in vec_full.iter().enumerate() {
            let wn = (-(ev_full[n_i] - ev_full[0]) / kbt).exp() / z_full;
            if wn <= 1e-12 {
                continue;
            }
            for (m_i, psi_m) in vec_full.iter().enumerate() {
                if m_i == n_i {
                    continue;
                }
                let mut v_nm = 0.0f64;
                for edge in &snap_big.edges {
                    let h_uv = -edge.j_ev;
                    v_nm += edge.dr[2] * h_uv * (psi_n[edge.u] * psi_m[edge.v] - psi_n[edge.v] * psi_m[edge.u]);
                }
                let de = ev_full[m_i] - ev_full[n_i];
                l2_z_ref += wn * 2.0 * v_nm * v_nm / (de * de + gamma * gamma);
            }
        }
        let l_ref = (l2_z_ref / 3.0).sqrt();
        let mu_ref = (l2_z_ref / 3.0) * 1e-2 / (2.0 * 0.4 * kbt);
        assert!((l_cc - l_ref).abs() < 1e-11, "M=500 component TLT vs full dense L_loc mismatch: {l_cc} vs {l_ref}");
        assert!((mu_cc - mu_ref).abs() < 1e-11, "M=500 component TLT vs full dense mu mismatch: {mu_cc} vs {mu_ref}");
        assert!(ipr_cc > 1.0 && ipr_cc <= 5.0);
    }

    #[test]
    fn kpm_tlt_matches_exact_within_2_percent_and_scales_to_2500() {
        // 1. M=144 2D crystalline network: KPM-TLT (cheb_order=256, n_vecs=32) vs Exact
        let nx = 12usize;
        let ny = 12usize;
        let m = nx * ny;
        let mut edges = Vec::new();
        let mut diag = Vec::with_capacity(m);
        let mut rng = SplitMix64(12345);
        for ix in 0..nx {
            for iy in 0..ny {
                let u = ix * ny + iy;
                let r_u = (rng.next_u64() as f64) / (u64::MAX as f64) - 0.5;
                diag.push(0.01 * r_u);
                if ix + 1 < nx {
                    let v = (ix + 1) * ny + iy;
                    edges.push(TbEdge { u, v, mol_u: u, mol_v: v, j_ev: 0.06, dr: [0.38, 0.0, 0.0] });
                }
                if iy + 1 < ny {
                    let v = ix * ny + (iy + 1);
                    edges.push(TbEdge { u, v, mol_u: u, mol_v: v, j_ev: 0.04, dr: [0.0, 0.45, 0.0] });
                }
            }
        }
        let snap = TightBindingFrameSnapshot {
            step: 0,
            time_ps: 0.0,
            temp_k: 300.0,
            cell_vol_nm3: 1000.0,
            mol_indices: (0..m).collect(),
            site_energies_ev: diag,
            edges,
            mu_marcus_iso_cm2_vs: 0.5,
            mu_marcus_z_cm2_vs: 0.5,
        };
        let (l_ex, _, mu_ex, _, _, used_ex, _, _, _) =
            solve_frame_tlt_with_kpm(&snap, 0.25, 1000, 256, 32, 77);
        assert!(!used_ex);
        let (l_kpm, _, mu_kpm, _, _, used_kpm, max_mc, dos_e, dos_v) =
            solve_frame_tlt_with_kpm(&snap, 0.25, 50, 384, 64, 77);
        assert!(used_kpm);
        assert_eq!(max_mc, m);
        assert!(!dos_e.is_empty() && dos_v.iter().any(|&v| v > 0.0));
        let rel_l = (l_kpm - l_ex).abs() / l_ex.max(1e-12);
        let rel_mu = (mu_kpm - mu_ex).abs() / mu_ex.max(1e-12);
        assert!(
            rel_l < 0.02 && rel_mu < 0.02,
            "KPM-TLT vs Exact error too high: L_loc {l_kpm:.4} vs {l_ex:.4} ({rel_l:.3}), mu {mu_kpm:.4} vs {mu_ex:.4} ({rel_mu:.3})"
        );

        // 2. M_c = 2500 percolating network scalability check
        let n2 = 50usize;
        let m2 = n2 * n2;
        let mut e2 = Vec::with_capacity(2 * m2);
        let mut d2 = Vec::with_capacity(m2);
        for ix in 0..n2 {
            for iy in 0..n2 {
                let u = ix * n2 + iy;
                d2.push(0.01 * (((u % 7) as f64) - 3.0) / 3.0);
                if ix + 1 < n2 {
                    e2.push(TbEdge { u, v: (ix + 1) * n2 + iy, mol_u: u, mol_v: (ix + 1) * n2 + iy, j_ev: 0.05, dr: [0.38, 0.0, 0.0] });
                }
                if iy + 1 < n2 {
                    e2.push(TbEdge { u, v: ix * n2 + iy + 1, mol_u: u, mol_v: ix * n2 + iy + 1, j_ev: 0.04, dr: [0.0, 0.42, 0.0] });
                }
            }
        }
        let snap2500 = TightBindingFrameSnapshot {
            step: 0,
            time_ps: 0.0,
            temp_k: 300.0,
            cell_vol_nm3: 25000.0,
            mol_indices: (0..m2).collect(),
            site_energies_ev: d2,
            edges: e2,
            mu_marcus_iso_cm2_vs: 0.5,
            mu_marcus_z_cm2_vs: 0.5,
        };
        let temps_scan = [200.0, 300.0, 400.0];
        let omegas = [0.0, 0.06, 0.12];
        let out2500 = solve_frame_tlt_with_spectra(
            &snap2500,
            0.25,
            1200,
            128,
            12,
            &temps_scan,
            &omegas,
            99,
        );
        assert!(out2500.used_kpm && out2500.max_mc == 2500);
        assert!(out2500.l_loc_nm > 0.5 && out2500.mu_tlt_iso > 0.1);
        assert_eq!(out2500.temp_scan.len(), 3);
        assert_eq!(out2500.sigma_omega.len(), 3);
        // Check Kubo-Greenwood omega=0 matches base mu_tlt_iso and M=144 KPM sigma(omega) matches Exact within 3%
        assert!(
            (out2500.sigma_omega[0].mu1_iso_cm2_vs - out2500.mu_tlt_iso).abs() / out2500.mu_tlt_iso < 1e-10
        );
        let ex_sp = solve_frame_tlt_with_spectra(&snap, 0.25, 1000, 256, 32, &temps_scan, &omegas, 77);
        let kpm_sp = solve_frame_tlt_with_spectra(&snap, 0.25, 50, 384, 128, &temps_scan, &omegas, 77);
        for (ex_t, kpm_t) in ex_sp.temp_scan.iter().zip(&kpm_sp.temp_scan) {
            let rel = (kpm_t.mu_tlt_iso_cm2_vs - ex_t.mu_tlt_iso_cm2_vs).abs() / ex_t.mu_tlt_iso_cm2_vs.max(1e-12);
            assert!(rel < 0.03, "KPM T={}K mu mismatch: kpm={} vs ex={} (rel={rel})", ex_t.temp_k, kpm_t.mu_tlt_iso_cm2_vs, ex_t.mu_tlt_iso_cm2_vs);
        }
        let sig0_ref = ex_sp.sigma_omega[0].sigma1_iso_s_cm.max(1e-12);
        for (wi, (ex_w, kpm_w)) in ex_sp.sigma_omega.iter().zip(&kpm_sp.sigma_omega).enumerate() {
            let denom = if wi == 0 { ex_w.sigma1_iso_s_cm } else { ex_w.sigma1_iso_s_cm.max(0.25 * sig0_ref) };
            let rel = (kpm_w.sigma1_iso_s_cm - ex_w.sigma1_iso_s_cm).abs() / denom.max(1e-12);
            assert!(rel < 0.03, "KPM hw={}eV sigma mismatch: kpm={} vs ex={} (rel={rel})", ex_w.hbar_omega_ev, kpm_w.sigma1_iso_s_cm, ex_w.sigma1_iso_s_cm);
        }
    }

    #[test]
    fn onsager_braun_dissociation_monotone_in_field_and_permittivity() {
        let (eta_low_f, kd_low, b_low, eb3, _) = onsager_braun_dissociation(300.0, 1.0e4, 3.0, 1.2, 0.05, 2.0e9);
        let (eta_hi_f, kd_hi, b_hi, _, _) = onsager_braun_dissociation(300.0, 5.0e5, 3.0, 1.2, 0.05, 2.0e9);
        let (eta_hi_eps, kd_eps, _, eb5, _) = onsager_braun_dissociation(300.0, 1.0e5, 5.0, 1.2, 0.05, 2.0e9);
        let (eta_lo_eps, kd_eps3, _, _, _) = onsager_braun_dissociation(300.0, 1.0e5, 3.0, 1.2, 0.05, 2.0e9);
        let (eta_zero_mu, kd_zero_mu, _, _, _) = onsager_braun_dissociation(300.0, 1.0e5, 3.0, 1.2, 0.0, 2.0e9);
        assert!(kd_hi > kd_low && eta_hi_f > eta_low_f && b_hi > b_low);
        assert!(kd_eps > kd_eps3 && eta_hi_eps > eta_lo_eps && eb5 < eb3);
        assert!((0.0..=1.0).contains(&eta_low_f) && (0.0..=1.0).contains(&eta_hi_f));
        assert_eq!(eta_zero_mu, 0.0);
        assert_eq!(kd_zero_mu, 0.0);
    }
}
