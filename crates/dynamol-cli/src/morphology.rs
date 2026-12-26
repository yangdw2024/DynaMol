//! OPV mesoscale morphology & Marcus kMC charge-transport module:
//! - 3D voxel Domain Purity & Donor/Acceptor interface area / S:V ratio
//! - Conjugated-core pi-pi / hopping network & 3D Z-spanning Percolation
//! - Marcus hopping rate k_ij & BKL Kinetic Monte Carlo (kMC) carrier mobility (mu_h, mu_e)

use crate::analyze::{FrameTopology, MolSpan, mic_cell, smallest_eigenvector_3x3};
use dynamol_core::Cell;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::f64::consts::PI;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

const HBAR_EV_S: f64 = 6.582_119_569e-16;
const HBAR_EV_PS: f64 = 6.582_119_569e-4;
const KB_EV_K: f64 = 8.617_333_262e-5;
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

/// Compute unit eigenvector corresponding to the largest eigenvalue of a symmetric 3x3 matrix
/// (molecular long axis / S0->S1 transition dipole orientation).
fn largest_eigenvector_3x3(mut a: [[f64; 3]; 3]) -> [f64; 3] {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..24 {
        let mut p = 0;
        let mut q = 1;
        let mut max_off = a[0][1].abs();
        if a[0][2].abs() > max_off {
            max_off = a[0][2].abs();
            p = 0;
            q = 2;
        }
        if a[1][2].abs() > max_off {
            max_off = a[1][2].abs();
            p = 1;
            q = 2;
        }
        if max_off < 1e-12 {
            break;
        }
        let tau = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        #[allow(clippy::needless_range_loop)]
        for r in 0..3 {
            if r != p && r != q {
                let arp = a[r][p];
                let arq = a[r][q];
                a[r][p] = c * arp - s * arq;
                a[p][r] = a[r][p];
                a[r][q] = s * arp + c * arq;
                a[q][r] = a[r][q];
            }
        }
        for row in &mut v {
            let vrp = row[p];
            let vrq = row[q];
            row[p] = c * vrp - s * vrq;
            row[q] = s * vrp + c * vrq;
        }
    }
    let mut best = 0usize;
    if a[1][1] > a[best][best] {
        best = 1;
    }
    if a[2][2] > a[best][best] {
        best = 2;
    }
    let vec = [v[0][best], v[1][best], v[2][best]];
    let nrm = (vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2]).sqrt();
    if nrm > 1e-12 {
        [vec[0] / nrm, vec[1] / nrm, vec[2] / nrm]
    } else {
        [1.0, 0.0, 0.0]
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
struct HopEdge {
    to: usize,
    dr: [f64; 3],
    d_nm: f64,
    abs_dot: f64,
    shift_z: i32,
}

struct SpeciesNetwork {
    centers: Vec<[f64; 3]>,
    dipoles: Vec<[f64; 3]>,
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
    let mut dipoles = Vec::new();
    let mut mol_indices = Vec::new();
    let mut normals = Vec::new();
    let mut r_bounds = Vec::new();
    for (midx, sp) in ft.mol_spans.iter().enumerate() {
        if roles[ft.mol_tmpl_id[midx]] == target_role {
            let (c, n, dip, rb) = mol_core_center_and_normal(positions, sp, cell);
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
fn compute_electrostatic_site_energies(
    positions: &[[f64; 3]],
    cell: Cell,
    ft: &FrameTopology,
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
    let erfc_rc = dynamol_cpu::spme::erfc_f64(alpha * rc) / rc;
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
                                let pot = dynamol_cpu::spme::erfc_f64(alpha * r) / r - erfc_rc;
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

struct SiteEnergyStats {
    site_energies_ev: Vec<f64>,
    mean_ev: f64,
    sigma_e_ev: f64,
    sigma_e_static_ev: f64,
    sigma_e_pol_ev: f64,
    mean_p_pol_ev: f64,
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
fn compute_polarizable_site_energies(
    positions: &[[f64; 3]],
    cell: Cell,
    ft: &FrameTopology,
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

#[inline]
fn pair_transfer_integral_ev(
    gi: usize,
    gj: usize,
    e: &HopEdge,
    ft: &FrameTopology,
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
    ext_coupling
        .and_then(|ex| {
            let k1 = format!("{gi}-{gj}");
            let k2 = format!("{gj}-{gi}");
            ex.pair_couplings_ev
                .get(&k1)
                .or_else(|| ex.pair_couplings_ev.get(&k2))
                .copied()
        })
        .unwrap_or_else(|| sym_v0 * (-cfg.beta_nm_inv * e.d_nm).exp() * e.abs_dot.max(0.05))
}

#[allow(clippy::too_many_arguments)]
fn run_marcus_kmc(
    net: &SpeciesNetwork,
    ft: &FrameTopology,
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
    ft: &FrameTopology,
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
#[allow(clippy::too_many_arguments)]
fn run_bipolar_device_kmc(
    cell: Cell,
    ft: &FrameTopology,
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
                let v_ij = ext_coupling
                    .and_then(|ex| {
                        ex.pair_couplings_ev
                            .get(&key_a)
                            .or_else(|| ex.pair_couplings_ev.get(&key_b))
                            .copied()
                    })
                    .unwrap_or_else(|| {
                        let v0 = ext_coupling
                            .and_then(|ex| {
                                ex.template_v0_ev
                                    .get(tmpl_i)
                                    .or_else(|| ex.template_v0_ev.get(tmpl_j))
                                    .copied()
                            })
                            .unwrap_or(cfg.v0_ev);
                        v0 * (-cfg.beta_nm_inv * e.d_nm).exp() * e.abs_dot.max(0.1)
                    });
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
    let coul_pref_ev_nm = F_ELEC_EV_NM / eps_r;
    let dyn_coul_u = |pos: [f64; 3],
                      q_self: f64,
                      self_is_hole: bool,
                      self_cid: usize,
                      h_sites: &[Option<usize>],
                      e_sites: &[Option<usize>]|
     -> f64 {
        let mut u = 0.0f64;
        for (ocid, &hs) in h_sites.iter().enumerate() {
            if self_is_hole && ocid == self_cid {
                continue;
            }
            if let Some(os) = hs {
                let op = d_net.centers[os];
                let d = mic_cell(cell, [pos[0] - op[0], pos[1] - op[1], pos[2] - op[2]]);
                let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(0.35);
                u += (q_self * 1.0) * coul_pref_ev_nm / r;
            }
        }
        for (ocid, &es) in e_sites.iter().enumerate() {
            if !self_is_hole && ocid == self_cid {
                continue;
            }
            if let Some(os) = es {
                let op = a_net.centers[os];
                let d = mic_cell(cell, [pos[0] - op[0], pos[1] - op[1], pos[2] - op[2]]);
                let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(0.35);
                u += (-q_self) * coul_pref_ev_nm / r;
            }
        }
        u
    };

    // Build D->A interface recombination map (reduced Langevin factor zeta = 0.05)
    let zeta_red = 0.05f64;
    let k_rec_0 = 2.0e10f64;
    let mut da_rec_adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); nd];
    for &(di, aj, d_min) in da_pairs {
        // Rate enhanced when d_min << r_C, scaled by non-Langevin reduction factor zeta_red
        let k_rec = zeta_red * k_rec_0 * (-d_min / 0.35).exp() * (r_coulomb_nm / 15.0).clamp(0.5, 2.0);
        da_rec_adj[di].push((aj, k_rec));
    }

    let lz_collect = cell.diagonal[2].max(2.0);
    let n_pairs = (cfg.kmc_carriers / 4).clamp(8, 32).min(da_pairs.len());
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

    for _ in 0..max_events {
        let mut k_sys = 0.0f64;
        let mut n_active_now = 0usize;
        // Precompute current Coulomb potential for each active carrier when --dynamic-coulomb is enabled
        let mut h_u0 = vec![0.0f64; n_seeded];
        let mut e_u0 = vec![0.0f64; n_seeded];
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
        // Hole hops + bimolecular recombination with adjacent occupied electron sites
        for (cid, &hs) in h_site.iter().enumerate() {
            if let Some(s) = hs {
                n_active_now += 1;
                for &(to, _, v_ij, base_dg, k_stat) in &h_adj[s] {
                    if occ_h[to].is_none() {
                        let k = if use_dyn_coul {
                            let u1 = dyn_coul_u(d_net.centers[to], 1.0, true, cid, &h_site, &e_site);
                            marcus_rate_s_inv(v_ij, lam_h, base_dg + (u1 - h_u0[cid]), cfg.temp_k)
                        } else {
                            k_stat
                        };
                        k_sys += k;
                    }
                }
                for &(aj, k_rec) in &da_rec_adj[s] {
                    if occ_e[aj].is_some() {
                        k_sys += k_rec;
                    }
                }
            }
        }
        // Electron hops
        for (cid, &es) in e_site.iter().enumerate() {
            if let Some(s) = es {
                n_active_now += 1;
                for &(to, _, v_ij, base_dg, k_stat) in &e_adj[s] {
                    if occ_e[to].is_none() {
                        let k = if use_dyn_coul {
                            let u1 = dyn_coul_u(a_net.centers[to], -1.0, false, cid, &h_site, &e_site);
                            marcus_rate_s_inv(v_ij, lam_e, base_dg + (u1 - e_u0[cid]), cfg.temp_k)
                        } else {
                            k_stat
                        };
                        k_sys += k;
                    }
                }
            }
        }
        if k_sys <= 0.0 || n_active_now == 0 {
            break;
        }
        // Exact Gillespie physical waiting time dt = -ln(u1) / k_sys
        let u1 = rng.next_f64().max(1e-15);
        let dt_s = -u1.ln() / k_sys;
        t_global_s += dt_s;
        active_time_sum_s += (n_active_now as f64) * dt_s;
        let t_ns = t_global_s * 1.0e9;

        let u2 = rng.next_f64() * k_sys;
        let mut acc = 0.0f64;
        let mut done = false;

        // Try hole hop or recombination
        for cid in 0..n_seeded {
            if let Some(s) = h_site[cid] {
                for &(to, dr, v_ij, base_dg, k_stat) in &h_adj[s] {
                    if occ_h[to].is_none() {
                        let k = if use_dyn_coul {
                            let u1 = dyn_coul_u(d_net.centers[to], 1.0, true, cid, &h_site, &e_site);
                            marcus_rate_s_inv(v_ij, lam_h, base_dg + (u1 - h_u0[cid]), cfg.temp_k)
                        } else {
                            k_stat
                        };
                        acc += k;
                        if acc >= u2 {
                            occ_h[s] = None;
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
                            done = true;
                            break;
                        }
                    }
                }
                if done {
                    break;
                }
                for &(aj, k_rec) in &da_rec_adj[s] {
                    if let Some(ecid) = occ_e[aj] {
                        acc += k_rec;
                        if acc >= u2 {
                            occ_h[s] = None;
                            occ_e[aj] = None;
                            h_site[cid] = None;
                            e_site[ecid] = None;
                            recombined += 2;
                            interface_recomb_events += 1;
                            if ecid == cid {
                                geminate_recomb_events += 1;
                            } else {
                                bimolecular_recomb_events += 1;
                            }
                            tof_events.push((t_ns, 0.0, collected, recombined));
                            done = true;
                            break;
                        }
                    }
                }
                if done {
                    break;
                }
            }
        }
        if done {
            continue;
        }
        // Try electron hop
        'e_pick: for cid in 0..n_seeded {
            if let Some(s) = e_site[cid] {
                for &(to, dr, v_ij, base_dg, k_stat) in &e_adj[s] {
                    if occ_e[to].is_none() {
                        let k = if use_dyn_coul {
                            let u1 = dyn_coul_u(a_net.centers[to], -1.0, false, cid, &h_site, &e_site);
                            marcus_rate_s_inv(v_ij, lam_e, base_dg + (u1 - e_u0[cid]), cfg.temp_k)
                        } else {
                            k_stat
                        };
                        acc += k;
                        if acc >= u2 {
                            occ_e[s] = None;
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
                            break 'e_pick;
                        }
                    }
                }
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

#[allow(clippy::too_many_arguments)]
fn build_tb_snapshot(
    step: u64,
    time_ps: f64,
    cell_vol_nm3: f64,
    net: &SpeciesNetwork,
    ft: &FrameTopology,
    site_stats: &SiteEnergyStats,
    transport: &TransportSpeciesResult,
    cfg: &MorphologyConfig,
    ext_coupling: Option<&ExternalCouplingTable>,
) -> TightBindingFrameSnapshot {
    let m = net.centers.len();
    let mut edges = Vec::with_capacity(net.n_undirected_edges);
    for i in 0..m {
        let gi = net.mol_indices[i];
        for e in &net.adj[i] {
            if i < e.to {
                let gj = net.mol_indices[e.to];
                let j_ev = pair_transfer_integral_ev(gi, gj, e, ft, cfg, ext_coupling);
                edges.push(TbEdge {
                    u: i,
                    v: e.to,
                    mol_u: gi,
                    mol_v: gj,
                    j_ev,
                    dr: e.dr,
                });
            }
        }
    }
    let site_energies_ev = if cfg.use_disorder {
        site_stats.site_energies_ev.clone()
    } else {
        vec![0.0; m]
    };
    TightBindingFrameSnapshot {
        step,
        time_ps,
        temp_k: cfg.temp_k,
        cell_vol_nm3,
        mol_indices: net.mol_indices.clone(),
        site_energies_ev,
        edges,
        mu_marcus_iso_cm2_vs: transport.mu_iso_cm2_vs,
        mu_marcus_z_cm2_vs: transport.mu_z_cm2_vs,
    }
}

/// Implicit QL eigensolver on a symmetric tridiagonal matrix `(d, e)` where `e[0..n-1]` are
/// off-diagonals `T_{i, i+1}` and `e[n-1] == 0.0`. Accumulates orthogonal matrix into columns of `z`.
fn tridiag_ql(d: &mut [f64], e: &mut [f64], mut z: Option<&mut [Vec<f64>]>) {
    let n = d.len();
    if n == 0 {
        return;
    }
    for l in 0..n {
        let mut iter = 0usize;
        loop {
            let mut m = l;
            while m + 1 < n {
                let dd = d[m].abs() + d[m + 1].abs();
                if e[m].abs() <= 1e-14 * dd.max(1e-30) {
                    break;
                }
                m += 1;
            }
            if m == l || iter >= 80 {
                break;
            }
            iter += 1;
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let mut r = g.hypot(1.0);
            g = d[m] - d[l] + e[l] / (g + if g >= 0.0 { r } else { -r });
            let mut s = 1.0f64;
            let mut c = 1.0f64;
            let mut p = 0.0f64;
            let mut broke = false;
            for i in (l..m).rev() {
                let f = s * e[i];
                let b = c * e[i];
                r = f.hypot(g);
                e[i + 1] = r;
                if r == 0.0 {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    broke = true;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                if let Some(ref mut zv) = z {
                    for row in zv.iter_mut() {
                        let tmp = row[i + 1];
                        row[i + 1] = s * row[i] + c * tmp;
                        row[i] = c * row[i] - s * tmp;
                    }
                }
            }
            if !broke {
                d[l] -= p;
                e[l] = g;
                e[m] = 0.0;
            }
        }
    }
}

/// Exact dense real-symmetric eigensolver via Householder tridiagonalization + implicit QL.
/// Returns sorted `(evals, evecs)` where `evecs[state_idx][site_idx]`.
#[allow(clippy::needless_range_loop)]
fn symmetric_eigen_exact(mut a: Vec<Vec<f64>>) -> (Vec<f64>, Vec<Vec<f64>>) {
    let n = a.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    if n == 1 {
        return (vec![a[0][0]], vec![vec![1.0]]);
    }
    let mut d = vec![0.0f64; n];
    let mut e = vec![0.0f64; n];
    for i in (1..n).rev() {
        let l = i - 1;
        let mut h = 0.0f64;
        let scale: f64 = a[i][..=l].iter().map(|v| v.abs()).sum();
        if l > 0 && scale > 0.0 {
            let inv_s = 1.0 / scale;
            for k in 0..=l {
                a[i][k] *= inv_s;
                h += a[i][k] * a[i][k];
            }
            let f = a[i][l];
            let g = if f >= 0.0 { -h.sqrt() } else { h.sqrt() };
            e[i] = scale * g;
            h -= f * g;
            a[i][l] = f - g;
            let mut ff = 0.0f64;
            for j in 0..=l {
                a[j][i] = a[i][j] / h;
                let mut g = 0.0f64;
                for k in 0..=j {
                    g += a[j][k] * a[i][k];
                }
                for k in (j + 1)..=l {
                    g += a[k][j] * a[i][k];
                }
                e[j] = g / h;
                ff += e[j] * a[i][j];
            }
            let hh = ff / (h + h);
            for j in 0..=l {
                let f = a[i][j];
                let g = e[j] - hh * f;
                e[j] = g;
                for k in 0..=j {
                    a[j][k] -= f * e[k] + g * a[i][k];
                }
            }
        } else {
            e[i] = a[i][l];
        }
        d[i] = h;
    }
    d[0] = 0.0;
    e[0] = 0.0;
    for i in 0..n {
        if d[i] != 0.0 {
            for j in 0..i {
                let mut g = 0.0f64;
                for k in 0..i {
                    g += a[i][k] * a[k][j];
                }
                for k in 0..i {
                    a[k][j] -= g * a[k][i];
                }
            }
        }
        d[i] = a[i][i];
        a[i][i] = 1.0;
        for j in 0..i {
            a[j][i] = 0.0;
            a[i][j] = 0.0;
        }
    }
    for i in 0..(n - 1) {
        e[i] = e[i + 1];
    }
    e[n - 1] = 0.0;
    tridiag_ql(&mut d, &mut e, Some(&mut a));

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&x, &y| d[x].total_cmp(&d[y]));
    let evals = order.iter().map(|&k| d[k]).collect();
    let evecs = order
        .iter()
        .map(|&col| (0..n).map(|row| a[row][col]).collect())
        .collect();
    (evals, evecs)
}

/// Reorthogonalized Lanczos eigensolver for large sparse molecular tight-binding networks (`M > 450`).
#[allow(dead_code)]
fn symmetric_eigen_lanczos(n: usize, diag: &[f64], edges: &[TbEdge], max_vecs: usize) -> (Vec<f64>, Vec<Vec<f64>>) {
    let m = n.min(max_vecs.max(16));
    let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for edge in edges {
        let h_uv = -edge.j_ev;
        adj[edge.u].push((edge.v, h_uv));
        adj[edge.v].push((edge.u, h_uv));
    }

    let mut q_basis: Vec<Vec<f64>> = Vec::with_capacity(m);
    let mut q0 = vec![0.0f64; n];
    // Deterministic smooth broadband initial vector weighted slightly toward low-energy sites
    let mut norm2 = 0.0f64;
    for (i, q_val) in q0.iter_mut().enumerate() {
        let phase = ((i as f64) * 1.272_019_649_514).cos() + 0.37 * ((i as f64) * 0.713).sin();
        *q_val = 1.0 + 0.25 * phase;
        norm2 += *q_val * *q_val;
    }
    let inv_n = 1.0 / norm2.sqrt().max(1e-30);
    for v in &mut q0 {
        *v *= inv_n;
    }
    q_basis.push(q0);

    let mut alpha = vec![0.0f64; m];
    let mut beta = vec![0.0f64; m];
    let mut k_actual = 0usize;

    for j in 0..m {
        let qj = &q_basis[j];
        let mut w = vec![0.0f64; n];
        for i in 0..n {
            let mut sum = diag[i] * qj[i];
            for &(nb, h_ij) in &adj[i] {
                sum += h_ij * qj[nb];
            }
            w[i] = sum;
        }
        let a_j: f64 = w.iter().zip(qj.iter()).map(|(&wi, &qi)| wi * qi).sum();
        alpha[j] = a_j;
        k_actual = j + 1;
        if j + 1 == m {
            break;
        }
        // Full Gram-Schmidt reorthogonalization
        for qi in &q_basis {
            let dot: f64 = w.iter().zip(qi.iter()).map(|(&wi, &qik)| wi * qik).sum();
            for (wi, &qik) in w.iter_mut().zip(qi.iter()) {
                *wi -= dot * qik;
            }
        }
        let b_j = w.iter().map(|v| v * v).sum::<f64>().sqrt();
        if b_j < 1e-12 {
            break;
        }
        beta[j] = b_j;
        let inv_b = 1.0 / b_j;
        for wi in &mut w {
            *wi *= inv_b;
        }
        q_basis.push(w);
    }

    let mut d = alpha[..k_actual].to_vec();
    let mut e = vec![0.0f64; k_actual];
    let n_off = k_actual.saturating_sub(1);
    e[..n_off].copy_from_slice(&beta[..n_off]);
    let mut z = vec![vec![0.0f64; k_actual]; k_actual];
    for (i, row) in z.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    tridiag_ql(&mut d, &mut e, Some(&mut z));

    let mut order: Vec<usize> = (0..k_actual).collect();
    order.sort_by(|&x, &y| d[x].total_cmp(&d[y]));
    let evals: Vec<f64> = order.iter().map(|&k| d[k]).collect();
    let mut evecs = Vec::with_capacity(k_actual);
    for &col in &order {
        let mut psi = vec![0.0f64; n];
        for (j, qj) in q_basis.iter().enumerate() {
            let coef = z[j][col];
            for (p, &qji) in psi.iter_mut().zip(qj.iter()) {
                *p += coef * qji;
            }
        }
        let nrm = psi.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-30);
        for p in &mut psi {
            *p /= nrm;
        }
        evecs.push(psi);
    }
    (evals, evecs)
}

/// Closed-form complex Chebyshev coefficients `c_m` of the Lorentzian kernel
/// `f(y) = 2 / ((a * y + b - e0)^2 + gamma^2)` on `y in [-1, 1]`.
/// Uses the exact Green's function expansion `1/(z - y) = (1/sqrt(z^2 - 1)) [1 + 2 sum_{m>=1} s^m T_m(y)]`
/// with branch selection `|s| < 1`.
fn lorentzian_cheb_moments(a: f64, b: f64, e0: f64, gamma_ev: f64, cheb_order: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; cheb_order];
    if cheb_order == 0 || a <= 0.0 || gamma_ev <= 0.0 {
        return out;
    }
    let x0 = (e0 - b) / a;
    let eta = (gamma_ev / a).max(1e-12);
    let u_re = x0 * x0 - eta * eta - 1.0;
    let u_im = 2.0 * x0 * eta;
    let u_mag = u_re.hypot(u_im);
    let w_re0 = (0.5 * (u_mag + u_re)).max(0.0).sqrt();
    let w_im0 = (0.5 * (u_mag - u_re)).max(0.0).sqrt().copysign(u_im);
    let s1_re = x0 - w_re0;
    let s1_im = eta - w_im0;
    let s2_re = x0 + w_re0;
    let s2_im = eta + w_im0;
    let (w_re, w_im, s_re, s_im) = if s1_re * s1_re + s1_im * s1_im <= s2_re * s2_re + s2_im * s2_im {
        (w_re0, w_im0, s1_re, s1_im)
    } else {
        (-w_re0, -w_im0, s2_re, s2_im)
    };
    let w_n2 = (w_re * w_re + w_im * w_im).max(1e-30);
    let mut cur_re = w_re / w_n2;
    let mut cur_im = -w_im / w_n2;
    let pref = 2.0 / (a * gamma_ev);
    out[0] = pref * (-cur_im);
    for slot in out.iter_mut().skip(1) {
        let next_re = cur_re * s_re - cur_im * s_im;
        let next_im = cur_re * s_im + cur_im * s_re;
        cur_re = next_re;
        cur_im = next_im;
        *slot = 2.0 * pref * (-cur_im);
    }
    out
}

fn default_omega_grid_ev() -> Vec<f64> {
    (0..=20).map(|k| (k as f64) * 0.02).collect()
}

struct KpmCompSpectraOut {
    z_by_t: Vec<f64>,
    num_by_t_axes: Vec<[f64; 3]>,
    num_by_w_axes: Vec<[f64; 3]>,
    e_band_min: f64,
    dos_energies: Vec<f64>,
    dos_vals: Vec<f64>,
}

/// Linear-scaling Kernel Polynomial Method (KPM-TLT) solver evaluating DOS, multi-temperature
/// TLT denominators & current-current numerators, and Kubo-Greenwood frequency conductivity
/// numerators in a single Chebyshev matrix-vector pass.
#[allow(clippy::too_many_arguments)]
fn solve_component_tlt_kpm_spectra(
    mc: usize,
    diag: &[f64],
    edges: &[TbEdge],
    temps_k: &[f64],
    omega_grid_ev: &[f64],
    tau_ps: f64,
    cheb_order: usize,
    n_vecs: usize,
    seed: u64,
) -> KpmCompSpectraOut {
    let cheb_order = cheb_order.clamp(32, 2048);
    let n_vecs = n_vecs.max(4);
    let n_t = temps_k.len().max(1);
    let n_w = omega_grid_ev.len();
    let max_temp = temps_k.iter().copied().fold(300.0, f64::max).max(1.0);
    let kbt_max = KB_EV_K * max_temp;
    let gamma_ev = HBAR_EV_PS / tau_ps.max(1e-4);

    let mut adj: Vec<Vec<(usize, f64, [f64; 3])>> = vec![Vec::new(); mc];
    let mut abs_row_sum = vec![0.0f64; mc];
    for e in edges {
        let h_uv = -e.j_ev;
        adj[e.u].push((e.v, h_uv, e.dr));
        adj[e.v].push((e.u, h_uv, [-e.dr[0], -e.dr[1], -e.dr[2]]));
        abs_row_sum[e.u] += h_uv.abs();
        abs_row_sum[e.v] += h_uv.abs();
    }

    let mut e_lo = f64::INFINITY;
    let mut e_hi = f64::NEG_INFINITY;
    for i in 0..mc {
        e_lo = e_lo.min(diag[i] - abs_row_sum[i]);
        e_hi = e_hi.max(diag[i] + abs_row_sum[i]);
    }
    let span = (e_hi - e_lo).max(0.1);
    let pad = 0.03 * span;
    let e_min = e_lo - pad;
    let e_max = e_hi + pad;
    let a = 0.5 * (e_max - e_min);
    let b = 0.5 * (e_max + e_min);
    if !(a.is_finite() && a > 1e-12) {
        return KpmCompSpectraOut {
            z_by_t: vec![mc as f64; n_t],
            num_by_t_axes: vec![[0.0; 3]; n_t],
            num_by_w_axes: vec![[0.0; 3]; n_w],
            e_band_min: e_lo,
            dos_energies: Vec::new(),
            dos_vals: Vec::new(),
        };
    }
    let inv_a = 1.0 / a;

    let apply_htilde = |x: &[f64], y: &mut [f64]| {
        for i in 0..mc {
            let mut sum = (diag[i] - b) * x[i];
            for &(nb, h_ij, _) in &adj[i] {
                sum += h_ij * x[nb];
            }
            y[i] = sum * inv_a;
        }
    };

    let apply_a_axis = |axis: usize, x: &[f64], y: &mut [f64]| {
        for i in 0..mc {
            let mut sum = 0.0f64;
            for &(nb, h_ij, dr) in &adj[i] {
                sum += dr[axis] * h_ij * x[nb];
            }
            y[i] = sum;
        }
    };

    let np1 = (cheb_order + 1) as f64;
    let theta = PI / np1;
    let cot_theta = theta.cos() / theta.sin();
    let jackson: Vec<f64> = (0..cheb_order)
        .map(|m| {
            let mf = m as f64;
            ((np1 - mf) * (mf * theta).cos() + (mf * theta).sin() * cot_theta) / np1
        })
        .collect();

    // Pass 1: DOS & active band edge
    let mu_sum: Vec<f64> = (0..n_vecs)
        .into_par_iter()
        .map(|rv| {
            let mut rng = SplitMix64(seed ^ ((rv as u64).wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
            let r_vec: Vec<f64> = (0..mc)
                .map(|_| if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 })
                .collect();
            let mut mu_loc = vec![0.0f64; cheb_order];
            let mut t0 = r_vec.clone();
            let mut t1 = vec![0.0f64; mc];
            let mut t2 = vec![0.0f64; mc];
            apply_htilde(&t0, &mut t1);
            mu_loc[0] = r_vec.iter().zip(&t0).map(|(&a, &b)| a * b).sum();
            if cheb_order > 1 {
                mu_loc[1] = r_vec.iter().zip(&t1).map(|(&a, &b)| a * b).sum();
            }
            for slot in mu_loc.iter_mut().take(cheb_order).skip(2) {
                apply_htilde(&t1, &mut t2);
                let mut dot = 0.0f64;
                for i in 0..mc {
                    let v = 2.0 * t2[i] - t0[i];
                    t2[i] = v;
                    dot += r_vec[i] * v;
                }
                *slot = dot;
                std::mem::swap(&mut t0, &mut t1);
                std::mem::swap(&mut t1, &mut t2);
            }
            mu_loc
        })
        .reduce(
            || vec![0.0f64; cheb_order],
            |mut acc, v| {
                for (a, b) in acc.iter_mut().zip(v) {
                    *a += b;
                }
                acc
            },
        );
    let mu_avg: Vec<f64> = mu_sum.into_iter().map(|s| s / (n_vecs as f64)).collect();

    let n_e = cheb_order.max(128);
    let mut dos_energies = Vec::with_capacity(n_e);
    let mut dos_vals = Vec::with_capacity(n_e);
    let mut e_band_min = e_lo;
    let mut found_band = false;
    for k in (0..n_e).rev() {
        let xk = (PI * ((k as f64) + 0.5) / (n_e as f64)).cos();
        let ek = b + a * xk;
        let mut s = jackson[0] * mu_avg[0];
        let mut tm2 = 1.0f64;
        let mut tm1 = xk;
        if cheb_order > 1 {
            s += 2.0 * jackson[1] * mu_avg[1] * tm1;
        }
        for m in 2..cheb_order {
            let tm = 2.0 * xk * tm1 - tm2;
            s += 2.0 * jackson[m] * mu_avg[m] * tm;
            tm2 = tm1;
            tm1 = tm;
        }
        let w_k = (s / (n_e as f64)).max(0.0);
        let g_k = w_k * (n_e as f64) / (PI * a * (1.0 - xk * xk).sqrt().max(1e-12));
        let band_thresh = (1e-4 * (mc as f64) / (n_e as f64)).min(1e-2 / (n_e as f64));
        if !found_band && w_k > band_thresh {
            e_band_min = ek;
            found_band = true;
        }
        dos_energies.push(ek);
        dos_vals.push(g_k);
    }

    let sigma_k = PI * a / (cheb_order as f64);
    let e_win_lo = (e_band_min - 4.0 * sigma_k).max(e_min + 1e-4 * a);
    let mut e_win_hi = (e_band_min + 8.0 * kbt_max).min(e_max - 1e-4 * a);
    if e_win_hi <= e_win_lo {
        e_win_hi = (e_win_lo + 4.0 * kbt_max).min(e_max - 1e-4 * a);
    }
    let n_q = (((e_win_hi - e_win_lo) / (0.5 * sigma_k)).ceil() as usize).clamp(32, 160);
    let de_q = (e_win_hi - e_win_lo) / (n_q as f64);
    let e_q_grid: Vec<f64> = (0..n_q)
        .map(|q| e_win_lo + ((q as f64) + 0.5) * de_q)
        .collect();

    let mut d_qm = vec![vec![0.0f64; cheb_order]; n_q];
    for q in 0..n_q {
        let xq = ((e_q_grid[q] - b) * inv_a).clamp(-0.9999, 0.9999);
        let denom = PI * a * (1.0 - xq * xq).sqrt().max(1e-12);
        let mut tm2 = 1.0f64;
        let mut tm1 = xq;
        d_qm[q][0] = jackson[0] / denom;
        if cheb_order > 1 {
            d_qm[q][1] = 2.0 * jackson[1] * tm1 / denom;
        }
        for m in 2..cheb_order {
            let tm = 2.0 * xq * tm1 - tm2;
            d_qm[q][m] = 2.0 * jackson[m] * tm / denom;
            tm2 = tm1;
            tm1 = tm;
        }
    }

    let apply_jackson_to_lorentz = gamma_ev < 0.5 * sigma_k;
    let c0_qm: Vec<Vec<f64>> = e_q_grid
        .iter()
        .map(|&eq| {
            let mut m = lorentzian_cheb_moments(a, b, eq, gamma_ev, cheb_order);
            if apply_jackson_to_lorentz {
                for (dst, &jk) in m.iter_mut().zip(&jackson) {
                    *dst *= jk;
                }
            }
            m
        })
        .collect();
    let cw_qm: Vec<Vec<Vec<f64>>> = omega_grid_ev
        .iter()
        .map(|&hw| {
            e_q_grid
                .iter()
                .map(|&eq| {
                    let mut m = lorentzian_cheb_moments(a, b, eq + hw, gamma_ev, cheb_order);
                    if apply_jackson_to_lorentz {
                        for (dst, &jk) in m.iter_mut().zip(&jackson) {
                            *dst *= jk;
                        }
                    }
                    m
                })
                .collect()
        })
        .collect();

    let (dos_r_avg, jj_avg) = (0..n_vecs)
        .into_par_iter()
        .map(|rv| {
            let mut rng = SplitMix64(seed ^ ((rv as u64).wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
            let r_vec: Vec<f64> = (0..mc)
                .map(|_| if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 })
                .collect();

            let mut psi_q = vec![vec![0.0f64; mc]; n_q];
            let mut t0 = r_vec.clone();
            let mut t1 = vec![0.0f64; mc];
            let mut t2 = vec![0.0f64; mc];
            for (dq, pq) in d_qm.iter().zip(&mut psi_q) {
                let d0 = dq[0];
                for (dst, &v) in pq.iter_mut().zip(&t0) {
                    *dst += d0 * v;
                }
            }
            if cheb_order > 1 {
                apply_htilde(&t0, &mut t1);
                for (dq, pq) in d_qm.iter().zip(&mut psi_q) {
                    let d1 = dq[1];
                    for (dst, &v) in pq.iter_mut().zip(&t1) {
                        *dst += d1 * v;
                    }
                }
            }
            for m in 2..cheb_order {
                apply_htilde(&t1, &mut t2);
                for i in 0..mc {
                    t2[i] = 2.0 * t2[i] - t0[i];
                }
                for (dq, pq) in d_qm.iter().zip(&mut psi_q) {
                    let dm = dq[m];
                    for (dst, &v) in pq.iter_mut().zip(&t2) {
                        *dst += dm * v;
                    }
                }
                std::mem::swap(&mut t0, &mut t1);
                std::mem::swap(&mut t1, &mut t2);
            }

            let dos_r: Vec<f64> = psi_q
                .iter()
                .map(|pq| r_vec.iter().zip(pq).map(|(&ri, &pi)| ri * pi).sum())
                .collect();

            let mut phi_all_q = vec![vec![0.0f64; mc]; n_q];
            let mut jj_axes = vec![vec![vec![0.0f64; cheb_order]; n_q]; 3];
            for (axis, jj_axis) in jj_axes.iter_mut().enumerate().take(3) {
                for (pq, phq) in psi_q.iter().zip(&mut phi_all_q) {
                    apply_a_axis(axis, pq, phq);
                }
                apply_a_axis(axis, &r_vec, &mut t0);
                for (phq, jj) in phi_all_q.iter().zip(jj_axis.iter_mut()) {
                    jj[0] = phq.iter().zip(&t0).map(|(&p, &v)| p * v).sum();
                }
                if cheb_order > 1 {
                    apply_htilde(&t0, &mut t1);
                    for (phq, jj) in phi_all_q.iter().zip(jj_axis.iter_mut()) {
                        jj[1] = phq.iter().zip(&t1).map(|(&p, &v)| p * v).sum();
                    }
                }
                for m in 2..cheb_order {
                    apply_htilde(&t1, &mut t2);
                    for i in 0..mc {
                        t2[i] = 2.0 * t2[i] - t0[i];
                    }
                    for (phq, jj) in phi_all_q.iter().zip(jj_axis.iter_mut()) {
                        jj[m] = phq.iter().zip(&t2).map(|(&p, &v)| p * v).sum();
                    }
                    std::mem::swap(&mut t0, &mut t1);
                    std::mem::swap(&mut t1, &mut t2);
                }
            }
            (dos_r, jj_axes)
        })
        .reduce(
            || (vec![0.0f64; n_q], vec![vec![vec![0.0f64; cheb_order]; n_q]; 3]),
            |mut acc, item| {
                for (a, b) in acc.0.iter_mut().zip(item.0) {
                    *a += b;
                }
                for ax in 0..3 {
                    for q in 0..n_q {
                        for m in 0..cheb_order {
                            acc.1[ax][q][m] += item.1[ax][q][m];
                        }
                    }
                }
                acc
            },
        );

    let inv_r = 1.0 / (n_vecs as f64);
    let dos_avg: Vec<f64> = dos_r_avg.into_iter().map(|v| v * inv_r).collect();

    let mut z_by_t = vec![0.0f64; n_t];
    let mut num_by_t_axes = vec![[0.0f64; 3]; n_t];
    for (ti, &temp_k) in temps_k.iter().enumerate() {
        let kbt_ev = (KB_EV_K * temp_k.max(1.0)).max(1e-6);
        let mut z_t = 0.0f64;
        let mut n_ax = [0.0f64; 3];
        for q in 0..n_q {
            let wq = de_q * (-(e_q_grid[q] - e_band_min) / kbt_ev).exp();
            z_t += wq * dos_avg[q];
            for ax in 0..3 {
                let s_q: f64 = c0_qm[q]
                    .iter()
                    .zip(&jj_avg[ax][q])
                    .map(|(&c, &m)| c * m * inv_r)
                    .sum();
                n_ax[ax] += wq * s_q;
            }
        }
        z_by_t[ti] = z_t.max(0.0);
        num_by_t_axes[ti] = [n_ax[0].max(0.0), n_ax[1].max(0.0), n_ax[2].max(0.0)];
    }

    let kbt0 = (KB_EV_K * temps_k.first().copied().unwrap_or(300.0).max(1.0)).max(1e-6);
    let boltz0: Vec<f64> = e_q_grid
        .iter()
        .map(|&eq| de_q * (-(eq - e_band_min) / kbt0).exp())
        .collect();
    let mut num_by_w_axes = vec![[0.0f64; 3]; n_w];
    for wi in 0..n_w {
        let mut n_ax = [0.0f64; 3];
        for q in 0..n_q {
            let wq = boltz0[q];
            for ax in 0..3 {
                let s_q: f64 = cw_qm[wi][q]
                    .iter()
                    .zip(&jj_avg[ax][q])
                    .map(|(&c, &m)| c * m * inv_r)
                    .sum();
                n_ax[ax] += wq * s_q;
            }
        }
        num_by_w_axes[wi] = [n_ax[0].max(0.0), n_ax[1].max(0.0), n_ax[2].max(0.0)];
    }

    KpmCompSpectraOut {
        z_by_t,
        num_by_t_axes,
        num_by_w_axes,
        e_band_min,
        dos_energies,
        dos_vals,
    }
}

/// Linear-scaling Kernel Polynomial Method (KPM) Kubo-TLT solver for a single connected component
/// using Jackson-damped Chebyshev expansion and Hutchinson Rademacher random vectors.
#[allow(dead_code)]
#[allow(clippy::too_many_arguments)]
fn solve_component_tlt_kpm(
    mc: usize,
    diag: &[f64],
    edges: &[TbEdge],
    temp_k: f64,
    tau_ps: f64,
    cheb_order: usize,
    n_vecs: usize,
    seed: u64,
) -> (f64, [f64; 3], f64, Vec<f64>, Vec<f64>) {
    let out = solve_component_tlt_kpm_spectra(
        mc,
        diag,
        edges,
        &[temp_k],
        &[],
        tau_ps,
        cheb_order,
        n_vecs,
        seed,
    );
    (
        out.z_by_t[0],
        out.num_by_t_axes[0],
        out.e_band_min,
        out.dos_energies,
        out.dos_vals,
    )
}

struct FrameTltSpectraOut {
    l_loc_nm: f64,
    l_loc_z_nm: f64,
    mu_tlt_iso: f64,
    mu_tlt_z: f64,
    ipr_avg: f64,
    used_kpm: bool,
    max_mc: usize,
    dos_e: Vec<f64>,
    dos_v: Vec<f64>,
    sigma_omega: Vec<TltConductivityPoint>,
    temp_scan: Vec<TltTempPoint>,
}

/// Solves a single-frame tight-binding Hamiltonian via exact connected-component decomposition
/// and KPM-TLT for giant clusters (`M_c > kpm_threshold`), returning base TLT mobility alongside
/// full Kubo-Greenwood frequency-dependent conductivity `sigma(omega)` and multi-temperature `mu_TLT(T)`.
#[allow(clippy::too_many_arguments)]
fn solve_frame_tlt_with_spectra(
    snap: &TightBindingFrameSnapshot,
    tau_vib_ps: f64,
    kpm_threshold: usize,
    kpm_order: usize,
    kpm_vecs: usize,
    extra_temps_k: &[f64],
    omega_grid_ev: &[f64],
    seed: u64,
) -> FrameTltSpectraOut {
    let m = snap.mol_indices.len();
    let base_temp = if snap.temp_k > 1.0 { snap.temp_k } else { 300.0 };
    let mut temps_all = vec![base_temp];
    for &t in extra_temps_k {
        if t.is_finite() && t > 1.0 {
            temps_all.push(t);
        }
    }
    let n_t = temps_all.len();
    let n_w = omega_grid_ev.len();
    if m < 2 || snap.edges.is_empty() {
        return FrameTltSpectraOut {
            l_loc_nm: 0.0,
            l_loc_z_nm: 0.0,
            mu_tlt_iso: 0.0,
            mu_tlt_z: 0.0,
            ipr_avg: 1.0,
            used_kpm: false,
            max_mc: m.min(1),
            dos_e: Vec::new(),
            dos_v: Vec::new(),
            sigma_omega: omega_grid_ev
                .iter()
                .map(|&hw| TltConductivityPoint {
                    hbar_omega_ev: hw,
                    omega_rad_ps: hw / HBAR_EV_PS,
                    wavenumber_cm_inv: hw * 8065.54429,
                    mu1_iso_cm2_vs: 0.0,
                    mu1_z_cm2_vs: 0.0,
                    sigma1_iso_s_cm: 0.0,
                    sigma1_z_s_cm: 0.0,
                })
                .collect(),
            temp_scan: extra_temps_k
                .iter()
                .map(|&tk| TltTempPoint {
                    temp_k: tk,
                    l_loc_nm: 0.0,
                    l_loc_z_nm: 0.0,
                    mu_tlt_iso_cm2_vs: 0.0,
                    mu_tlt_z_cm2_vs: 0.0,
                })
                .collect(),
        };
    }

    let mut adj: Vec<Vec<(usize, &TbEdge)>> = vec![Vec::new(); m];
    for e in &snap.edges {
        adj[e.u].push((e.v, e));
        adj[e.v].push((e.u, e));
    }

    let mut visited = vec![false; m];
    let mut comp_id = vec![0usize; m];
    let mut comp_local = vec![0usize; m];
    let mut comps: Vec<Vec<usize>> = Vec::new();
    let mut q = VecDeque::new();
    for start in 0..m {
        if visited[start] {
            continue;
        }
        let cid = comps.len();
        visited[start] = true;
        q.push_back(start);
        let mut nodes = Vec::new();
        while let Some(u) = q.pop_front() {
            comp_id[u] = cid;
            comp_local[u] = nodes.len();
            nodes.push(u);
            for &(v, _) in &adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    q.push_back(v);
                }
            }
        }
        comps.push(nodes);
    }

    let mut comp_edges: Vec<Vec<TbEdge>> = vec![Vec::new(); comps.len()];
    for e in &snap.edges {
        let cid = comp_id[e.u];
        comp_edges[cid].push(TbEdge {
            u: comp_local[e.u],
            v: comp_local[e.v],
            mol_u: e.mol_u,
            mol_v: e.mol_v,
            j_ev: e.j_ev,
            dr: e.dr,
        });
    }

    let tau_ps = tau_vib_ps.max(1e-4);
    let gamma_ev = HBAR_EV_PS / tau_ps;
    let gamma2 = gamma_ev * gamma_ev;

    struct StateTerm {
        e_ev: f64,
        ipr: f64,
        s_axes: [f64; 3],
        s_w_axes: Vec<[f64; 3]>,
    }
    let mut state_terms: Vec<StateTerm> = Vec::with_capacity(m);
    struct KpmCompAccum {
        z_by_t: Vec<f64>,
        num_by_t_axes: Vec<[f64; 3]>,
        num_by_w_axes: Vec<[f64; 3]>,
        e_band_min: f64,
        mc: usize,
    }
    let mut kpm_terms: Vec<KpmCompAccum> = Vec::new();
    let mut used_kpm = false;
    let mut max_mc = 1usize;
    let mut kpm_dos_e: Vec<f64> = Vec::new();
    let mut kpm_dos_v: Vec<f64> = Vec::new();
    let mut e_min = f64::INFINITY;

    for (cid, nodes) in comps.iter().enumerate() {
        let mc = nodes.len();
        max_mc = max_mc.max(mc);
        if mc == 1 {
            let e0 = snap.site_energies_ev[nodes[0]];
            e_min = e_min.min(e0);
            state_terms.push(StateTerm {
                e_ev: e0,
                ipr: 1.0,
                s_axes: [0.0; 3],
                s_w_axes: vec![[0.0; 3]; n_w],
            });
            continue;
        }
        let c_edges = &comp_edges[cid];
        if mc > kpm_threshold {
            used_kpm = true;
            let c_diag: Vec<f64> = nodes.iter().map(|&gi| snap.site_energies_ev[gi]).collect();
            let kout = solve_component_tlt_kpm_spectra(
                mc,
                &c_diag,
                c_edges,
                &temps_all,
                omega_grid_ev,
                tau_ps,
                kpm_order,
                kpm_vecs,
                seed ^ ((cid as u64).wrapping_add(1).wrapping_mul(0x517C_C1B7_2722_0A95)),
            );
            e_min = e_min.min(kout.e_band_min);
            kpm_terms.push(KpmCompAccum {
                z_by_t: kout.z_by_t,
                num_by_t_axes: kout.num_by_t_axes,
                num_by_w_axes: kout.num_by_w_axes,
                e_band_min: kout.e_band_min,
                mc,
            });
            if kpm_dos_v.is_empty() && !kout.dos_energies.is_empty() {
                kpm_dos_e = kout.dos_energies;
                kpm_dos_v = kout.dos_vals;
            }
            continue;
        }
        let mut a = vec![vec![0.0f64; mc]; mc];
        for (li, &gi) in nodes.iter().enumerate() {
            a[li][li] = snap.site_energies_ev[gi];
        }
        for e in c_edges {
            let h_uv = -e.j_ev;
            a[e.u][e.v] = h_uv;
            a[e.v][e.u] = h_uv;
        }
        let (evals, evecs) = symmetric_eigen_exact(a);

        let k_states = evals.len();
        if k_states == 0 {
            continue;
        }
        e_min = e_min.min(evals[0]);

        let mut comp_s = vec![[0.0f64; 3]; k_states];
        let mut comp_sw = vec![vec![[0.0f64; 3]; n_w]; k_states];
        let mut cx = vec![0.0f64; mc];
        let mut cy = vec![0.0f64; mc];
        let mut cz = vec![0.0f64; mc];
        for (m_idx, psi_m) in evecs.iter().enumerate() {
            cx.fill(0.0);
            cy.fill(0.0);
            cz.fill(0.0);
            for edge in c_edges {
                let h_uv = -edge.j_ev;
                let pm_v = psi_m[edge.v];
                let pm_u = psi_m[edge.u];
                cx[edge.u] += edge.dr[0] * h_uv * pm_v;
                cy[edge.u] += edge.dr[1] * h_uv * pm_v;
                cz[edge.u] += edge.dr[2] * h_uv * pm_v;
                cx[edge.v] -= edge.dr[0] * h_uv * pm_u;
                cy[edge.v] -= edge.dr[1] * h_uv * pm_u;
                cz[edge.v] -= edge.dr[2] * h_uv * pm_u;
            }
            let em = evals[m_idx];
            for (n_idx, psi_n) in evecs.iter().enumerate() {
                if n_idx == m_idx {
                    continue;
                }
                let de = em - evals[n_idx];
                let mut dot_x = 0.0f64;
                let mut dot_y = 0.0f64;
                let mut dot_z = 0.0f64;
                for i in 0..mc {
                    let pn = psi_n[i];
                    dot_x += pn * cx[i];
                    dot_y += pn * cy[i];
                    dot_z += pn * cz[i];
                }
                let dx2 = dot_x * dot_x;
                let dy2 = dot_y * dot_y;
                let dz2 = dot_z * dot_z;
                let inv_denom = 2.0 / (de * de + gamma2);
                comp_s[n_idx][0] += inv_denom * dx2;
                comp_s[n_idx][1] += inv_denom * dy2;
                comp_s[n_idx][2] += inv_denom * dz2;
                for (wi, &hw) in omega_grid_ev.iter().enumerate() {
                    let dw = de - hw;
                    let w_den = 2.0 / (dw * dw + gamma2);
                    comp_sw[n_idx][wi][0] += w_den * dx2;
                    comp_sw[n_idx][wi][1] += w_den * dy2;
                    comp_sw[n_idx][wi][2] += w_den * dz2;
                }
            }
        }

        for (n_idx, psi_n) in evecs.iter().enumerate() {
            let p4: f64 = psi_n.iter().map(|&c| { let c2 = c * c; c2 * c2 }).sum();
            let ipr = if p4 > 0.0 { 1.0 / p4 } else { 1.0 };
            state_terms.push(StateTerm {
                e_ev: evals[n_idx],
                ipr,
                s_axes: comp_s[n_idx],
                s_w_axes: std::mem::take(&mut comp_sw[n_idx]),
            });
        }
    }

    let mut l_loc_by_t = Vec::with_capacity(n_t);
    let mut l_loc_z_by_t = Vec::with_capacity(n_t);
    let mut mu_iso_by_t = Vec::with_capacity(n_t);
    let mut mu_z_by_t = Vec::with_capacity(n_t);
    let mut ipr_base = 1.0f64;
    let mut l2_w_base = vec![[0.0f64; 3]; n_w];

    for (ti, &tk) in temps_all.iter().enumerate() {
        let kbt_ev = (KB_EV_K * tk.max(1.0)).max(1e-6);
        let mut z_part = 0.0f64;
        for st in &state_terms {
            z_part += (-(st.e_ev - e_min) / kbt_ev).exp();
        }
        for kt in &kpm_terms {
            let shift = (-(kt.e_band_min - e_min) / kbt_ev).exp();
            z_part += kt.z_by_t[ti] * shift;
        }
        if z_part <= 0.0 || !z_part.is_finite() {
            l_loc_by_t.push(0.0);
            l_loc_z_by_t.push(0.0);
            mu_iso_by_t.push(0.0);
            mu_z_by_t.push(0.0);
            continue;
        }
        let mut l2_axes = [0.0f64; 3];
        let mut ipr_acc = 0.0f64;
        for st in &state_terms {
            let wn = (-(st.e_ev - e_min) / kbt_ev).exp() / z_part;
            if wn > 1e-12 {
                if ti == 0 {
                    ipr_acc += wn * st.ipr;
                    for (l2_w, s_w) in l2_w_base.iter_mut().zip(&st.s_w_axes) {
                        l2_w[0] += wn * s_w[0];
                        l2_w[1] += wn * s_w[1];
                        l2_w[2] += wn * s_w[2];
                    }
                }
                l2_axes[0] += wn * st.s_axes[0];
                l2_axes[1] += wn * st.s_axes[1];
                l2_axes[2] += wn * st.s_axes[2];
            }
        }
        for kt in &kpm_terms {
            let z_kt = kt.z_by_t[ti];
            if z_kt > 0.0 {
                let shift = (-(kt.e_band_min - e_min) / kbt_ev).exp();
                let comp_w = (z_kt * shift) / z_part;
                let l2_x = kt.num_by_t_axes[ti][0] / z_kt;
                let l2_y = kt.num_by_t_axes[ti][1] / z_kt;
                let l2_z = kt.num_by_t_axes[ti][2] / z_kt;
                l2_axes[0] += comp_w * l2_x;
                l2_axes[1] += comp_w * l2_y;
                l2_axes[2] += comp_w * l2_z;
                if ti == 0 {
                    let l2_iso_c = (l2_x + l2_y + l2_z) / 3.0;
                    let ipr_est = (l2_iso_c.sqrt() / 0.38).powi(2).clamp(1.0, kt.mc as f64);
                    ipr_acc += comp_w * ipr_est;
                    for (l2_w, num_w) in l2_w_base.iter_mut().zip(&kt.num_by_w_axes) {
                        l2_w[0] += comp_w * (num_w[0] / z_kt);
                        l2_w[1] += comp_w * (num_w[1] / z_kt);
                        l2_w[2] += comp_w * (num_w[2] / z_kt);
                    }
                }
            }
        }
        if ti == 0 {
            ipr_base = ipr_acc.max(1.0);
        }
        let l2_iso = (l2_axes[0] + l2_axes[1] + l2_axes[2]) / 3.0;
        let l2_z = l2_axes[2];
        let conv = 1.0e-2 / (2.0 * tau_ps * kbt_ev);
        l_loc_by_t.push(l2_iso.sqrt());
        l_loc_z_by_t.push(l2_z.sqrt());
        mu_iso_by_t.push(l2_iso * conv);
        mu_z_by_t.push(l2_z * conv);
    }

    // Optical / frequency-dependent Kubo-Greenwood conductivity sigma(omega) at base temperature
    let kbt0 = (KB_EV_K * base_temp.max(1.0)).max(1e-6);
    // Nominal mobile carrier concentration = 1% of molecular sites / cell_vol (in cm^-3)
    let n_c_cm3 = if snap.cell_vol_nm3 > 1e-6 {
        0.01 * (m as f64) / (snap.cell_vol_nm3 * 1.0e-21)
    } else {
        1.0e19
    };
    const Q_E_COUL: f64 = 1.602_176_634e-19;
    let sigma_omega: Vec<TltConductivityPoint> = omega_grid_ev
        .iter()
        .enumerate()
        .map(|(wi, &hw)| {
            let db_fac = if hw < 1.0e-9 {
                1.0 / kbt0
            } else {
                (1.0 - (-hw / kbt0).exp()) / hw
            };
            let pref = (1.0e-2 / (2.0 * tau_ps)) * db_fac;
            let s_iso = (l2_w_base[wi][0] + l2_w_base[wi][1] + l2_w_base[wi][2]) / 3.0;
            let s_z = l2_w_base[wi][2];
            let mu1_iso = (s_iso * pref).max(0.0);
            let mu1_z = (s_z * pref).max(0.0);
            TltConductivityPoint {
                hbar_omega_ev: hw,
                omega_rad_ps: hw / HBAR_EV_PS,
                wavenumber_cm_inv: hw * 8065.54429,
                mu1_iso_cm2_vs: mu1_iso,
                mu1_z_cm2_vs: mu1_z,
                sigma1_iso_s_cm: n_c_cm3 * Q_E_COUL * mu1_iso,
                sigma1_z_s_cm: n_c_cm3 * Q_E_COUL * mu1_z,
            }
        })
        .collect();

    let temp_scan: Vec<TltTempPoint> = extra_temps_k
        .iter()
        .enumerate()
        .filter_map(|(k, &tk)| {
            let idx = k + 1;
            if idx < n_t && tk.is_finite() && tk > 1.0 {
                Some(TltTempPoint {
                    temp_k: tk,
                    l_loc_nm: l_loc_by_t[idx],
                    l_loc_z_nm: l_loc_z_by_t[idx],
                    mu_tlt_iso_cm2_vs: mu_iso_by_t[idx],
                    mu_tlt_z_cm2_vs: mu_z_by_t[idx],
                })
            } else {
                None
            }
        })
        .collect();

    FrameTltSpectraOut {
        l_loc_nm: l_loc_by_t[0],
        l_loc_z_nm: l_loc_z_by_t[0],
        mu_tlt_iso: mu_iso_by_t[0],
        mu_tlt_z: mu_z_by_t[0],
        ipr_avg: ipr_base,
        used_kpm,
        max_mc,
        dos_e: kpm_dos_e,
        dos_v: kpm_dos_v,
        sigma_omega,
        temp_scan,
    }
}

/// Solves a single-frame tight-binding Hamiltonian via exact connected-component decomposition
/// (block-diagonal exact eigensolve for components `M_c <= kpm_threshold`, linear-scaling KPM-TLT for giant percolating clusters)
/// and evaluates Transient Localization Theory (TLT) localization lengths and mobilities.
fn solve_frame_tlt_with_kpm(
    snap: &TightBindingFrameSnapshot,
    tau_vib_ps: f64,
    kpm_threshold: usize,
    kpm_order: usize,
    kpm_vecs: usize,
    seed: u64,
) -> (f64, f64, f64, f64, f64, bool, usize, Vec<f64>, Vec<f64>) {
    let out = solve_frame_tlt_with_spectra(
        snap,
        tau_vib_ps,
        kpm_threshold,
        kpm_order,
        kpm_vecs,
        &[],
        &[],
        seed,
    );
    (
        out.l_loc_nm,
        out.l_loc_z_nm,
        out.mu_tlt_iso,
        out.mu_tlt_z,
        out.ipr_avg,
        out.used_kpm,
        out.max_mc,
        out.dos_e,
        out.dos_v,
    )
}

#[allow(dead_code)]
fn solve_frame_tlt(
    snap: &TightBindingFrameSnapshot,
    tau_vib_ps: f64,
) -> (f64, f64, f64, f64, f64) {
    let (l, lz, mu, muz, ipr, _, _, _, _) =
        solve_frame_tlt_with_kpm(snap, tau_vib_ps, 1200, 256, 16, 42);
    (l, lz, mu, muz, ipr)
}

/// Computes normalized zero-mean temporal autocorrelation for time-series maps and integrated relaxation time.
fn compute_pair_and_site_autocorr(
    n_frames: usize,
    mean_dt_ps: f64,
    pair_series: &BTreeMap<(usize, usize), Vec<(usize, f64)>>,
    site_series: &BTreeMap<usize, Vec<(usize, f64)>>,
    vib_spectrum: bool,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, f64, f64, bool) {
    let high_freq = vib_spectrum || (mean_dt_ps > 0.0 && mean_dt_ps < 0.05);
    let max_lag = if high_freq {
        (n_frames / 2).min(512)
    } else {
        (n_frames / 2).min(24)
    };
    let mut acf_lags = Vec::with_capacity(max_lag + 1);
    let mut acf_j = vec![0.0f64; max_lag + 1];
    let mut acf_e = vec![0.0f64; max_lag + 1];

    // Precompute zero-mean dense arrays over [0..n_frames] (Option<f64>) for pairs/sites with >= 2 samples.
    let mut pair_flucts: Vec<Vec<Option<f64>>> = Vec::new();
    for entries in pair_series.values() {
        if entries.len() < 2 {
            continue;
        }
        let mean_v = entries.iter().map(|&(_, v)| v).sum::<f64>() / (entries.len() as f64);
        let mut arr = vec![None; n_frames];
        for &(fi, v) in entries {
            arr[fi] = Some(v - mean_v);
        }
        pair_flucts.push(arr);
    }

    let mut site_flucts: Vec<Vec<Option<f64>>> = Vec::new();
    for entries in site_series.values() {
        if entries.len() < 2 {
            continue;
        }
        let mean_v = entries.iter().map(|&(_, v)| v).sum::<f64>() / (entries.len() as f64);
        let mut arr = vec![None; n_frames];
        for &(fi, v) in entries {
            arr[fi] = Some(v - mean_v);
        }
        site_flucts.push(arr);
    }

    for lag in 0..=max_lag {
        acf_lags.push((lag as f64) * mean_dt_ps);
        let (mut num_j, mut den_j) = (0.0f64, 0.0f64);
        for arr in &pair_flucts {
            for t in 0..(n_frames - lag) {
                if let (Some(a), Some(b)) = (arr[t], arr[t + lag]) {
                    num_j += a * b;
                    den_j += 0.5 * (a * a + b * b);
                }
            }
        }
        acf_j[lag] = if den_j > 0.0 {
            (num_j / den_j).clamp(-1.0, 1.0)
        } else if lag == 0 {
            1.0
        } else {
            0.0
        };

        let (mut num_e, mut den_e) = (0.0f64, 0.0f64);
        for arr in &site_flucts {
            for t in 0..(n_frames - lag) {
                if let (Some(a), Some(b)) = (arr[t], arr[t + lag]) {
                    num_e += a * b;
                    den_e += 0.5 * (a * a + b * b);
                }
            }
        }
        acf_e[lag] = if den_e > 0.0 {
            (num_e / den_e).clamp(-1.0, 1.0)
        } else if lag == 0 {
            1.0
        } else {
            0.0
        };
    }

    // Estimate intermolecular vibrational correlation time tau_vib (ps) from C_J(tau).
    let (tau_vib_raw_ps, tau_vib_ps, tau_vib_clamped) =
        if n_frames >= 2 && mean_dt_ps > 0.0 && acf_lags.len() >= 2 {
            let mut integral = 0.0f64;
            let mut crossed_zero = false;
            let mut last_pos_lag = 0usize;
            for lag in 1..acf_lags.len() {
                let c0 = acf_j[lag - 1];
                let c1 = acf_j[lag];
                let dt = acf_lags[lag] - acf_lags[lag - 1];
                if c1 <= 0.0 {
                    if c0 > 0.0 {
                        let frac = c0 / (c0 - c1).max(1e-12);
                        integral += 0.5 * c0 * dt * frac;
                    }
                    crossed_zero = true;
                    break;
                }
                integral += 0.5 * (c0 + c1) * dt;
                last_pos_lag = lag;
            }
            if !crossed_zero && last_pos_lag >= 1 {
                let c_last = acf_j[last_pos_lag];
                let t_last = acf_lags[last_pos_lag];
                if c_last > 0.05 && c_last < 0.995 && t_last > 0.0 {
                    let tau_tail = -t_last / c_last.ln();
                    integral += c_last * tau_tail;
                }
            }
            if high_freq {
                let raw = integral.max(1e-4);
                (raw, raw, false)
            } else if crossed_zero && acf_j[1] < 0.05 && mean_dt_ps >= 0.25 {
                let clamped = integral.clamp(0.08, 0.50);
                (integral, clamped, (clamped - integral).abs() > 1e-12)
            } else {
                let clamped = integral.clamp(0.04, 10.0);
                (integral, clamped, (clamped - integral).abs() > 1e-12)
            }
        } else {
            (0.25, 0.25, true)
        };

    (acf_lags, acf_j, acf_e, tau_vib_raw_ps, tau_vib_ps, tau_vib_clamped)
}

/// Computes Peierls coupling spectral density J_Peierls(omega) from C_J(tau) via Hann-windowed cosine FT.
fn compute_peierls_vib_spectrum(
    acf_lags_ps: &[f64],
    acf_j: &[f64],
    sigma_j_ev: f64,
    mean_dt_ps: f64,
    kbt_ev: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, f64) {
    if acf_lags_ps.len() < 2 || mean_dt_ps <= 0.0 || sigma_j_ev <= 0.0 {
        return (Vec::new(), Vec::new(), Vec::new(), Vec::new(), 0.0);
    }
    let tau_max = *acf_lags_ps.last().unwrap_or(&0.0);
    if tau_max <= 0.0 {
        return (Vec::new(), Vec::new(), Vec::new(), Vec::new(), 0.0);
    }
    let omega_nyq = (PI / mean_dt_ps).min(450.0);
    let n_freq = 128usize;
    let d_omega = omega_nyq / (n_freq as f64);
    let var_j = sigma_j_ev * sigma_j_ev;
    // 1 rad/ps -> cm^-1 = 1 / (2 * pi * c_cm_per_ps), c_cm_per_ps = 0.0299792458
    let rad_ps_to_cm_inv = 1.0 / (2.0 * PI * 0.0299792458);

    let mut omega_vec = Vec::with_capacity(n_freq);
    let mut wn_vec = Vec::with_capacity(n_freq);
    let mut sj_vec = Vec::with_capacity(n_freq);
    let mut j_peierls_vec = Vec::with_capacity(n_freq);

    let mut peak_j = -1.0f64;
    let mut peak_wn = 0.0f64;
    for k in 1..=n_freq {
        let omega = (k as f64) * d_omega;
        let mut integral = 0.0f64;
        for idx in 1..acf_lags_ps.len() {
            let t0 = acf_lags_ps[idx - 1];
            let t1 = acf_lags_ps[idx];
            let w0 = 0.5 * (1.0 + (PI * t0 / tau_max).cos());
            let w1 = 0.5 * (1.0 + (PI * t1 / tau_max).cos());
            let y0 = var_j * acf_j[idx - 1] * w0 * (omega * t0).cos();
            let y1 = var_j * acf_j[idx] * w1 * (omega * t1).cos();
            integral += 0.5 * (y0 + y1) * (t1 - t0);
        }
        let sj = (2.0 * integral).max(0.0);
        let j_p = if kbt_ev > 0.0 {
            (omega / (2.0 * kbt_ev)) * sj
        } else {
            0.0
        };
        let wn = omega * rad_ps_to_cm_inv;
        if j_p > peak_j {
            peak_j = j_p;
            peak_wn = wn;
        }
        omega_vec.push(omega);
        wn_vec.push(wn);
        sj_vec.push(sj);
        j_peierls_vec.push(j_p);
    }
    (omega_vec, wn_vec, sj_vec, j_peierls_vec, peak_wn)
}

/// Analyzes Peierls off-diagonal dynamic disorder and Transient Localization Theory (TLT) across
/// consecutive tight-binding snapshots of a molecular species (`hole` or `electron`).
#[allow(dead_code)]
pub fn analyze_dynamic_disorder_species(
    carrier: &str,
    snaps: &[TightBindingFrameSnapshot],
) -> DynamicDisorderSpeciesSummary {
    analyze_dynamic_disorder_species_ex(carrier, snaps, &MorphologyConfig::default())
}

pub fn analyze_dynamic_disorder_species_ex(
    carrier: &str,
    snaps: &[TightBindingFrameSnapshot],
    cfg: &MorphologyConfig,
) -> DynamicDisorderSpeciesSummary {
    let nf = snaps.len();
    if nf == 0 {
        return DynamicDisorderSpeciesSummary {
            carrier: carrier.to_string(),
            n_frames: 0,
            n_sites: 0,
            n_tracked_pairs: 0,
            mean_abs_j_ev: 0.0,
            sigma_j_ev: 0.0,
            relative_disorder_ratio: 0.0,
            sigma_e_dyn_ev: 0.0,
            peierls_reorg_ev: 0.0,
            g_peierls: 0.0,
            tau_vib_ps: 0.25,
            tau_vib_raw_ps: 0.25,
            tau_vib_clamped: true,
            acf_dt_ps: 0.0,
            acf_lags_ps: vec![0.0],
            acf_j: vec![1.0],
            acf_e: vec![1.0],
            mean_l_loc_nm: 0.0,
            mean_l_loc_z_nm: 0.0,
            mean_mu_tlt_iso_cm2_vs: 0.0,
            mean_mu_tlt_z_cm2_vs: 0.0,
            mean_mu_marcus_iso_cm2_vs: 0.0,
            mean_mu_marcus_z_cm2_vs: 0.0,
            tlt_over_marcus_ratio: 0.0,
            kpm_used_frames: 0,
            kpm_max_component_size: 0,
            dos_energies_ev: Vec::new(),
            dos_values: Vec::new(),
            optical_conductivity: Vec::new(),
            tlt_temperature_scan: Vec::new(),
            vib_omega_rad_ps: Vec::new(),
            vib_wavenumber_cm_inv: Vec::new(),
            vib_s_j_ev2_ps: Vec::new(),
            vib_j_peierls_ev: Vec::new(),
            vib_peak_wavenumber_cm_inv: 0.0,
            frames: Vec::new(),
        };
    }

    let mut pair_series: BTreeMap<(usize, usize), Vec<(usize, f64)>> = BTreeMap::new();
    let mut site_series: BTreeMap<usize, Vec<(usize, f64)>> = BTreeMap::new();
    let mut abs_j_sum = 0.0f64;
    let mut abs_j_cnt = 0usize;

    for (fi, snap) in snaps.iter().enumerate() {
        for (i, &mol_id) in snap.mol_indices.iter().enumerate() {
            site_series.entry(mol_id).or_default().push((fi, snap.site_energies_ev[i]));
        }
        for edge in &snap.edges {
            let (a, b) = if edge.mol_u <= edge.mol_v {
                (edge.mol_u, edge.mol_v)
            } else {
                (edge.mol_v, edge.mol_u)
            };
            pair_series.entry((a, b)).or_default().push((fi, edge.j_ev));
            abs_j_sum += edge.j_ev.abs();
            abs_j_cnt += 1;
        }
    }

    let mean_abs_j_ev = if abs_j_cnt > 0 { abs_j_sum / (abs_j_cnt as f64) } else { 0.0 };

    // Peierls off-diagonal variance across tracked pairs (requires >= 2 observations per pair)
    let mut var_j_sum = 0.0f64;
    let mut var_j_cnt = 0usize;
    let mut n_tracked_pairs = 0usize;
    for entries in pair_series.values() {
        if entries.len() >= 2 {
            n_tracked_pairs += 1;
            let mean_p = entries.iter().map(|&(_, v)| v).sum::<f64>() / (entries.len() as f64);
            for &(_, v) in entries {
                let d = v - mean_p;
                var_j_sum += d * d;
                var_j_cnt += 1;
            }
        }
    }
    let dof_j = var_j_cnt.saturating_sub(n_tracked_pairs);
    let sigma_j_ev = if dof_j > 0 {
        (var_j_sum / (dof_j as f64)).sqrt()
    } else if var_j_cnt > 0 {
        (var_j_sum / (var_j_cnt as f64)).sqrt()
    } else {
        0.0
    };
    let relative_disorder_ratio = if mean_abs_j_ev > 1e-12 {
        sigma_j_ev / mean_abs_j_ev
    } else {
        0.0
    };

    // Dynamic diagonal site-energy fluctuation sigma_{E,dyn} (Bessel-corrected)
    let mut var_e_sum = 0.0f64;
    let mut var_e_cnt = 0usize;
    let mut n_tracked_sites = 0usize;
    for entries in site_series.values() {
        if entries.len() >= 2 {
            n_tracked_sites += 1;
            let mean_s = entries.iter().map(|&(_, v)| v).sum::<f64>() / (entries.len() as f64);
            for &(_, v) in entries {
                let d = v - mean_s;
                var_e_sum += d * d;
                var_e_cnt += 1;
            }
        }
    }
    let dof_e = var_e_cnt.saturating_sub(n_tracked_sites);
    let sigma_e_dyn_ev = if dof_e > 0 {
        (var_e_sum / (dof_e as f64)).sqrt()
    } else if var_e_cnt > 0 {
        (var_e_sum / (var_e_cnt as f64)).sqrt()
    } else {
        0.0
    };

    let mean_dt_ps = if nf >= 2 {
        let dt_tot = snaps[nf - 1].time_ps - snaps[0].time_ps;
        if dt_tot > 1e-9 {
            dt_tot / ((nf - 1) as f64)
        } else {
            0.25
        }
    } else {
        0.25
    };
    let mean_temp_k = snaps.iter().map(|s| s.temp_k).sum::<f64>() / (nf as f64);
    let kbt_ev = KB_EV_K * mean_temp_k.max(1.0);
    let peierls_reorg_ev = if kbt_ev > 0.0 {
        0.5 * sigma_j_ev * sigma_j_ev / kbt_ev
    } else {
        0.0
    };
    let g_peierls = relative_disorder_ratio;

    let (acf_lags_ps, acf_j, acf_e, tau_vib_raw_ps, tau_vib_ps, tau_vib_clamped) =
        compute_pair_and_site_autocorr(nf, mean_dt_ps, &pair_series, &site_series, cfg.vib_spectrum);

    let (vib_omega_rad_ps, vib_wavenumber_cm_inv, vib_s_j_ev2_ps, vib_j_peierls_ev, vib_peak_wavenumber_cm_inv) =
        if cfg.vib_spectrum || mean_dt_ps < 0.05 {
            compute_peierls_vib_spectrum(&acf_lags_ps, &acf_j, sigma_j_ev, mean_dt_ps, kbt_ev)
        } else {
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), 0.0)
        };

    let mut frame_results = Vec::with_capacity(nf);
    let mut kpm_used_frames = 0usize;
    let mut kpm_max_component_size = 0usize;
    let mut last_dos_e = Vec::new();
    let mut last_dos_v = Vec::new();
    let omega_grid = default_omega_grid_ev();
    let mut sigma_acc: Vec<TltConductivityPoint> = Vec::new();
    let mut temp_acc: Vec<TltTempPoint> = Vec::new();
    for (fi, snap) in snaps.iter().enumerate() {
        let f_out = solve_frame_tlt_with_spectra(
            snap,
            tau_vib_ps,
            cfg.tlt_kpm_threshold,
            cfg.tlt_kpm_order,
            cfg.tlt_kpm_vectors,
            &cfg.tlt_temps_k,
            &omega_grid,
            cfg.seed ^ ((fi as u64).wrapping_add(1)),
        );
        let (l_loc_nm, l_loc_z_nm, mu_tlt_iso, mu_tlt_z, ipr_avg, used_kpm, max_mc, dos_e, dos_v) = (
            f_out.l_loc_nm,
            f_out.l_loc_z_nm,
            f_out.mu_tlt_iso,
            f_out.mu_tlt_z,
            f_out.ipr_avg,
            f_out.used_kpm,
            f_out.max_mc,
            f_out.dos_e,
            f_out.dos_v,
        );
        if sigma_acc.is_empty() {
            sigma_acc = f_out.sigma_omega;
        } else {
            for (acc, cur) in sigma_acc.iter_mut().zip(&f_out.sigma_omega) {
                acc.mu1_iso_cm2_vs += cur.mu1_iso_cm2_vs;
                acc.mu1_z_cm2_vs += cur.mu1_z_cm2_vs;
                acc.sigma1_iso_s_cm += cur.sigma1_iso_s_cm;
                acc.sigma1_z_s_cm += cur.sigma1_z_s_cm;
            }
        }
        if temp_acc.is_empty() {
            temp_acc = f_out.temp_scan;
        } else {
            for (acc, cur) in temp_acc.iter_mut().zip(&f_out.temp_scan) {
                acc.l_loc_nm += cur.l_loc_nm;
                acc.l_loc_z_nm += cur.l_loc_z_nm;
                acc.mu_tlt_iso_cm2_vs += cur.mu_tlt_iso_cm2_vs;
                acc.mu_tlt_z_cm2_vs += cur.mu_tlt_z_cm2_vs;
            }
        }
        if used_kpm {
            kpm_used_frames += 1;
        }
        kpm_max_component_size = kpm_max_component_size.max(max_mc);
        if !dos_e.is_empty() && last_dos_e.is_empty() {
            last_dos_e = dos_e;
            last_dos_v = dos_v;
        }
        let f_abs_j = if snap.edges.is_empty() {
            0.0
        } else {
            snap.edges.iter().map(|e| e.j_ev.abs()).sum::<f64>() / (snap.edges.len() as f64)
        };
        let ratio = if snap.mu_marcus_iso_cm2_vs > 1e-18 {
            mu_tlt_iso / snap.mu_marcus_iso_cm2_vs
        } else {
            0.0
        };
        frame_results.push(DynamicDisorderFrameResult {
            step: snap.step,
            time_ps: snap.time_ps,
            carrier: carrier.to_string(),
            l_loc_nm,
            l_loc_z_nm,
            mu_tlt_iso_cm2_vs: mu_tlt_iso,
            mu_tlt_z_cm2_vs: mu_tlt_z,
            mu_marcus_iso_cm2_vs: snap.mu_marcus_iso_cm2_vs,
            mu_marcus_z_cm2_vs: snap.mu_marcus_z_cm2_vs,
            tlt_over_marcus_ratio: ratio,
            mean_abs_j_ev: f_abs_j,
            ipr_avg,
        });
    }

    let nf_f = nf as f64;
    for pt in &mut sigma_acc {
        pt.mu1_iso_cm2_vs /= nf_f;
        pt.mu1_z_cm2_vs /= nf_f;
        pt.sigma1_iso_s_cm /= nf_f;
        pt.sigma1_z_s_cm /= nf_f;
    }
    for pt in &mut temp_acc {
        pt.l_loc_nm /= nf_f;
        pt.l_loc_z_nm /= nf_f;
        pt.mu_tlt_iso_cm2_vs /= nf_f;
        pt.mu_tlt_z_cm2_vs /= nf_f;
    }
    let mean_l_loc_nm = frame_results.iter().map(|r| r.l_loc_nm).sum::<f64>() / nf_f;
    let mean_l_loc_z_nm = frame_results.iter().map(|r| r.l_loc_z_nm).sum::<f64>() / nf_f;
    let mean_mu_tlt_iso = frame_results.iter().map(|r| r.mu_tlt_iso_cm2_vs).sum::<f64>() / nf_f;
    let mean_mu_tlt_z = frame_results.iter().map(|r| r.mu_tlt_z_cm2_vs).sum::<f64>() / nf_f;
    let mean_mu_marcus_iso = frame_results.iter().map(|r| r.mu_marcus_iso_cm2_vs).sum::<f64>() / nf_f;
    let mean_mu_marcus_z = frame_results.iter().map(|r| r.mu_marcus_z_cm2_vs).sum::<f64>() / nf_f;
    let overall_ratio = if mean_mu_marcus_iso > 1e-18 {
        mean_mu_tlt_iso / mean_mu_marcus_iso
    } else {
        0.0
    };

    DynamicDisorderSpeciesSummary {
        carrier: carrier.to_string(),
        n_frames: nf,
        n_sites: site_series.len(),
        n_tracked_pairs,
        mean_abs_j_ev,
        sigma_j_ev,
        relative_disorder_ratio,
        sigma_e_dyn_ev,
        peierls_reorg_ev,
        g_peierls,
        tau_vib_ps,
        tau_vib_raw_ps,
        tau_vib_clamped,
        acf_dt_ps: mean_dt_ps,
        acf_lags_ps,
        acf_j,
        acf_e,
        mean_l_loc_nm,
        mean_l_loc_z_nm,
        mean_mu_tlt_iso_cm2_vs: mean_mu_tlt_iso,
        mean_mu_tlt_z_cm2_vs: mean_mu_tlt_z,
        mean_mu_marcus_iso_cm2_vs: mean_mu_marcus_iso,
        mean_mu_marcus_z_cm2_vs: mean_mu_marcus_z,
        tlt_over_marcus_ratio: overall_ratio,
        kpm_used_frames,
        kpm_max_component_size,
        dos_energies_ev: last_dos_e,
        dos_values: last_dos_v,
        optical_conductivity: sigma_acc,
        tlt_temperature_scan: temp_acc,
        vib_omega_rad_ps,
        vib_wavenumber_cm_inv,
        vib_s_j_ev2_ps,
        vib_j_peierls_ev,
        vib_peak_wavenumber_cm_inv,
        frames: frame_results,
    }
}

fn dynamic_disorder_species_json(dd: &DynamicDisorderSpeciesSummary) -> serde_json::Value {
    json!({
        "carrier": dd.carrier,
        "n_frames": dd.n_frames,
        "n_sites": dd.n_sites,
        "n_tracked_pairs": dd.n_tracked_pairs,
        "mean_abs_j_ev": dd.mean_abs_j_ev,
        "sigma_j_ev": dd.sigma_j_ev,
        "relative_disorder_ratio": dd.relative_disorder_ratio,
        "sigma_e_dyn_ev": dd.sigma_e_dyn_ev,
        "peierls_reorg_ev": dd.peierls_reorg_ev,
        "g_peierls": dd.g_peierls,
        "tau_vib_ps": dd.tau_vib_ps,
        "tau_vib_raw_ps": dd.tau_vib_raw_ps,
        "tau_vib_clamped": dd.tau_vib_clamped,
        "acf_dt_ps": dd.acf_dt_ps,
        "acf_lags_ps": dd.acf_lags_ps,
        "acf_j": dd.acf_j,
        "acf_e": dd.acf_e,
        "mean_l_loc_nm": dd.mean_l_loc_nm,
        "mean_l_loc_z_nm": dd.mean_l_loc_z_nm,
        "mean_mu_tlt_iso_cm2_vs": dd.mean_mu_tlt_iso_cm2_vs,
        "mean_mu_tlt_z_cm2_vs": dd.mean_mu_tlt_z_cm2_vs,
        "mean_mu_marcus_iso_cm2_vs": dd.mean_mu_marcus_iso_cm2_vs,
        "mean_mu_marcus_z_cm2_vs": dd.mean_mu_marcus_z_cm2_vs,
        "tlt_over_marcus_ratio": dd.tlt_over_marcus_ratio,
        "kpm_used_frames": dd.kpm_used_frames,
        "kpm_max_component_size": dd.kpm_max_component_size,
        "dos_energies_ev": dd.dos_energies_ev,
        "dos_values": dd.dos_values,
        "optical_conductivity": dd.optical_conductivity,
        "tlt_temperature_scan": dd.tlt_temperature_scan,
        "vib_spectrum": {
            "omega_rad_ps": dd.vib_omega_rad_ps,
            "wavenumber_cm_inv": dd.vib_wavenumber_cm_inv,
            "s_j_ev2_ps": dd.vib_s_j_ev2_ps,
            "j_peierls_ev": dd.vib_j_peierls_ev,
            "peak_wavenumber_cm_inv": dd.vib_peak_wavenumber_cm_inv,
        },
    })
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

    #[test]
    fn z_percolation_handles_periodic_chain_and_thin_film_and_marcus_rate() {
        // 1. Bulk periodic Z-spanning chain of 3 nodes (lz = 3.0)
        let net_bulk = SpeciesNetwork {
            centers: vec![[0.0, 0.0, 0.5], [0.0, 0.0, 1.5], [0.0, 0.0, 2.5]],
            dipoles: vec![[1.0, 0.0, 0.0]; 3],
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
            dipoles: vec![[1.0, 0.0, 0.0]; 3],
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
