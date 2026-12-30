//! Morphology/transport configuration, donor/acceptor species roles, kMC mode
//! selection, and the optional external coupling JSON table.

use crate::fmo_coupling::CouplingModel;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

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
