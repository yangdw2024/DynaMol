//! Unified `dynamol run` and `dynamol resume` CLI commands for full-force-field CPU f64 & CUDA GPU MD.

use dynamol_core::Modifier;
use dynamol_core::cmap::CmapGrid;
use dynamol_core::evaporation::{DynamicSystemState, EvaporationConfig, MoleculeInstance};
use dynamol_core::external_force::{
    DynamicLibExternalForce, ExternalForceHook, Morse3BodyRefPotential, OnnxCAbiExternalForce,
    ShmExternalForce,
};
#[cfg(feature = "cuda")]
use dynamol_core::external_force::select_env_atoms;
use dynamol_core::nonbonded::{AtomType, Pair as NbPair};
use dynamol_cpu::alchemical::AlchemicalConfig;
use dynamol_cpu::bonded::Potential as BondedPot;
#[cfg(feature = "cuda")]
use dynamol_cpu::engine::{
    EnergyBreakdown, EvalResult, RunSummary, StepRecord, dispersion_correction,
};
use dynamol_cpu::engine::{
    BondedKind, BondedTerm, CmapTerm, DispCorr, FullTopology, PositionRestraint, RunConfig,
    UmbrellaRestraint, run_md,
};
#[cfg(feature = "cuda")]
use dynamol_cpu::ensemble::{CRescale, KB, KJ_MOL_NM3_TO_BAR, RngState};
use dynamol_cpu::ensemble::{BarostatMode, Checkpoint};
use dynamol_cpu::film::{WallAtomParams, ZWallConfig};
use dynamol_cpu::lincs::{BondConstraint, LincsSystem};
use dynamol_cpu::metad::{CollectiveVariable, Metadynamics2DState, MetadynamicsState};
use dynamol_cpu::settle::{SettleConstraint, SettleSystem};
use dynamol_cpu::spme::SpmeParams;
use dynamol_cpu::vsite::{VSiteKind, VSiteSystem, VirtualSite};
#[cfg(feature = "cuda")]
use dynamol_cuda::m3::{AngleGpu, BondGpu, DihedralGpu};
#[cfg(feature = "cuda")]
use dynamol_cuda::resident::{
    CmapGpu, HarmonicImproperGpu, LincsGpu, Pair14Gpu, PosResGpu, RbDihedralGpu,
    ResidentGpuEngine, SettleGpu, UbAngleGpu, VSiteGpu,
};
use dynamol_io::traj::{TrajFrame, TrajWriter};
use dynamol_io::xtc::XtcWriter;
use serde_json::json;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

mod setup;
pub(crate) use self::setup::*;

mod cuda;
use self::cuda::*;
pub(crate) use self::cuda::copy_top_with_rewritten_includes;

pub fn run_cli(is_resume: bool, args: &[String]) -> Result<(), String> {
    if args
        .iter()
        .any(|a| matches!(a.as_str(), "-h" | "--help" | "help"))
    {
        crate::onboarding::print_run_help(is_resume);
        return Ok(());
    }
    let mut gro: Option<PathBuf> = None;
    let mut gpu_id: Option<usize> = None;
    let mut ref_gro: Option<PathBuf> = None;
    let mut top: Option<PathBuf> = None;
    let mut mdp_path: Option<PathBuf> = None;
    let mut cpt_in: Option<PathBuf> = None;
    let mut cpt_out: Option<PathBuf> = None;
    let mut barostat_scale_vel = true;
    let mut print_forces = false;
    let mut traj_out: Option<PathBuf> = None;
    let mut traj_compressed = false;
    let mut gro_out: Option<PathBuf> = None;
    let mut top_out: Option<PathBuf> = None;
    let mut evap_z: Option<f64> = None;
    let mut evap_every = 5_u64;
    let mut evap_templates = Vec::<String>::new();
    let mut device = String::from("cpu");
    let mut gpu_fast = false;
    let mut nstcouple = 1_usize;
    let mut temp_end_k: Option<f64> = None;
    let mut pull_z: Option<f64> = None;
    let mut pull_k: Option<f64> = None;
    let mut pull_group: Option<String> = None;
    let mut pull_ref: Option<String> = None;
    let mut pmf_out: Option<PathBuf> = None;
    let mut metad_enable = false;
    let mut metad_cv = String::from("dist");
    let mut metad_atoms: Option<String> = None;
    let mut metad_group_a: Option<String> = None;
    let mut metad_group_b: Option<String> = None;
    let mut metad_atoms2: Option<String> = None;
    let mut metad_group2_a: Option<String> = None;
    let mut metad_group2_b: Option<String> = None;
    let mut metad_hill_height: f64 = 1.2;
    let mut metad_hill_width_str = String::from("0.1");
    let mut metad_biasfactor: f64 = 10.0;
    let mut metad_pace: u64 = 100;
    let mut metad_hills_out: Option<PathBuf> = None;
    let mut metad_fes_out: Option<PathBuf> = None;
    let mut lambda_vdw: Option<f64> = None;
    let mut lambda_coul: Option<f64> = None;
    let mut sc_alpha: f64 = 0.5;
    let mut sc_power: u32 = 1;
    let mut sc_sigma: f64 = 0.3;
    let mut sc_coul = false;
    let mut couple_moltype: Option<String> = None;
    let mut couple_intramol = false;
    let mut dhdl_out: Option<PathBuf> = None;
    let mut fep_eval_lambdas_spec: Option<String> = None;
    let mut fep_out: Option<PathBuf> = None;
    let mut external_force_spec: Option<String> = None;
    let mut external_force_lib: Option<PathBuf> = None;
    let mut external_force_shm: Option<PathBuf> = None;
    let mut external_force_onnx: Option<PathBuf> = None;
    let mut external_force_config: Option<String> = None;
    let mut external_force_atoms: Option<String> = None;
    let mut external_force_pme = false;
    let mut mlmm_zero_subset_charges = false;
    let mut mlmm_strict_charges = false;
    let mut spme_zero_net_force = false;
    let mut no_barostat = false;
    let mut telemetry_jsonl_out: Option<PathBuf> = None;
    let mut telemetry_append = false;
    let mut telemetry_stage: Option<String> = None;
    let mut xvg_out_dir: Option<PathBuf> = None;
    let mut molnova_scene_out: Option<PathBuf> = None;

    // First scan for --mdp so explicit CLI flags always override .mdp defaults regardless of order.
    let mut p = CommonSimParams::default();
    let mut idx_scan = 0;
    while idx_scan < args.len() {
        if args[idx_scan] == "--mdp" {
            let val = args
                .get(idx_scan + 1)
                .ok_or("missing value for --mdp")?;
            mdp_path = Some(PathBuf::from(val));
            idx_scan += 2;
        } else {
            idx_scan += 1;
        }
    }
    if let Some(ref mp) = mdp_path {
        let mdp = dynamol_io::mdp::read_mdp(mp)?;
        apply_mdp_to_params(&mdp, &mut p);
    }

    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        let next = |idx: usize| -> Result<&str, String> {
            args.get(idx + 1)
                .map(String::as_str)
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match flag {
            "--mdp" => { i += 2; }
            "--gro" => { gro = Some(PathBuf::from(next(i)?)); i += 2; }
            "--ref-gro" => { ref_gro = Some(PathBuf::from(next(i)?)); i += 2; }
            "--pull-z" => { pull_z = Some(next(i)?.parse().map_err(|_| "bad --pull-z")?); i += 2; }
            "--pull-k" => { pull_k = Some(next(i)?.parse().map_err(|_| "bad --pull-k")?); i += 2; }
            "--pull-group" => { pull_group = Some(next(i)?.to_string()); i += 2; }
            "--pull-ref" => { pull_ref = Some(next(i)?.to_string()); i += 2; }
            "--pmf-out" => { pmf_out = Some(PathBuf::from(next(i)?)); i += 2; }
            "--metad" => { metad_enable = true; i += 1; }
            "--cv" => { metad_cv = next(i)?.to_ascii_lowercase(); i += 2; }
            "--cv-atoms" => { metad_atoms = Some(next(i)?.to_string()); i += 2; }
            "--cv-group-a" => { metad_group_a = Some(next(i)?.to_string()); i += 2; }
            "--cv-group-b" => { metad_group_b = Some(next(i)?.to_string()); i += 2; }
            "--cv2-atoms" => { metad_atoms2 = Some(next(i)?.to_string()); i += 2; }
            "--cv2-group-a" => { metad_group2_a = Some(next(i)?.to_string()); i += 2; }
            "--cv2-group-b" => { metad_group2_b = Some(next(i)?.to_string()); i += 2; }
            "--hill-height" => { metad_hill_height = next(i)?.parse().map_err(|_| "bad --hill-height")?; i += 2; }
            "--hill-width" => { metad_hill_width_str = next(i)?.to_string(); i += 2; }
            "--biasfactor" => { metad_biasfactor = next(i)?.parse().map_err(|_| "bad --biasfactor")?; i += 2; }
            "--pace" => { metad_pace = next(i)?.parse().map_err(|_| "bad --pace")?; i += 2; }
            "--metad-hills" => { metad_hills_out = Some(PathBuf::from(next(i)?)); i += 2; }
            "--metad-fes" => { metad_fes_out = Some(PathBuf::from(next(i)?)); i += 2; }
            "--lambda-vdw" => { lambda_vdw = Some(next(i)?.parse().map_err(|_| "bad --lambda-vdw")?); i += 2; }
            "--lambda-coul" => { lambda_coul = Some(next(i)?.parse().map_err(|_| "bad --lambda-coul")?); i += 2; }
            "--sc-alpha" => { sc_alpha = next(i)?.parse().map_err(|_| "bad --sc-alpha")?; i += 2; }
            "--sc-power" => { sc_power = next(i)?.parse().map_err(|_| "bad --sc-power")?; i += 2; }
            "--sc-sigma" => { sc_sigma = next(i)?.parse().map_err(|_| "bad --sc-sigma")?; i += 2; }
            "--sc-coul" => { sc_coul = true; i += 1; }
            "--couple-moltype" => { couple_moltype = Some(next(i)?.to_string()); i += 2; }
            "--couple-intramol" => { couple_intramol = true; i += 1; }
            "--dhdl-out" => { dhdl_out = Some(PathBuf::from(next(i)?)); i += 2; }
            "--fep-eval-lambdas" => { fep_eval_lambdas_spec = Some(next(i)?.to_string()); i += 2; }
            "--fep-out" => { fep_out = Some(PathBuf::from(next(i)?)); i += 2; }
            "--external-force" => { external_force_spec = Some(next(i)?.to_string()); i += 2; }
            "--external-force-lib" => { external_force_lib = Some(PathBuf::from(next(i)?)); i += 2; }
            "--external-force-shm" => { external_force_shm = Some(PathBuf::from(next(i)?)); i += 2; }
            "--external-force-onnx" => { external_force_onnx = Some(PathBuf::from(next(i)?)); i += 2; }
            "--external-force-config" => { external_force_config = Some(next(i)?.to_string()); i += 2; }
            "--external-force-atoms" => { external_force_atoms = Some(next(i)?.to_string()); i += 2; }
            "--external-force-pme" => { external_force_pme = true; i += 1; }
            "--mlmm-zero-subset-charges" => { mlmm_zero_subset_charges = true; i += 1; }
            "--mlmm-strict-charges" => { mlmm_strict_charges = true; i += 1; }
            "--spme-zero-net-force" => { spme_zero_net_force = true; i += 1; }
            "--umbrella" => {
                let parts: Vec<&str> = next(i)?.split(',').collect();
                if parts.len() < 2 {
                    return Err("usage: --umbrella <z0_nm>,<k_kj_mol_nm2>[,<group>[,<ref>]]".into());
                }
                pull_z = Some(parts[0].parse().map_err(|_| "bad --umbrella z0")?);
                pull_k = Some(parts[1].parse().map_err(|_| "bad --umbrella k")?);
                if let Some(g) = parts.get(2) && !g.is_empty() {
                    pull_group = Some((*g).to_string());
                }
                if let Some(r) = parts.get(3) && !r.is_empty() {
                    pull_ref = Some((*r).to_string());
                }
                i += 2;
            }
            "--top" => { top = Some(PathBuf::from(next(i)?)); i += 2; }
            "--checkpoint-in" => { cpt_in = Some(PathBuf::from(next(i)?)); i += 2; }
            "--checkpoint-out" => { cpt_out = Some(PathBuf::from(next(i)?)); i += 2; }
            "--dt" => { p.dt_ps = next(i)?.parse().map_err(|_| "bad --dt")?; i += 2; }
            "--steps" => { p.steps = next(i)?.parse().map_err(|_| "bad --steps")?; i += 2; }
            "--stride" => { p.stride = next(i)?.parse().map_err(|_| "bad --stride")?; i += 2; }
            "--cutoff" => { p.cutoff = next(i)?.parse().map_err(|_| "bad --cutoff")?; i += 2; }
            "--lj-modifier" => {
                match next(i)?.to_ascii_lowercase().as_str() {
                    "plain" | "none" => {
                        p.use_force_switch = false;
                        p.lj_mod = Modifier::Plain;
                    }
                    "shift" | "potential-shift" => {
                        p.use_force_switch = false;
                        p.lj_mod = Modifier::PotentialShift;
                    }
                    "switch" | "force-switch" => {
                        p.use_force_switch = true;
                    }
                    other => return Err(format!("unknown --lj-modifier {other}")),
                };
                i += 2;
            }
            "--lj-rswitch" => {
                let sw: f64 = next(i)?.parse().map_err(|_| "bad --lj-rswitch")?;
                p.lj_rswitch = Some(sw);
                i += 2;
            }
            "--dispcorr" => {
                p.disp_corr = match next(i)?.to_ascii_lowercase().as_str() {
                    "no" | "none" => DispCorr::None,
                    "enerpres" => DispCorr::EnerPres,
                    other => return Err(format!("unknown --dispcorr {other} (expected none|enerpres)")),
                };
                i += 2;
            }
            "--no-spme" => { p.enable_spme = false; i += 1; }
            "--spme-grid" => {
                let parts: Vec<usize> = next(i)?
                    .split(',')
                    .map(|s| s.parse::<usize>().map_err(|_| "bad --spme-grid"))
                    .collect::<Result<_, _>>()?;
                if parts.len() != 3 {
                    return Err("--spme-grid requires Nx,Ny,Nz".into());
                }
                p.spme_grid = [parts[0], parts[1], parts[2]];
                p.spme_grid_explicit = true;
                i += 2;
            }
            "--ewald-rtol" => { p.ewald_rtol = next(i)?.parse().map_err(|_| "bad --ewald-rtol")?; i += 2; }
            "--no-coul-shift" => { p.coul_shift = false; i += 1; }
            "--ewald-zfac" => { p.ewald_zfac = next(i)?.parse().map_err(|_| "bad --ewald-zfac")?; i += 2; }
            "--3dc" => { p.enable_3dc = true; i += 1; }
            "--z-walls" => { p.enable_walls = true; i += 1; }
            "--wall-density" => { p.wall_density = next(i)?.parse().map_err(|_| "bad --wall-density")?; i += 2; }
            "--wall-r-linpot" => { p.wall_r_linpot = next(i)?.parse().map_err(|_| "bad --wall-r-linpot")?; i += 2; }
            "--wall-type" => { p.wall_type = Some(next(i)?.to_string()); i += 2; }
            "--lincs" => {
                if p.constraint_mode == ConstraintMode::None {
                    p.constraint_mode = ConstraintMode::HBonds;
                }
                i += 1;
            }
            "--constraints" => {
                p.constraint_mode = match next(i)?.to_ascii_lowercase().as_str() {
                    "none" | "no" => ConstraintMode::None,
                    "h-bonds" | "hbonds" => ConstraintMode::HBonds,
                    "all-bonds" | "allbonds" => ConstraintMode::AllBonds,
                    other => return Err(format!("unknown --constraints {other} (expected none|h-bonds|all-bonds)")),
                };
                i += 2;
            }
            "--lincs-order" => {
                p.lincs_order = next(i)?.parse().map_err(|_| "bad --lincs-order")?;
                p.lincs_order_explicit = true;
                i += 2;
            }
            "--lincs-iter" => {
                p.lincs_iter = next(i)?.parse().map_err(|_| "bad --lincs-iter")?;
                p.lincs_iter_explicit = true;
                i += 2;
            }
            "--hmr" => {
                if let Some(nxt) = args.get(i + 1)
                    && !nxt.starts_with('-')
                    && let Ok(val) = nxt.parse::<f64>()
                {
                    if !val.is_finite() || val < 1.0 {
                        return Err(format!("--hmr factor must be finite and >= 1.0, got {val}"));
                    }
                    p.hmr_factor = Some(val);
                    i += 2;
                } else {
                    p.hmr_factor = Some(3.0);
                    i += 1;
                }
            }
            "--temp" => { p.temp_ref_k = Some(next(i)?.parse().map_err(|_| "bad --temp")?); i += 2; }
            "--tau-t" => { p.tau_t_ps = next(i)?.parse().map_err(|_| "bad --tau-t")?; i += 2; }
            "--pressure" => { p.pressure_bar = Some(next(i)?.parse().map_err(|_| "bad --pressure")?); i += 2; }
            "--semiisotropic" => { p.baro_mode = BarostatMode::SemiIsotropicXyOnly; i += 1; }
            "--semiisotropic-z" => { p.baro_mode = BarostatMode::SemiIsotropicZOnly; i += 1; }
            "--anisotropic-xy" => { p.baro_mode = BarostatMode::AnisotropicXy; i += 1; }
            "--anisotropic" => { p.baro_mode = BarostatMode::Anisotropic; i += 1; }
            "--define" => {
                for tok in next(i)?.split(',') {
                    let s = tok.trim().strip_prefix("-D").unwrap_or(tok.trim());
                    if !s.is_empty() && !p.top_defines.iter().any(|x| x == s) {
                        p.top_defines.push(s.to_string());
                    }
                }
                i += 2;
            }
            "--include-dir" | "-I" => {
                p.include_dirs.push(PathBuf::from(next(i)?));
                i += 2;
            }
            "--gpu-id" => {
                gpu_id = Some(next(i)?.parse().map_err(|_| "bad --gpu-id")?);
                i += 2;
            }
            "--threads" => {
                let nt: usize = next(i)?.parse().map_err(|_| "bad --threads")?;
                if nt == 0 {
                    return Err("--threads must be >= 1".into());
                }
                let _ = rayon::ThreadPoolBuilder::new().num_threads(nt).build_global();
                i += 2;
            }
            "--barostat-scale-vel" => { barostat_scale_vel = true; i += 1; }
            "--no-barostat-scale-vel" => { barostat_scale_vel = false; i += 1; }
            "--tau-p" => { p.tau_p_ps = next(i)?.parse().map_err(|_| "bad --tau-p")?; i += 2; }
            "--compressibility" => { p.compressibility = next(i)?.parse().map_err(|_| "bad --compressibility")?; i += 2; }
            "--seed" => { p.rng_seed = next(i)?.parse().map_err(|_| "bad --seed")?; i += 2; }
            "--print-forces" => { print_forces = true; i += 1; }
            "--traj-out" => { traj_out = Some(PathBuf::from(next(i)?)); i += 2; }
            "--traj-compressed" => { traj_compressed = true; i += 1; }
            "--gro-out" => { gro_out = Some(PathBuf::from(next(i)?)); i += 2; }
            "--top-out" => { top_out = Some(PathBuf::from(next(i)?)); i += 2; }
            "--evap-z" => { evap_z = Some(next(i)?.parse().map_err(|_| "bad --evap-z")?); i += 2; }
            "--evap-every" => { evap_every = next(i)?.parse().map_err(|_| "bad --evap-every")?; i += 2; }
            "--evap-template" => {
                for part in next(i)?.split(',') {
                    let s = part.trim();
                    if !s.is_empty() {
                        evap_templates.push(s.to_string());
                    }
                }
                i += 2;
            }
            "--device" => { device = next(i)?.to_ascii_lowercase(); i += 2; }
            "--fast" => { gpu_fast = true; i += 1; }
            "--deterministic" => { gpu_fast = false; i += 1; }
            "--nstlist" => { p.nstlist = next(i)?.parse().map_err(|_| "bad --nstlist")?; i += 2; }
            "--nstcouple" => { nstcouple = next(i)?.parse().map_err(|_| "bad --nstcouple")?; i += 2; }
            "--temp-end" => { temp_end_k = Some(next(i)?.parse().map_err(|_| "bad --temp-end")?); i += 2; }
            "--minimize-steps" => { p.minimize_steps = next(i)?.parse().map_err(|_| "bad --minimize-steps")?; i += 2; }
            "--minimize-step-nm" => { p.minimize_step_nm = next(i)?.parse().map_err(|_| "bad --minimize-step-nm")?; i += 2; }
            "--no-barostat" => { no_barostat = true; i += 1; }
            "--telemetry-jsonl" => { telemetry_jsonl_out = Some(PathBuf::from(next(i)?)); i += 2; }
            "--telemetry-append" => { telemetry_append = true; i += 1; }
            "--telemetry-stage" => { telemetry_stage = Some(next(i)?.to_string()); i += 2; }
            "--xvg-out" => { xvg_out_dir = Some(PathBuf::from(next(i)?)); i += 2; }
            "--molnova-scene" => { molnova_scene_out = Some(PathBuf::from(next(i)?)); i += 2; }
            other => return Err(format!("unknown flag {other}")),
        }
    }

    if p.use_force_switch {
        p.lj_mod = Modifier::ForceSwitch {
            start: p.lj_rswitch.unwrap_or(p.cutoff * 0.8),
        };
    }
    if p.baro_mode == BarostatMode::Anisotropic && (p.enable_3dc || p.enable_walls) {
        return Err(
            "--anisotropic (3x3 Z-tilting) barostat is incompatible with --3dc or --z-walls (use --semiisotropic or --anisotropic-xy instead)"
                .into(),
        );
    }

    let top_path = top.ok_or("missing --top <system.top> (run `dynamol run --help` for usage & examples)")?;
    let resume_cpt = if is_resume {
        let path_c = cpt_in.as_deref().ok_or("dynamol resume requires --checkpoint-in <file.cpt>")?;
        Some(Checkpoint::load_verified(path_c)?)
    } else if let Some(ref path_c) = cpt_in {
        Some(Checkpoint::load_verified(path_c)?)
    } else {
        None
    };
    let gro_path: Option<PathBuf> = if let Some(gp) = gro {
        Some(gp)
    } else if resume_cpt.is_some() {
        None
    } else {
        return Err("missing --gro <frame.gro> (run `dynamol run --help` for usage & examples)".into());
    };

    for p_out in [
        &cpt_out,
        &traj_out,
        &gro_out,
        &top_out,
        &pmf_out,
        &metad_hills_out,
        &metad_fes_out,
        &dhdl_out,
        &fep_out,
        &telemetry_jsonl_out,
        &molnova_scene_out,
    ]
    .into_iter()
    .flatten()
    {
        crate::onboarding::ensure_parent_dir(p_out)?;
    }
    if let Some(ref xdir) = xvg_out_dir {
        fs::create_dir_all(xdir)
            .map_err(|e| format!("failed to create --xvg-out directory {}: {e}", xdir.display()))?;
    }

    if device == "auto" {
        device = crate::onboarding::resolve_auto_device(gpu_id).to_string();
    }

    if let Some(gid) = gpu_id {
        #[cfg(feature = "cuda")]
        {
            dynamol_cuda::resident::set_cuda_device(gid)?;
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = gid;
        }
    }
    let mut top_opts = dynamol_io::top::TopReadOptions {
        include_dirs: p.include_dirs.clone(),
        ..Default::default()
    };
    for d in &p.top_defines {
        top_opts.defines.insert(d.clone(), "1".into());
    }
    let model = if let Some(ref gp) = gro_path {
        dynamol_io::load_with_options(gp, &top_path, &top_opts)?
    } else {
        let cpt = resume_cpt
            .as_ref()
            .ok_or("missing --gro <frame.gro> (run `dynamol run --help` for usage & examples)")?;
        dynamol_io::load_from_checkpoint_with_options(
            &top_path,
            &top_opts,
            cpt.cell,
            &cpt.positions,
            &cpt.velocities,
            &cpt.surviving_mol_ids,
        )?
    };
    if !p.spme_grid_explicit
        && let Some(fs) = p.fourier_spacing_nm
        && fs > 0.0
    {
        let diag = model.gro.cell.diagonal;
        let z_ext = diag[2] * p.ewald_zfac;
        let to_grid = |len: f64| -> usize {
            let n = (len / fs).ceil() as usize;
            let even = if n.is_multiple_of(2) { n } else { n + 1 };
            even.max(8)
        };
        p.spme_grid = [to_grid(diag[0]), to_grid(diag[1]), to_grid(z_ext)];
    }
    let mut positions: Vec<[f64; 3]> = model.gro.atoms.iter().map(|a| a.position).collect();
    let ref_positions: Vec<[f64; 3]> = if let Some(ref rg) = ref_gro {
        let rgro = dynamol_io::gro::read_gro(rg)?;
        if rgro.atoms.len() != model.gro.atoms.len() {
            return Err(format!(
                "--ref-gro {} atom count ({}) mismatches --gro ({})",
                rg.display(),
                rgro.atoms.len(),
                model.gro.atoms.len()
            ));
        }
        rgro.atoms.iter().map(|a| a.position).collect()
    } else {
        positions.clone()
    };
    let mut topo = build_full_topology_with_options(
        &model,
        p.wall_type.as_deref(),
        &ref_positions,
        TopologyBuildOptions {
            constraint_mode: p.constraint_mode,
            hmr_factor: p.hmr_factor,
        },
    )?;
    if let Some(z0_nm) = pull_z {
        let k_umb = pull_k.unwrap_or(1000.0);
        let (group_a, weights_a) = resolve_mass_group(&model, &topo.masses, pull_group.as_deref(), true)?;
        let (group_b, weights_b) = resolve_mass_group(&model, &topo.masses, pull_ref.as_deref(), false)?;
        topo.umbrella = Some(UmbrellaRestraint {
            group_a,
            weights_a,
            group_b,
            weights_b,
            z0_nm,
            k_kj_mol_nm2: k_umb,
        });
    }
    if metad_enable {
        let resolve_metad_group = |spec_opt: Option<&str>, default_mol_idx: usize| -> Result<(Vec<usize>, Vec<f64>), String> {
            let indices: Vec<usize> = match spec_opt {
                Some(spec) => {
                    let s = spec.trim();
                    if let Some((a, b)) = s.split_once('-').or_else(|| s.split_once(".."))
                        && let (Ok(start), Ok(end)) = (a.trim().parse::<usize>(), b.trim().parse::<usize>())
                    {
                        if start == 0 || end < start || end > topo.masses.len() {
                            return Err(format!("atom range {s} out of 1..={}", topo.masses.len()));
                        }
                        (start - 1..end).collect()
                    } else if s.chars().all(|c| c.is_ascii_digit() || c == ',' || c.is_whitespace()) {
                        let mut v = Vec::new();
                        for tok in s.split(',') {
                            let idx: usize = tok.trim().parse().map_err(|_| format!("bad atom index {tok}"))?;
                            if idx == 0 || idx > topo.masses.len() {
                                return Err(format!("atom index {idx} out of 1..={}", topo.masses.len()));
                            }
                            v.push(idx - 1);
                        }
                        v
                    } else {
                        let mut v = Vec::new();
                        let mut off = 0usize;
                        for block in &model.top.blocks {
                            let tmpl = &model.top.templates[&block.name];
                            let n_m = tmpl.atoms.len();
                            for _ in 0..block.count {
                                if block.name.eq_ignore_ascii_case(s) {
                                    v.extend(off..off + n_m);
                                }
                                off += n_m;
                            }
                        }
                        if v.is_empty() {
                            return Err(format!("MetaD group '{s}' matched 0 atoms"));
                        }
                        v
                    }
                }
                None => {
                    let mut mol_ranges = Vec::new();
                    let mut off = 0usize;
                    for block in &model.top.blocks {
                        let n_m = model.top.templates[&block.name].atoms.len();
                        for _ in 0..block.count {
                            mol_ranges.push(off..off + n_m);
                            off += n_m;
                        }
                    }
                    if let Some(r) = mol_ranges.get(default_mol_idx) {
                        r.clone().collect()
                    } else if default_mol_idx == 0 {
                        (0..topo.masses.len()).collect()
                    } else {
                        Vec::new()
                    }
                }
            };
            if indices.is_empty() {
                return Ok((Vec::new(), Vec::new()));
            }
            let m_tot: f64 = indices.iter().map(|&idx| topo.masses[idx]).sum();
            let weights: Vec<f64> = if m_tot > 0.0 {
                indices.iter().map(|&idx| topo.masses[idx] / m_tot).collect()
            } else {
                vec![1.0 / (indices.len() as f64); indices.len()]
            };
            Ok((indices, weights))
        };
        let parse_atoms_n = |spec_opt: Option<&str>, expected: usize| -> Result<Vec<usize>, String> {
            if let Some(spec) = spec_opt {
                let mut v = Vec::new();
                for tok in spec.split(',') {
                    let idx: usize = tok.trim().parse().map_err(|_| format!("bad --cv-atoms index {tok}"))?;
                    if idx == 0 || idx > topo.masses.len() {
                        return Err(format!("--cv-atoms index {idx} out of 1..={}", topo.masses.len()));
                    }
                    v.push(idx - 1);
                }
                if v.len() != expected {
                    return Err(format!("--cv {metad_cv} requires {expected} atom indices in --cv-atoms"));
                }
                Ok(v)
            } else {
                if topo.masses.len() < expected {
                    return Err(format!("system has < {expected} atoms for --cv {metad_cv}"));
                }
                Ok((0..expected).collect())
            }
        };
        let build_cv = |cv_kind: &str,
                        atoms_spec: Option<&str>,
                        ga_spec: Option<&str>,
                        gb_spec: Option<&str>|
         -> Result<CollectiveVariable, String> {
            match cv_kind.trim() {
                "dist" | "distance" => {
                    let (group_a, weights_a) = resolve_metad_group(ga_spec, 0)?;
                    let (group_b, weights_b) = resolve_metad_group(gb_spec, 1)?;
                    Ok(CollectiveVariable::ComDist {
                        group_a,
                        weights_a,
                        group_b,
                        weights_b,
                    })
                }
                "z" | "comz" => {
                    let (group_a, weights_a) = resolve_metad_group(ga_spec, 0)?;
                    let (group_b, weights_b) = if gb_spec.is_some() {
                        resolve_metad_group(gb_spec, 1)?
                    } else {
                        (Vec::new(), Vec::new())
                    };
                    Ok(CollectiveVariable::ComZ {
                        group_a,
                        weights_a,
                        group_b,
                        weights_b,
                        periodic: true,
                    })
                }
                "angle" => {
                    let a = parse_atoms_n(atoms_spec, 3)?;
                    Ok(CollectiveVariable::Angle {
                        atoms: [a[0], a[1], a[2]],
                    })
                }
                "dihedral" | "torsion" => {
                    let a = parse_atoms_n(atoms_spec, 4)?;
                    Ok(CollectiveVariable::Dihedral {
                        atoms: [a[0], a[1], a[2], a[3]],
                    })
                }
                other => Err(format!("unknown --cv '{other}' (expected dist|z|angle|dihedral)")),
            }
        };
        let ga_spec = metad_group_a.as_deref().or(pull_group.as_deref());
        let gb_spec = metad_group_b.as_deref().or(pull_ref.as_deref());
        let t_metad = p.temp_ref_k.unwrap_or(300.0);
        let cv_parts: Vec<&str> = metad_cv.split(',').map(str::trim).filter(|s| !s.is_empty()).collect();
        let width_parts: Vec<f64> = metad_hill_width_str
            .split(',')
            .map(|s| s.trim().parse::<f64>().map_err(|_| "bad --hill-width".to_string()))
            .collect::<Result<Vec<_>, _>>()?;
        if cv_parts.len() == 2 {
            let cv0 = build_cv(cv_parts[0], metad_atoms.as_deref(), ga_spec, gb_spec)?;
            let ga2 = metad_group2_a.as_deref().or(ga_spec);
            let gb2 = metad_group2_b.as_deref().or(gb_spec);
            let atoms2 = metad_atoms2.as_deref().or(metad_atoms.as_deref());
            let cv1 = build_cv(cv_parts[1], atoms2, ga2, gb2)?;
            let w0 = width_parts[0];
            let w1 = *width_parts.get(1).unwrap_or(&w0);
            topo.metad2d = Some(Metadynamics2DState::new(
                [cv0, cv1],
                metad_hill_height,
                [w0, w1],
                metad_biasfactor,
                t_metad,
                metad_pace,
            )?);
        } else if cv_parts.len() == 1 {
            let cv = build_cv(cv_parts[0], metad_atoms.as_deref(), ga_spec, gb_spec)?;
            topo.metad = Some(MetadynamicsState::new(
                cv,
                metad_hill_height,
                width_parts[0],
                metad_biasfactor,
                t_metad,
                metad_pace,
            )?);
        } else {
            return Err("invalid --cv: specify 1 CV or 2 comma-separated CVs (e.g. dist,dihedral)".into());
        }
    }
    if lambda_vdw.is_some()
        || lambda_coul.is_some()
        || dhdl_out.is_some()
        || fep_eval_lambdas_spec.is_some()
    {
        let lv = lambda_vdw.unwrap_or(0.0);
        let lc = lambda_coul.unwrap_or(0.0);
        let mut perturbed_atoms = vec![false; topo.masses.len()];
        let target_mol = couple_moltype
            .clone()
            .or_else(|| model.top.blocks.first().map(|b| b.name.clone()))
            .ok_or_else(|| "no [ molecules ] entries for alchemical decoupling".to_string())?;
        let mut off = 0usize;
        let mut matched = 0usize;
        for block in &model.top.blocks {
            let n_m = model.top.templates[&block.name].atoms.len();
            for _ in 0..block.count {
                if block.name.eq_ignore_ascii_case(&target_mol) {
                    for slot in &mut perturbed_atoms[off..off + n_m] {
                        *slot = true;
                    }
                    matched += n_m;
                }
                off += n_m;
            }
        }
        if matched == 0 {
            return Err(format!("--couple-moltype '{target_mol}' matched 0 atoms"));
        }
        let alc = AlchemicalConfig {
            perturbed_atoms,
            lambda_vdw: lv,
            lambda_coul: lc,
            sc_alpha,
            sc_power,
            sc_sigma,
            sc_coul,
            couple_intramol,
        };
        alc.validate(topo.masses.len())?;
        topo.alchemical = Some(alc);
    }
    if external_force_spec.is_some()
        || external_force_lib.is_some()
        || external_force_shm.is_some()
        || external_force_onnx.is_some()
    {
        let subset: Vec<usize> = match external_force_atoms.as_deref() {
            Some(spec) => {
                let s = spec.trim();
                if let Some((a, b)) = s.split_once('-').or_else(|| s.split_once(".."))
                    && let (Ok(start), Ok(end)) = (a.trim().parse::<usize>(), b.trim().parse::<usize>())
                {
                    if start == 0 || end < start || end > topo.masses.len() {
                        return Err(format!("--external-force-atoms range {s} out of 1..={}", topo.masses.len()));
                    }
                    (start - 1..end).collect()
                } else {
                    let mut v = Vec::new();
                    for tok in s.split(',') {
                        let idx: usize = tok.trim().parse().map_err(|_| format!("bad --external-force-atoms {tok}"))?;
                        if idx == 0 || idx > topo.masses.len() {
                            return Err(format!("--external-force-atoms index {idx} out of 1..={}", topo.masses.len()));
                        }
                        v.push(idx - 1);
                    }
                    v
                }
            }
            None => (0..topo.masses.len()).collect(),
        };
        if let Some(ref ext_spec) = external_force_spec {
            match ext_spec.to_ascii_lowercase().as_str() {
                "morse3body" | "morse_3body_ref" => {
                    let pot = Morse3BodyRefPotential {
                        subset: subset.clone(),
                        ..Default::default()
                    };
                    topo.external_forces.push(ExternalForceHook(std::sync::Arc::new(pot)));
                }
                other => {
                    return Err(format!(
                        "unknown --external-force '{other}' (supported: morse3body, or use --external-force-lib / --external-force-shm)"
                    ));
                }
            }
        }
        if let Some(ref lib_path) = external_force_lib
            && external_force_onnx.is_none()
        {
            let prov = DynamicLibExternalForce::load(
                lib_path,
                subset.clone(),
                external_force_config.as_deref(),
            )?;
            topo.external_forces.push(ExternalForceHook(std::sync::Arc::new(prov)));
        }
        if let Some(ref onnx_path) = external_force_onnx {
            fn infer_z_from_mass(m: f64) -> i64 {
                const TABLE: &[(f64, i64, f64)] = &[
                    (1.008, 1, 0.25),   // H
                    (4.0026, 2, 0.30),  // He
                    (6.94, 3, 0.40),    // Li
                    (9.012, 4, 0.40),   // Be
                    (10.81, 5, 0.45),   // B
                    (12.011, 6, 0.40),  // C
                    (14.007, 7, 0.40),  // N
                    (15.999, 8, 0.40),  // O
                    (18.998, 9, 0.40),  // F
                    (20.180, 10, 0.40), // Ne
                    (22.990, 11, 0.50), // Na
                    (24.305, 12, 0.50), // Mg
                    (26.982, 13, 0.50), // Al
                    (28.085, 14, 0.50), // Si
                    (30.974, 15, 0.50), // P
                    (32.06, 16, 0.50),  // S
                    (35.45, 17, 0.60),  // Cl
                    (39.098, 19, 0.45), // K
                    (39.948, 18, 0.35), // Ar
                    (40.078, 20, 0.45), // Ca
                    (55.845, 26, 0.80), // Fe
                    (63.546, 29, 0.80), // Cu
                    (65.38, 30, 0.80),  // Zn
                    (78.971, 34, 0.50), // Se
                    (79.904, 35, 0.55), // Br
                    (126.904, 53, 0.90),// I
                    (195.084, 78, 0.90),// Pt
                    (196.967, 79, 0.90),// Au
                ];
                let mut best = (f64::INFINITY, 1i64);
                for &(mass, z, tol) in TABLE {
                    let d = (m - mass).abs();
                    if d < tol && d < best.0 {
                        best = (d, z);
                    }
                }
                best.1
            }
            let inferred_z: Vec<i64> = subset.iter().map(|&idx| infer_z_from_mass(topo.masses[idx])).collect();
            let base_cfg_text = match &external_force_config {
                Some(raw) => {
                    let t = raw.trim();
                    if !t.is_empty() && !t.starts_with('{') {
                        Some(std::fs::read_to_string(t).map_err(|e| {
                            format!("failed to read external-force config '{t}': {e}")
                        })?)
                    } else {
                        Some(t.to_string())
                    }
                }
                None => None,
            };
            let zs_arr: Vec<String> = inferred_z.iter().map(|z| z.to_string()).collect();
            let zs_json = format!("\"atomic_numbers\":[{}]", zs_arr.join(","));
            let cfg_with_ort = match (&external_force_lib, base_cfg_text) {
                (Some(lp), Some(cfg_str)) => {
                    let t = cfg_str.trim();
                    if t.is_empty() {
                        let esc = lp.display().to_string().replace('\\', "\\\\").replace('"', "\\\"");
                        Some(format!("{{\"ort_lib\":\"{esc}\",{zs_json}}}"))
                    } else if t.starts_with('{') && t.ends_with('}') && t.len() >= 2 {
                        let mut additions = Vec::new();
                        if !t.contains("\"ort_lib\"") {
                            let esc = lp.display().to_string().replace('\\', "\\\\").replace('"', "\\\"");
                            additions.push(format!("\"ort_lib\":\"{esc}\""));
                        }
                        if !t.contains("\"atomic_numbers\"") {
                            additions.push(zs_json);
                        }
                        if additions.is_empty() {
                            Some(t.to_string())
                        } else {
                            let inner = t[1..t.len() - 1].trim();
                            if inner.is_empty() {
                                Some(format!("{{{}}}", additions.join(",")))
                            } else {
                                Some(format!("{{{},{inner}}}", additions.join(",")))
                            }
                        }
                    } else {
                        Some(cfg_str)
                    }
                }
                (Some(lp), None) => {
                    let esc = lp.display().to_string().replace('\\', "\\\\").replace('"', "\\\"");
                    Some(format!("{{\"ort_lib\":\"{esc}\",{zs_json}}}"))
                }
                (None, Some(cfg_str)) => {
                    let t = cfg_str.trim();
                    if t.starts_with('{') && t.ends_with('}') && !t.contains("\"atomic_numbers\"") {
                        let inner = t[1..t.len() - 1].trim();
                        if inner.is_empty() {
                            Some(format!("{{{zs_json}}}"))
                        } else {
                            Some(format!("{{{zs_json},{inner}}}"))
                        }
                    } else {
                        Some(cfg_str)
                    }
                }
                (None, None) => Some(format!("{{{zs_json}}}")),
            };
            let prov = OnnxCAbiExternalForce::load(
                onnx_path,
                subset.clone(),
                cfg_with_ort.as_deref(),
            )?;
            topo.external_forces.push(ExternalForceHook(std::sync::Arc::new(prov)));
        }
        if let Some(ref shm_path) = external_force_shm {
            let prov = ShmExternalForce::open(shm_path, subset, 30_000)?;
            topo.external_forces.push(ExternalForceHook(std::sync::Arc::new(prov)));
        }
    }
    let mut velocities: Vec<[f64; 3]> = model
        .gro
        .atoms
        .iter()
        .map(|a| a.velocity.unwrap_or([0.0; 3]))
        .collect();
    let mut p_init = [0.0f64; 3];
    if external_force_pme && !topo.external_forces.iter().any(|h| h.0.pme_enabled()) {
        return Err(
            "--external-force-pme requires an SHM v3 or PME-enabled ML/MM provider (enable_pme=True)".into(),
        );
    }
    let mut mlmm_zeroed_count = 0usize;
    let mlmm_nonzero_classical_count = if mlmm_zero_subset_charges {
        let (n_z, _) = topo.zero_external_force_subset_charges();
        mlmm_zeroed_count = n_z;
        0usize
    } else if !topo.external_forces.is_empty() {
        let nonzero = topo.nonzero_external_force_subset_charges();
        if external_force_pme && !nonzero.is_empty() {
            if mlmm_strict_charges {
                return Err(format!(
                    "PME-ML/MM double-counting guard: {} ML subset atom(s) (first 1-based idx={}, q={:.4} e) have non-zero classical charges in .top while --external-force-pme is enabled. Pass --mlmm-zero-subset-charges to zero ML subset classical charges automatically.",
                    nonzero.len(),
                    nonzero[0].0 + 1,
                    nonzero[0].1
                ));
            }
            eprintln!(
                "[WARN] PME-ML/MM double-counting risk: {} ML subset atom(s) (first 1-based idx={}, q={:.4} e) carry non-zero classical charges in .top. Pass --mlmm-zero-subset-charges to zero them automatically.",
                nonzero.len(),
                nonzero[0].0 + 1,
                nonzero[0].1
            );
        }
        nonzero.len()
    } else {
        0usize
    };
    for (v, &m) in velocities.iter().zip(&topo.masses) {
        if m > 0.0 {
            p_init[0] += m * v[0];
            p_init[1] += m * v[1];
            p_init[2] += m * v[2];
        }
    }

    let use_lincs = p.constraint_mode != ConstraintMode::None;
    let lincs_order = if p.lincs_order_explicit {
        p.lincs_order
    } else if p.constraint_mode == ConstraintMode::AllBonds {
        6
    } else {
        4
    };
    let lincs_iter = if p.lincs_iter_explicit {
        p.lincs_iter
    } else if p.constraint_mode == ConstraintMode::AllBonds {
        2
    } else {
        1
    };

    if no_barostat {
        p.pressure_bar = None;
    }

    let cfg = RunConfig {
        dt_ps: p.dt_ps,
        steps: p.steps,
        stride: p.stride,
        lj_cutoff_nm: p.cutoff,
        lj_modifier: p.lj_mod,
        disp_corr: p.disp_corr,
        spme: if p.enable_spme {
            Some(SpmeParams {
                cutoff: p.cutoff,
                ewald_rtol: p.ewald_rtol,
                grid: p.spme_grid,
                order: 4,
                shift: p.coul_shift,
            })
        } else {
            None
        },
        spme_zero_net_force,
        ewald_zfac: p.ewald_zfac,
        enable_3dc: p.enable_3dc,
        z_walls: if p.enable_walls {
            Some(ZWallConfig {
                enable_bottom: true,
                enable_top: true,
                density_nm3: p.wall_density,
                cutoff_nm: f64::INFINITY,
                r_linpot_nm: p.wall_r_linpot,
            })
        } else {
            None
        },
        use_lincs,
        lincs_order,
        lincs_iter,
        temp_ref_k: p.temp_ref_k,
        temp_end_k,
        tau_t_ps: p.tau_t_ps,
        pressure_bar: p.pressure_bar,
        barostat_mode: p.baro_mode,
        barostat_scale_vel,
        tau_p_ps: p.tau_p_ps,
        compressibility_bar_inv: p.compressibility,
        rng_seed: p.rng_seed,
    };

    let mut dyn_state_opt = if evap_z.is_some() {
        let mut mols = Vec::new();
        let mut off = 0usize;
        let mut mid = 1u64;
        for (seg_idx, block) in model.top.blocks.iter().enumerate() {
            let n_m = model.top.templates[&block.name].atoms.len();
            for _ in 0..block.count {
                let ids: Vec<u64> = (off..(off + n_m)).map(|x| x as u64).collect();
                mols.push(MoleculeInstance {
                    mol_id: mid,
                    template_name: block.name.clone(),
                    segment_index: seg_idx,
                    stable_atom_ids: ids,
                });
                mid += 1;
                off += n_m;
            }
        }
        Some(DynamicSystemState::new(
            mols,
            positions.clone(),
            velocities.clone(),
            topo.masses.clone(),
            topo.charges.clone(),
            model.top.blocks.len(),
        )?)
    } else {
        None
    };

    if let Some(ref cpt) = resume_cpt
        && (cpt.topology_version > 0
            || (!cpt.surviving_mol_ids.is_empty() && cpt.positions.len() != positions.len()))
    {
        if cpt.surviving_mol_ids.is_empty() {
            return Err(format!(
                "checkpoint was saved after evaporation (topology_version={}, {} atoms vs {} in --gro), but lacks surviving_mol_ids metadata; resume with the evaporated --gro-out/--top-out files",
                cpt.topology_version,
                cpt.positions.len(),
                positions.len()
            ));
        }
        if !cpt.segment_counts.is_empty() && cpt.segment_counts.len() != model.top.blocks.len() {
            return Err(format!(
                "evaporated checkpoint segment_counts length ({}) != --top [molecules] block count ({})",
                cpt.segment_counts.len(),
                model.top.blocks.len()
            ));
        }
        let surviving_set: HashSet<u64> = cpt.surviving_mol_ids.iter().copied().collect();
        let mut off = 0usize;
        let mut mid = 1u64;
        let mut kept_indices = Vec::with_capacity(cpt.positions.len());
        let mut kept_mols = Vec::with_capacity(cpt.surviving_mol_ids.len());
        for (seg_idx, block) in model.top.blocks.iter().enumerate() {
            let n_m = model.top.templates[&block.name].atoms.len();
            for _ in 0..block.count {
                if surviving_set.contains(&mid) {
                    let ids: Vec<u64> = (off..(off + n_m)).map(|x| x as u64).collect();
                    kept_indices.extend(off..(off + n_m));
                    kept_mols.push(MoleculeInstance {
                        mol_id: mid,
                        template_name: block.name.clone(),
                        segment_index: seg_idx,
                        stable_atom_ids: ids,
                    });
                }
                mid += 1;
                off += n_m;
            }
        }
        if kept_indices.len() != cpt.positions.len() {
            return Err(format!(
                "evaporated checkpoint surviving_mol_ids resolved to {} atoms, but checkpoint has {} atoms (verify --top matches original system)",
                kept_indices.len(),
                cpt.positions.len()
            ));
        }
        topo = topo.rebuild_from_kept_indices(&kept_indices);
        positions = cpt.positions.clone();
        velocities = cpt.velocities.clone();
        if evap_z.is_some() {
            let mut ds = DynamicSystemState::new(
                kept_mols,
                positions.clone(),
                velocities.clone(),
                topo.masses.clone(),
                topo.charges.clone(),
                model.top.blocks.len(),
            )?;
            ds.topology_version = cpt.topology_version;
            if !cpt.segment_counts.is_empty() {
                ds.segment_counts = cpt.segment_counts.clone();
            }
            dyn_state_opt = Some(ds);
        }
    }
    let evap_set: HashSet<String> = if evap_templates.is_empty() {
        HashSet::from([String::from("CF")])
    } else {
        evap_templates.into_iter().collect()
    };
    let evap_cfg_opt = evap_z.map(|z_abs| EvaporationConfig {
        z_absorb_nm: z_abs,
        evaporable_templates: evap_set,
        max_removals_per_step: None,
        max_mol_charge_residual_e: 1e-4,
    });

    let mut telemetry_writer = match telemetry_jsonl_out.as_deref() {
        Some(tp) => Some(crate::ecosystem::TelemetryJsonlWriter::open(
            tp,
            telemetry_append,
            telemetry_stage.clone(),
        )?),
        None => None,
    };
    let mut cpu_em_fmax: Option<f64> = None;

    let t0 = Instant::now();
    let nstlist = p.nstlist;
    let steps = p.steps;
    let dt_ps = p.dt_ps;
    let minimize_steps = p.minimize_steps;
    let minimize_step_nm = p.minimize_step_nm;
    let (summary, gpu_stats, traj_streamed): (dynamol_cpu::engine::RunSummary, GpuRunStats, bool) = match device.as_str() {
        "cpu" => {
            if minimize_steps > 0 && resume_cpt.is_none() {
                let (_em_pe, fmax) = cpu_steepest_descent_minimize(
                    model.gro.cell,
                    &mut positions,
                    &topo,
                    &cfg,
                    minimize_steps,
                    minimize_step_nm,
                )?;
                cpu_em_fmax = Some(fmax);
                if let Some(ref mut ds) = dyn_state_opt {
                    ds.positions.clone_from(&positions);
                }
            }
            let s = match (&mut dyn_state_opt, &evap_cfg_opt) {
                (Some(ds), Some(ecfg)) => run_md(
                    model.gro.cell,
                    positions,
                    velocities,
                    &topo,
                    &cfg,
                    resume_cpt.as_ref(),
                    cpt_out.as_deref().map(Path::new),
                    Some((ds, ecfg, evap_every)),
                )?,
                _ => run_md(
                    model.gro.cell,
                    positions,
                    velocities,
                    &topo,
                    &cfg,
                    resume_cpt.as_ref(),
                    cpt_out.as_deref().map(Path::new),
                    None,
                )?,
            };
            if let Some(ref mut tw) = telemetry_writer {
                let cpu_elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let cpu_ns_day = if steps > 0 && cpu_elapsed_ms > 0.0 {
                    ((steps as f64) * dt_ps / 1000.0) * (86_400_000.0 / cpu_elapsed_ms)
                } else {
                    0.0
                };
                let cur_masses: &[f64] = dyn_state_opt
                    .as_ref()
                    .map_or(&topo.masses, |ds| &ds.masses);
                let total_mass_amu: f64 = cur_masses.iter().copied().filter(|m| *m > 0.0).sum();
                let n_atoms_now = summary_atom_count(&s, cur_masses.len());
                let n_recs = s.trajectory.len();
                for (idx, rec) in s.trajectory.iter().enumerate() {
                    let is_last = idx + 1 == n_recs;
                    tw.emit(crate::ecosystem::TelemetryFrame {
                        stage_override: None,
                        step: rec.step,
                        time_ps: rec.time_ps,
                        pot_kj: rec.potential_kj,
                        kin_kj: Some(rec.kinetic_kj),
                        tot_kj: Some(rec.total_kj),
                        temp_k: Some(rec.temperature_k),
                        pressure_bar: Some(rec.pressure_bar),
                        box_diag_nm: rec.box_diag,
                        total_mass_amu,
                        atoms: n_atoms_now,
                        ns_per_day: if steps > 0 { Some(cpu_ns_day) } else { None },
                        vram_mib: None,
                        evap_count: evap_cfg_opt.as_ref().map(|_| s.evaporation_events.len() as u64),
                        fmax_kj_mol_nm: if steps == 0 { cpu_em_fmax } else { None },
                        finished: is_last,
                        converged: if steps == 0 { cpu_em_fmax.map(|fm| fm <= 1000.0) } else { None },
                    })?;
                }
            }
            (s, GpuRunStats::default(), false)
        }
        "cuda" => {
            #[cfg(feature = "cuda")]
            {
                let evap_arg = match (&mut dyn_state_opt, &evap_cfg_opt) {
                    (Some(ds), Some(ecfg)) => Some((ds, ecfg, evap_every)),
                    _ => None,
                };
                let (s, gs) = run_md_cuda(
                    model.gro.cell,
                    positions,
                    velocities,
                    &topo,
                    &cfg,
                    resume_cpt.as_ref(),
                    cpt_out.as_deref().map(Path::new),
                    evap_arg,
                    gpu_fast,
                    nstlist,
                    nstcouple,
                    temp_end_k,
                    minimize_steps,
                    minimize_step_nm,
                    print_forces,
                    traj_out.as_deref().map(|p| (p, traj_compressed)),
                    fep_eval_lambdas_spec.is_some(),
                    telemetry_writer.as_mut(),
                )?;
                (s, gs, traj_out.is_some())
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = (gpu_fast, nstlist, nstcouple, temp_end_k, minimize_steps, minimize_step_nm);
                return Err(
                    "CUDA execution requires building dynamol-cli with --features cuda".into(),
                );
            }
        }
        other => return Err(format!("unknown --device {other} (expected auto, cpu, or cuda)")),
    };
    let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let ms_per_step = if steps > 0 { wall_ms / (steps as f64) } else { 0.0 };
    let ns_per_day = if ms_per_step > 0.0 {
        (dt_ps / 1000.0) * (86_400_000.0 / ms_per_step)
    } else {
        0.0
    };

    if let Some(ref tpath) = traj_out {
        if !traj_streamed {
            let is_xtc = tpath
                .extension()
                .and_then(|s| s.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("xtc"));
            if is_xtc {
                let mut by_ver: BTreeMap<u64, Vec<&dynamol_cpu::engine::SampledFrame>> = BTreeMap::new();
                for fr in &summary.sampled_frames {
                    by_ver.entry(fr.topology_version).or_default().push(fr);
                }
                let multi_ver = by_ver.len() > 1;
                for (ver, vframes) in &by_ver {
                    let out_path = if multi_ver {
                        let stem = tpath
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .unwrap_or("traj");
                        tpath.with_file_name(format!("{stem}_v{ver}.xtc"))
                    } else {
                        tpath.clone()
                    };
                    let mut xw = XtcWriter::create(&out_path)?;
                    for fr in vframes {
                        xw.write_frame(&TrajFrame {
                            topology_version: fr.topology_version,
                            step: fr.step,
                            time_ps: fr.time_ps,
                            cell: fr.cell,
                            positions: fr.positions.clone(),
                        })?;
                    }
                    xw.flush()?;
                }
            } else {
                let mut tw = if traj_compressed {
                    TrajWriter::create_compressed(tpath)?
                } else {
                    TrajWriter::create(tpath)?
                };
                for fr in &summary.sampled_frames {
                    tw.write_frame(&TrajFrame {
                        topology_version: fr.topology_version,
                        step: fr.step,
                        time_ps: fr.time_ps,
                        cell: fr.cell,
                        positions: fr.positions.clone(),
                    })?;
                }
                tw.flush()?;
            }
        }
        if !summary.evaporation_events.is_empty() {
            let mut cur_blocks: Vec<(String, usize)> = model
                .top
                .blocks
                .iter()
                .map(|b| (b.name.clone(), b.count))
                .collect();
            let total_init_mols: usize = cur_blocks.iter().map(|(_, c)| *c).sum();
            let mut surviving_ids: Vec<u64> = (1..=(total_init_mols as u64)).collect();
            let init_ver = summary
                .evaporation_events
                .first()
                .map_or(0, |e| e.from_version);
            let mut versions_map: BTreeMap<String, Vec<(String, usize)>> = BTreeMap::new();
            let mut mol_ids_map: BTreeMap<String, Vec<u64>> = BTreeMap::new();
            versions_map.insert(init_ver.to_string(), cur_blocks.clone());
            mol_ids_map.insert(init_ver.to_string(), surviving_ids.clone());
            for ev in &summary.evaporation_events {
                let mut rm_ids = HashSet::new();
                for rm in &ev.removed {
                    if let Some(slot) = cur_blocks.get_mut(rm.segment_index) {
                        slot.1 = slot.1.saturating_sub(1);
                    }
                    rm_ids.insert(rm.mol_id);
                }
                surviving_ids.retain(|id| !rm_ids.contains(id));
                versions_map.insert(ev.to_version.to_string(), cur_blocks.clone());
                mol_ids_map.insert(ev.to_version.to_string(), surviving_ids.clone());
            }
            let topo_sidecar = PathBuf::from(format!("{}.topo.json", tpath.display()));
            let payload = serde_json::to_string_pretty(&json!({
                "versions": versions_map,
                "surviving_mol_ids": mol_ids_map,
            }))
            .map_err(|e| e.to_string())?;
            fs::write(&topo_sidecar, payload)
                .map_err(|e| format!("write {}: {e}", topo_sidecar.display()))?;
        }
    }

    if let Some(ref gpath) = gro_out {
        write_final_gro(
            gpath,
            &model,
            dyn_state_opt.as_ref(),
            &summary.final_positions,
            &summary.final_velocities,
            summary.final_cell,
        )?;
    }
    if let Some(ref tp_out) = top_out {
        write_updated_top(&top_path, tp_out, &model, &summary.final_segment_counts)?;
    }

    let evap_events_json: Vec<_> = summary
        .evaporation_events
        .iter()
        .map(|ev| {
            json!({
                "step": ev.step,
                "time_ps": ev.time_ps,
                "from_version": ev.from_version,
                "to_version": ev.to_version,
                "removed_molecules": ev.removed.len(),
                "removed_mass_amu": ev.total_removed_mass_amu,
                "removed_charge_e": ev.total_removed_charge_e,
                "removed_ke_kj": ev.total_removed_ke_kj,
                "delta_dof": ev.delta_dof,
            })
        })
        .collect();

    if let Some(ref pmf_path) = pmf_out
        && let Some(ref umb) = topo.umbrella
    {
        if let Some(parent) = pmf_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let mut w = BufWriter::new(File::create(pmf_path).map_err(|e| e.to_string())?);
        writeln!(w, "step,time_ps,z_com_nm,z0_nm,u_umbrella_kj,force_z_kj_mol_nm")
            .map_err(|e| e.to_string())?;
        let mut dummy_f = vec![[0.0; 3]; topo.masses.len()];
        let mut dummy_v = [[0.0; 3]; 3];
        let mut pmf_wrote_traj = false;
        if let Some(ref tp) = traj_out {
            let mut seg_paths = Vec::new();
            if tp.exists() {
                seg_paths.push(tp.clone());
            } else if let (Some(stem), Some(ext)) = (tp.file_stem().and_then(|s| s.to_str()), tp.extension().and_then(|s| s.to_str())) {
                let parent = tp.parent().unwrap_or_else(|| Path::new("."));
                for v in 0..64u64 {
                    let cand = parent.join(format!("{stem}_v{v}.{ext}"));
                    if cand.exists() {
                        seg_paths.push(cand);
                    } else if v > 0 {
                        break;
                    }
                }
            }
            for seg in seg_paths {
                pmf_wrote_traj = true;
                dynamol_io::traj::for_each_trajectory_chunk(&seg, 1, 0, None, 32, |chunk| {
                    for f in chunk {
                        let max_a = umb.group_a.iter().chain(umb.group_b.iter()).copied().max().unwrap_or(0);
                        if max_a >= f.positions.len() {
                            continue;
                        }
                        if dummy_f.len() < f.positions.len() {
                            dummy_f.resize(f.positions.len(), [0.0; 3]);
                        }
                        dummy_f.fill([0.0; 3]);
                        dummy_v = [[0.0; 3]; 3];
                        let (u_umb, z_cur) = dynamol_cpu::engine::evaluate_umbrella_restraint(
                            f.cell,
                            &f.positions,
                            umb,
                            &mut dummy_f,
                            &mut dummy_v,
                        )?;
                        let fz = -umb.k_kj_mol_nm2 * (z_cur - umb.z0_nm);
                        writeln!(
                            w,
                            "{},{:.6},{:.6},{:.6},{:.6},{:.6}",
                            f.step, f.time_ps, z_cur, umb.z0_nm, u_umb, fz
                        )
                        .map_err(|e| e.to_string())?;
                    }
                    Ok(())
                })?;
            }
        }
        if !pmf_wrote_traj {
            let max_a = umb.group_a.iter().chain(umb.group_b.iter()).copied().max().unwrap_or(0);
            if max_a < summary.final_positions.len() {
                let (u_umb, z_cur) = dynamol_cpu::engine::evaluate_umbrella_restraint(
                    summary.final_cell,
                    &summary.final_positions,
                    umb,
                    &mut dummy_f,
                    &mut dummy_v,
                )?;
                let fz = -umb.k_kj_mol_nm2 * (z_cur - umb.z0_nm);
                writeln!(
                    w,
                    "{},{:.6},{:.6},{:.6},{:.6},{:.6}",
                    summary.final_step, summary.final_time_ps, z_cur, umb.z0_nm, u_umb, fz
                )
                .map_err(|e| e.to_string())?;
            }
        }
        w.flush().map_err(|e| e.to_string())?;
    }

    if let Some(ref hills_path) = metad_hills_out {
        if let Some(parent) = hills_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| format!("create dir failed: {e}"))?;
        }
        let mut w = BufWriter::new(
            File::create(hills_path)
                .map_err(|e| format!("create {} failed: {e}", hills_path.display()))?,
        );
        if topo.metad2d.is_some() {
            writeln!(w, "hill_idx,center0,center1,height_kj_mol,sigma0,sigma1")
                .map_err(|e| e.to_string())?;
            for (idx, h) in summary.final_metad2d_hills.iter().enumerate() {
                writeln!(
                    w,
                    "{},{:.8},{:.8},{:.8},{:.8},{:.8}",
                    idx, h.center[0], h.center[1], h.height, h.sigma[0], h.sigma[1]
                )
                .map_err(|e| e.to_string())?;
            }
        } else {
            writeln!(w, "hill_idx,center,height_kj_mol,sigma").map_err(|e| e.to_string())?;
            for (idx, h) in summary.final_metad_hills.iter().enumerate() {
                writeln!(w, "{},{:.8},{:.8},{:.8}", idx, h.center, h.height, h.sigma)
                    .map_err(|e| e.to_string())?;
            }
        }
        w.flush().map_err(|e| e.to_string())?;
    }
    if let Some(ref fes_path) = metad_fes_out {
        if let Some(ref mut metad2d) = topo.metad2d {
            metad2d.hills = summary.final_metad2d_hills.clone();
            let periods = metad2d.periods(summary.final_cell);
            let axis_range = |dim: usize| -> (f64, f64) {
                if let Some(per) = periods[dim] {
                    if matches!(metad2d.cvs[dim], CollectiveVariable::Dihedral { .. }) {
                        (-std::f64::consts::PI, std::f64::consts::PI)
                    } else {
                        (0.0, per)
                    }
                } else if !metad2d.hills.is_empty() {
                    let min_c = metad2d
                        .hills
                        .iter()
                        .map(|h| h.center[dim])
                        .fold(f64::INFINITY, f64::min);
                    let max_c = metad2d
                        .hills
                        .iter()
                        .map(|h| h.center[dim])
                        .fold(f64::NEG_INFINITY, f64::max);
                    (
                        min_c - 2.0 * metad2d.hill_width[dim],
                        max_c + 2.0 * metad2d.hill_width[dim],
                    )
                } else {
                    (0.0, 1.0)
                }
            };
            let (lo0, hi0) = axis_range(0);
            let (lo1, hi1) = axis_range(1);
            let n_grid = 40usize;
            let g0: Vec<f64> = (0..n_grid)
                .map(|k| lo0 + (hi0 - lo0) * (k as f64) / ((n_grid - 1) as f64))
                .collect();
            let g1: Vec<f64> = (0..n_grid)
                .map(|k| lo1 + (hi1 - lo1) * (k as f64) / ((n_grid - 1) as f64))
                .collect();
            let fes2d = metad2d.reconstruct_fes_2d(&g0, &g1, periods);
            if let Some(parent) = fes_path.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent).map_err(|e| format!("create dir failed: {e}"))?;
            }
            let mut w = BufWriter::new(
                File::create(fes_path)
                    .map_err(|e| format!("create {} failed: {e}", fes_path.display()))?,
            );
            writeln!(w, "cv0,cv1,fes_kj_mol").map_err(|e| e.to_string())?;
            for (i0, &s0) in g0.iter().enumerate() {
                for (i1, &s1) in g1.iter().enumerate() {
                    writeln!(w, "{:.8},{:.8},{:.8}", s0, s1, fes2d[i0][i1])
                        .map_err(|e| e.to_string())?;
                }
            }
            w.flush().map_err(|e| e.to_string())?;
        } else if let Some(ref mut metad) = topo.metad {
            metad.hills = summary.final_metad_hills.clone();
            let period = metad.period(summary.final_cell);
            let (lo, hi) = if let Some(per) = period {
                if matches!(metad.cv, CollectiveVariable::Dihedral { .. }) {
                    (-std::f64::consts::PI, std::f64::consts::PI)
                } else {
                    (0.0, per)
                }
            } else if !metad.hills.is_empty() {
                let min_c = metad.hills.iter().map(|h| h.center).fold(f64::INFINITY, f64::min);
                let max_c = metad.hills.iter().map(|h| h.center).fold(f64::NEG_INFINITY, f64::max);
                (min_c - 2.0 * metad.hill_width, max_c + 2.0 * metad.hill_width)
            } else {
                (0.0, 1.0)
            };
            let n_grid = 100usize;
            let grid: Vec<f64> = (0..n_grid)
                .map(|k| lo + (hi - lo) * (k as f64) / ((n_grid - 1) as f64))
                .collect();
            let fes = metad.reconstruct_fes(&grid, period);
            if let Some(parent) = fes_path.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent).map_err(|e| format!("create dir failed: {e}"))?;
            }
            let mut w = BufWriter::new(
                File::create(fes_path)
                    .map_err(|e| format!("create {} failed: {e}", fes_path.display()))?,
            );
            writeln!(w, "cv,fes_kj_mol").map_err(|e| e.to_string())?;
            for (&s, &f) in grid.iter().zip(&fes) {
                writeln!(w, "{:.8},{:.8}", s, f).map_err(|e| e.to_string())?;
            }
            w.flush().map_err(|e| e.to_string())?;
        }
    }
    // Parse --fep-eval-lambdas (supports `l0,l1,...` or `lv0:lc0,lv1:lc1,...`) and evaluate U_k(x_n)
    let fep_eval_states: Vec<(f64, f64)> = if let Some(ref spec) = fep_eval_lambdas_spec {
        let mut pairs = Vec::new();
        for tok in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            if let Some((a, b)) = tok.split_once(':') {
                let lv: f64 = a.trim().parse().map_err(|_| format!("bad --fep-eval-lambdas token '{tok}'"))?;
                let lc: f64 = b.trim().parse().map_err(|_| format!("bad --fep-eval-lambdas token '{tok}'"))?;
                pairs.push((lv, lc));
            } else {
                let l: f64 = tok.parse().map_err(|_| format!("bad --fep-eval-lambdas token '{tok}'"))?;
                if lambda_coul.is_some() && lambda_vdw.is_none() {
                    pairs.push((0.0, l));
                } else if lambda_vdw.is_some() && lambda_coul.is_none() {
                    pairs.push((l, 0.0));
                } else {
                    pairs.push((l, l));
                }
            }
        }
        if pairs.is_empty() {
            return Err("--fep-eval-lambdas requires at least one lambda value".into());
        }
        pairs
    } else {
        Vec::new()
    };

    let fep_u_matrix: Vec<Vec<f64>> = if !fep_eval_states.is_empty() {
        let mut eval_topo = topo.clone();
        let mut rows = Vec::with_capacity(summary.sampled_frames.len());
        for fr in &summary.sampled_frames {
            let mut u_row = Vec::with_capacity(fep_eval_states.len());
            for &(lv_k, lc_k) in &fep_eval_states {
                if let Some(ref mut alc) = eval_topo.alchemical {
                    alc.lambda_vdw = lv_k;
                    alc.lambda_coul = lc_k;
                }
                let ev = dynamol_cpu::engine::evaluate_full(fr.cell, &fr.positions, &eval_topo, &cfg)?;
                u_row.push(ev.energies.total_potential());
            }
            rows.push(u_row);
        }
        rows
    } else {
        Vec::new()
    };

    if let Some(ref fep_path) = fep_out
        && !fep_eval_states.is_empty()
    {
        if let Some(parent) = fep_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| format!("create dir failed: {e}"))?;
        }
        let states_json: Vec<serde_json::Value> = fep_eval_states
            .iter()
            .enumerate()
            .map(|(idx, &(lv_k, lc_k))| {
                json!({
                    "index": idx,
                    "lambda_vdw": lv_k,
                    "lambda_coul": lc_k,
                    "label": format!("lv{lv_k:.3}_lc{lc_k:.3}"),
                })
            })
            .collect();
        let payload = json!({
            "temperature_k": cfg.temp_ref_k.unwrap_or(300.0),
            "simulated_lambda_vdw": topo.alchemical.as_ref().map_or(0.0, |a| a.lambda_vdw),
            "simulated_lambda_coul": topo.alchemical.as_ref().map_or(0.0, |a| a.lambda_coul),
            "states": states_json,
            "n_samples": fep_u_matrix.len(),
            "u_kj_mol": fep_u_matrix,
        });
        fs::write(
            fep_path,
            serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?,
        )
        .map_err(|e| format!("write {} failed: {e}", fep_path.display()))?;
    }

    if let Some(ref dhdl_path) = dhdl_out {
        if let Some(parent) = dhdl_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| format!("create dir failed: {e}"))?;
        }
        let mut w = BufWriter::new(
            File::create(dhdl_path)
                .map_err(|e| format!("create {} failed: {e}", dhdl_path.display()))?,
        );
        let lv = topo.alchemical.as_ref().map_or(0.0, |a| a.lambda_vdw);
        let lc = topo.alchemical.as_ref().map_or(0.0, |a| a.lambda_coul);
        if !fep_eval_states.is_empty() {
            let spec_str: Vec<String> = fep_eval_states
                .iter()
                .map(|&(a, b)| format!("{a:.6}:{b:.6}"))
                .collect();
            writeln!(w, "# fep_eval_lambdas={}", spec_str.join(",")).map_err(|e| e.to_string())?;
        }
        write!(
            w,
            "step,time_ps,lambda_vdw,lambda_coul,dhdl_vdw_kj_mol,dhdl_coul_kj_mol,dhdl_total_kj_mol"
        )
        .map_err(|e| e.to_string())?;
        for k in 0..fep_eval_states.len() {
            write!(w, ",u_state_{k}_kj_mol").map_err(|e| e.to_string())?;
        }
        writeln!(w).map_err(|e| e.to_string())?;
        for (idx, t) in summary.trajectory.iter().enumerate() {
            write!(
                w,
                "{},{:.6},{:.6},{:.6},{:.8},{:.8},{:.8}",
                t.step,
                t.time_ps,
                lv,
                lc,
                t.dhdl_vdw,
                t.dhdl_coul,
                t.dhdl_vdw + t.dhdl_coul
            )
            .map_err(|e| e.to_string())?;
            if let Some(u_row) = fep_u_matrix.get(idx) {
                for &u_val in u_row {
                    write!(w, ",{u_val:.10}").map_err(|e| e.to_string())?;
                }
            }
            writeln!(w).map_err(|e| e.to_string())?;
        }
        w.flush().map_err(|e| e.to_string())?;
    }

    let e = &summary.initial_eval.energies;
    let mut out = json!({
        "device": device,
        "gpu_mode": if device == "cuda" { if gpu_fast { "fast-mixed" } else { "deterministic-f64" } } else { "cpu-f64" },
        "peak_vram_mib": (gpu_stats.peak_vram_bytes as f64) / (1024.0 * 1024.0),
        "gpu_nb_rebuilds": gpu_stats.nb_total_rebuilds,
        "gpu_nb_disp_rebuilds": gpu_stats.nb_disp_rebuilds,
        "gpu_evap_probes": gpu_stats.evap_probes,
        "gpu_evap_d2h_skipped": gpu_stats.evap_d2h_skipped,
        "wall_ms": wall_ms,
        "ms_per_step": ms_per_step,
        "ns_per_day": ns_per_day,
        "atoms_initial": model.gro.atoms.len(),
        "atoms_final": summary.final_positions.len(),
        "atoms": model.gro.atoms.len(),
        "final_step": summary.final_step,
        "final_time_ps": summary.final_time_ps,
        "metad_hills_count": summary.final_metad_hills.len() + summary.final_metad2d_hills.len(),
        "final_topology_version": summary.final_topology_version,
        "final_segment_counts": summary.final_segment_counts,
        "evaporation_events": evap_events_json,
        "final_box_diag_nm": summary.final_cell.diagonal,
        "initial_energies_kj_mol": {
            "bond": e.bond,
            "angle": e.angle,
            "proper_dih": e.proper_dih,
            "improper_dih": e.improper_dih,
            "lj_sr": e.lj_sr,
            "lj_14": e.lj_14,
            "disp_corr": e.disp_corr,
            "coul_direct": e.coul_direct,
            "coul_recip": e.coul_recip,
            "coul_self": e.coul_self,
            "coul_excl": e.coul_excl,
            "coul_14": e.coul_14,
            "slab_3dc": e.slab_3dc,
            "z_walls": e.z_walls,
            "posres": e.posres,
            "umbrella": e.umbrella,
            "metad": e.metad,
            "external": e.external,
            "dhdl_vdw_kj_mol": e.dhdl_vdw,
            "dhdl_coul_kj_mol": e.dhdl_coul,
            "total_potential": e.total_potential(),
        },
        "initial_virial_kj_mol": summary.initial_eval.virial,
        "trajectory": summary.trajectory.iter().map(|t| json!({
            "step": t.step,
            "time_ps": t.time_ps,
            "potential_kj": t.potential_kj,
            "kinetic_kj": t.kinetic_kj,
            "total_kj": t.total_kj,
            "temperature_k": t.temperature_k,
            "pressure_bar": t.pressure_bar,
            "pressure_diag_bar": t.pressure_diag_bar,
            "box_diag": t.box_diag,
        })).collect::<Vec<_>>(),
    });
    let final_masses: &[f64] = dyn_state_opt
        .as_ref()
        .map_or(&topo.masses, |ds| &ds.masses);
    if summary.final_velocities.len() != final_masses.len() {
        return Err(format!(
            "final velocity/mass length mismatch ({} vs {})",
            summary.final_velocities.len(),
            final_masses.len()
        ));
    }
    let mut p_final = [0.0f64; 3];
    for (v, &m) in summary.final_velocities.iter().zip(final_masses) {
        if m > 0.0 {
            p_final[0] += m * v[0];
            p_final[1] += m * v[1];
            p_final[2] += m * v[2];
        }
    }
    let dp = [
        p_final[0] - p_init[0],
        p_final[1] - p_init[1],
        p_final[2] - p_init[2],
    ];
    let momentum_drift_norm = (dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2]).sqrt();
    out["initial_momentum_amu_nm_ps"] = json!(p_init);
    out["final_momentum_amu_nm_ps"] = json!(p_final);
    out["momentum_drift_norm"] = json!(momentum_drift_norm);
    if !topo.external_forces.is_empty() {
        out["mlmm_subset_charges_zeroed"] = json!(mlmm_zero_subset_charges);
        out["mlmm_zeroed_charge_count"] = json!(mlmm_zeroed_count);
        out["mlmm_nonzero_classical_charges_count"] = json!(mlmm_nonzero_classical_count);
    }
    if let Some(fmax) = cpu_em_fmax {
        out["minimize_fmax_kj_mol_nm"] = json!(fmax);
    }
    if let Some(ref tp) = telemetry_jsonl_out {
        out["telemetry_jsonl"] = json!(tp.display().to_string());
    }
    if let Some(ref xdir) = xvg_out_dir {
        let total_mass_final: f64 = final_masses.iter().copied().filter(|m| *m > 0.0).sum();
        let xvg_files = crate::ecosystem::write_xvg_suite(xdir, &summary.trajectory, total_mass_final)?;
        out["xvg_files"] = json!(xvg_files);
    }
    if let Some(ref mscene) = molnova_scene_out {
        let mut res_names: Vec<String> = model.top.blocks.iter().map(|b| b.name.clone()).collect();
        if res_names.is_empty() {
            for a in &model.gro.atoms {
                if !res_names.contains(&a.residue_name) {
                    res_names.push(a.residue_name.clone());
                }
            }
        }
        let struct_for_scene = gro_out.as_deref().or(gro_path.as_deref()).or(cpt_in.as_deref()).unwrap_or(&top_path);
        let top_for_scene = top_out.as_deref().unwrap_or(&top_path);
        let scene_title = model.top.system.trim();
        let title_str = if scene_title.is_empty() { "DynaMol MD Scene" } else { scene_title };
        crate::ecosystem::write_molnova_scene_v1(
            mscene,
            title_str,
            struct_for_scene,
            traj_out.as_deref(),
            Some(top_for_scene),
            &res_names,
        )?;
        out["molnova_scene"] = json!(mscene.display().to_string());
    }
    if print_forces {
        out["initial_forces_kj_mol_nm"] = json!(summary.initial_eval.forces);
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&out).map_err(|e| e.to_string())?
    );
    Ok(())
}

pub(crate) fn resolve_mass_group(
    model: &dynamol_io::Model,
    masses: &[f64],
    spec_opt: Option<&str>,
    default_first_mol: bool,
) -> Result<(Vec<usize>, Vec<f64>), String> {
    let indices: Vec<usize> = match spec_opt {
        Some(spec) => {
            let s = spec.trim();
            if let Some((a, b)) = s.split_once('-').or_else(|| s.split_once(".."))
                && let (Ok(start), Ok(end)) = (a.trim().parse::<usize>(), b.trim().parse::<usize>())
            {
                if start == 0 || end < start || end > masses.len() {
                    return Err(format!("atom range {s} out of 1..={}", masses.len()));
                }
                (start - 1..end).collect()
            } else if s.chars().all(|c| c.is_ascii_digit() || c == ',' || c.is_whitespace()) {
                let mut v = Vec::new();
                for tok in s.split(',') {
                    let idx: usize = tok.trim().parse().map_err(|_| format!("bad atom index {tok}"))?;
                    if idx == 0 || idx > masses.len() {
                        return Err(format!("atom index {idx} out of 1..={}", masses.len()));
                    }
                    v.push(idx - 1);
                }
                v
            } else {
                let mut v = Vec::new();
                let mut off = 0usize;
                for block in &model.top.blocks {
                    let tmpl = &model.top.templates[&block.name];
                    let n_m = tmpl.atoms.len();
                    for _ in 0..block.count {
                        if block.name.eq_ignore_ascii_case(s) {
                            v.extend(off..off + n_m);
                        }
                        off += n_m;
                    }
                }
                if v.is_empty() {
                    return Err(format!("pull group template '{s}' matched 0 atoms"));
                }
                v
            }
        }
        None if default_first_mol => {
            if let Some(first_blk) = model.top.blocks.first() {
                let n_m = model.top.templates[&first_blk.name].atoms.len();
                (0..n_m).collect()
            } else {
                (0..masses.len()).collect()
            }
        }
        None => Vec::new(),
    };
    if indices.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let m_tot: f64 = indices.iter().map(|&idx| masses[idx]).sum();
    let weights: Vec<f64> = if m_tot > 0.0 {
        indices.iter().map(|&idx| masses[idx] / m_tot).collect()
    } else {
        vec![1.0 / (indices.len() as f64); indices.len()]
    };
    Ok((indices, weights))
}

#[cfg(feature = "cuda")]
pub(crate) fn build_resident_gpu_engine(
    cell: dynamol_core::Cell,
    positions: &[dynamol_core::Vec3],
    velocities: &[dynamol_core::Vec3],
    topo: &FullTopology,
    cfg: &RunConfig,
    fast_mode: bool,
    nstlist: usize,
) -> Result<ResidentGpuEngine, String> {
    let spme = cfg.spme.unwrap_or(SpmeParams {
        cutoff: cfg.lj_cutoff_nm,
        ewald_rtol: 1e-5,
        grid: [32, 32, 32],
        order: 4,
        shift: true,
    });
    let beta = if cfg.spme.is_some() { spme.beta()? } else { 0.0 };
    let spme_grid = if cfg.spme.is_some() {
        spme.grid
    } else {
        [8, 8, 8]
    };

    let atom_types_i32: Vec<i32> = topo.atom_type_ids.iter().map(|&t| t as i32).collect();
    let type_sig: Vec<f64> = topo.atom_types.iter().map(|t| t.sigma).collect();
    let type_eps: Vec<f64> = topo.atom_types.iter().map(|t| t.epsilon).collect();
    let wall_sig: Vec<f64> = topo.wall_params.iter().map(|w| w.sigma).collect();
    let wall_eps: Vec<f64> = topo.wall_params.iter().map(|w| w.epsilon).collect();

    let mut excl_off = Vec::with_capacity(topo.exclusions.len() + 1);
    let mut excl_idx = Vec::new();
    excl_off.push(0i32);
    for row in &topo.exclusions {
        for &j in row {
            excl_idx.push(j as i32);
        }
        excl_off.push(excl_idx.len() as i32);
    }

    let mut bonds = Vec::new();
    let mut angles = Vec::new();
    let mut ub_angles = Vec::new();
    let mut dihedrals = Vec::new();
    let mut rb_dihedrals = Vec::new();
    let mut harm_impropers = Vec::new();
    for term in &topo.bonded {
        match term.potential {
            BondedPot::Bond { length_nm, k } => bonds.push(BondGpu {
                i: term.atoms[0] as i32,
                j: term.atoms[1] as i32,
                r0: length_nm,
                k,
            }),
            BondedPot::Angle { radians, k } => angles.push(AngleGpu {
                i: term.atoms[0] as i32,
                j: term.atoms[1] as i32,
                k: term.atoms[2] as i32,
                theta0: radians,
                k_theta: k,
            }),
            BondedPot::UreyBradley {
                radians,
                k_theta,
                r13_nm,
                k_ub,
            } => ub_angles.push(UbAngleGpu {
                i: term.atoms[0] as i32,
                j: term.atoms[1] as i32,
                k: term.atoms[2] as i32,
                theta0: radians,
                k_theta,
                r13_0: r13_nm,
                k_ub,
            }),
            BondedPot::Periodic {
                phase_radians,
                k,
                multiplicity,
            } => dihedrals.push(DihedralGpu {
                i: term.atoms[0] as i32,
                j: term.atoms[1] as i32,
                k: term.atoms[2] as i32,
                l: term.atoms[3] as i32,
                phi0: phase_radians,
                k_phi: k,
                mult: multiplicity as i32,
            }),
            BondedPot::RyckaertBellemans { c } => rb_dihedrals.push(RbDihedralGpu {
                i: term.atoms[0] as i32,
                j: term.atoms[1] as i32,
                k: term.atoms[2] as i32,
                l: term.atoms[3] as i32,
                c,
            }),
            BondedPot::ImproperHarmonic { xi0_radians, k } => {
                harm_impropers.push(HarmonicImproperGpu {
                    i: term.atoms[0] as i32,
                    j: term.atoms[1] as i32,
                    k: term.atoms[2] as i32,
                    l: term.atoms[3] as i32,
                    xi0: xi0_radians,
                    k_xi: k,
                })
            }
        }
    }

    let mut pairs_14 = Vec::with_capacity(topo.lj_pairs.len());
    let mut seen_coul_14 = HashSet::<(usize, usize)>::new();
    for (idx, p) in topo.lj_pairs.iter().enumerate() {
        let (a, b) = if p.atoms[0] < p.atoms[1] {
            (p.atoms[0], p.atoms[1])
        } else {
            (p.atoms[1], p.atoms[0])
        };
        let fudge_qq = if seen_coul_14.insert((a, b)) {
            topo.coul_14_scales.get(&(a, b)).copied().unwrap_or(0.0)
        } else {
            0.0
        };
        let [c6, c12] = topo
            .lj_pair_14_c6_c12
            .get(idx)
            .copied()
            .unwrap_or_else(|| {
                let s6 = p.parameters.sigma.powi(6);
                [4.0 * p.parameters.epsilon * s6, 4.0 * p.parameters.epsilon * s6 * s6]
            });
        pairs_14.push(Pair14Gpu {
            i: a as i32,
            j: b as i32,
            sigma: p.parameters.sigma,
            epsilon: p.parameters.epsilon,
            fudge_qq,
            c6,
            c12,
        });
    }

    let lincs: Vec<LincsGpu> = topo
        .active_constraints(cfg.use_lincs)
        .into_iter()
        .map(|c| LincsGpu {
            i: c.i as i32,
            j: c.j as i32,
            length: c.length,
        })
        .collect();

    let settles: Vec<SettleGpu> = topo
        .settles
        .iter()
        .map(|s| SettleGpu {
            ow: s.ow as i32,
            hw1: s.hw1 as i32,
            hw2: s.hw2 as i32,
            d_oh: s.d_oh,
            d_hh: s.d_hh,
        })
        .collect();

    let vsites: Vec<VSiteGpu> = topo
        .vsites
        .iter()
        .map(|v| {
            let (kind, i, j, k, l, a, b, c) = match v.kind {
                VSiteKind::TwoLinear { i, j, a } => (21, i as i32, j as i32, -1, -1, a, 0.0, 0.0),
                VSiteKind::TwoFixedDist { i, j, d } => (22, i as i32, j as i32, -1, -1, d, 0.0, 0.0),
                VSiteKind::ThreeLinear { i, j, k, a, b } => (31, i as i32, j as i32, k as i32, -1, a, b, 0.0),
                VSiteKind::ThreeFixedDist { i, j, k, a, d } => (32, i as i32, j as i32, k as i32, -1, a, d, 0.0),
                VSiteKind::ThreeOutOfPlane { i, j, k, a, b, c } => (34, i as i32, j as i32, k as i32, -1, a, b, c),
                VSiteKind::FourFixedDistNormal { i, j, k, l, a, b, c } => (42, i as i32, j as i32, k as i32, l as i32, a, b, c),
            };
            VSiteGpu {
                vsite: v.vsite as i32,
                i,
                j,
                k,
                l,
                kind,
                a,
                b,
                c,
            }
        })
        .collect();

    let (enable_walls, wall_rho, wall_r_linpot) = match cfg.z_walls {
        Some(w) => (true, w.density_nm3, w.r_linpot_nm),
        None => (false, 0.0, 0.0),
    };

    let remove_com_mode: u8 = if cfg.temp_ref_k.is_some()
        && topo.posres.is_empty()
        && topo
            .umbrella
            .as_ref()
            .is_none_or(|u| !u.group_b.is_empty())
    {
        if cfg.z_walls.is_some() { 2 } else { 1 }
    } else {
        0
    };

    let (lj_shift, lj_rswitch) = match cfg.lj_modifier {
        Modifier::PotentialShift => (true, 0.0),
        Modifier::Plain => (false, 0.0),
        Modifier::ForceSwitch { start } => (false, start),
    };
    let coul_shift = cfg.spme.as_ref().is_none_or(|spme| spme.shift);

    let mut eng = ResidentGpuEngine::new(
        positions,
        velocities,
        &topo.masses,
        &topo.charges,
        &atom_types_i32,
        &type_sig,
        &type_eps,
        &wall_sig,
        &wall_eps,
        &excl_off,
        &excl_idx,
        &bonds,
        &angles,
        &ub_angles,
        &dihedrals,
        &rb_dihedrals,
        &harm_impropers,
        &pairs_14,
        &lincs,
        &settles,
        &vsites,
        cell,
        cfg.lj_cutoff_nm,
        beta,
        spme_grid,
        cfg.ewald_zfac,
        cfg.enable_3dc,
        enable_walls,
        wall_rho,
        wall_r_linpot,
        fast_mode,
        nstlist.max(1),
        remove_com_mode,
        lj_shift,
        coul_shift,
        topo.comb_rule,
        lj_rswitch,
    )?;
    if topo.lj_pair_matrix.len() == topo.atom_types.len() * topo.atom_types.len() {
        let (pair_c6, pair_c12): (Vec<f64>, Vec<f64>) = topo
            .lj_pair_matrix
            .iter()
            .map(|&[c6, c12]| (c6, c12))
            .unzip();
        eng.set_pair_matrix(&pair_c6, &pair_c12)?;
    }
    eng.set_lincs_params(cfg.lincs_order, cfg.lincs_iter)?;
    if cfg.spme_zero_net_force {
        eng.set_spme_zero_net_force(true)?;
    }
    if !topo.posres.is_empty() {
        let posres_gpu: Vec<PosResGpu> = topo
            .posres
            .iter()
            .map(|pr| PosResGpu {
                atom: pr.atom as i32,
                _pad: 0,
                ref_pos: pr.ref_pos,
                fc: pr.fc,
            })
            .collect();
        eng.set_position_restraints(&posres_gpu)?;
    }
    if !topo.cmaps.is_empty() {
        let mut grid_offsets = Vec::with_capacity(topo.cmap_grids.len());
        let mut flat_coeffs = Vec::<f64>::new();
        for g in &topo.cmap_grids {
            grid_offsets.push((flat_coeffs.len() / 16) as i32);
            for c in &g.coeffs {
                flat_coeffs.extend_from_slice(c);
            }
        }
        let cmaps_gpu: Vec<CmapGpu> = topo
            .cmaps
            .iter()
            .map(|cm| {
                let g = &topo.cmap_grids[cm.grid_idx];
                CmapGpu {
                    i: cm.atoms[0] as i32,
                    j: cm.atoms[1] as i32,
                    k: cm.atoms[2] as i32,
                    l: cm.atoms[3] as i32,
                    m: cm.atoms[4] as i32,
                    grid_offset: grid_offsets[cm.grid_idx],
                    n_phi: g.n_phi as i32,
                    n_psi: g.n_psi as i32,
                }
            })
            .collect();
        eng.set_cmaps(&cmaps_gpu, &flat_coeffs)?;
    }
    if let Some(ref umb) = topo.umbrella {
        let ga: Vec<i32> = umb.group_a.iter().map(|&a| a as i32).collect();
        let gb: Vec<i32> = umb.group_b.iter().map(|&a| a as i32).collect();
        eng.set_umbrella(
            &ga,
            &umb.weights_a,
            &gb,
            &umb.weights_b,
            umb.z0_nm,
            umb.k_kj_mol_nm2,
        )?;
    }
    if let Some(ref metad) = topo.metad {
        let mut flat_hills = Vec::with_capacity(metad.hills.len() * 3);
        for h in &metad.hills {
            flat_hills.push(h.center);
            flat_hills.push(h.height);
            flat_hills.push(h.sigma);
        }
        match &metad.cv {
            CollectiveVariable::ComZ {
                group_a,
                weights_a,
                group_b,
                weights_b,
                periodic,
            } => {
                let ga: Vec<i32> = group_a.iter().map(|&a| a as i32).collect();
                let gb: Vec<i32> = group_b.iter().map(|&a| a as i32).collect();
                eng.set_metad(1, *periodic, [0; 4], &ga, weights_a, &gb, weights_b, &flat_hills)?;
            }
            CollectiveVariable::ComDist {
                group_a,
                weights_a,
                group_b,
                weights_b,
            } => {
                let ga: Vec<i32> = group_a.iter().map(|&a| a as i32).collect();
                let gb: Vec<i32> = group_b.iter().map(|&a| a as i32).collect();
                eng.set_metad(2, false, [0; 4], &ga, weights_a, &gb, weights_b, &flat_hills)?;
            }
            CollectiveVariable::Angle { atoms } => {
                eng.set_metad(
                    3,
                    false,
                    [atoms[0] as i32, atoms[1] as i32, atoms[2] as i32, 0],
                    &[],
                    &[],
                    &[],
                    &[],
                    &flat_hills,
                )?;
            }
            CollectiveVariable::Dihedral { atoms } => {
                eng.set_metad(
                    4,
                    true,
                    [
                        atoms[0] as i32,
                        atoms[1] as i32,
                        atoms[2] as i32,
                        atoms[3] as i32,
                    ],
                    &[],
                    &[],
                    &[],
                    &[],
                    &flat_hills,
                )?;
            }
        }
    }
    if let Some(ref metad2d) = topo.metad2d {
        let mut flat_hills = Vec::with_capacity(metad2d.hills.len() * 5);
        for h in &metad2d.hills {
            flat_hills.push(h.center[0]);
            flat_hills.push(h.center[1]);
            flat_hills.push(h.height);
            flat_hills.push(h.sigma[0]);
            flat_hills.push(h.sigma[1]);
        }
        type EncodedCv = (i32, bool, [i32; 4], Vec<i32>, Vec<f64>, Vec<i32>, Vec<f64>);
        let encode_cv = |cv: &CollectiveVariable| -> EncodedCv {
            match cv {
                CollectiveVariable::ComZ { group_a, weights_a, group_b, weights_b, periodic } => (
                    1, *periodic, [0; 4],
                    group_a.iter().map(|&a| a as i32).collect(), weights_a.clone(),
                    group_b.iter().map(|&a| a as i32).collect(), weights_b.clone(),
                ),
                CollectiveVariable::ComDist { group_a, weights_a, group_b, weights_b } => (
                    2, false, [0; 4],
                    group_a.iter().map(|&a| a as i32).collect(), weights_a.clone(),
                    group_b.iter().map(|&a| a as i32).collect(), weights_b.clone(),
                ),
                CollectiveVariable::Angle { atoms } => (
                    3, false, [atoms[0] as i32, atoms[1] as i32, atoms[2] as i32, 0],
                    Vec::new(), Vec::new(), Vec::new(), Vec::new(),
                ),
                CollectiveVariable::Dihedral { atoms } => (
                    4, true, [atoms[0] as i32, atoms[1] as i32, atoms[2] as i32, atoms[3] as i32],
                    Vec::new(), Vec::new(), Vec::new(), Vec::new(),
                ),
            }
        };
        let (k0, p0, a0, ga0, wa0, gb0, wb0) = encode_cv(&metad2d.cvs[0]);
        let (k1, p1, a1, ga1, wa1, gb1, wb1) = encode_cv(&metad2d.cvs[1]);
        eng.set_metad2d(
            k0, p0, a0, &ga0, &wa0, &gb0, &wb0,
            k1, p1, a1, &ga1, &wa1, &gb1, &wb1,
            &flat_hills,
        )?;
    }
    if let Some(ref alc) = topo.alchemical {
        eng.set_alchemical(
            &alc.perturbed_atoms,
            &topo.charges,
            alc.lambda_vdw,
            alc.lambda_coul,
            alc.sc_alpha,
            alc.sc_power,
            alc.sc_sigma,
            alc.sc_coul,
            alc.couple_intramol,
        )?;
    }
    Ok(eng)
}

#[cfg(feature = "cuda")]
#[cfg(test)]
mod tests {
    use super::{ConstraintMode, TopologyBuildOptions, build_full_topology_with_options};

    #[test]
    fn hmr_conserves_molecule_mass_and_protects_settle_and_vsites() {
        let top_src = "\
[ defaults ]
1 2 yes 0.5 0.83333333
[ atomtypes ]
c3  c3  6 12.011 0.0 A 0.340 0.360
hc  hc  1  1.008 0.0 A 0.260 0.065
OW  OW  8 15.9994 0.0 A 0.316 0.650
HW  HW  1  1.008  0.0 A 0.000 0.000
MW  MW  0  0.000  0.0 D 0.000 0.000
[ moleculetype ]
Eth 3
[ atoms ]
1 c3 1 ETH C1 1 0.0 12.011
2 c3 1 ETH C2 1 0.0 12.011
3 hc 1 ETH H1 1 0.0  1.008
4 hc 1 ETH H2 1 0.0  1.008
[ bonds ]
1 2 1 0.153 250000
1 3 1 0.109 300000
2 4 1 0.109 300000
[ moleculetype ]
VSOL 2
[ atoms ]
1 OW 1 VSW OW  1  0.00 15.9994
2 HW 1 VSW HW1 1  0.52  1.008
3 HW 1 VSW HW2 1  0.52  1.008
4 MW 1 VSW MW  1 -1.04  0.000
[ bonds ]
1 2 1 0.09572 450000
1 3 1 0.09572 450000
[ virtual_sites3 ]
4 1 2 3 1 0.128 0.128
[ moleculetype ]
SOL 2
[ atoms ]
1 OW 1 SOL OW  1 -0.8476 15.9994
2 HW 1 SOL HW1 1  0.4238  1.008
3 HW 1 SOL HW2 1  0.4238  1.008
[ settles ]
1 1 0.1000 0.1633
[ system ]
Mix
[ molecules ]
Eth 1
VSOL 1
SOL 1
";
        let gro_src = "\
Mix
11
    1ETH     C1    1   0.500   0.500   0.500
    1ETH     C2    2   0.653   0.500   0.500
    1ETH     H1    3   0.500   0.609   0.500
    1ETH     H2    4   0.653   0.609   0.500
    2VSW     OW    5   1.500   0.500   0.500
    2VSW    HW1    6   1.596   0.500   0.500
    2VSW    HW2    7   1.476   0.592   0.500
    2VSW     MW    8   1.510   0.512   0.500
    3SOL     OW    9   2.000   1.500   1.500
    3SOL    HW1   10   2.100   1.500   1.500
    3SOL    HW2   11   1.967   1.594   1.500
   3.00000   3.00000   3.00000
";
        let pid = std::process::id();
        let top_p = std::env::temp_dir().join(format!("dynamol-hmr-test-{pid}.top"));
        let gro_p = std::env::temp_dir().join(format!("dynamol-hmr-test-{pid}.gro"));
        std::fs::write(&top_p, top_src).unwrap();
        std::fs::write(&gro_p, gro_src).unwrap();
        let model = dynamol_io::load(&gro_p, &top_p).unwrap();
        let _ = std::fs::remove_file(&top_p);
        let _ = std::fs::remove_file(&gro_p);

        let opts_ref = TopologyBuildOptions {
            constraint_mode: ConstraintMode::HBonds,
            hmr_factor: None,
        };
        let opts_hmr = TopologyBuildOptions {
            constraint_mode: ConstraintMode::AllBonds,
            hmr_factor: Some(3.0),
        };
        let ref_topo = build_full_topology_with_options(&model, None, &[], opts_ref).unwrap();
        let hmr_topo = build_full_topology_with_options(&model, None, &[], opts_hmr).unwrap();

        // Total Eth mass strictly conserved
        let m_eth_ref: f64 = ref_topo.masses[0..4].iter().sum();
        let m_eth_hmr: f64 = hmr_topo.masses[0..4].iter().sum();
        assert!((m_eth_ref - m_eth_hmr).abs() < 1e-12);
        // Eth H redistributed 3x; C reduced symmetrically
        assert!((hmr_topo.masses[2] - 3.024).abs() < 1e-12);
        assert!((hmr_topo.masses[0] - (12.011 - 2.016)).abs() < 1e-12);
        // Virtual site MW stays 0.0; SOL (SETTLE) stays 1.008; all-bonds removes Eth C-C harmonic bond
        assert_eq!(hmr_topo.masses[7], 0.0);
        assert!((hmr_topo.masses[9] - 1.008).abs() < 1e-12);
        assert!((hmr_topo.masses[10] - 1.008).abs() < 1e-12);
        // Pre-HMR H-bonds in all-bonds are still detected (Eth 1-2,1-3,2-4 + VSOL 1-2,1-3)
        assert_eq!(hmr_topo.constraints.len(), 5);
        assert!(hmr_topo.bonded.is_empty());
    }
}

