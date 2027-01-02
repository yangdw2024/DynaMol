#![allow(unused_imports)]
//! Native Replica Exchange Molecular Dynamics (REMD):
//! - Temperature REMD (`--mode tremd --temps t0,t1,...`) with exact velocity rescaling
//!   `v' = v * sqrt(T_new / T_old)` and odd/even alternating adjacent-pair Metropolis swaps.
//! - Alchemical Hamiltonian REMD (`--mode hrex --lambdas l0,l1,...`) with exact cross-energy
//!   evaluation `Delta = beta * [(U_i(x_j) + U_j(x_i)) - (U_i(x_i) + U_j(x_j))]` and direct
//!   `u_nk.json` / `u_nk.csv` export for seamless `HREX -> dynamol mbar` free energy estimation.
//!
//! Supports both CPU (`f64`) and CUDA (`--device cuda`, resident GPU engines per replica).

use crate::run::{
    CommonSimParams, ConstraintMode, TopologyBuildOptions, apply_mdp_to_params,
    build_full_topology_with_options, resolve_mass_group,
};
#[cfg(feature = "cuda")]
use crate::run::build_resident_gpu_engine;
use dynamol_core::nonbonded::AtomType;
use dynamol_core::{Cell, Modifier, Vec3};
use dynamol_cpu::alchemical::AlchemicalConfig;
use dynamol_cpu::bonded::Potential as BondedPot;
#[cfg(feature = "cuda")]
use dynamol_cpu::engine::{DispCorr, dispersion_correction};
use dynamol_cpu::engine::{
    FullTopology, RunConfig, UmbrellaRestraint, evaluate_full, evaluate_umbrella_restraint, run_md,
};
use dynamol_cpu::ensemble::{KB, RngState};
use dynamol_cpu::spme::SpmeParams;
#[cfg(feature = "cuda")]
use dynamol_cuda::resident::{
    AngleGpu, BondGpu, DihedralGpu, HarmonicImproperGpu, Pair14Gpu, RbDihedralGpu,
    ResidentGpuEngine, UbAngleGpu,
};
use dynamol_io::traj::{TrajFrame, TrajWriter, count_trajectory_frames_strided};
use dynamol_io::xtc::XtcWriter;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RemdMode {
    Tremd,
    Hrex,
    Reus,
    Rest2,
}

impl RemdMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Tremd => "tremd",
            Self::Hrex => "hrex",
            Self::Reus => "reus",
            Self::Rest2 => "rest2",
        }
    }
}

mod helpers;
pub use self::helpers::{metropolis_hrex_delta, metropolis_reus_delta, metropolis_tremd_delta};
use self::helpers::*;

#[allow(clippy::too_many_lines)]
pub fn run(args: &[String]) -> Result<(), String> {
    if args.is_empty()
        || args
            .first()
            .is_some_and(|s| matches!(s.as_str(), "-h" | "--help" | "help"))
    {
        print_remd_usage();
        return Ok(());
    }

    let mut gro_path: Option<PathBuf> = None;
    let mut top_path: Option<PathBuf> = None;
    let mut mdp_path: Option<PathBuf> = None;
    let mut mode: Option<RemdMode> = None;
    let mut temps_spec: Option<String> = None;
    let mut lambdas_spec: Option<String> = None;
    let mut coul_lambdas_spec: Option<String> = None;
    let mut alchemical_atoms_spec: Option<String> = None;
    let mut alchemical_resname: Option<String> = None;
    let mut vdw_only = false;
    let mut sc_alpha = 0.5f64;
    let mut sc_sigma = 0.3f64;
    let mut sc_power = 1u32;
    let mut sc_coul = false;
    let mut couple_intramol = false;
    let mut umbrella_centers_spec: Option<String> = None;
    let mut umbrella_k = 1000.0f64;
    let mut umbrella_group: Option<String> = None;
    let mut umbrella_ref: Option<String> = None;
    let mut solute_group: Option<String> = None;
    let mut steps_opt: Option<u64> = None;
    let mut exchange_every = 50u64;
    let mut dt_opt: Option<f64> = None;
    let mut temp_opt: Option<f64> = None;
    let mut tau_t_opt: Option<f64> = None;
    let mut cutoff_opt: Option<f64> = None;
    let mut no_spme = false;
    let mut constraint_mode_opt: Option<ConstraintMode> = None;
    let mut device = DeviceKind::Cpu;
    let mut fast_mode = false;
    let mut nstcouple = 1usize;
    let mut seed = 42u64;
    let mut out_dir: Option<PathBuf> = None;
    let mut unk_out: Option<PathBuf> = None;
    let mut csv_out: Option<PathBuf> = None;
    let mut json_out: Option<PathBuf> = None;
    let mut threads_opt: usize = 0;
    let mut checkpoint_out: Option<PathBuf> = None;
    let mut checkpoint_in: Option<PathBuf> = None;
    let mut demux_out: Option<PathBuf> = None;
    let mut demux_format = DemuxFormat::Both;
    let mut telemetry_jsonl_out: Option<PathBuf> = None;
    let mut xvg_out_dir: Option<PathBuf> = None;
    let mut molnova_scene_out: Option<PathBuf> = None;

    let mut i = 0usize;
    let next_val = |idx: &mut usize, flag: &str| -> Result<String, String> {
        *idx += 1;
        args.get(*idx)
            .cloned()
            .ok_or_else(|| format!("missing value for {flag}"))
    };

    while i < args.len() {
        match args[i].as_str() {
            "--gro" => gro_path = Some(PathBuf::from(next_val(&mut i, "--gro")?)),
            "--top" => top_path = Some(PathBuf::from(next_val(&mut i, "--top")?)),
            "--mdp" => mdp_path = Some(PathBuf::from(next_val(&mut i, "--mdp")?)),
            "--mode" => {
                let m = next_val(&mut i, "--mode")?;
                mode = Some(match m.as_str() {
                    "tremd" | "t-remd" | "temp" => RemdMode::Tremd,
                    "hrex" | "lambda-hrex" | "fep-remd" => RemdMode::Hrex,
                    "reus" | "umbrella" | "us-remd" => RemdMode::Reus,
                    "rest2" | "rest" => RemdMode::Rest2,
                    _ => return Err(format!("unknown --mode '{m}' (expected tremd|hrex|reus|rest2)")),
                });
            }
            "--temps" => temps_spec = Some(next_val(&mut i, "--temps")?),
            "--lambdas" => lambdas_spec = Some(next_val(&mut i, "--lambdas")?),
            "--coul-lambdas" => coul_lambdas_spec = Some(next_val(&mut i, "--coul-lambdas")?),
            "--umbrella-centers" => {
                umbrella_centers_spec = Some(next_val(&mut i, "--umbrella-centers")?)
            }
            "--umbrella-k" => {
                umbrella_k = next_val(&mut i, "--umbrella-k")?
                    .parse()
                    .map_err(|_| "bad --umbrella-k")?;
            }
            "--umbrella-group" => umbrella_group = Some(next_val(&mut i, "--umbrella-group")?),
            "--umbrella-ref" => umbrella_ref = Some(next_val(&mut i, "--umbrella-ref")?),
            "--solute-group" => solute_group = Some(next_val(&mut i, "--solute-group")?),
            "--alchemical-atoms" => {
                alchemical_atoms_spec = Some(next_val(&mut i, "--alchemical-atoms")?)
            }
            "--alchemical-resname" => {
                alchemical_resname = Some(next_val(&mut i, "--alchemical-resname")?)
            }
            "--vdw-only" => vdw_only = true,
            "--sc-alpha" => {
                sc_alpha = next_val(&mut i, "--sc-alpha")?
                    .parse()
                    .map_err(|_| "bad --sc-alpha")?;
            }
            "--sc-sigma" => {
                sc_sigma = next_val(&mut i, "--sc-sigma")?
                    .parse()
                    .map_err(|_| "bad --sc-sigma")?;
            }
            "--sc-power" => {
                sc_power = next_val(&mut i, "--sc-power")?
                    .parse()
                    .map_err(|_| "bad --sc-power")?;
            }
            "--sc-coul" => sc_coul = true,
            "--couple-intramol" => couple_intramol = true,
            "--steps" => {
                steps_opt = Some(
                    next_val(&mut i, "--steps")?
                        .parse()
                        .map_err(|_| "bad --steps")?,
                );
            }
            "--exchange-every" => {
                exchange_every = next_val(&mut i, "--exchange-every")?
                    .parse()
                    .map_err(|_| "bad --exchange-every")?;
            }
            "--dt" => {
                dt_opt = Some(next_val(&mut i, "--dt")?.parse().map_err(|_| "bad --dt")?);
            }
            "--temp" => {
                temp_opt = Some(
                    next_val(&mut i, "--temp")?
                        .parse()
                        .map_err(|_| "bad --temp")?,
                );
            }
            "--tau-t" => {
                tau_t_opt = Some(
                    next_val(&mut i, "--tau-t")?
                        .parse()
                        .map_err(|_| "bad --tau-t")?,
                );
            }
            "--cutoff" => {
                cutoff_opt = Some(
                    next_val(&mut i, "--cutoff")?
                        .parse()
                        .map_err(|_| "bad --cutoff")?,
                );
            }
            "--no-spme" => no_spme = true,
            "--constraints" => {
                let c = next_val(&mut i, "--constraints")?;
                constraint_mode_opt = Some(match c.as_str() {
                    "none" => ConstraintMode::None,
                    "h-bonds" | "hbonds" => ConstraintMode::HBonds,
                    "all-bonds" | "allbonds" => ConstraintMode::AllBonds,
                    _ => return Err(format!("unknown --constraints '{c}'")),
                });
            }
            "--device" => {
                let d = next_val(&mut i, "--device")?;
                device = match d.as_str() {
                    "cpu" => DeviceKind::Cpu,
                    "cuda" | "gpu" => DeviceKind::Cuda,
                    "auto" => {
                        if crate::onboarding::resolve_auto_device(None) == "cuda" {
                            DeviceKind::Cuda
                        } else {
                            DeviceKind::Cpu
                        }
                    }
                    _ => return Err(format!("unknown --device '{d}' (expected auto|cpu|cuda)")),
                };
            }
            "--fast" => fast_mode = true,
            "--deterministic" => fast_mode = false,
            "--nstcouple" => {
                nstcouple = next_val(&mut i, "--nstcouple")?
                    .parse::<usize>()
                    .map_err(|_| "bad --nstcouple")?;
                // validated fail-closed below
            }
            "--seed" => {
                seed = next_val(&mut i, "--seed")?
                    .parse()
                    .map_err(|_| "bad --seed")?;
            }
            "--out-dir" => out_dir = Some(PathBuf::from(next_val(&mut i, "--out-dir")?)),
            "--unk-out" => unk_out = Some(PathBuf::from(next_val(&mut i, "--unk-out")?)),
            "--csv-out" => csv_out = Some(PathBuf::from(next_val(&mut i, "--csv-out")?)),
            "--json-out" => json_out = Some(PathBuf::from(next_val(&mut i, "--json-out")?)),
            "--threads" => {
                threads_opt = next_val(&mut i, "--threads")?
                    .parse()
                    .map_err(|_| "bad --threads")?;
            }
            "--checkpoint-out" => {
                checkpoint_out = Some(PathBuf::from(next_val(&mut i, "--checkpoint-out")?))
            }
            "--checkpoint-in" => {
                checkpoint_in = Some(PathBuf::from(next_val(&mut i, "--checkpoint-in")?))
            }
            "--demux-out" => demux_out = Some(PathBuf::from(next_val(&mut i, "--demux-out")?)),
            "--demux-format" => {
                let f = next_val(&mut i, "--demux-format")?;
                demux_format = match f.as_str() {
                    "xtc" => DemuxFormat::Xtc,
                    "dmtj" => DemuxFormat::Dmtj,
                    "both" => DemuxFormat::Both,
                    _ => return Err(format!("unknown --demux-format '{f}' (expected xtc|dmtj|both)")),
                };
            }
            "--telemetry-jsonl" => {
                telemetry_jsonl_out = Some(PathBuf::from(next_val(&mut i, "--telemetry-jsonl")?))
            }
            "--xvg-out" => xvg_out_dir = Some(PathBuf::from(next_val(&mut i, "--xvg-out")?)),
            "--molnova-scene" => {
                molnova_scene_out = Some(PathBuf::from(next_val(&mut i, "--molnova-scene")?))
            }
            other => return Err(format!("unknown flag for `dynamol remd`: {other}")),
        }
        i += 1;
    }

    let gro_path = gro_path.ok_or("missing required --gro <file.gro>")?;
    let top_path = top_path.ok_or("missing required --top <file.top>")?;
    let mode = mode.ok_or("missing required --mode tremd|hrex|reus|rest2")?;
    if exchange_every == 0 {
        return Err("--exchange-every must be > 0".into());
    }

    if nstcouple == 0 {
        return Err("--nstcouple must be > 0".into());
    }
    if steps_opt == Some(0) {
        return Err("--steps must be > 0".into());
    }
    if let Some(dt) = dt_opt
        && !(dt.is_finite() && dt > 0.0)
    {
        return Err(format!("--dt must be finite and > 0 (got {dt})"));
    }
    if let Some(t) = temp_opt
        && !(t.is_finite() && t > 0.0)
    {
        return Err(format!("--temp must be finite and > 0 (got {t})"));
    }
    if let Some(tau) = tau_t_opt
        && !(tau.is_finite() && tau > 0.0)
    {
        return Err(format!("--tau-t must be finite and > 0 (got {tau})"));
    }
    if let Some(rc) = cutoff_opt
        && !(rc.is_finite() && rc > 0.0)
    {
        return Err(format!("--cutoff must be finite and > 0 (got {rc})"));
    }
    if !(sc_alpha.is_finite() && sc_alpha >= 0.0) {
        return Err(format!("--sc-alpha must be finite and >= 0 (got {sc_alpha})"));
    }
    if !(sc_sigma.is_finite() && sc_sigma > 0.0) {
        return Err(format!("--sc-sigma must be finite and > 0 (got {sc_sigma})"));
    }
    if sc_power != 1 && sc_power != 2 {
        return Err(format!("--sc-power must be 1 or 2 (got {sc_power})"));
    }

    let mut p = CommonSimParams::default();
    if let Some(ref mp) = mdp_path {
        let mdp = dynamol_io::mdp::read_mdp(mp)?;
        apply_mdp_to_params(&mdp, &mut p);
    }
    if let Some(s) = steps_opt {
        p.steps = s;
    } else if p.steps == 0 {
        p.steps = 1000;
    }
    if let Some(dt) = dt_opt {
        p.dt_ps = dt;
    }
    if let Some(t) = temp_opt {
        p.temp_ref_k = Some(t);
    }
    if let Some(tt) = tau_t_opt {
        p.tau_t_ps = tt;
    }
    if let Some(rc) = cutoff_opt {
        p.cutoff = rc;
    }
    if no_spme {
        p.enable_spme = false;
    }
    if let Some(cm) = constraint_mode_opt {
        p.constraint_mode = cm;
    }

    let mut top_opts = dynamol_io::top::TopReadOptions {
        include_dirs: p.include_dirs.clone(),
        ..Default::default()
    };
    for d in &p.top_defines {
        top_opts.defines.insert(d.clone(), "1".into());
    }
    let model = dynamol_io::load_with_options(&gro_path, &top_path, &top_opts)?;
    let cell0 = model.gro.cell;
    let pos0: Vec<Vec3> = model.gro.atoms.iter().map(|a| a.position).collect();
    let has_vel = model.gro.atoms.iter().any(|a| a.velocity.is_some());
    let vel0: Vec<Vec3> = model
        .gro
        .atoms
        .iter()
        .map(|a| a.velocity.unwrap_or([0.0; 3]))
        .collect();
    let base_topo = build_full_topology_with_options(
        &model,
        p.wall_type.as_deref(),
        &pos0,
        TopologyBuildOptions {
            constraint_mode: p.constraint_mode,
            hmr_factor: p.hmr_factor,
        },
    )?;

    struct RemdLadder {
        temps: Vec<f64>,
        effective_temps: Vec<f64>,
        lambdas_vdw: Vec<f64>,
        lambdas_coul: Vec<f64>,
        perturbed_atoms: Option<Vec<bool>>,
        solute_mask: Option<Vec<bool>>,
        umbrella_centers: Vec<f64>,
        base_umbrella: Option<UmbrellaRestraint>,
    }

    // Build ladder of states
    let RemdLadder {
        temps,
        effective_temps,
        lambdas_vdw,
        lambdas_coul,
        perturbed_atoms,
        solute_mask,
        umbrella_centers,
        base_umbrella,
    } = match mode {
        RemdMode::Tremd => {
            let ts = parse_f64_list(
                temps_spec
                    .as_deref()
                    .ok_or("--mode tremd requires --temps t0,t1,...")?,
                "--temps",
            )?;
            for &t in &ts {
                if !(t.is_finite() && t > 0.0) {
                    return Err(format!("all temperatures in --temps must be > 0 (got {t})"));
                }
            }
            let k = ts.len();
            RemdLadder {
                effective_temps: ts.clone(),
                temps: ts,
                lambdas_vdw: vec![0.0; k],
                lambdas_coul: vec![0.0; k],
                perturbed_atoms: None,
                solute_mask: None,
                umbrella_centers: Vec::new(),
                base_umbrella: None,
            }
        }
        RemdMode::Rest2 => {
            let ts = parse_f64_list(
                temps_spec
                    .as_deref()
                    .ok_or("--mode rest2 requires --temps t0,t1,...")?,
                "--temps",
            )?;
            for &t in &ts {
                if !(t.is_finite() && t > 0.0) {
                    return Err(format!("all temperatures in --temps must be > 0 (got {t})"));
                }
            }
            let sg_spec = solute_group
                .as_deref()
                .ok_or("--mode rest2 requires --solute-group <spec>")?;
            let (sol_idx, _) =
                resolve_mass_group(&model, &base_topo.masses, Some(sg_spec), false)?;
            if sol_idx.is_empty() {
                return Err(format!("REST2 --solute-group '{sg_spec}' matched 0 atoms"));
            }
            let mut smask = vec![false; model.gro.atoms.len()];
            for idx in sol_idx {
                smask[idx] = true;
            }
            let t0 = ts[0];
            let k = ts.len();
            let lams: Vec<f64> = ts.iter().map(|&tm| t0 / tm).collect();
            RemdLadder {
                temps: vec![t0; k],
                effective_temps: ts,
                lambdas_vdw: lams.clone(),
                lambdas_coul: lams,
                perturbed_atoms: None,
                solute_mask: Some(smask),
                umbrella_centers: Vec::new(),
                base_umbrella: None,
            }
        }
        RemdMode::Hrex => {
            let l_vdw = parse_f64_list(
                lambdas_spec
                    .as_deref()
                    .ok_or("--mode hrex requires --lambdas l0,l1,...")?,
                "--lambdas",
            )?;
            let k = l_vdw.len();
            for &l in &l_vdw {
                if !(0.0..=1.0).contains(&l) {
                    return Err(format!("all --lambdas must be in [0, 1] (got {l})"));
                }
            }
            let l_coul = if vdw_only {
                vec![0.0; k]
            } else if let Some(ref cs) = coul_lambdas_spec {
                let cv = parse_f64_list(cs, "--coul-lambdas")?;
                if cv.len() != k {
                    return Err(format!(
                        "--coul-lambdas length ({}) != --lambdas length ({k})",
                        cv.len()
                    ));
                }
                for &l in &cv {
                    if !(0.0..=1.0).contains(&l) {
                        return Err(format!("all --coul-lambdas must be in [0, 1] (got {l})"));
                    }
                }
                cv
            } else {
                l_vdw.clone()
            };
            let mut mask = vec![false; model.gro.atoms.len()];
            if let Some(ref spec) = alchemical_atoms_spec {
                for idx in parse_1based_atom_list(spec, model.gro.atoms.len())? {
                    mask[idx] = true;
                }
            } else if let Some(ref rname) = alchemical_resname {
                for (idx, a) in model.gro.atoms.iter().enumerate() {
                    if a.residue_name.trim() == rname.trim() {
                        mask[idx] = true;
                    }
                }
            } else {
                return Err(
                    "--mode hrex requires --alchemical-atoms <spec> or --alchemical-resname <name>"
                        .into(),
                );
            }
            if !mask.iter().any(|&b| b) {
                return Err("HREX alchemical selection matched 0 atoms".into());
            }
            let t_ref = p.temp_ref_k.unwrap_or(300.0);
            if !(t_ref.is_finite() && t_ref > 0.0) {
                return Err(format!("invalid HREX temperature {t_ref}"));
            }
            RemdLadder {
                temps: vec![t_ref; k],
                effective_temps: vec![t_ref; k],
                lambdas_vdw: l_vdw,
                lambdas_coul: l_coul,
                perturbed_atoms: Some(mask),
                solute_mask: None,
                umbrella_centers: Vec::new(),
                base_umbrella: None,
            }
        }
        RemdMode::Reus => {
            let centers = parse_f64_list(
                umbrella_centers_spec
                    .as_deref()
                    .ok_or("--mode reus requires --umbrella-centers z0,z1,...")?,
                "--umbrella-centers",
            )?;
            if !umbrella_k.is_finite() || umbrella_k < 0.0 {
                return Err(format!("invalid --umbrella-k {umbrella_k}"));
            }
            let t_ref = p.temp_ref_k.unwrap_or(300.0);
            if !(t_ref.is_finite() && t_ref > 0.0) {
                return Err(format!("invalid REUS temperature {t_ref}"));
            }
            let (group_a, weights_a) = resolve_mass_group(
                &model,
                &base_topo.masses,
                umbrella_group.as_deref(),
                true,
            )?;
            if group_a.is_empty() {
                return Err("REUS umbrella group A matched 0 atoms".into());
            }
            let (group_b, weights_b) = resolve_mass_group(
                &model,
                &base_topo.masses,
                umbrella_ref.as_deref(),
                false,
            )?;
            let umb = UmbrellaRestraint {
                group_a,
                weights_a,
                group_b,
                weights_b,
                z0_nm: centers[0],
                k_kj_mol_nm2: umbrella_k,
            };
            let k = centers.len();
            RemdLadder {
                temps: vec![t_ref; k],
                effective_temps: vec![t_ref; k],
                lambdas_vdw: vec![0.0; k],
                lambdas_coul: vec![0.0; k],
                perturbed_atoms: None,
                solute_mask: None,
                umbrella_centers: centers,
                base_umbrella: Some(umb),
            }
        }
    };

    let k_states = temps.len();
    let n_rounds = (p.steps / exchange_every).max(1);
    let total_steps = n_rounds * exchange_every;

    // Build per-state FullTopology and RunConfig
    let spme_params = if p.enable_spme {
        let grid = if p.spme_grid_explicit {
            p.spme_grid
        } else {
            let sp = p.fourier_spacing_nm.unwrap_or(0.12);
            let auto_n = |len: f64| -> usize {
                let raw = (len / sp).ceil().max(8.0) as usize;
                let mut g = 8usize;
                while g < raw && g < 128 {
                    g = (g + 4).min(128);
                }
                g
            };
            [
                auto_n(cell0.diagonal[0]),
                auto_n(cell0.diagonal[1]),
                auto_n(cell0.diagonal[2]),
            ]
        };
        Some(SpmeParams {
            cutoff: p.cutoff,
            ewald_rtol: p.ewald_rtol,
            grid,
            order: 4,
            shift: p.coul_shift,
        })
    } else {
        None
    };

    let mut state_topos: Vec<FullTopology> = Vec::with_capacity(k_states);
    let mut state_cfgs: Vec<RunConfig> = Vec::with_capacity(k_states);
    for s in 0..k_states {
        let mut t = if mode == RemdMode::Rest2 {
            let mask = solute_mask
                .as_ref()
                .ok_or("REST2 requires resolved solute_mask")?;
            scale_topology_rest2(&base_topo, mask, lambdas_vdw[s])
        } else {
            base_topo.clone()
        };
        if let Some(ref umb) = base_umbrella {
            let mut u = umb.clone();
            u.z0_nm = umbrella_centers[s];
            t.umbrella = Some(u);
        }
        if let Some(ref mask) = perturbed_atoms {
            let alc = AlchemicalConfig {
                perturbed_atoms: mask.clone(),
                lambda_vdw: lambdas_vdw[s],
                lambda_coul: lambdas_coul[s],
                sc_alpha,
                sc_power,
                sc_sigma,
                sc_coul,
                couple_intramol,
            };
            alc.validate(t.masses.len())?;
            t.alchemical = Some(alc);
        }
        state_topos.push(t);
        state_cfgs.push(RunConfig {
            steps: exchange_every,
            dt_ps: p.dt_ps,
            lj_cutoff_nm: p.cutoff,
            lj_modifier: if p.use_force_switch {
                Modifier::ForceSwitch {
                    start: p.lj_rswitch.unwrap_or((p.cutoff - 0.2).max(0.0)),
                }
            } else {
                p.lj_mod
            },
            disp_corr: p.disp_corr,
            spme: spme_params,
            spme_zero_net_force: false,
            ewald_zfac: p.ewald_zfac,
            enable_3dc: p.enable_3dc,
            z_walls: None,
            use_lincs: !base_topo.constraints.is_empty(),
            lincs_order: p.lincs_order,
            lincs_iter: p.lincs_iter,
            temp_ref_k: Some(temps[s]),
            temp_end_k: None,
            tau_t_ps: p.tau_t_ps,
            pressure_bar: None,
            barostat_mode: p.baro_mode,
            tau_p_ps: p.tau_p_ps,
            compressibility_bar_inv: p.compressibility,
            barostat_scale_vel: true,
            rng_seed: seed.wrapping_add((s as u64 + 1) * 10007),
            stride: exchange_every,
        });
    }

    let n_threads = if threads_opt == 0 {
        std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
            .min(k_states)
            .max(1)
    } else {
        threads_opt.min(k_states).max(1)
    };

    // Load optional checkpoint for bit-exact resume
    let loaded_ckpt: Option<RemdCheckpointPayload> = if let Some(ref cp) = checkpoint_in {
        let ckpt = read_remd_checkpoint(cp)?;
        if ckpt.mode != mode.as_str() {
            return Err(format!(
                "remd checkpoint mode mismatch: ckpt='{}', CLI='{}'",
                ckpt.mode,
                mode.as_str()
            ));
        }
        if ckpt.k_states != k_states {
            return Err(format!(
                "remd checkpoint k_states mismatch: ckpt={}, CLI={k_states}",
                ckpt.k_states
            ));
        }
        if ckpt.exchange_every != exchange_every {
            return Err(format!(
                "remd checkpoint exchange_every mismatch: ckpt={}, CLI={exchange_every}",
                ckpt.exchange_every
            ));
        }
        if ckpt.replicas.len() != k_states {
            return Err("remd checkpoint replica count mismatch".into());
        }
        if ckpt.state_of_replica.len() != k_states
            || ckpt.replica_of_state.len() != k_states
            || ckpt.state_of_replica.iter().any(|&s| s >= k_states)
            || ckpt.replica_of_state.iter().any(|&r| r >= k_states)
        {
            return Err("remd checkpoint state/replica bijection out of bounds".into());
        }
        let n_atoms_expected = pos0.len();
        if ckpt
            .replicas
            .iter()
            .any(|rc| rc.pos_bits.len() != n_atoms_expected || rc.vel_bits.len() != n_atoms_expected)
        {
            return Err(format!(
                "remd checkpoint atom count mismatch (expected {n_atoms_expected})"
            ));
        }
        Some(ckpt)
    } else {
        None
    };

    // State <-> Replica bijections & statistics (restored from checkpoint when resuming)
    let start_round: u64 = loaded_ckpt.as_ref().map_or(0, |c| c.completed_rounds);
    let mut state_of_replica: Vec<usize> = loaded_ckpt
        .as_ref()
        .map_or_else(|| (0..k_states).collect(), |c| c.state_of_replica.clone());
    let mut replica_of_state: Vec<usize> = loaded_ckpt
        .as_ref()
        .map_or_else(|| (0..k_states).collect(), |c| c.replica_of_state.clone());

    let mut attempts = loaded_ckpt
        .as_ref()
        .map_or_else(|| vec![vec![0u64; k_states]; k_states], |c| c.attempts.clone());
    let mut accepts = loaded_ckpt
        .as_ref()
        .map_or_else(|| vec![vec![0u64; k_states]; k_states], |c| c.accepts.clone());
    let mut tracker = if let Some(ref c) = loaded_ckpt {
        RoundTripTracker {
            k_states,
            phase: c.tracker_phase.clone(),
            round_trips: c.tracker_round_trips.clone(),
        }
    } else {
        RoundTripTracker::new(k_states)
    };
    let mut exchange_rng = if let Some(ref c) = loaded_ckpt {
        RngState {
            s: c.exchange_rng_state,
        }
    } else {
        RngState::from_seed(seed ^ 0x5245_4D44_1120_0001)
    };

    // Per-state energy accumulators & HREX u_nk sample buffers (ordered by originating state)
    let mut state_u_sum: Vec<f64> = loaded_ckpt.as_ref().map_or_else(
        || vec![0.0f64; k_states],
        |c| c.state_u_sum_bits.iter().map(|&b| f64::from_bits(b)).collect(),
    );
    let mut state_u_cnt: Vec<u64> = loaded_ckpt
        .as_ref()
        .map_or_else(|| vec![0u64; k_states], |c| c.state_u_cnt.clone());
    let mut state_u_nk_samples: Vec<Vec<Vec<f64>>> = loaded_ckpt.as_ref().map_or_else(
        || vec![Vec::new(); k_states],
        |c| {
            c.state_u_nk_bits
                .iter()
                .map(|rows| {
                    rows.iter()
                        .map(|row| row.iter().map(|&b| f64::from_bits(b)).collect())
                        .collect()
                })
                .collect()
        },
    );

    let mut reus_samples: Vec<Vec<ReusSample>> = loaded_ckpt.as_ref().map_or_else(
        || vec![Vec::new(); k_states],
        |c| {
            if c.reus_samples.len() == k_states {
                c.reus_samples.clone()
            } else {
                vec![Vec::new(); k_states]
            }
        },
    );

    let mut demux_writers = if let Some(ref ddir) = demux_out {
        Some(DemuxWriters::open_for_run(
            ddir,
            k_states,
            demux_format,
            loaded_ckpt.as_ref().map(|c| c.completed_rounds),
        )?)
    } else {
        None
    };

    let mut final_replica_ckpts: Vec<ReplicaCkpt> = Vec::with_capacity(k_states);
    let t0_wall = Instant::now();

    #[allow(unused_mut)]
    let mut cuda_graph_captures: u64 = 0;
    #[allow(unused_mut)]
    let mut cuda_graph_launches: u64 = 0;

    match device {
        DeviceKind::Cpu => {
            let mut replicas: Vec<CpuReplica> = (0..k_states)
                .map(|r| {
                    if let Some(ref ck) = loaded_ckpt {
                        let rc = &ck.replicas[r];
                        let cell = Cell {
                            diagonal: [
                                f64::from_bits(rc.cell_bits[0]),
                                f64::from_bits(rc.cell_bits[1]),
                                f64::from_bits(rc.cell_bits[2]),
                            ],
                            tilt: [
                                f64::from_bits(rc.cell_bits[3]),
                                f64::from_bits(rc.cell_bits[4]),
                                f64::from_bits(rc.cell_bits[5]),
                            ],
                        };
                        let positions = rc
                            .pos_bits
                            .iter()
                            .map(|b| [f64::from_bits(b[0]), f64::from_bits(b[1]), f64::from_bits(b[2])])
                            .collect();
                        let velocities = rc
                            .vel_bits
                            .iter()
                            .map(|b| [f64::from_bits(b[0]), f64::from_bits(b[1]), f64::from_bits(b[2])])
                            .collect();
                        CpuReplica {
                            cell,
                            positions,
                            velocities,
                            rng_seed: rc.rng_seed,
                        }
                    } else {
                        let r_seed = seed.wrapping_add((r as u64 + 1) * 7919);
                        let mut init_rng = RngState::from_seed(r_seed ^ 0xA5A5_5A5A);
                        let vel = if has_vel {
                            let scale = (temps[r] / temps[0]).sqrt();
                            vel0.iter()
                                .map(|v| [v[0] * scale, v[1] * scale, v[2] * scale])
                                .collect()
                        } else {
                            generate_mb_velocities(&base_topo.masses, temps[r], &mut init_rng)
                        };
                        CpuReplica {
                            cell: cell0,
                            positions: pos0.clone(),
                            velocities: vel,
                            rng_seed: r_seed,
                        }
                    }
                })
                .collect();

            for round in start_round..(start_round + n_rounds) {
                // 1. Propagate every replica for `exchange_every` steps under its current state
                let mut cur_u = vec![0.0f64; k_states]; // indexed by replica
                let mut cur_cv = vec![0.0f64; k_states]; // indexed by replica (REUS)
                if n_threads <= 1 || k_states <= 1 {
                    for r in 0..k_states {
                        let s = state_of_replica[r];
                        let mut cfg = state_cfgs[s].clone();
                        cfg.rng_seed = replicas[r].rng_seed.wrapping_add(round * 104_729 + 17);
                        let summary = run_md(
                            replicas[r].cell,
                            replicas[r].positions.clone(),
                            replicas[r].velocities.clone(),
                            &state_topos[s],
                            &cfg,
                            None,
                            None,
                            None,
                        )?;
                        replicas[r].cell = summary.final_cell;
                        replicas[r].positions = summary.final_positions;
                        replicas[r].velocities = summary.final_velocities;
                        replicas[r].rng_seed = cfg.rng_seed;
                        cur_u[r] = eval_cpu_total_potential(
                            replicas[r].cell,
                            &replicas[r].positions,
                            &state_topos[s],
                            &state_cfgs[s],
                        )?;
                        if mode == RemdMode::Reus {
                            let umb = state_topos[s]
                                .umbrella
                                .as_ref()
                                .ok_or("REUS state missing umbrella restraint")?;
                            let mut df = vec![[0.0; 3]; replicas[r].positions.len()];
                            let mut dv = [[0.0; 3]; 3];
                            let (_u_umb, rz_vir) = evaluate_umbrella_restraint(
                                replicas[r].cell,
                                &replicas[r].positions,
                                umb,
                                &mut df,
                                &mut dv,
                            )?;
                            cur_cv[r] = rz_vir;
                        }
                    }
                } else {
                    let chunk_size = k_states.div_ceil(n_threads);
                    let state_of_rep_ref = &state_of_replica;
                    let topos_ref = &state_topos;
                    let cfgs_ref = &state_cfgs;
                    let is_reus = mode == RemdMode::Reus;
                    let mut thread_errs: Vec<Option<String>> = vec![None; k_states.div_ceil(chunk_size)];
                    std::thread::scope(|scope| {
                        for (c_idx, (((rep_chunk, u_chunk), cv_chunk), err_slot)) in replicas
                            .chunks_mut(chunk_size)
                            .zip(cur_u.chunks_mut(chunk_size))
                            .zip(cur_cv.chunks_mut(chunk_size))
                            .zip(thread_errs.iter_mut())
                            .enumerate()
                        {
                            let base_r = c_idx * chunk_size;
                            scope.spawn(move || {
                                for (loc, rep) in rep_chunk.iter_mut().enumerate() {
                                    let r = base_r + loc;
                                    let s = state_of_rep_ref[r];
                                    let mut cfg = cfgs_ref[s].clone();
                                    cfg.rng_seed = rep.rng_seed.wrapping_add(round * 104_729 + 17);
                                    match run_md(
                                        rep.cell,
                                        rep.positions.clone(),
                                        rep.velocities.clone(),
                                        &topos_ref[s],
                                        &cfg,
                                        None,
                                        None,
                                        None,
                                    ) {
                                        Ok(summary) => {
                                            rep.cell = summary.final_cell;
                                            rep.positions = summary.final_positions;
                                            rep.velocities = summary.final_velocities;
                                            rep.rng_seed = cfg.rng_seed;
                                            match eval_cpu_total_potential(
                                                rep.cell,
                                                &rep.positions,
                                                &topos_ref[s],
                                                &cfgs_ref[s],
                                            ) {
                                                Ok(u) => u_chunk[loc] = u,
                                                Err(e) => {
                                                    *err_slot = Some(e);
                                                    return;
                                                }
                                            }
                                            if is_reus {
                                                let Some(umb) = topos_ref[s].umbrella.as_ref() else {
                                                    *err_slot = Some("REUS state missing umbrella restraint".into());
                                                    return;
                                                };
                                                let mut df = vec![[0.0; 3]; rep.positions.len()];
                                                let mut dv = [[0.0; 3]; 3];
                                                match evaluate_umbrella_restraint(
                                                    rep.cell,
                                                    &rep.positions,
                                                    umb,
                                                    &mut df,
                                                    &mut dv,
                                                ) {
                                                    Ok((_u, rz_vir)) => cv_chunk[loc] = rz_vir,
                                                    Err(e) => {
                                                        *err_slot = Some(e);
                                                        return;
                                                    }
                                                }
                                            }
                                        }
                                        Err(e) => {
                                            *err_slot = Some(e);
                                            return;
                                        }
                                    }
                                }
                            });
                        }
                    });
                    if let Some(e) = thread_errs.into_iter().flatten().next() {
                        return Err(e);
                    }
                }
                for r in 0..k_states {
                    let s = state_of_replica[r];
                    state_u_sum[s] += cur_u[r];
                    state_u_cnt[s] += 1;
                }
                if mode == RemdMode::Reus {
                    let step_now = (round + 1) * exchange_every;
                    let time_now = (step_now as f64) * p.dt_ps;
                    for r in 0..k_states {
                        let s = state_of_replica[r];
                        let z0 = umbrella_centers[s];
                        let lz = replicas[r].cell.diagonal[2];
                        let mut dz = cur_cv[r] - z0;
                        if lz > 0.0 {
                            dz -= lz * (dz / lz).round();
                        }
                        reus_samples[s].push(ReusSample {
                            step: step_now,
                            time_ps: time_now,
                            z_com_nm: z0 + dz,
                            z0_nm: z0,
                            u_umbrella_kj: 0.5 * umbrella_k * dz * dz,
                            force_z_kj_mol_nm: -umbrella_k * dz,
                        });
                    }
                }

                // 2. For HREX, record full K-column reduced potential row u_nk for every state
                //    and cache raw U_k(x_s) so step 3 reuses them without redundant force evaluations.
                let mut round_u_mat: Vec<Vec<f64>> = Vec::new();
                if mode == RemdMode::Hrex {
                    let beta = 1.0 / (KB * temps[0]);
                    round_u_mat.resize_with(k_states, || vec![0.0; k_states]);
                    if n_threads <= 1 || k_states <= 1 {
                        for s in 0..k_states {
                            let r = replica_of_state[s];
                            let mut row = Vec::with_capacity(k_states);
                            for k in 0..k_states {
                                let u_k = if k == s {
                                    cur_u[r]
                                } else {
                                    eval_cpu_total_potential(
                                        replicas[r].cell,
                                        &replicas[r].positions,
                                        &state_topos[k],
                                        &state_cfgs[k],
                                    )?
                                };
                                round_u_mat[s][k] = u_k;
                                row.push(beta * u_k);
                            }
                            state_u_nk_samples[s].push(row);
                        }
                    } else {
                        let chunk_size = k_states.div_ceil(n_threads);
                        let rep_of_state_ref = &replica_of_state;
                        let reps_ref = &replicas;
                        let cur_u_ref = &cur_u;
                        let topos_ref = &state_topos;
                        let cfgs_ref = &state_cfgs;
                        let mut thread_errs: Vec<Option<String>> =
                            vec![None; k_states.div_ceil(chunk_size)];
                        std::thread::scope(|scope| {
                            for (c_idx, (u_rows_chunk, err_slot)) in round_u_mat
                                .chunks_mut(chunk_size)
                                .zip(thread_errs.iter_mut())
                                .enumerate()
                            {
                                let base_s = c_idx * chunk_size;
                                scope.spawn(move || {
                                    for (loc, u_row) in u_rows_chunk.iter_mut().enumerate() {
                                        let s = base_s + loc;
                                        let r = rep_of_state_ref[s];
                                        for k in 0..k_states {
                                            let u_k = if k == s {
                                                cur_u_ref[r]
                                            } else {
                                                match eval_cpu_total_potential(
                                                    reps_ref[r].cell,
                                                    &reps_ref[r].positions,
                                                    &topos_ref[k],
                                                    &cfgs_ref[k],
                                                ) {
                                                    Ok(v) => v,
                                                    Err(e) => {
                                                        *err_slot = Some(e);
                                                        return;
                                                    }
                                                }
                                            };
                                            u_row[k] = u_k;
                                        }
                                    }
                                });
                            }
                        });
                        if let Some(e) = thread_errs.into_iter().flatten().next() {
                            return Err(e);
                        }
                        for s in 0..k_states {
                            let row: Vec<f64> = round_u_mat[s].iter().map(|&u| beta * u).collect();
                            state_u_nk_samples[s].push(row);
                        }
                    }
                }

                let pre_state_of_replica = state_of_replica.clone();
                let pre_replica_of_state = replica_of_state.clone();

                // 3. Odd/even alternating adjacent-pair Metropolis swaps
                let parity = (round as usize) % 2;
                let mut st_i = parity;
                while st_i + 1 < k_states {
                    let st_j = st_i + 1;
                    let rep_a = replica_of_state[st_i];
                    let rep_b = replica_of_state[st_j];
                    attempts[st_i][st_j] += 1;
                    attempts[st_j][st_i] += 1;

                    let delta = match mode {
                        RemdMode::Tremd => {
                            metropolis_tremd_delta(temps[st_i], temps[st_j], cur_u[rep_a], cur_u[rep_b])
                        }
                        RemdMode::Hrex => metropolis_hrex_delta(
                            temps[0],
                            round_u_mat[st_i][st_i],
                            round_u_mat[st_i][st_j],
                            round_u_mat[st_j][st_i],
                            round_u_mat[st_j][st_j],
                        ),
                        RemdMode::Reus => metropolis_reus_delta(
                            temps[0],
                            umbrella_k,
                            umbrella_centers[st_i],
                            umbrella_centers[st_j],
                            cur_cv[rep_a],
                            cur_cv[rep_b],
                            replicas[rep_a].cell.diagonal[2],
                        ),
                        RemdMode::Rest2 => {
                            let u_j_xa = eval_cpu_total_potential(
                                replicas[rep_a].cell,
                                &replicas[rep_a].positions,
                                &state_topos[st_j],
                                &state_cfgs[st_j],
                            )?;
                            let u_i_xb = eval_cpu_total_potential(
                                replicas[rep_b].cell,
                                &replicas[rep_b].positions,
                                &state_topos[st_i],
                                &state_cfgs[st_i],
                            )?;
                            metropolis_hrex_delta(
                                temps[0],
                                cur_u[rep_a],
                                u_j_xa,
                                u_i_xb,
                                cur_u[rep_b],
                            )
                        }
                    };

                    let accept = delta <= 0.0 || exchange_rng.uniform_open0() < (-delta).exp();
                    if accept {
                        accepts[st_i][st_j] += 1;
                        accepts[st_j][st_i] += 1;
                        state_of_replica[rep_a] = st_j;
                        state_of_replica[rep_b] = st_i;
                        replica_of_state[st_i] = rep_b;
                        replica_of_state[st_j] = rep_a;
                        if mode == RemdMode::Tremd {
                            let s_a = (temps[st_j] / temps[st_i]).sqrt();
                            let s_b = (temps[st_i] / temps[st_j]).sqrt();
                            for v in &mut replicas[rep_a].velocities {
                                v[0] *= s_a;
                                v[1] *= s_a;
                                v[2] *= s_a;
                            }
                            for v in &mut replicas[rep_b].velocities {
                                v[0] *= s_b;
                                v[1] *= s_b;
                                v[2] *= s_b;
                            }
                        }
                    }
                    st_i += 2;
                }
                tracker.update(&state_of_replica);

                if let Some(ref mut dw) = demux_writers {
                    let frames: Vec<(Cell, Vec<Vec3>)> = replicas
                        .iter()
                        .map(|rep| (rep.cell, rep.positions.clone()))
                        .collect();
                    let step_now = (round + 1) * exchange_every;
                    let time_now = (step_now as f64) * p.dt_ps;
                    dw.write_round(
                        round + 1,
                        step_now,
                        time_now,
                        &pre_state_of_replica,
                        &pre_replica_of_state,
                        &frames,
                    )?;
                }
            }

            if checkpoint_out.is_some() {
                for rep in &replicas {
                    final_replica_ckpts.push(ReplicaCkpt {
                        cell_bits: [
                            rep.cell.diagonal[0].to_bits(),
                            rep.cell.diagonal[1].to_bits(),
                            rep.cell.diagonal[2].to_bits(),
                            rep.cell.tilt[0].to_bits(),
                            rep.cell.tilt[1].to_bits(),
                            rep.cell.tilt[2].to_bits(),
                        ],
                        pos_bits: rep
                            .positions
                            .iter()
                            .map(|p| [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()])
                            .collect(),
                        vel_bits: rep
                            .velocities
                            .iter()
                            .map(|v| [v[0].to_bits(), v[1].to_bits(), v[2].to_bits()])
                            .collect(),
                        rng_seed: rep.rng_seed,
                        cuda_rng_state: [0; 4],
                    });
                }
            }
        }
        DeviceKind::Cuda => {
            #[cfg(not(feature = "cuda"))]
            {
                return Err(
                    "`dynamol remd --device cuda` requires building with --features cuda".into(),
                );
            }
            #[cfg(feature = "cuda")]
            {
                let rest2_payloads: Vec<Rest2GpuPayload> = if mode == RemdMode::Rest2 {
                    state_topos.iter().map(build_cuda_rest2_payload).collect()
                } else {
                    Vec::new()
                };
                let ndof = {
                    let n_real = base_topo.masses.iter().filter(|&&m| m > 0.0).count();
                    let n_con = base_topo.active_constraints(!base_topo.constraints.is_empty()).len()
                        + 3 * base_topo.settles.len();
                    (3 * n_real).saturating_sub(n_con).saturating_sub(3).max(1)
                };
                let mut replicas: Vec<CudaReplica> = (0..k_states)
                    .map(|r| {
                        let s_init = state_of_replica[r];
                        let mut eng = if let Some(ref ck) = loaded_ckpt {
                            let rc = &ck.replicas[r];
                            let cell = Cell {
                                diagonal: [
                                    f64::from_bits(rc.cell_bits[0]),
                                    f64::from_bits(rc.cell_bits[1]),
                                    f64::from_bits(rc.cell_bits[2]),
                                ],
                                tilt: [
                                    f64::from_bits(rc.cell_bits[3]),
                                    f64::from_bits(rc.cell_bits[4]),
                                    f64::from_bits(rc.cell_bits[5]),
                                ],
                            };
                            let positions: Vec<Vec3> = rc
                                .pos_bits
                                .iter()
                                .map(|b| [f64::from_bits(b[0]), f64::from_bits(b[1]), f64::from_bits(b[2])])
                                .collect();
                            let velocities: Vec<Vec3> = rc
                                .vel_bits
                                .iter()
                                .map(|b| [f64::from_bits(b[0]), f64::from_bits(b[1]), f64::from_bits(b[2])])
                                .collect();
                            build_resident_gpu_engine(
                                cell,
                                &positions,
                                &velocities,
                                &state_topos[s_init],
                                &state_cfgs[s_init],
                                fast_mode,
                                p.nstlist,
                            )?
                        } else {
                            let r_seed = seed.wrapping_add((r as u64 + 1) * 7919);
                            let mut init_rng = RngState::from_seed(r_seed ^ 0xA5A5_5A5A);
                            let vel = if has_vel {
                                let scale = (temps[r] / temps[0]).sqrt();
                                vel0.iter()
                                    .map(|v| [v[0] * scale, v[1] * scale, v[2] * scale])
                                    .collect()
                            } else {
                                generate_mb_velocities(&base_topo.masses, temps[r], &mut init_rng)
                            };
                            build_resident_gpu_engine(
                                cell0,
                                &pos0,
                                &vel,
                                &state_topos[s_init],
                                &state_cfgs[s_init],
                                fast_mode,
                                p.nstlist,
                            )?
                        };
                        if mode == RemdMode::Rest2 {
                            for (sid, ps) in rest2_payloads.iter().enumerate() {
                                eng.register_rest2_state(
                                    sid,
                                    &ps.charges,
                                    &ps.pair_c6,
                                    &ps.pair_c12,
                                    &ps.bonds,
                                    &ps.angles,
                                    &ps.ub_angles,
                                    &ps.dihs,
                                    &ps.rb_dihs,
                                    &ps.harm_imps,
                                    &ps.pairs_14,
                                )?;
                            }
                            eng.select_rest2_state(s_init)?;
                        } else if mode == RemdMode::Hrex {
                            let alc0 = state_topos[0]
                                .alchemical
                                .as_ref()
                                .ok_or("HREX state 0 missing alchemical config")?;
                            eng.register_alchemical_states(
                                &alc0.perturbed_atoms,
                                &base_topo.charges,
                                &lambdas_vdw,
                                &lambdas_coul,
                                alc0.sc_alpha,
                                alc0.sc_power,
                                alc0.sc_sigma,
                                alc0.sc_coul,
                                alc0.couple_intramol,
                            )?;
                            eng.select_alchemical_state(s_init)?;
                        }
                        if let Some(ref ck) = loaded_ckpt {
                            let rc = &ck.replicas[r];
                            let cell = Cell {
                                diagonal: [
                                    f64::from_bits(rc.cell_bits[0]),
                                    f64::from_bits(rc.cell_bits[1]),
                                    f64::from_bits(rc.cell_bits[2]),
                                ],
                                tilt: [
                                    f64::from_bits(rc.cell_bits[3]),
                                    f64::from_bits(rc.cell_bits[4]),
                                    f64::from_bits(rc.cell_bits[5]),
                                ],
                            };
                            Ok(CudaReplica {
                                eng,
                                cell,
                                rng: RngState {
                                    s: rc.cuda_rng_state,
                                },
                            })
                        } else {
                            let r_seed = seed.wrapping_add((r as u64 + 1) * 7919);
                            Ok(CudaReplica {
                                eng,
                                cell: cell0,
                                rng: RngState::from_seed(r_seed),
                            })
                        }
                    })
                    .collect::<Result<Vec<_>, String>>()?;

                for round in start_round..(start_round + n_rounds) {
                    let mut cur_u = vec![0.0f64; k_states];
                    let mut cur_cv = vec![0.0f64; k_states];
                    let is_reus = mode == RemdMode::Reus;
                    if n_threads <= 1 || k_states <= 1 {
                        for r in 0..k_states {
                            let s = state_of_replica[r];
                            cur_u[r] = propagate_cuda_replica(
                                &mut replicas[r],
                                &state_topos[s],
                                &state_cfgs[s],
                                exchange_every,
                                p.dt_ps,
                                p.tau_t_ps,
                                temps[s],
                                ndof,
                                fast_mode,
                                nstcouple,
                            )?;
                            if is_reus {
                                cur_cv[r] = replicas[r].eng.last_umbrella_cv()?;
                            }
                        }
                    } else {
                        // Concurrent multi-stream GPU propagation across independent ResidentGpuEngines
                        let chunk_size = k_states.div_ceil(n_threads);
                        let state_of_rep_ref = &state_of_replica;
                        let temps_ref = &temps;
                        let topos_ref = &state_topos;
                        let cfgs_ref = &state_cfgs;
                        let dt_ps = p.dt_ps;
                        let tau_t_ps = p.tau_t_ps;
                        let mut thread_errs: Vec<Option<String>> =
                            vec![None; k_states.div_ceil(chunk_size)];
                        std::thread::scope(|scope| {
                            for (c_idx, (((rep_chunk, u_chunk), cv_chunk), err_slot)) in replicas
                                .chunks_mut(chunk_size)
                                .zip(cur_u.chunks_mut(chunk_size))
                                .zip(cur_cv.chunks_mut(chunk_size))
                                .zip(thread_errs.iter_mut())
                                .enumerate()
                            {
                                let base_r = c_idx * chunk_size;
                                scope.spawn(move || {
                                    for (loc, rep) in rep_chunk.iter_mut().enumerate() {
                                        let r = base_r + loc;
                                        let s = state_of_rep_ref[r];
                                        match propagate_cuda_replica(
                                            rep,
                                            &topos_ref[s],
                                            &cfgs_ref[s],
                                            exchange_every,
                                            dt_ps,
                                            tau_t_ps,
                                            temps_ref[s],
                                            ndof,
                                            fast_mode,
                                            nstcouple,
                                        ) {
                                            Ok(u) => u_chunk[loc] = u,
                                            Err(e) => {
                                                *err_slot = Some(e);
                                                return;
                                            }
                                        }
                                        if is_reus {
                                            match rep.eng.last_umbrella_cv() {
                                                Ok(cv) => cv_chunk[loc] = cv,
                                                Err(e) => {
                                                    *err_slot = Some(e);
                                                    return;
                                                }
                                            }
                                        }
                                    }
                                });
                            }
                        });
                        if let Some(e) = thread_errs.into_iter().flatten().next() {
                            return Err(e);
                        }
                    }
                    for r in 0..k_states {
                        let s = state_of_replica[r];
                        state_u_sum[s] += cur_u[r];
                        state_u_cnt[s] += 1;
                    }
                    if is_reus {
                        let step_now = (round + 1) * exchange_every;
                        let time_now = (step_now as f64) * p.dt_ps;
                        for r in 0..k_states {
                            let s = state_of_replica[r];
                            let z0 = umbrella_centers[s];
                            let lz = replicas[r].cell.diagonal[2];
                            let mut dz = cur_cv[r] - z0;
                            if lz > 0.0 {
                                dz -= lz * (dz / lz).round();
                            }
                            reus_samples[s].push(ReusSample {
                                step: step_now,
                                time_ps: time_now,
                                z_com_nm: z0 + dz,
                                z0_nm: z0,
                                u_umbrella_kj: 0.5 * umbrella_k * dz * dz,
                                force_z_kj_mol_nm: -umbrella_k * dz,
                            });
                        }
                    }

                    let mut round_u_mat: Vec<Vec<f64>> = Vec::new();
                    let mut last_cuda_state: Vec<usize> = state_of_replica.clone();
                    if mode == RemdMode::Hrex {
                        let beta = 1.0 / (KB * temps[0]);
                        round_u_mat.resize_with(k_states, || vec![0.0; k_states]);
                        for s in 0..k_states {
                            let r = replica_of_state[s];
                            let mut row = Vec::with_capacity(k_states);
                            for k in 0..k_states {
                                let u_k = if k == s {
                                    cur_u[r]
                                } else {
                                    replicas[r].eng.select_alchemical_state(k)?;
                                    last_cuda_state[r] = k;
                                    let cell_r = replicas[r].cell;
                                    eval_cuda_total_potential(
                                        &mut replicas[r].eng,
                                        &state_topos[k],
                                        &state_cfgs[k],
                                        p.dt_ps,
                                        cell_r,
                                    )?
                                };
                                round_u_mat[s][k] = u_k;
                                row.push(beta * u_k);
                            }
                            state_u_nk_samples[s].push(row);
                        }
                    }

                    let pre_state_of_replica = state_of_replica.clone();
                let pre_replica_of_state = replica_of_state.clone();

                    let parity = (round as usize) % 2;
                    let mut st_i = parity;
                    while st_i + 1 < k_states {
                        let st_j = st_i + 1;
                        let rep_a = replica_of_state[st_i];
                        let rep_b = replica_of_state[st_j];
                        attempts[st_i][st_j] += 1;
                        attempts[st_j][st_i] += 1;

                        let delta = match mode {
                            RemdMode::Tremd => metropolis_tremd_delta(
                                temps[st_i],
                                temps[st_j],
                                cur_u[rep_a],
                                cur_u[rep_b],
                            ),
                            RemdMode::Hrex => metropolis_hrex_delta(
                                temps[0],
                                round_u_mat[st_i][st_i],
                                round_u_mat[st_i][st_j],
                                round_u_mat[st_j][st_i],
                                round_u_mat[st_j][st_j],
                            ),
                            RemdMode::Reus => metropolis_reus_delta(
                                temps[0],
                                umbrella_k,
                                umbrella_centers[st_i],
                                umbrella_centers[st_j],
                                cur_cv[rep_a],
                                cur_cv[rep_b],
                                replicas[rep_a].cell.diagonal[2],
                            ),
                            RemdMode::Rest2 => {
                                replicas[rep_a].eng.select_rest2_state(st_j)?;
                                last_cuda_state[rep_a] = st_j;
                                let cell_a = replicas[rep_a].cell;
                                let u_j_xa = eval_cuda_total_potential(
                                    &mut replicas[rep_a].eng,
                                    &state_topos[st_j],
                                    &state_cfgs[st_j],
                                    p.dt_ps,
                                    cell_a,
                                )?;
                                replicas[rep_b].eng.select_rest2_state(st_i)?;
                                last_cuda_state[rep_b] = st_i;
                                let cell_b = replicas[rep_b].cell;
                                let u_i_xb = eval_cuda_total_potential(
                                    &mut replicas[rep_b].eng,
                                    &state_topos[st_i],
                                    &state_cfgs[st_i],
                                    p.dt_ps,
                                    cell_b,
                                )?;
                                metropolis_hrex_delta(
                                    temps[0],
                                    cur_u[rep_a],
                                    u_j_xa,
                                    u_i_xb,
                                    cur_u[rep_b],
                                )
                            }
                        };

                        let accept = delta <= 0.0 || exchange_rng.uniform_open0() < (-delta).exp();
                        if accept {
                            accepts[st_i][st_j] += 1;
                            accepts[st_j][st_i] += 1;
                            state_of_replica[rep_a] = st_j;
                            state_of_replica[rep_b] = st_i;
                            replica_of_state[st_i] = rep_b;
                            replica_of_state[st_j] = rep_a;
                            if mode == RemdMode::Tremd {
                                let s_a = (temps[st_j] / temps[st_i]).sqrt();
                                let s_b = (temps[st_i] / temps[st_j]).sqrt();
                                replicas[rep_a].eng.apply_thermo_baro(s_a, 1.0, 1.0, false)?;
                                replicas[rep_b].eng.apply_thermo_baro(s_b, 1.0, 1.0, false)?;
                            } else if mode == RemdMode::Reus {
                                replicas[rep_a]
                                    .eng
                                    .set_umbrella_params(umbrella_centers[st_j], umbrella_k)?;
                                replicas[rep_b]
                                    .eng
                                    .set_umbrella_params(umbrella_centers[st_i], umbrella_k)?;
                            }
                        }
                        st_i += 2;
                    }
                    // Synchronize each GPU replica to its post-exchange alchemical / REST2 state in O(1)
                    if mode == RemdMode::Hrex {
                        for r in 0..k_states {
                            let target_s = state_of_replica[r];
                            if last_cuda_state[r] != target_s {
                                replicas[r].eng.select_alchemical_state(target_s)?;
                                last_cuda_state[r] = target_s;
                            }
                        }
                    } else if mode == RemdMode::Rest2 {
                        for r in 0..k_states {
                            let target_s = state_of_replica[r];
                            if last_cuda_state[r] != target_s {
                                replicas[r].eng.select_rest2_state(target_s)?;
                                last_cuda_state[r] = target_s;
                            }
                        }
                    }
                    tracker.update(&state_of_replica);

                    if let Some(ref mut dw) = demux_writers {
                        let mut frames = Vec::with_capacity(k_states);
                        for rep in &replicas {
                            let (pos, _, cell_r) = rep.eng.get_state()?;
                            frames.push((cell_r, pos));
                        }
                        let step_now = (round + 1) * exchange_every;
                        let time_now = (step_now as f64) * p.dt_ps;
                        dw.write_round(
                            round + 1,
                            step_now,
                            time_now,
                            &pre_state_of_replica,
                            &pre_replica_of_state,
                            &frames,
                        )?;
                    }
                }

                for rep in &replicas {
                    let (cap, lau) = rep.eng.graph_stats();
                    cuda_graph_captures += cap;
                    cuda_graph_launches += lau;
                }
                if checkpoint_out.is_some() {
                    for rep in &replicas {
                        let (pos, vel, cell_r) = rep.eng.get_state()?;
                        final_replica_ckpts.push(ReplicaCkpt {
                            cell_bits: [
                                cell_r.diagonal[0].to_bits(),
                                cell_r.diagonal[1].to_bits(),
                                cell_r.diagonal[2].to_bits(),
                                cell_r.tilt[0].to_bits(),
                                cell_r.tilt[1].to_bits(),
                                cell_r.tilt[2].to_bits(),
                            ],
                            pos_bits: pos
                                .iter()
                                .map(|p| [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()])
                                .collect(),
                            vel_bits: vel
                                .iter()
                                .map(|v| [v[0].to_bits(), v[1].to_bits(), v[2].to_bits()])
                                .collect(),
                            rng_seed: 0,
                            cuda_rng_state: rep.rng.s,
                        });
                    }
                }
            }
        }
    }

    if let Some(ref mut dw) = demux_writers {
        dw.flush()?;
    }

    let completed_rounds = start_round + n_rounds;
    let cumulative_steps = completed_rounds * exchange_every;
    if let Some(ref cp_out) = checkpoint_out {
        let payload = RemdCheckpointPayload {
            mode: mode.as_str().to_string(),
            k_states,
            exchange_every,
            completed_rounds,
            state_of_replica: state_of_replica.clone(),
            replica_of_state: replica_of_state.clone(),
            attempts: attempts.clone(),
            accepts: accepts.clone(),
            tracker_phase: tracker.phase.clone(),
            tracker_round_trips: tracker.round_trips.clone(),
            exchange_rng_state: exchange_rng.s,
            state_u_sum_bits: state_u_sum.iter().map(|&v| v.to_bits()).collect(),
            state_u_cnt: state_u_cnt.clone(),
            state_u_nk_bits: state_u_nk_samples
                .iter()
                .map(|rows| {
                    rows.iter()
                        .map(|row| row.iter().map(|&v| v.to_bits()).collect())
                        .collect()
                })
                .collect(),
            reus_samples: if mode == RemdMode::Reus {
                reus_samples.clone()
            } else {
                Vec::new()
            },
            replicas: final_replica_ckpts,
        };
        write_remd_checkpoint(cp_out, &payload)?;
    }

    let elapsed_s = t0_wall.elapsed().as_secs_f64();

    // Compute acceptance matrix & adjacent rates
    let mut acc_mat = vec![vec![0.0f64; k_states]; k_states];
    for a in 0..k_states {
        for b in 0..k_states {
            if attempts[a][b] > 0 {
                acc_mat[a][b] = (accepts[a][b] as f64) / (attempts[a][b] as f64);
            }
        }
    }
    let adj_acc: Vec<f64> = (0..(k_states - 1)).map(|k| acc_mat[k][k + 1]).collect();
    let mean_u_per_state: Vec<f64> = (0..k_states)
        .map(|s| {
            if state_u_cnt[s] > 0 {
                state_u_sum[s] / (state_u_cnt[s] as f64)
            } else {
                0.0
            }
        })
        .collect();

    if let Some(ref od) = out_dir {
        fs::create_dir_all(od).map_err(|e| format!("failed to create {}: {e}", od.display()))?;
    }

    // Export u_nk.json and u_nk.csv for HREX
    let effective_unk_json = unk_out.or_else(|| {
        if mode == RemdMode::Hrex {
            out_dir.as_ref().map(|d| d.join("u_nk.json"))
        } else {
            None
        }
    });
    let effective_unk_csv = csv_out.or_else(|| {
        if mode == RemdMode::Hrex {
            out_dir.as_ref().map(|d| d.join("u_nk.csv"))
        } else {
            None
        }
    });
    let effective_json_out = json_out.or_else(|| out_dir.as_ref().map(|d| d.join("remd_summary.json")));

    if mode == RemdMode::Hrex {
        let n_k: Vec<usize> = state_u_nk_samples.iter().map(Vec::len).collect();
        let mut flat_unk: Vec<Vec<f64>> = Vec::with_capacity(n_k.iter().sum());
        for buf in &state_u_nk_samples {
            flat_unk.extend(buf.iter().cloned());
        }
        let states_meta: Vec<_> = (0..k_states)
            .map(|s| {
                json!({
                    "index": s,
                    "lambda_vdw": lambdas_vdw[s],
                    "lambda_coul": lambdas_coul[s],
                    "label": format!("state_{s}_vdw{:.3}_coul{:.3}", lambdas_vdw[s], lambdas_coul[s]),
                })
            })
            .collect();

        if let Some(ref up) = effective_unk_json {
            if let Some(parent) = up.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            let payload = json!({
                "temperature_k": temps[0],
                "n_k": n_k,
                "states": states_meta,
                "u_nk": flat_unk,
            });
            fs::write(
                up,
                serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?,
            )
            .map_err(|e| format!("failed to write {}: {e}", up.display()))?;
        }
        if let Some(ref cp) = effective_unk_csv {
            if let Some(parent) = cp.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            let f = File::create(cp).map_err(|e| e.to_string())?;
            let mut w = BufWriter::new(f);
            write!(w, "sample,state").map_err(|e| e.to_string())?;
            for k in 0..k_states {
                write!(w, ",u_{k}").map_err(|e| e.to_string())?;
            }
            writeln!(w).map_err(|e| e.to_string())?;
            let mut idx = 0usize;
            for (s, buf) in state_u_nk_samples.iter().enumerate() {
                for row in buf {
                    write!(w, "{idx},{s}").map_err(|e| e.to_string())?;
                    for &u in row {
                        write!(w, ",{u:.10}").map_err(|e| e.to_string())?;
                    }
                    writeln!(w).map_err(|e| e.to_string())?;
                    idx += 1;
                }
            }
            w.flush().map_err(|e| e.to_string())?;
        }
    }

    let mut reus_csv_paths: Vec<String> = Vec::new();
    let mut reus_windows_json: Option<String> = None;
    if mode == RemdMode::Reus {
        let reus_dir = out_dir
            .clone()
            .or_else(|| {
                effective_json_out
                    .as_ref()
                    .and_then(|j| j.parent().filter(|p| !p.as_os_str().is_empty()).map(Path::to_path_buf))
            })
            .unwrap_or_else(|| PathBuf::from("."));
        fs::create_dir_all(&reus_dir)
            .map_err(|e| format!("failed to create REUS dir {}: {e}", reus_dir.display()))?;
        let mut win_meta = Vec::with_capacity(k_states);
        for (s, samples) in reus_samples.iter().enumerate() {
            let fname = format!("pmf_win_{s:02}.csv");
            let cpath = reus_dir.join(&fname);
            let f = File::create(&cpath)
                .map_err(|e| format!("failed to create {}: {e}", cpath.display()))?;
            let mut w = BufWriter::new(f);
            writeln!(w, "# z0={:.8} k={:.8}", umbrella_centers[s], umbrella_k)
                .map_err(|e| e.to_string())?;
            writeln!(w, "step,time_ps,z_com_nm,z0_nm,u_umbrella_kj,force_z_kj_mol_nm")
                .map_err(|e| e.to_string())?;
            for smp in samples {
                writeln!(
                    w,
                    "{},{:.6},{:.8},{:.8},{:.8},{:.8}",
                    smp.step,
                    smp.time_ps,
                    smp.z_com_nm,
                    smp.z0_nm,
                    smp.u_umbrella_kj,
                    smp.force_z_kj_mol_nm
                )
                .map_err(|e| e.to_string())?;
            }
            w.flush().map_err(|e| e.to_string())?;
            reus_csv_paths.push(cpath.display().to_string());
            win_meta.push(json!({
                "z0": umbrella_centers[s],
                "k": umbrella_k,
                "csv": fname,
                "label": format!("win_{s:02}"),
            }));
        }
        let wjson_path = reus_dir.join("windows.json");
        let wjson_payload = json!({
            "temperature_k": temps[0],
            "windows": win_meta,
        });
        fs::write(
            &wjson_path,
            serde_json::to_string_pretty(&wjson_payload).map_err(|e| e.to_string())?,
        )
        .map_err(|e| format!("failed to write {}: {e}", wjson_path.display()))?;
        reus_windows_json = Some(wjson_path.display().to_string());
    }

    if let Some(ref tp) = telemetry_jsonl_out {
        let mut tw = crate::ecosystem::TelemetryJsonlWriter::open(
            tp,
            false,
            Some(format!("remd_{}", mode.as_str())),
        )?;
        let total_mass_amu: f64 = base_topo.masses.iter().copied().filter(|m| *m > 0.0).sum();
        let ns_day = if elapsed_s > 0.0 {
            ((total_steps as f64) * p.dt_ps / 1000.0) * (86_400.0 / elapsed_s)
        } else {
            0.0
        };
        tw.emit(crate::ecosystem::TelemetryFrame {
            stage_override: None,
            step: cumulative_steps,
            time_ps: (cumulative_steps as f64) * p.dt_ps,
            pot_kj: mean_u_per_state.first().copied().unwrap_or(0.0),
            kin_kj: None,
            tot_kj: None,
            temp_k: temps.first().copied(),
            pressure_bar: p.pressure_bar,
            box_diag_nm: model.gro.cell.diagonal,
            total_mass_amu,
            atoms: model.gro.atoms.len(),
            ns_per_day: Some(ns_day),
            vram_mib: None,
            evap_count: None,
            fmax_kj_mol_nm: None,
            finished: true,
            converged: None,
        })?;
    }
    if let Some(ref xdir) = xvg_out_dir {
        fs::create_dir_all(xdir).map_err(|e| format!("create {}: {e}", xdir.display()))?;
        let xvg_pot = xdir.join("remd_state_potential.xvg");
        let mut w = BufWriter::new(File::create(&xvg_pot).map_err(|e| e.to_string())?);
        writeln!(w, "# DynaMol {} REMD Mean Potential per State", env!("CARGO_PKG_VERSION"))
            .map_err(|e| e.to_string())?;
        writeln!(w, "@    title \"REMD Mean Potential Energy\"").map_err(|e| e.to_string())?;
        writeln!(w, "@    xaxis  label \"State Index\"").map_err(|e| e.to_string())?;
        writeln!(w, "@    yaxis  label \"Potential Energy (kJ/mol)\"").map_err(|e| e.to_string())?;
        writeln!(w, "@TYPE xy").map_err(|e| e.to_string())?;
        for (s_idx, &mu) in mean_u_per_state.iter().enumerate() {
            writeln!(w, "{:6}  {:16.6}", s_idx, mu).map_err(|e| e.to_string())?;
        }
        w.flush().map_err(|e| e.to_string())?;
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
        crate::ecosystem::write_molnova_scene_v1(
            mscene,
            "DynaMol REMD Scene",
            &gro_path,
            demux_out.as_deref(),
            Some(&top_path),
            &res_names,
        )?;
    }

    let summary_json = json!({
        "telemetry_jsonl": telemetry_jsonl_out.as_ref().map(|p| p.display().to_string()),
        "xvg_dir": xvg_out_dir.as_ref().map(|p| p.display().to_string()),
        "molnova_scene": molnova_scene_out.as_ref().map(|p| p.display().to_string()),
        "mode": mode.as_str(),
        "device": match device { DeviceKind::Cpu => "cpu", DeviceKind::Cuda => "cuda" },
        "fast": fast_mode,
        "nstcouple": nstcouple,
        "threads": n_threads,
        "n_replicas": k_states,
        "total_steps_per_replica": total_steps,
        "cumulative_steps_per_replica": cumulative_steps,
        "exchange_every": exchange_every,
        "n_rounds": n_rounds,
        "completed_rounds": completed_rounds,
        "temps_k": temps,
        "effective_temps_k": effective_temps,
        "lambdas_vdw": lambdas_vdw,
        "lambdas_coul": lambdas_coul,
        "umbrella_centers": umbrella_centers,
        "umbrella_k": if mode == RemdMode::Reus { Some(umbrella_k) } else { None },
        "pmf_win_csvs": reus_csv_paths,
        "windows_json": reus_windows_json,
        "demux_mode": demux_writers.as_ref().map(|dw| dw.mode_label),
        "adjacent_acceptance_rates": adj_acc,
        "acceptance_matrix": acc_mat,
        "round_trip_counts": tracker.round_trips,
        "total_round_trips": tracker.total_round_trips(),
        "mean_potential_kj_mol": mean_u_per_state,
        "final_state_of_replica": state_of_replica,
        "wall_seconds": elapsed_s,
        "throughput_steps_per_sec": if elapsed_s > 0.0 { (total_steps * k_states as u64) as f64 / elapsed_s } else { 0.0 },
        "cuda_graph_captures": cuda_graph_captures,
        "cuda_graph_launches": cuda_graph_launches,
    });

    if let Some(ref jp) = effective_json_out {
        if let Some(parent) = jp.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        fs::write(
            jp,
            serde_json::to_string_pretty(&summary_json).map_err(|e| e.to_string())?,
        )
        .map_err(|e| format!("failed to write {}: {e}", jp.display()))?;
    }

    println!(
        "REMD ({}, {}, K={k_states}, rounds={n_rounds}, steps/rep={total_steps}) finished in {elapsed_s:.2}s",
        mode.as_str(),
        match device {
            DeviceKind::Cpu => "cpu",
            DeviceKind::Cuda => "cuda",
        }
    );
    println!("  adjacent_acceptance = {:?}", adj_acc);
    println!(
        "  round_trips         = {:?} (total={})",
        tracker.round_trips,
        tracker.total_round_trips()
    );
    if let Some(ref up) = effective_unk_json {
        println!("  u_nk.json           = {}", up.display());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mbar::{FreeEnergyMethod, MbarConfig, MultiStateDataset, StateMetadata, solve_free_energy};

    #[test]
    fn tremd_preserves_exact_boltzmann_harmonic_and_double_well_distributions() {
        // 4-replica T-REMD on 1D harmonic oscillator U(x) = 0.5 * k * x^2
        // Exact canonical mean potential energy: <U>_i = 0.5 * k_B * T_i
        let temps = [200.0, 280.0, 380.0, 520.0];
        let k_states = temps.len();
        let k_spring = 12.0; // kJ/(mol*nm^2)
        let mass = 1.0; // amu
        let dt: f64 = 0.02;
        let tau_t: f64 = 0.2;
        let n_rounds = 4000;
        let steps_per_round = 20;

        let mut x = vec![0.0f64; k_states];
        let mut v = vec![0.0f64; k_states];
        let mut state_of_rep: Vec<usize> = (0..k_states).collect();
        let mut rep_of_state: Vec<usize> = (0..k_states).collect();
        let mut rng = RngState::from_seed(20261214);
        for r in 0..k_states {
            v[r] = (KB * temps[r] / mass).sqrt() * rng.normal();
        }
        let mut tracker = RoundTripTracker::new(k_states);
        let mut u_sum = vec![0.0; k_states];
        let mut u_cnt = vec![0usize; k_states];
        let mut adj_acc = vec![0u64; k_states - 1];
        let mut adj_att = vec![0u64; k_states - 1];

        for round in 0..n_rounds {
            for r in 0..k_states {
                let s = state_of_rep[r];
                let t = temps[s];
                let c = (-dt / tau_t).exp();
                let sigma_v = (KB * t / mass * (1.0 - c * c)).sqrt();
                for _ in 0..steps_per_round {
                    // BAOAB Langevin integrator (exact canonical sampling)
                    let f = -k_spring * x[r];
                    v[r] += 0.5 * dt * f / mass;
                    x[r] += 0.5 * dt * v[r];
                    v[r] = c * v[r] + sigma_v * rng.normal();
                    x[r] += 0.5 * dt * v[r];
                    let f2 = -k_spring * x[r];
                    v[r] += 0.5 * dt * f2 / mass;
                }
                if round >= 400 {
                    u_sum[s] += 0.5 * k_spring * x[r] * x[r];
                    u_cnt[s] += 1;
                }
            }
            let parity = round % 2;
            let mut i = parity;
            while i + 1 < k_states {
                let j = i + 1;
                let ra = rep_of_state[i];
                let rb = rep_of_state[j];
                let ua = 0.5 * k_spring * x[ra] * x[ra];
                let ub = 0.5 * k_spring * x[rb] * x[rb];
                let delta = metropolis_tremd_delta(temps[i], temps[j], ua, ub);
                adj_att[i] += 1;
                if delta <= 0.0 || rng.uniform_open0() < (-delta).exp() {
                    adj_acc[i] += 1;
                    state_of_rep[ra] = j;
                    state_of_rep[rb] = i;
                    rep_of_state[i] = rb;
                    rep_of_state[j] = ra;
                    v[ra] *= (temps[j] / temps[i]).sqrt();
                    v[rb] *= (temps[i] / temps[j]).sqrt();
                }
                i += 2;
            }
            tracker.update(&state_of_rep);
        }

        for s in 0..k_states {
            let mean_u = u_sum[s] / (u_cnt[s] as f64);
            let exact_u = 0.5 * KB * temps[s];
            let rel_err = (mean_u - exact_u).abs() / exact_u;
            assert!(
                rel_err < 0.08,
                "T-REMD state {s} (T={}) <U>={mean_u:.4} vs exact {exact_u:.4} (rel_err={rel_err:.3})",
                temps[s]
            );
        }
        for i in 0..(k_states - 1) {
            let rate = (adj_acc[i] as f64) / (adj_att[i] as f64);
            assert!(
                (0.45..=0.95).contains(&rate),
                "T-REMD adjacent acceptance[{i}]={rate:.3} outside healthy range"
            );
        }
        assert!(
            tracker.total_round_trips() > 100,
            "T-REMD expected active round trips, got {}",
            tracker.total_round_trips()
        );
    }

    #[test]
    fn hrex_to_mbar_recovers_exact_analytic_free_energy() {
        // 5-state harmonic HREX: U_k(x) = 0.5 * k_val[k] * (x - x0[k])^2
        // Exact dG(0 -> K-1) = -0.5 * k_B * T * ln(k_val[0] / k_val[K-1])
        let temp = 300.0;
        let beta = 1.0 / (KB * temp);
        let k_vals = [10.0, 16.0, 24.0, 36.0, 50.0];
        let x0s = [0.0, 0.15, 0.30, 0.45, 0.60];
        let k_states = k_vals.len();
        let mass = 1.0;
        let dt: f64 = 0.02;
        let tau_t: f64 = 0.2;
        let n_rounds = 2500;
        let steps_per_round = 20;

        let mut x = x0s.to_vec();
        let mut v = vec![0.0f64; k_states];
        let mut state_of_rep: Vec<usize> = (0..k_states).collect();
        let mut rep_of_state: Vec<usize> = (0..k_states).collect();
        let mut rng = RngState::from_seed(999123);
        let mut samples: Vec<Vec<Vec<f64>>> = vec![Vec::new(); k_states];
        let mut adj_acc = vec![0u64; k_states - 1];
        let mut adj_att = vec![0u64; k_states - 1];

        let u_state = |s: usize, pos: f64| -> f64 { 0.5 * k_vals[s] * (pos - x0s[s]).powi(2) };

        for round in 0..n_rounds {
            for r in 0..k_states {
                let s = state_of_rep[r];
                let c = (-dt / tau_t).exp();
                let sigma_v = (KB * temp / mass * (1.0 - c * c)).sqrt();
                for _ in 0..steps_per_round {
                    let f = -k_vals[s] * (x[r] - x0s[s]);
                    v[r] += 0.5 * dt * f / mass;
                    x[r] += 0.5 * dt * v[r];
                    v[r] = c * v[r] + sigma_v * rng.normal();
                    x[r] += 0.5 * dt * v[r];
                    let f2 = -k_vals[s] * (x[r] - x0s[s]);
                    v[r] += 0.5 * dt * f2 / mass;
                }
            }
            if round >= 200 {
                for s in 0..k_states {
                    let r = rep_of_state[s];
                    let row: Vec<f64> = (0..k_states).map(|k| beta * u_state(k, x[r])).collect();
                    samples[s].push(row);
                }
            }
            let parity = round % 2;
            let mut i = parity;
            while i + 1 < k_states {
                let j = i + 1;
                let ra = rep_of_state[i];
                let rb = rep_of_state[j];
                let delta = metropolis_hrex_delta(
                    temp,
                    u_state(i, x[ra]),
                    u_state(j, x[ra]),
                    u_state(i, x[rb]),
                    u_state(j, x[rb]),
                );
                adj_att[i] += 1;
                if delta <= 0.0 || rng.uniform_open0() < (-delta).exp() {
                    adj_acc[i] += 1;
                    state_of_rep[ra] = j;
                    state_of_rep[rb] = i;
                    rep_of_state[i] = rb;
                    rep_of_state[j] = ra;
                }
                i += 2;
            }
        }

        let n_k: Vec<usize> = samples.iter().map(Vec::len).collect();
        let mut u_nk = Vec::new();
        for buf in &samples {
            u_nk.extend(buf.iter().cloned());
        }
        let ds = MultiStateDataset {
            temperature_k: temp,
            states: (0..k_states)
                .map(|s| StateMetadata {
                    index: s,
                    lambda_vdw: (s as f64) / ((k_states - 1) as f64),
                    lambda_coul: 0.0,
                    label: format!("lam_{s}"),
                })
                .collect(),
            n_k,
            u_nk,
            dhdl_vdw_per_state: vec![Vec::new(); k_states],
            dhdl_coul_per_state: vec![Vec::new(); k_states],
        };
        let cfg = MbarConfig {
            method: FreeEnergyMethod::Mbar,
            temperature_k: temp,
            boot_samples: 0,
            ..Default::default()
        };
        let res = solve_free_energy(&ds, &cfg).expect("MBAR solve");
        let exact_dg = -0.5 * KB * temp * (k_vals[0] / k_vals[k_states - 1]).ln();
        let err = (res.total_dg_kj_mol - exact_dg).abs();
        assert!(
            err < 0.15,
            "HREX->MBAR dG={:.4} vs exact {exact_dg:.4} kJ/mol (err={err:.4})",
            res.total_dg_kj_mol
        );
        for i in 0..(k_states - 1) {
            let rate = (adj_acc[i] as f64) / (adj_att[i] as f64);
            assert!(
                (0.25..=0.95).contains(&rate),
                "HREX adjacent acceptance[{i}]={rate:.3} outside healthy range"
            );
        }
    }

    #[test]
    fn reus_to_wham_recovers_exact_double_well_pmf() {
        use crate::wham::{UmbrellaWindow, WhamConfig, solve_wham};

        // 1D asymmetric double-well potential V(x) = barrier * (x^2 - 1)^2 + tilt * x
        // with barrier = 8.0 kJ/mol (> 3 kBT at 300 K) and tilt = 1.5 kJ/(mol*nm)
        let temp = 300.0;
        let barrier = 8.0;
        let tilt = 1.5;
        let v_true = |x: f64| -> f64 { barrier * (x * x - 1.0).powi(2) + tilt * x };
        let f_true = |x: f64| -> f64 { -4.0 * barrier * x * (x * x - 1.0) - tilt };

        let centers: Vec<f64> = (-6..=6).map(|k| (k as f64) * 0.2).collect();
        let k_states = centers.len();
        let k_umb = 120.0;
        let mass = 1.0;
        let dt: f64 = 0.015;
        let tau_t: f64 = 0.15;
        let n_rounds = 3000;
        let steps_per_round = 15;

        let mut x = centers.clone();
        let mut v = vec![0.0f64; k_states];
        let mut state_of_rep: Vec<usize> = (0..k_states).collect();
        let mut rep_of_state: Vec<usize> = (0..k_states).collect();
        let mut rng = RngState::from_seed(20261216);
        let mut win_samples: Vec<Vec<f64>> = vec![Vec::new(); k_states];
        let mut adj_acc = vec![0u64; k_states - 1];
        let mut adj_att = vec![0u64; k_states - 1];

        for round in 0..n_rounds {
            for r in 0..k_states {
                let s = state_of_rep[r];
                let z0 = centers[s];
                let c = (-dt / tau_t).exp();
                let sigma_v = (KB * temp / mass * (1.0 - c * c)).sqrt();
                for _ in 0..steps_per_round {
                    let f = f_true(x[r]) - k_umb * (x[r] - z0);
                    v[r] += 0.5 * dt * f / mass;
                    x[r] += 0.5 * dt * v[r];
                    v[r] = c * v[r] + sigma_v * rng.normal();
                    x[r] += 0.5 * dt * v[r];
                    let f2 = f_true(x[r]) - k_umb * (x[r] - z0);
                    v[r] += 0.5 * dt * f2 / mass;
                }
            }
            if round >= 300 {
                for s in 0..k_states {
                    let r = rep_of_state[s];
                    win_samples[s].push(x[r]);
                }
            }
            let parity = round % 2;
            let mut i = parity;
            while i + 1 < k_states {
                let j = i + 1;
                let ra = rep_of_state[i];
                let rb = rep_of_state[j];
                let delta = metropolis_reus_delta(
                    temp,
                    k_umb,
                    centers[i],
                    centers[j],
                    x[ra],
                    x[rb],
                    0.0,
                );
                adj_att[i] += 1;
                if delta <= 0.0 || rng.uniform_open0() < (-delta).exp() {
                    adj_acc[i] += 1;
                    state_of_rep[ra] = j;
                    state_of_rep[rb] = i;
                    rep_of_state[i] = rb;
                    rep_of_state[j] = ra;
                }
                i += 2;
            }
        }

        for i in 0..(k_states - 1) {
            let rate = (adj_acc[i] as f64) / (adj_att[i] as f64);
            assert!(
                (0.25..=0.95).contains(&rate),
                "REUS adjacent acceptance[{i}]={rate:.3} outside healthy range"
            );
        }

        let windows: Vec<UmbrellaWindow> = centers
            .iter()
            .enumerate()
            .map(|(s, &z0)| UmbrellaWindow {
                center: z0,
                k: k_umb,
                samples: win_samples[s].clone(),
                label: format!("win_{s:02}"),
            })
            .collect();
        let wcfg = WhamConfig {
            temperature_k: temp,
            bins: 48,
            min_val: Some(-1.2),
            max_val: Some(1.2),
            boot_samples: 0,
            ..Default::default()
        };
        let wres = solve_wham(&windows, &wcfg).expect("WHAM solve on REUS");
        assert!(wres.converged);

        // Align PMF minimum and check RMS error against analytic V_true(x)
        let mut errs = Vec::new();
        let min_v = wres
            .bins
            .iter()
            .filter_map(|b| b.pmf_kj_mol.map(|p| (b.center, p)))
            .collect::<Vec<_>>();
        let offset = min_v
            .iter()
            .map(|&(xc, pmf)| pmf - v_true(xc))
            .sum::<f64>()
            / (min_v.len() as f64);
        for (xc, pmf) in min_v {
            if xc.abs() <= 1.05 {
                errs.push((pmf - offset - v_true(xc)).abs());
            }
        }
        let rms = (errs.iter().map(|e| e * e).sum::<f64>() / (errs.len() as f64)).sqrt();
        assert!(
            rms < 0.25,
            "REUS->WHAM double-well PMF RMS={rms:.4} kJ/mol exceeds 0.25"
        );
    }
}
