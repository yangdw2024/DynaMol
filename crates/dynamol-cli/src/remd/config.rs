use super::RemdMode;
use super::helpers::{DemuxFormat, DeviceKind};
use crate::run::ConstraintMode;
use std::path::PathBuf;

pub(super) struct RemdCliConfig {
    pub gro_path: PathBuf,
    pub top_path: PathBuf,
    pub mdp_path: Option<PathBuf>,
    pub mode: RemdMode,
    pub temps_spec: Option<String>,
    pub lambdas_spec: Option<String>,
    pub coul_lambdas_spec: Option<String>,
    pub alchemical_atoms_spec: Option<String>,
    pub alchemical_resname: Option<String>,
    pub vdw_only: bool,
    pub sc_alpha: f64,
    pub sc_sigma: f64,
    pub sc_power: u32,
    pub sc_coul: bool,
    pub couple_intramol: bool,
    pub umbrella_centers_spec: Option<String>,
    pub umbrella_k: f64,
    pub umbrella_group: Option<String>,
    pub umbrella_ref: Option<String>,
    pub solute_group: Option<String>,
    pub steps_opt: Option<u64>,
    pub exchange_every: u64,
    pub dt_opt: Option<f64>,
    pub temp_opt: Option<f64>,
    pub tau_t_opt: Option<f64>,
    pub cutoff_opt: Option<f64>,
    pub no_spme: bool,
    pub constraint_mode_opt: Option<ConstraintMode>,
    pub device: DeviceKind,
    pub fast_mode: bool,
    pub nstcouple: usize,
    pub seed: u64,
    pub out_dir: Option<PathBuf>,
    pub unk_out: Option<PathBuf>,
    pub csv_out: Option<PathBuf>,
    pub json_out: Option<PathBuf>,
    pub threads_opt: usize,
    pub checkpoint_out: Option<PathBuf>,
    pub checkpoint_in: Option<PathBuf>,
    pub demux_out: Option<PathBuf>,
    pub demux_format: DemuxFormat,
    pub telemetry_jsonl_out: Option<PathBuf>,
    pub xvg_out_dir: Option<PathBuf>,
    pub molnova_scene_out: Option<PathBuf>,
}

impl RemdCliConfig {
    #[allow(clippy::too_many_lines)]
    pub(super) fn parse(args: &[String]) -> Result<Self, String> {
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

        Ok(Self {
            gro_path,
            top_path,
            mdp_path,
            mode,
            temps_spec,
            lambdas_spec,
            coul_lambdas_spec,
            alchemical_atoms_spec,
            alchemical_resname,
            vdw_only,
            sc_alpha,
            sc_sigma,
            sc_power,
            sc_coul,
            couple_intramol,
            umbrella_centers_spec,
            umbrella_k,
            umbrella_group,
            umbrella_ref,
            solute_group,
            steps_opt,
            exchange_every,
            dt_opt,
            temp_opt,
            tau_t_opt,
            cutoff_opt,
            no_spme,
            constraint_mode_opt,
            device,
            fast_mode,
            nstcouple,
            seed,
            out_dir,
            unk_out,
            csv_out,
            json_out,
            threads_opt,
            checkpoint_out,
            checkpoint_in,
            demux_out,
            demux_format,
            telemetry_jsonl_out,
            xvg_out_dir,
            molnova_scene_out,
        })
    }
}
