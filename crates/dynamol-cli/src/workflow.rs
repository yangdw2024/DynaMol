//! Declarative multi-stage MD workflow orchestrator (`dynamol workflow <plan.json> [OPTIONS]`).
//! Chains: minimize -> NVT heating -> semi-isotropic/isotropic NPT -> M4 solvent evaporation -> thermal annealing,
//! with per-stage atomic checkpoints, idempotent crash resume, live `telemetry.jsonl`, `.xvg` export,
//! `molnova.scene.v1` 600 DPI handoff, and dual-flavor (`DynaMol`/`GROMACS-Studio` + `MolForge v0.12.0`) schema support.

use crate::ecosystem::{
    validate_portable_topology_includes, write_molnova_scene_v1, write_xvg_suite,
};
use dynamol_cpu::engine::StepRecord;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, Deserialize)]
struct WorkflowPlan {
    #[serde(default)]
    schema: Option<String>,
    #[serde(default = "default_plan_name", alias = "system")]
    name: String,
    #[serde(default)]
    gro: Option<String>,
    #[serde(default)]
    top: Option<String>,
    #[serde(default)]
    ref_gro: Option<String>,
    #[serde(default)]
    work_dir: Option<String>,
    #[serde(default)]
    device: Option<String>,
    #[serde(default = "default_true")]
    fast: bool,
    #[serde(default)]
    cutoff_nm: Option<f64>,
    #[serde(default)]
    dispcorr: Option<String>,
    #[serde(default)]
    spme_grid: Option<[usize; 3]>,
    #[serde(default)]
    ewald_zfac: Option<f64>,
    #[serde(default)]
    enable_3dc: Option<bool>,
    #[serde(default)]
    enable_walls: Option<bool>,
    #[serde(default)]
    wall_type: Option<String>,
    #[serde(default = "default_wall_density")]
    wall_density: f64,
    #[serde(default = "default_wall_linpot")]
    wall_r_linpot: f64,
    #[serde(default)]
    nstlist: Option<usize>,
    #[serde(default = "default_nstcouple")]
    nstcouple: usize,
    #[serde(default = "default_true")]
    traj_compressed: bool,
    #[serde(default = "default_traj_format")]
    traj_format: String,
    #[serde(default)]
    mdp: Option<String>,
    #[serde(default)]
    constraints: Option<String>,
    #[serde(default)]
    hmr: Option<f64>,
    #[serde(default)]
    telemetry_jsonl: Option<String>,
    #[serde(default)]
    molnova_scene: Option<String>,
    stages: Vec<StageSpec>,
}

fn default_plan_name() -> String {
    "opv_workflow".into()
}

fn default_traj_format() -> String {
    "dmtj".into()
}

#[derive(Debug, Deserialize)]
struct AnnealSegment {
    temp_start_k: f64,
    temp_end_k: f64,
    steps: u64,
}

#[derive(Debug, Deserialize)]
struct StageSpec {
    #[serde(alias = "id")]
    name: String,
    kind: String, // minimize | nvt | npt | evaporation | annealing
    #[serde(default)]
    ref_gro: Option<String>,
    #[serde(default, alias = "nsteps", alias = "max_steps")]
    steps: Option<u64>,
    #[serde(default)]
    dt_ps: Option<f64>,
    #[serde(default)]
    stride: Option<u64>,
    #[serde(default)]
    lincs: bool,
    #[serde(default)]
    constraints: Option<String>,
    #[serde(default)]
    hmr: Option<f64>,
    #[serde(default)]
    mdp: Option<String>,
    #[serde(default)]
    temp_k: Option<f64>,
    #[serde(default)]
    temp_end_k: Option<f64>,
    #[serde(default = "default_tau_t")]
    tau_t_ps: f64,
    #[serde(default)]
    pressure_bar: Option<f64>,
    #[serde(default)]
    semiisotropic: Option<bool>,
    #[serde(default)]
    semiisotropic_z: bool,
    #[serde(default)]
    anisotropic: bool,
    #[serde(default = "default_tau_p")]
    tau_p_ps: f64,
    #[serde(default)]
    evap_z: Option<f64>,
    #[serde(default = "default_evap_every")]
    evap_every: u64,
    #[serde(default)]
    evap_template: Option<String>,
    #[serde(default)]
    evap_templates: Vec<String>,
    #[serde(default = "default_min_step")]
    minimize_step_nm: f64,
    #[serde(default)]
    #[allow(dead_code)]
    fmax_kj_mol_nm: Option<f64>,
    #[serde(default)]
    segments: Vec<AnnealSegment>,
}

#[derive(Debug, Serialize, Deserialize)]
struct StageReport {
    index: usize,
    name: String,
    kind: String,
    skipped_resumed: bool,
    atoms_initial: u64,
    atoms_final: u64,
    steps: u64,
    final_time_ps: f64,
    final_potential_kj_mol: f64,
    final_temp_k: f64,
    ms_per_step: f64,
    ns_per_day: f64,
    peak_vram_mib: f64,
    evaporation_events: usize,
    checkpoint: String,
    trajectory: String,
    gro_out: String,
    top_out: String,
}

fn default_device() -> String {
    if cfg!(feature = "cuda") {
        "cuda".into()
    } else {
        "cpu".into()
    }
}
fn default_true() -> bool {
    true
}
fn default_cutoff() -> f64 {
    1.2
}
fn default_dispcorr() -> String {
    "none".into()
}
fn default_grid() -> [usize; 3] {
    [32, 32, 64]
}
fn default_zfac() -> f64 {
    3.0
}
fn default_wall_density() -> f64 {
    10.0
}
fn default_wall_linpot() -> f64 {
    0.2
}
fn default_nstlist() -> usize {
    10
}
fn default_nstcouple() -> usize {
    10
}
fn default_dt() -> f64 {
    0.002
}
fn default_stride() -> u64 {
    10
}
fn default_tau_t() -> f64 {
    0.5
}
fn default_tau_p() -> f64 {
    2.0
}
fn default_evap_every() -> u64 {
    10
}
fn default_min_step() -> f64 {
    0.001
}

fn copy_portable_includes_recursive(
    src_file: &Path,
    dst_file_dir: &Path,
    visited: &mut HashSet<PathBuf>,
) -> Result<(), String> {
    let canonical = fs::canonicalize(src_file).unwrap_or_else(|_| src_file.to_path_buf());
    if !visited.insert(canonical) {
        return Ok(());
    }
    let src_parent = src_file
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let Ok(raw) = fs::read_to_string(src_file) else {
        return Ok(());
    };
    for line in raw.lines() {
        let code = line.split_once(';').map_or(line, |(head, _)| head).trim();
        if !code.starts_with("#include") {
            continue;
        }
        let Ok(rel_incs) = validate_portable_topology_includes(code) else {
            continue;
        };
        for rel in rel_incs {
            let src_inc = src_parent.join(&rel);
            let dst_inc = dst_file_dir.join(&rel);
            if src_inc.is_file() {
                if !dst_inc.exists() {
                    if let Some(dp) = dst_inc.parent()
                        && !dp.as_os_str().is_empty()
                    {
                        fs::create_dir_all(dp).map_err(|e| e.to_string())?;
                    }
                    fs::copy(&src_inc, &dst_inc)
                        .map_err(|e| format!("copy {}: {e}", src_inc.display()))?;
                }
                let next_dst_dir = dst_inc
                    .parent()
                    .filter(|p| !p.as_os_str().is_empty())
                    .unwrap_or(dst_file_dir);
                copy_portable_includes_recursive(&src_inc, next_dst_dir, visited)?;
            }
        }
    }
    Ok(())
}

/// Copy both top-level `*.itp` files and any nested relative `#include "sub/foo.itp"` files into
/// `dst_dir` so stage `.top` files written into `work_dir` or `--final-top-out` resolve cleanly.
fn copy_itps(src_top: &Path, dst_dir: &Path) -> Result<(), String> {
    let Some(parent) = src_top.parent() else {
        return Ok(());
    };
    let parent = if parent.as_os_str().is_empty() {
        Path::new(".")
    } else {
        parent
    };
    let mut visited = HashSet::new();
    copy_portable_includes_recursive(src_top, dst_dir, &mut visited)?;
    if let Ok(entries) = fs::read_dir(parent) {
        for entry in entries {
            let p = entry.map_err(|e| e.to_string())?.path();
            if p.extension().and_then(|s| s.to_str()) == Some("itp")
                && let Some(fname) = p.file_name()
            {
                let dst = dst_dir.join(fname);
                if !dst.exists() {
                    fs::copy(&p, &dst).map_err(|e| format!("copy {}: {e}", p.display()))?;
                }
                copy_portable_includes_recursive(&p, dst_dir, &mut visited)?;
            }
        }
    }
    Ok(())
}

fn resolve_rel_to_plan(plan_dir: &Path, raw: &str) -> PathBuf {
    let p = Path::new(raw);
    if p.is_absolute() || p.exists() {
        p.to_path_buf()
    } else {
        let joined = plan_dir.join(p);
        if joined.exists() || !plan_dir.as_os_str().is_empty() {
            joined
        } else {
            p.to_path_buf()
        }
    }
}

fn invoke_stage(exe: &Path, cmd_args: &[String]) -> Result<Value, String> {
    let out = Command::new(exe)
        .args(cmd_args)
        .output()
        .map_err(|e| format!("spawn {}: {e}", exe.display()))?;
    if !out.status.success() {
        return Err(format!(
            "workflow stage failed ({}):\n{}\n{}",
            out.status,
            String::from_utf8_lossy(&out.stderr),
            String::from_utf8_lossy(&out.stdout)
        ));
    }
    serde_json::from_slice(&out.stdout).map_err(|e| format!("parse stage JSON: {e}"))
}

fn parse_step_records_from_json(
    tarr: &[Value],
    time_offset_ps: f64,
    step_offset: u64,
) -> Vec<StepRecord> {
    let mut out = Vec::with_capacity(tarr.len());
    for v in tarr {
        let step = v.get("step").and_then(Value::as_u64).unwrap_or(0) + step_offset;
        let time_ps = v.get("time_ps").and_then(Value::as_f64).unwrap_or(0.0) + time_offset_ps;
        let box_diag = v
            .get("box_diag")
            .and_then(Value::as_array)
            .filter(|a| a.len() == 3)
            .map(|a| {
                [
                    a[0].as_f64().unwrap_or(0.0),
                    a[1].as_f64().unwrap_or(0.0),
                    a[2].as_f64().unwrap_or(0.0),
                ]
            })
            .unwrap_or([0.0; 3]);
        out.push(StepRecord {
            step,
            time_ps,
            potential_kj: v.get("potential_kj").and_then(Value::as_f64).unwrap_or(0.0),
            kinetic_kj: v.get("kinetic_kj").and_then(Value::as_f64).unwrap_or(0.0),
            total_kj: v.get("total_kj").and_then(Value::as_f64).unwrap_or(0.0),
            temperature_k: v.get("temperature_k").and_then(Value::as_f64).unwrap_or(0.0),
            pressure_bar: v.get("pressure_bar").and_then(Value::as_f64).unwrap_or(0.0),
            pressure_diag_bar: [0.0; 3],
            box_diag,
            dhdl_vdw: 0.0,
            dhdl_coul: 0.0,
        });
    }
    out
}

fn load_thermo_sidecar(path: &Path, time_offset_ps: f64, step_offset: u64) -> Vec<StepRecord> {
    let Ok(raw) = fs::read_to_string(path) else {
        return Vec::new();
    };
    let Ok(val) = serde_json::from_str::<Value>(&raw) else {
        return Vec::new();
    };
    val.get("trajectory")
        .and_then(Value::as_array)
        .map(|tarr| parse_step_records_from_json(tarr, time_offset_ps, step_offset))
        .unwrap_or_default()
}

pub fn run(args: &[String]) -> Result<(), String> {
    let usage = "usage: dynamol workflow <plan.json> [--resume] [--device cpu|cuda] [--fast|--deterministic] [--max-stage-steps <N>] [--stride <N>] [--telemetry-jsonl <path>] [--xvg-out <dir>] [--molnova-scene <out.json>] [--final-traj-out <path>] [--final-gro-out <path>] [--final-top-out <path>]";
    if args.is_empty()
        || args
            .first()
            .is_some_and(|s| matches!(s.as_str(), "-h" | "--help" | "help"))
    {
        if args.is_empty() {
            return Err(usage.into());
        }
        println!("{usage}");
        return Ok(());
    }

    let plan_path = PathBuf::from(&args[0]);
    let mut resume_mode = false;
    let mut cli_device: Option<String> = None;
    let mut cli_fast: Option<bool> = None;
    let mut max_stage_steps: Option<u64> = None;
    let mut cli_stride: Option<u64> = None;
    let mut cli_telemetry: Option<PathBuf> = None;
    let mut cli_xvg_dir: Option<PathBuf> = None;
    let mut cli_molnova_scene: Option<PathBuf> = None;
    let mut final_traj_copy: Option<PathBuf> = None;
    let mut final_gro_copy: Option<PathBuf> = None;
    let mut final_top_copy: Option<PathBuf> = None;

    let mut i = 1usize;
    while i < args.len() {
        let flag = args[i].as_str();
        let next = |idx: usize| -> Result<&str, String> {
            args.get(idx + 1)
                .map(String::as_str)
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match flag {
            "--resume" => {
                resume_mode = true;
                i += 1;
            }
            "--device" => {
                cli_device = Some(next(i)?.to_ascii_lowercase());
                i += 2;
            }
            "--fast" => {
                cli_fast = Some(true);
                i += 1;
            }
            "--deterministic" => {
                cli_fast = Some(false);
                i += 1;
            }
            "--max-stage-steps" => {
                max_stage_steps = Some(
                    next(i)?
                        .parse()
                        .map_err(|_| "bad --max-stage-steps".to_string())?,
                );
                i += 2;
            }
            "--stride" => {
                cli_stride = Some(next(i)?.parse().map_err(|_| "bad --stride".to_string())?);
                i += 2;
            }
            "--telemetry-jsonl" => {
                cli_telemetry = Some(PathBuf::from(next(i)?));
                i += 2;
            }
            "--xvg-out" => {
                cli_xvg_dir = Some(PathBuf::from(next(i)?));
                i += 2;
            }
            "--molnova-scene" => {
                cli_molnova_scene = Some(PathBuf::from(next(i)?));
                i += 2;
            }
            "--final-traj-out" => {
                final_traj_copy = Some(PathBuf::from(next(i)?));
                i += 2;
            }
            "--final-gro-out" => {
                final_gro_copy = Some(PathBuf::from(next(i)?));
                i += 2;
            }
            "--final-top-out" => {
                final_top_copy = Some(PathBuf::from(next(i)?));
                i += 2;
            }
            other => return Err(format!("unknown flag for `dynamol workflow`: {other}")),
        }
    }

    let raw = fs::read_to_string(&plan_path)
        .map_err(|e| format!("read {}: {e}", plan_path.display()))?;
    let plan: WorkflowPlan =
        serde_json::from_str(&raw).map_err(|e| format!("parse {}: {e}", plan_path.display()))?;

    let plan_dir = plan_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));

    let work_dir = match plan.work_dir.as_deref() {
        Some(".") | None => plan_dir.to_path_buf(),
        Some(wd) => resolve_rel_to_plan(plan_dir, wd),
    };
    fs::create_dir_all(&work_dir).map_err(|e| format!("create {}: {e}", work_dir.display()))?;

    let init_gro = match plan.gro.as_deref() {
        Some(g) => resolve_rel_to_plan(plan_dir, g),
        None => plan_dir.join("frame.gro"),
    };
    let init_top = match plan.top.as_deref() {
        Some(t) => resolve_rel_to_plan(plan_dir, t),
        None => plan_dir.join("system.top"),
    };
    copy_itps(&init_top, &work_dir)?;

    let effective_device = cli_device
        .or_else(|| plan.device.clone())
        .unwrap_or_else(default_device);
    let effective_fast = cli_fast.unwrap_or(plan.fast);
    let has_evap_stage = plan
        .stages
        .iter()
        .any(|s| s.kind == "evaporation" || s.evap_z.is_some());
    let is_molforge_schema = plan.schema.as_deref() == Some("dynamol.workflow.v1");
    let enable_3dc = plan
        .enable_3dc
        .unwrap_or(if is_molforge_schema { has_evap_stage } else { true });
    let enable_walls = plan
        .enable_walls
        .unwrap_or(if is_molforge_schema { has_evap_stage } else { true });

    let plan_mdp_resolved: Option<PathBuf> = match plan.mdp.as_deref() {
        Some(m) => Some(resolve_rel_to_plan(plan_dir, m)),
        None if is_molforge_schema && plan_dir.join("md.mdp").is_file() => {
            Some(plan_dir.join("md.mdp"))
        }
        None => None,
    };

    let telemetry_target: Option<PathBuf> = cli_telemetry.or_else(|| {
        plan.telemetry_jsonl
            .as_deref()
            .map(|p| plan_dir.join(p))
    });
    if let Some(ref tp) = telemetry_target
        && !resume_mode
    {
        if let Some(parent) = tp.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        fs::write(tp, "").map_err(|e| format!("init telemetry {}: {e}", tp.display()))?;
    }
    let scene_target: Option<PathBuf> = cli_molnova_scene.or_else(|| {
        plan.molnova_scene
            .as_deref()
            .map(|p| plan_dir.join(p))
    });

    let exe = std::env::current_exe().map_err(|e| format!("current_exe: {e}"))?;
    let mut cur_gro = init_gro.clone();
    let mut cur_top = init_top.clone();
    let mut active_plan_ref_gro = plan.ref_gro.as_deref().map(|r| resolve_rel_to_plan(plan_dir, r));
    let mut cur_cpt: Option<PathBuf> = None;
    let mut reports: Vec<StageReport> = Vec::new();
    let mut combined_records: Vec<StepRecord> = Vec::new();
    let mut cum_time_ps = 0.0f64;
    let mut cum_steps = 0u64;

    for (idx, st) in plan.stages.iter().enumerate() {
        let tag = format!("stage_{idx:02}_{}", st.name);
        let done_path = work_dir.join(format!("{tag}.done.json"));
        let cpt_out = work_dir.join(format!("{tag}.cpt"));
        let traj_ext = if plan.traj_format.eq_ignore_ascii_case("xtc") {
            "xtc"
        } else {
            "dmtj"
        };
        let traj_out = work_dir.join(format!("{tag}.{traj_ext}"));
        let gro_out = work_dir.join(format!("{tag}.gro"));
        let top_out = work_dir.join(format!("{tag}.top"));

        if resume_mode
            && done_path.exists()
            && cpt_out.exists()
            && gro_out.exists()
            && top_out.exists()
        {
            let prev_raw = fs::read_to_string(&done_path).map_err(|e| e.to_string())?;
            let mut rep: StageReport = serde_json::from_str(&prev_raw)
                .map_err(|e| format!("parse {tag}.done.json: {e}"))?;
            rep.skipped_resumed = true;
            let stage_start_steps = cum_steps;
            if st.kind != "minimize" {
                let mut seg_has_cpt = cur_cpt.is_some();
                if st.kind == "annealing" && st.segments.len() > 1 {
                    for seg_idx in 0..(st.segments.len() - 1) {
                        let seg_sidecar =
                            work_dir.join(format!("{tag}_seg{seg_idx}.{traj_ext}.thermo.json"));
                        let recs = load_thermo_sidecar(
                            &seg_sidecar,
                            if seg_has_cpt { 0.0 } else { cum_time_ps },
                            if seg_has_cpt { 0 } else { cum_steps },
                        );
                        if let Some(last_r) = recs.last() {
                            cum_time_ps = cum_time_ps.max(last_r.time_ps);
                            cum_steps = cum_steps.max(last_r.step);
                        }
                        combined_records.extend(recs);
                        seg_has_cpt = true;
                    }
                }
                let final_sidecar = PathBuf::from(format!("{}.thermo.json", rep.trajectory));
                let recs = load_thermo_sidecar(
                    &final_sidecar,
                    if seg_has_cpt { 0.0 } else { cum_time_ps },
                    if seg_has_cpt { 0 } else { cum_steps },
                );
                if let Some(last_r) = recs.last() {
                    cum_time_ps = cum_time_ps.max(last_r.time_ps);
                    cum_steps = cum_steps.max(last_r.step);
                }
                combined_records.extend(recs);
            }
            cur_gro = gro_out;
            cur_top = top_out;
            if rep.evaporation_events > 0 {
                active_plan_ref_gro = None;
                cur_cpt = None;
            } else {
                cur_cpt = Some(cpt_out);
            }
            cum_steps = cum_steps.max(stage_start_steps + rep.steps);
            cum_time_ps = cum_time_ps.max(rep.final_time_ps);
            reports.push(rep);
            continue;
        }

        let stage_mdp_resolved: Option<PathBuf> = st
            .mdp
            .as_deref()
            .map(|m| resolve_rel_to_plan(plan_dir, m))
            .or_else(|| plan_mdp_resolved.clone());
        let has_mdp = stage_mdp_resolved.is_some();
        let cap_steps = |raw_s: u64| -> u64 {
            match max_stage_steps {
                Some(cap) => raw_s.min(cap),
                None => raw_s,
            }
        };
        let st_steps_val = cap_steps(st.steps.unwrap_or(0));

        let sub_runs: Vec<(Option<f64>, Option<f64>, Option<u64>)> =
            if st.kind == "annealing" && !st.segments.is_empty() {
                st.segments
                    .iter()
                    .map(|seg| {
                        (
                            Some(seg.temp_start_k),
                            Some(seg.temp_end_k),
                            Some(cap_steps(seg.steps)),
                        )
                    })
                    .collect()
            } else {
                vec![(
                    st.temp_k,
                    st.temp_end_k,
                    if st.steps.is_some() || !has_mdp || max_stage_steps.is_some() {
                        Some(if st.steps.is_some() || !has_mdp {
                            st_steps_val
                        } else {
                            max_stage_steps.unwrap_or(0)
                        })
                    } else {
                        None
                    },
                )]
            };

        let mut last_val = Value::Null;
        let mut last_seg_thermo: Vec<Value> = Vec::new();
        let mut total_steps = 0u64;
        let mut total_evap = 0usize;
        let mut total_wall_ms = 0.0f64;
        let mut max_vram = 0.0f64;
        let mut stage_atoms_init = 0u64;

        for (seg_idx, &(t_start, t_end, seg_steps)) in sub_runs.iter().enumerate() {
            let is_last_seg = seg_idx + 1 == sub_runs.len();
            let seg_cpt_out = if is_last_seg {
                cpt_out.clone()
            } else {
                work_dir.join(format!("{tag}_seg{seg_idx}.cpt"))
            };
            let seg_traj_out = if is_last_seg {
                traj_out.clone()
            } else {
                work_dir.join(format!("{tag}_seg{seg_idx}.{traj_ext}"))
            };

            let mut cmd: Vec<String> = Vec::new();
            if let Some(ref c_in) = cur_cpt {
                cmd.push("resume".into());
                cmd.push("--checkpoint-in".into());
                cmd.push(c_in.display().to_string());
            } else {
                cmd.push("run".into());
            }
            cmd.extend([
                "--device".into(),
                effective_device.clone(),
                "--gro".into(),
                cur_gro.display().to_string(),
                "--top".into(),
                cur_top.display().to_string(),
                "--nstcouple".into(),
                plan.nstcouple.to_string(),
                "--checkpoint-out".into(),
                seg_cpt_out.display().to_string(),
                "--traj-out".into(),
                seg_traj_out.display().to_string(),
            ]);
            if let Some(ref tp) = telemetry_target {
                cmd.extend([
                    "--telemetry-jsonl".into(),
                    tp.display().to_string(),
                    "--telemetry-append".into(),
                    "--telemetry-stage".into(),
                    st.name.clone(),
                ]);
            }
            if let Some(ref mdp_p) = stage_mdp_resolved {
                cmd.push("--mdp".into());
                cmd.push(mdp_p.display().to_string());
            }
            if let Some(rc) = plan.cutoff_nm.or_else(|| (!has_mdp).then(default_cutoff)) {
                cmd.push("--cutoff".into());
                cmd.push(rc.to_string());
            }
            if let Some(dc) = plan
                .dispcorr
                .clone()
                .or_else(|| (!has_mdp).then(default_dispcorr))
            {
                cmd.push("--dispcorr".into());
                cmd.push(dc);
            }
            if let Some(g) = plan.spme_grid.or_else(|| (!has_mdp).then(default_grid)) {
                cmd.push("--spme-grid".into());
                cmd.push(format!("{},{},{}", g[0], g[1], g[2]));
            }
            if let Some(zf) = plan.ewald_zfac.or_else(|| (!has_mdp).then(default_zfac)) {
                cmd.push("--ewald-zfac".into());
                cmd.push(zf.to_string());
            }
            if let Some(nl) = plan.nstlist.or_else(|| (!has_mdp).then(default_nstlist)) {
                cmd.push("--nstlist".into());
                cmd.push(nl.to_string());
            }
            if let Some(dt) = st.dt_ps.or_else(|| (!has_mdp).then(default_dt)) {
                cmd.push("--dt".into());
                cmd.push(dt.to_string());
            }
            if let Some(strd) = cli_stride
                .or(st.stride)
                .or_else(|| (!has_mdp).then(default_stride))
            {
                cmd.push("--stride".into());
                cmd.push(strd.to_string());
            }
            if effective_device == "cuda" {
                cmd.push(if effective_fast {
                    "--fast".into()
                } else {
                    "--deterministic".into()
                });
            }
            if plan.traj_compressed {
                cmd.push("--traj-compressed".into());
            }
            if enable_3dc {
                cmd.push("--3dc".into());
            }
            if enable_walls {
                cmd.push("--z-walls".into());
                cmd.push("--wall-density".into());
                cmd.push(plan.wall_density.to_string());
                cmd.push("--wall-r-linpot".into());
                cmd.push(plan.wall_r_linpot.to_string());
                if let Some(ref wt) = plan.wall_type {
                    cmd.push("--wall-type".into());
                    cmd.push(wt.clone());
                }
            }
            if let Some(rg) = st
                .ref_gro
                .as_deref()
                .map(|r| resolve_rel_to_plan(plan_dir, r))
                .or_else(|| active_plan_ref_gro.clone())
            {
                cmd.push("--ref-gro".into());
                cmd.push(rg.display().to_string());
            }
            if st.kind == "minimize" {
                cmd.push("--minimize-steps".into());
                cmd.push(seg_steps.unwrap_or(0).to_string());
                cmd.push("--minimize-step-nm".into());
                cmd.push(st.minimize_step_nm.to_string());
                cmd.push("--steps".into());
                cmd.push("0".into());
            } else {
                if let Some(s_val) = seg_steps {
                    cmd.push("--steps".into());
                    cmd.push(s_val.to_string());
                }
                if let Some(cm) = st.constraints.as_deref().or(plan.constraints.as_deref()) {
                    cmd.push("--constraints".into());
                    cmd.push(cm.to_string());
                } else if st.lincs {
                    cmd.push("--lincs".into());
                }
                if let Some(hmr_factor) = st.hmr.or(plan.hmr) {
                    cmd.push("--hmr".into());
                    cmd.push(hmr_factor.to_string());
                }
                if let Some(tk) = t_start {
                    cmd.push("--temp".into());
                    cmd.push(tk.to_string());
                    cmd.push("--tau-t".into());
                    cmd.push(st.tau_t_ps.to_string());
                }
                if let Some(te) = t_end {
                    cmd.push("--temp-end".into());
                    cmd.push(te.to_string());
                }
                if st.kind == "nvt" {
                    cmd.push("--no-barostat".into());
                } else if let Some(pb) = st.pressure_bar {
                    cmd.push("--pressure".into());
                    cmd.push(pb.to_string());
                    cmd.push("--tau-p".into());
                    cmd.push(st.tau_p_ps.to_string());
                    let use_semi = st.semiisotropic.unwrap_or(enable_3dc || enable_walls);
                    if st.anisotropic {
                        cmd.push("--anisotropic".into());
                    } else if st.semiisotropic_z {
                        cmd.push("--semiisotropic-z".into());
                    } else if use_semi {
                        cmd.push("--semiisotropic".into());
                    }
                }
                if st.kind == "evaporation"
                    && let Some(ez) = st.evap_z
                {
                    cmd.push("--evap-z".into());
                    cmd.push(ez.to_string());
                    cmd.push("--evap-every".into());
                    cmd.push(st.evap_every.to_string());
                    let merged_evap = if !st.evap_templates.is_empty() {
                        Some(st.evap_templates.join(","))
                    } else {
                        st.evap_template.clone()
                    };
                    if let Some(et) = merged_evap {
                        cmd.push("--evap-template".into());
                        cmd.push(et);
                    }
                }
            }
            if is_last_seg {
                cmd.push("--gro-out".into());
                cmd.push(gro_out.display().to_string());
                cmd.push("--top-out".into());
                cmd.push(top_out.display().to_string());
            }

            let val = invoke_stage(&exe, &cmd)?;
            if seg_idx == 0 {
                stage_atoms_init = val["atoms_initial"].as_u64().unwrap_or(0);
            }
            let seg_exec = seg_steps.unwrap_or_else(|| {
                let w = val["wall_ms"].as_f64().unwrap_or(0.0);
                let m = val["ms_per_step"].as_f64().unwrap_or(0.0);
                if m > 0.0 {
                    (w / m).round() as u64
                } else {
                    val["final_step"].as_u64().unwrap_or(0)
                }
            });
            total_steps += seg_exec;
            total_evap += val["evaporation_events"].as_array().map_or(0, Vec::len);
            total_wall_ms += val["wall_ms"].as_f64().unwrap_or(0.0);
            max_vram = max_vram.max(val["peak_vram_mib"].as_f64().unwrap_or(0.0));
            if let Some(tarr) = val["trajectory"].as_array() {
                let base_offset_t = if cur_cpt.is_some() { 0.0 } else { cum_time_ps };
                let base_offset_s = if cur_cpt.is_some() { 0 } else { cum_steps };
                let parsed_recs = parse_step_records_from_json(tarr, base_offset_t, base_offset_s);
                if let Some(last_r) = parsed_recs.last() {
                    cum_time_ps = cum_time_ps.max(last_r.time_ps);
                    cum_steps = cum_steps.max(last_r.step);
                }
                combined_records.extend(parsed_recs);

                if st.kind != "minimize" && !tarr.is_empty() && !is_last_seg {
                    let seg_sidecar =
                        PathBuf::from(format!("{}.thermo.json", seg_traj_out.display()));
                    let payload = serde_json::to_string(&json!({ "trajectory": tarr }))
                        .map_err(|e| e.to_string())?;
                    fs::write(&seg_sidecar, payload)
                        .map_err(|e| format!("write {}: {e}", seg_sidecar.display()))?;
                }
                if is_last_seg {
                    last_seg_thermo = tarr.clone();
                }
            }
            cur_cpt = Some(seg_cpt_out);
            last_val = val;
        }
        let actual_traj_out = if !traj_out.exists() && traj_ext == "xtc" && total_evap > 0 {
            let split_last = work_dir.join(format!("{tag}_v{total_evap}.xtc"));
            if split_last.exists() {
                split_last
            } else {
                traj_out.clone()
            }
        } else {
            traj_out.clone()
        };
        if st.kind != "minimize" && !last_seg_thermo.is_empty() {
            let thermo_sidecar =
                PathBuf::from(format!("{}.thermo.json", actual_traj_out.display()));
            let payload = serde_json::to_string(&json!({ "trajectory": last_seg_thermo }))
                .map_err(|e| e.to_string())?;
            fs::write(&thermo_sidecar, payload)
                .map_err(|e| format!("write {}: {e}", thermo_sidecar.display()))?;
        }

        let traj_arr = last_val["trajectory"].as_array();
        let last_rec = traj_arr.and_then(|a| a.last());
        let final_pot = last_rec
            .and_then(|r| r["potential_kj"].as_f64())
            .unwrap_or_else(|| {
                last_val["initial_energies_kj_mol"]["total_potential"]
                    .as_f64()
                    .unwrap_or(0.0)
            });
        let final_temp = last_rec
            .and_then(|r| r["temperature_k"].as_f64())
            .unwrap_or(0.0);
        let ms_per_step = if total_steps > 0 {
            total_wall_ms / (total_steps as f64)
        } else {
            0.0
        };
        let ns_per_day = if let Some(nsd) = last_val["ns_per_day"].as_f64()
            && nsd > 0.0
        {
            nsd
        } else if ms_per_step > 0.0 && st.kind != "minimize" {
            let dt_val = st.dt_ps.unwrap_or_else(default_dt);
            (dt_val / 1000.0) * (86_400_000.0 / ms_per_step)
        } else {
            0.0
        };

        let rep = StageReport {
            index: idx,
            name: st.name.clone(),
            kind: st.kind.clone(),
            skipped_resumed: false,
            atoms_initial: stage_atoms_init,
            atoms_final: last_val["atoms_final"].as_u64().unwrap_or(stage_atoms_init),
            steps: total_steps,
            final_time_ps: last_val["final_time_ps"].as_f64().unwrap_or(0.0),
            final_potential_kj_mol: final_pot,
            final_temp_k: final_temp,
            ms_per_step,
            ns_per_day,
            peak_vram_mib: max_vram,
            evaporation_events: total_evap,
            checkpoint: cpt_out.display().to_string(),
            trajectory: actual_traj_out.display().to_string(),
            gro_out: gro_out.display().to_string(),
            top_out: top_out.display().to_string(),
        };
        let rep_str = serde_json::to_string_pretty(&rep).map_err(|e| e.to_string())?;
        fs::write(&done_path, rep_str).map_err(|e| e.to_string())?;

        cur_gro = gro_out;
        cur_top = top_out;
        if total_evap > 0 {
            active_plan_ref_gro = None;
            cur_cpt = None;
        }
        reports.push(rep);
    }

    if let Some(last_rep) = reports.last() {
        let last_traj = PathBuf::from(&last_rep.trajectory);
        if let Some(ref dst_traj) = final_traj_copy
            && last_traj.is_file()
            && last_traj != *dst_traj
        {
            if let Some(p) = dst_traj.parent()
                && !p.as_os_str().is_empty()
            {
                fs::create_dir_all(p).map_err(|e| e.to_string())?;
            }
            fs::copy(&last_traj, dst_traj)
                .map_err(|e| format!("copy final trajectory {}: {e}", dst_traj.display()))?;
            let sidecar_src = PathBuf::from(format!("{}.topo.json", last_traj.display()));
            if sidecar_src.is_file() {
                let sidecar_dst = PathBuf::from(format!("{}.topo.json", dst_traj.display()));
                let _ = fs::copy(&sidecar_src, &sidecar_dst);
            }
        }
        if let Some(ref dst_gro) = final_gro_copy
            && cur_gro.is_file()
            && cur_gro != *dst_gro
        {
            if let Some(p) = dst_gro.parent()
                && !p.as_os_str().is_empty()
            {
                fs::create_dir_all(p).map_err(|e| e.to_string())?;
            }
            fs::copy(&cur_gro, dst_gro).map_err(|e| e.to_string())?;
        }
        if let Some(ref dst_top) = final_top_copy
            && cur_top.is_file()
            && cur_top != *dst_top
        {
            let dst_parent = dst_top
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            if dst_parent != Path::new(".") {
                fs::create_dir_all(dst_parent).map_err(|e| e.to_string())?;
            }
            copy_itps(&init_top, dst_parent)?;
            crate::run::copy_top_with_rewritten_includes(&cur_top, dst_top)?;
        }
    }

    let final_model_opt = if cur_gro.is_file() && cur_top.is_file() {
        dynamol_io::load(&cur_gro, &cur_top).ok()
    } else {
        dynamol_io::load(&init_gro, &init_top).ok()
    };

    let mut xvg_files = Vec::new();
    if let Some(ref xdir) = cli_xvg_dir {
        let total_mass: f64 = final_model_opt
            .as_ref()
            .map(|m| {
                m.top
                    .blocks
                    .iter()
                    .map(|b| {
                        let m_mol: f64 = m
                            .top
                            .templates
                            .get(&b.name)
                            .map_or(0.0, |t| t.atoms.iter().map(|a| a.mass).sum());
                        m_mol * (b.count as f64)
                    })
                    .sum()
            })
            .unwrap_or(0.0);
        xvg_files = write_xvg_suite(xdir, &combined_records, total_mass)?;
    }

    if let Some(ref spath) = scene_target {
        let struct_for_scene = final_gro_copy
            .as_ref()
            .filter(|p| p.is_file())
            .unwrap_or(&cur_gro);
        let top_for_scene = final_top_copy
            .as_ref()
            .filter(|p| p.is_file())
            .unwrap_or(&cur_top);
        let traj_for_scene = final_traj_copy
            .clone()
            .filter(|p| p.is_file())
            .or_else(|| {
                reports
                    .last()
                    .map(|r| PathBuf::from(&r.trajectory))
                    .filter(|p| p.is_file())
            });
        let resnames: Vec<String> = final_model_opt
            .as_ref()
            .map(|m| m.gro.atoms.iter().map(|a| a.residue_name.clone()).collect())
            .unwrap_or_default();
        write_molnova_scene_v1(
            spath,
            &plan.name,
            struct_for_scene,
            traj_for_scene.as_deref(),
            Some(top_for_scene),
            &resnames,
        )?;
    }

    let summary_json = json!({
        "workflow": plan.name,
        "work_dir": work_dir.display().to_string(),
        "device": effective_device,
        "fast_mode": effective_fast,
        "resumed": resume_mode,
        "telemetry_jsonl": telemetry_target.as_ref().map(|p| p.display().to_string()),
        "xvg_files": xvg_files,
        "molnova_scene": scene_target.as_ref().map(|p| p.display().to_string()),
        "stages": reports,
    });
    let report_json_path = work_dir.join("workflow_report.json");
    let summary_str = serde_json::to_string_pretty(&summary_json).map_err(|e| e.to_string())?;
    fs::write(&report_json_path, &summary_str).map_err(|e| e.to_string())?;

    let mut md = format!(
        "# DynaMol Workflow Report: {}\n\n- **Device**: `{}` (`fast={}`)\n- **Work Dir**: `{}`\n\n| # | Stage | Kind | Resumed | Atoms | Steps | U_pot (kJ/mol) | T (K) | ns/day | VRAM (MiB) | Evap |\n|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|\n",
        plan.name,
        effective_device,
        effective_fast,
        work_dir.display()
    );
    for r in &reports {
        md.push_str(&format!(
            "| {} | {} | {} | {} | {} -> {} | {} | {:.2} | {:.1} | {:.2} | {:.1} | {} |\n",
            r.index,
            r.name,
            r.kind,
            r.skipped_resumed,
            r.atoms_initial,
            r.atoms_final,
            r.steps,
            r.final_potential_kj_mol,
            r.final_temp_k,
            r.ns_per_day,
            r.peak_vram_mib,
            r.evaporation_events
        ));
    }
    let report_md_path = work_dir.join("workflow_report.md");
    fs::write(&report_md_path, md).map_err(|e| e.to_string())?;

    println!("{summary_str}");
    Ok(())
}
