//! Declarative multi-stage MD workflow orchestrator (`dynamol workflow <plan.json> [--resume]`).
//! Chains: minimize -> NVT heating -> semi-isotropic NPT -> M4 solvent evaporation -> thermal annealing,
//! with per-stage atomic checkpoints, idempotent crash resume, and JSON + Markdown reports.

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, Deserialize)]
struct WorkflowPlan {
    name: String,
    gro: String,
    top: String,
    #[serde(default)]
    ref_gro: Option<String>,
    work_dir: String,
    #[serde(default = "default_device")]
    device: String,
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
    #[serde(default = "default_true")]
    enable_3dc: bool,
    #[serde(default = "default_true")]
    enable_walls: bool,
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
    stages: Vec<StageSpec>,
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
    name: String,
    kind: String, // minimize | nvt | npt | evaporation | annealing
    #[serde(default)]
    ref_gro: Option<String>,
    #[serde(default)]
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
    #[serde(default = "default_true")]
    semiisotropic: bool,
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

fn default_device() -> String { "cuda".into() }
fn default_true() -> bool { true }
fn default_cutoff() -> f64 { 1.2 }
fn default_dispcorr() -> String { "none".into() }
fn default_grid() -> [usize; 3] { [32, 32, 64] }
fn default_zfac() -> f64 { 3.0 }
fn default_wall_density() -> f64 { 10.0 }
fn default_wall_linpot() -> f64 { 0.2 }
fn default_nstlist() -> usize { 10 }
fn default_nstcouple() -> usize { 10 }
fn default_dt() -> f64 { 0.002 }
fn default_stride() -> u64 { 10 }
fn default_tau_t() -> f64 { 0.5 }
fn default_tau_p() -> f64 { 2.0 }
fn default_evap_every() -> u64 { 10 }
fn default_min_step() -> f64 { 0.001 }

fn copy_itps(src_top: &Path, dst_dir: &Path) -> Result<(), String> {
    if let Some(parent) = src_top.parent() {
        for entry in fs::read_dir(parent).map_err(|e| e.to_string())? {
            let p = entry.map_err(|e| e.to_string())?.path();
            if p.extension().and_then(|s| s.to_str()) == Some("itp")
                && let Some(fname) = p.file_name()
            {
                let dst = dst_dir.join(fname);
                if !dst.exists() {
                    fs::copy(&p, &dst).map_err(|e| format!("copy {}: {e}", p.display()))?;
                }
            }
        }
    }
    Ok(())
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

pub fn run(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("usage: dynamol workflow <plan.json> [--resume]".into());
    }
    let plan_path = PathBuf::from(&args[0]);
    let resume_mode = args.iter().skip(1).any(|a| a == "--resume");

    let raw = fs::read_to_string(&plan_path)
        .map_err(|e| format!("read {}: {e}", plan_path.display()))?;
    let plan: WorkflowPlan =
        serde_json::from_str(&raw).map_err(|e| format!("parse {}: {e}", plan_path.display()))?;

    let work_dir = PathBuf::from(&plan.work_dir);
    fs::create_dir_all(&work_dir).map_err(|e| format!("create {}: {e}", work_dir.display()))?;

    let init_gro = PathBuf::from(&plan.gro);
    let init_top = PathBuf::from(&plan.top);
    copy_itps(&init_top, &work_dir)?;

    let exe = std::env::current_exe().map_err(|e| format!("current_exe: {e}"))?;
    let mut cur_gro = init_gro;
    let mut cur_top = init_top;
    let mut active_plan_ref_gro = plan.ref_gro.clone();
    let mut cur_cpt: Option<PathBuf> = None;
    let mut reports: Vec<StageReport> = Vec::new();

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

        if resume_mode && done_path.exists() && cpt_out.exists() && gro_out.exists() && top_out.exists() {
            let prev_raw = fs::read_to_string(&done_path).map_err(|e| e.to_string())?;
            let mut rep: StageReport =
                serde_json::from_str(&prev_raw).map_err(|e| format!("parse {tag}.done.json: {e}"))?;
            rep.skipped_resumed = true;
            cur_gro = gro_out;
            cur_top = top_out;
            if rep.evaporation_events > 0 {
                active_plan_ref_gro = None;
                cur_cpt = None;
            } else {
                cur_cpt = Some(cpt_out);
            }
            reports.push(rep);
            continue;
        }

        let has_mdp = st.mdp.as_deref().or(plan.mdp.as_deref()).is_some();
        let st_steps_val = st.steps.unwrap_or(0);
        // Expand annealing segments into sequential sub-runs sharing the stage prefix
        let sub_runs: Vec<(Option<f64>, Option<f64>, Option<u64>)> =
            if st.kind == "annealing" && !st.segments.is_empty() {
                st.segments
                    .iter()
                    .map(|seg| (Some(seg.temp_start_k), Some(seg.temp_end_k), Some(seg.steps)))
                    .collect()
            } else {
                vec![(
                    st.temp_k,
                    st.temp_end_k,
                    if st.steps.is_some() || !has_mdp {
                        Some(st_steps_val)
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
                plan.device.clone(),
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
            if let Some(mdp_path) = st.mdp.as_deref().or(plan.mdp.as_deref()) {
                cmd.push("--mdp".into());
                cmd.push(mdp_path.to_string());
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
            if let Some(strd) = st.stride.or_else(|| (!has_mdp).then(default_stride)) {
                cmd.push("--stride".into());
                cmd.push(strd.to_string());
            }
            if plan.device == "cuda" {
                cmd.push(if plan.fast { "--fast".into() } else { "--deterministic".into() });
            }
            if plan.traj_compressed {
                cmd.push("--traj-compressed".into());
            }
            if plan.enable_3dc {
                cmd.push("--3dc".into());
            }
            if plan.enable_walls {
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
            if let Some(rg) = st.ref_gro.as_ref().or(active_plan_ref_gro.as_ref()) {
                cmd.push("--ref-gro".into());
                cmd.push(rg.clone());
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
                if let Some(pb) = st.pressure_bar {
                    cmd.push("--pressure".into());
                    cmd.push(pb.to_string());
                    cmd.push("--tau-p".into());
                    cmd.push(st.tau_p_ps.to_string());
                    if st.anisotropic {
                        cmd.push("--anisotropic".into());
                    } else if st.semiisotropic_z {
                        cmd.push("--semiisotropic-z".into());
                    } else if st.semiisotropic {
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
                if st.kind != "minimize" && !tarr.is_empty() && !is_last_seg {
                    let seg_sidecar = PathBuf::from(format!("{}.thermo.json", seg_traj_out.display()));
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
            .unwrap_or_else(|| last_val["initial_energies_kj_mol"]["total_potential"].as_f64().unwrap_or(0.0));
        let final_temp = last_rec.and_then(|r| r["temperature_k"].as_f64()).unwrap_or(0.0);
        let ms_per_step = if total_steps > 0 {
            total_wall_ms / (total_steps as f64)
        } else {
            0.0
        };
        let ns_per_day = if let Some(nsd) = last_val["ns_per_day"].as_f64() {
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

        // Update active GRO/TOP for subsequent stages (essential after M4 evaporation changes N!)
        cur_gro = gro_out;
        cur_top = top_out;
        if total_evap > 0 {
            // Atom count changed: downstream stage starts seamlessly from updated GRO/TOP with velocities!
            active_plan_ref_gro = None;
            cur_cpt = None;
        }
        reports.push(rep);
    }

    let summary_json = json!({
        "workflow": plan.name,
        "work_dir": work_dir.display().to_string(),
        "device": plan.device,
        "fast_mode": plan.fast,
        "resumed": resume_mode,
        "stages": reports,
    });
    let report_json_path = work_dir.join("workflow_report.json");
    let summary_str = serde_json::to_string_pretty(&summary_json).map_err(|e| e.to_string())?;
    fs::write(&report_json_path, &summary_str)
        .map_err(|e| e.to_string())?;

    let mut md = format!(
        "# DynaMol Workflow Report: {}\n\n- **Device**: `{}` (`fast={}`)\n- **Work Dir**: `{}`\n\n| # | Stage | Kind | Resumed | Atoms | Steps | U_pot (kJ/mol) | T (K) | ns/day | VRAM (MiB) | Evap |\n|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|\n",
        plan.name, plan.device, plan.fast, work_dir.display()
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
