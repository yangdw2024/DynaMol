//! Trajectory energy, force, and virial recomputation (`dynamol rerun`).

use crate::run::{
    CommonSimParams, ConstraintMode, TopologyBuildOptions, apply_mdp_to_params,
    build_full_topology_with_options,
};
#[cfg(feature = "cuda")]
use crate::run::build_resident_gpu_engine;
use dynamol_core::Modifier;
#[cfg(feature = "cuda")]
use dynamol_cpu::engine::dispersion_correction;
use dynamol_cpu::engine::{DispCorr, EnergyBreakdown, EvalResult, RunConfig, evaluate_full};
#[cfg(feature = "cuda")]
use dynamol_cpu::ensemble::KJ_MOL_NM3_TO_BAR;
use dynamol_cpu::film::ZWallConfig;
use dynamol_cpu::spme::SpmeParams;
use dynamol_io::traj::read_trajectory_strided;
use serde_json::json;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;

const USAGE: &str = "usage: dynamol rerun <traj.xtc|dmtj> --gro <ref.gro> --top <new.top> [OPTIONS]
Options:
  --mdp <file.mdp>             Import GROMACS .mdp cutoff/modifier/SPME/DispCorr/constraints settings
  --ref-gro <posres.gro>       Reference coordinates for [ position_restraints ]
  --device <cpu|cuda>          Execution backend (default: cpu)
  --fast | --deterministic     CUDA precision mode (default: deterministic f64)
  --cutoff <nm>                Short-range cutoff (default: 1.2)
  --lj-modifier <plain|shift|force-switch>
  --lj-rswitch <nm>
  --dispcorr <none|enerpres>
  --spme-grid Nx,Ny,Nz
  --ewald-rtol <val>
  --no-spme | --no-coul-shift | --3dc | --ewald-zfac <val>
  --z-walls | --wall-density <val> | --wall-r-linpot <val> | --wall-type <name>
  --lincs | --constraints <none|h-bonds|all-bonds>
  --frame-stride <N>           Evaluate every Nth trajectory frame (default: 1)
  --max-frames <N>             Stop after evaluating N frames
  --thermo [<out.thermo.json>] Write .thermo.json compatible with `dynamol analyze --thermo`
  --print-forces               Include per-atom forces per frame in JSON output
  --csv-dir <dir>              Write `rerun_energies.csv` (energies + virials per frame)";

fn energy_json(e: &EnergyBreakdown) -> serde_json::Value {
    json!({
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
        "coul_short_range": e.coul_direct + e.coul_self + e.coul_excl,
        "slab_3dc": e.slab_3dc,
        "z_walls": e.z_walls,
        "posres": e.posres,
        "umbrella": e.umbrella,
        "total_potential": e.total_potential(),
    })
}

pub fn run(args: &[String]) -> Result<(), String> {
    if args.is_empty()
        || args
            .first()
            .is_some_and(|s| matches!(s.as_str(), "-h" | "--help" | "help"))
    {
        println!("{USAGE}");
        return Ok(());
    }

    let mut traj_path: Option<PathBuf> = None;
    let mut gro: Option<PathBuf> = None;
    let mut ref_gro: Option<PathBuf> = None;
    let mut top: Option<PathBuf> = None;
    let mut mdp_path: Option<PathBuf> = None;
    let mut device = String::from("cpu");
    let mut gpu_fast = false;
    let mut frame_stride = 1usize;
    let mut max_frames: Option<usize> = None;
    let mut print_forces = false;
    let mut thermo_out: Option<PathBuf> = None;
    let mut include_thermo = false;
    let mut csv_dir: Option<PathBuf> = None;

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
        if !flag.starts_with('-') && traj_path.is_none() {
            traj_path = Some(PathBuf::from(flag));
            i += 1;
            continue;
        }
        match flag {
            "--mdp" => { i += 2; }
            "--traj" => { traj_path = Some(PathBuf::from(next(i)?)); i += 2; }
            "--gro" => { gro = Some(PathBuf::from(next(i)?)); i += 2; }
            "--ref-gro" => { ref_gro = Some(PathBuf::from(next(i)?)); i += 2; }
            "--top" => { top = Some(PathBuf::from(next(i)?)); i += 2; }
            "--device" => { device = next(i)?.to_ascii_lowercase(); i += 2; }
            "--fast" => { gpu_fast = true; i += 1; }
            "--deterministic" => { gpu_fast = false; i += 1; }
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
                p.lj_rswitch = Some(next(i)?.parse().map_err(|_| "bad --lj-rswitch")?);
                i += 2;
            }
            "--dispcorr" => {
                p.disp_corr = match next(i)?.to_ascii_lowercase().as_str() {
                    "no" | "none" => DispCorr::None,
                    "enerpres" => DispCorr::EnerPres,
                    other => return Err(format!("unknown --dispcorr {other}")),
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
                    other => return Err(format!("unknown --constraints {other}")),
                };
                i += 2;
            }
            "--frame-stride" => {
                frame_stride = next(i)?.parse::<usize>().map_err(|_| "bad --frame-stride")?.max(1);
                i += 2;
            }
            "--max-frames" => {
                max_frames = Some(next(i)?.parse().map_err(|_| "bad --max-frames")?);
                i += 2;
            }
            "--print-forces" => { print_forces = true; i += 1; }
            "--thermo" => {
                include_thermo = true;
                if let Some(nxt) = args.get(i + 1)
                    && !nxt.starts_with('-')
                    && nxt.to_ascii_lowercase().ends_with(".json")
                {
                    thermo_out = Some(PathBuf::from(nxt));
                    i += 2;
                } else {
                    i += 1;
                }
            }
            "--csv-dir" => { csv_dir = Some(PathBuf::from(next(i)?)); i += 2; }
            other => return Err(format!("unknown flag {other}\n{USAGE}")),
        }
    }

    if p.use_force_switch {
        p.lj_mod = Modifier::ForceSwitch {
            start: p.lj_rswitch.unwrap_or(p.cutoff * 0.8),
        };
    }

    let traj_path = traj_path.ok_or("missing <traj.xtc|dmtj>")?;
    let gro_path = gro.ok_or("missing --gro <ref.gro>")?;
    let top_path = top.ok_or("missing --top <new.top>")?;

    let frames = read_trajectory_strided(&traj_path, frame_stride, max_frames)?;
    if frames.is_empty() {
        return Err("trajectory contains zero frames".into());
    }

    let mut top_opts = dynamol_io::top::TopReadOptions {
        include_dirs: p.include_dirs.clone(),
        ..Default::default()
    };
    for d in &p.top_defines {
        top_opts.defines.insert(d.clone(), "1".into());
    }
    let model = dynamol_io::load_with_options(&gro_path, &top_path, &top_opts)?;
    if !p.spme_grid_explicit
        && let Some(fs) = p.fourier_spacing_nm
        && fs > 0.0
    {
        let diag = frames[0].cell.diagonal;
        let z_ext = diag[2] * p.ewald_zfac;
        let to_grid = |len: f64| -> usize {
            let n = (len / fs).ceil() as usize;
            let even = if n.is_multiple_of(2) { n } else { n + 1 };
            even.max(8)
        };
        p.spme_grid = [to_grid(diag[0]), to_grid(diag[1]), to_grid(z_ext)];
    }

    let gro_positions: Vec<[f64; 3]> = model.gro.atoms.iter().map(|a| a.position).collect();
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
        gro_positions
    };

    let topo = build_full_topology_with_options(
        &model,
        p.wall_type.as_deref(),
        &ref_positions,
        TopologyBuildOptions {
            constraint_mode: p.constraint_mode,
            hmr_factor: p.hmr_factor,
        },
    )?;

    let cfg = RunConfig {
        dt_ps: p.dt_ps,
        steps: 0,
        stride: 1,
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
        spme_zero_net_force: false,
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
        use_lincs: p.constraint_mode != ConstraintMode::None,
        lincs_order: p.lincs_order,
        lincs_iter: p.lincs_iter,
        temp_ref_k: None,
        temp_end_k: None,
        tau_t_ps: p.tau_t_ps,
        pressure_bar: None,
        barostat_mode: p.baro_mode,
        barostat_scale_vel: false,
        tau_p_ps: p.tau_p_ps,
        compressibility_bar_inv: p.compressibility,
        rng_seed: p.rng_seed,
    };

    let n_expected = model.gro.atoms.len();
    for (idx, fr) in frames.iter().enumerate() {
        if fr.positions.len() != n_expected {
            return Err(format!(
                "frame {idx} (step={}) atom count ({}) mismatches topology ({n_expected})",
                fr.step,
                fr.positions.len()
            ));
        }
    }

    let mut evals: Vec<EvalResult> = Vec::with_capacity(frames.len());
    match device.as_str() {
        "cpu" => {
            for fr in &frames {
                evals.push(evaluate_full(fr.cell, &fr.positions, &topo, &cfg)?);
            }
        }
        "cuda" => {
            #[cfg(feature = "cuda")]
            {
                let v0 = vec![[0.0; 3]; n_expected];
                let avg_c6 = if cfg.disp_corr == DispCorr::EnerPres {
                    topo.avg_c6()
                } else {
                    0.0
                };
                let mut eng = build_resident_gpu_engine(
                    frames[0].cell.reduced()?,
                    &frames[0].positions,
                    &v0,
                    &topo,
                    &cfg,
                    gpu_fast,
                    1,
                )?;
                for (idx, fr) in frames.iter().enumerate() {
                    if idx > 0 && eng.set_frame(&fr.positions, fr.cell).is_err() {
                        eng = build_resident_gpu_engine(
                            fr.cell.reduced()?,
                            &fr.positions,
                            &v0,
                            &topo,
                            &cfg,
                            gpu_fast,
                            1,
                        )?;
                    }
                    let (e_res, _vram) = eng.eval_and_step(false, cfg.dt_ps, 1.0, 1.0, 1.0)?;
                    let vol = fr.cell.diagonal[0] * fr.cell.diagonal[1] * fr.cell.diagonal[2];
                    let (u_dc, vir_dc) = dispersion_correction(
                        n_expected,
                        vol,
                        avg_c6,
                        cfg.lj_cutoff_nm,
                        cfg.lj_modifier,
                        cfg.disp_corr,
                    );
                    let mut vir = e_res.virial;
                    vir[0][0] += vir_dc;
                    vir[1][1] += vir_dc;
                    vir[2][2] += vir_dc;
                    let forces = if print_forces {
                        eng.get_forces()?
                    } else {
                        Vec::new()
                    };
                    evals.push(EvalResult {
                        energies: EnergyBreakdown {
                            bond: e_res.bond,
                            angle: e_res.angle,
                            proper_dih: e_res.dihedral,
                            improper_dih: 0.0,
                            lj_sr: e_res.lj_sr,
                            lj_14: e_res.lj_14,
                            disp_corr: u_dc,
                            coul_direct: e_res.coul_sr,
                            coul_recip: e_res.coul_recip,
                            coul_self: e_res.coul_self,
                            coul_excl: e_res.coul_excl_14,
                            coul_14: 0.0,
                            slab_3dc: e_res.slab_3dc,
                            z_walls: e_res.z_walls,
                            posres: e_res.posres,
                            umbrella: e_res.umbrella,
                            metad: e_res.metad,
                            external: 0.0,
                            dhdl_vdw: e_res.dhdl_vdw,
                            dhdl_coul: e_res.dhdl_coul,
                        },
                        forces,
                        virial: vir,
                    });
                }
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = gpu_fast;
                return Err(
                    "CUDA rerun requires building dynamol-cli with --features cuda".into(),
                );
            }
        }
        other => return Err(format!("unknown --device {other} (expected cpu or cuda)")),
    }

    let mut frame_json = Vec::with_capacity(frames.len());
    let mut thermo_records = Vec::with_capacity(frames.len());
    for (idx, (fr, ev)) in frames.iter().zip(&evals).enumerate() {
        let vol = fr.cell.diagonal[0] * fr.cell.diagonal[1] * fr.cell.diagonal[2];
        #[cfg(feature = "cuda")]
        let p_scale = if vol > 0.0 {
            (-2.0 / vol) * KJ_MOL_NM3_TO_BAR
        } else {
            0.0
        };
        #[cfg(not(feature = "cuda"))]
        let p_scale = if vol > 0.0 {
            (-2.0 / vol) * dynamol_cpu::ensemble::KJ_MOL_NM3_TO_BAR
        } else {
            0.0
        };
        let p_diag = [
            p_scale * ev.virial[0][0],
            p_scale * ev.virial[1][1],
            p_scale * ev.virial[2][2],
        ];
        let p_iso = (p_diag[0] + p_diag[1] + p_diag[2]) / 3.0;
        let pot = ev.energies.total_potential();
        if include_thermo {
            thermo_records.push(json!({
                "step": fr.step,
                "time_ps": fr.time_ps,
                "potential_kj": pot,
                "kinetic_kj": 0.0,
                "total_kj": pot,
                "temperature_k": 0.0,
                "pressure_bar": p_iso,
                "pressure_diag_bar": p_diag,
                "box_diag": fr.cell.diagonal,
            }));
        }
        let mut rec = json!({
            "frame": idx,
            "step": fr.step,
            "time_ps": fr.time_ps,
            "topology_version": fr.topology_version,
            "box_diag_nm": fr.cell.diagonal,
            "box_tilt_nm": fr.cell.tilt,
            "energies_kj_mol": energy_json(&ev.energies),
            "virial_kj_mol": ev.virial,
        });
        if include_thermo {
            rec["pressure_virial_bar"] = json!(p_iso);
            rec["pressure_virial_diag_bar"] = json!(p_diag);
        }
        if print_forces {
            rec["forces_kj_mol_nm"] = json!(ev.forces);
        }
        frame_json.push(rec);
    }

    if let Some(ref tp) = thermo_out {
        if let Some(parent) = tp.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
        }
        let payload = serde_json::to_string_pretty(&json!({
            "source": "dynamol rerun",
            "trajectory_file": traj_path.display().to_string(),
            "trajectory": thermo_records,
        }))
        .map_err(|e| e.to_string())?;
        fs::write(tp, payload).map_err(|e| format!("write {}: {e}", tp.display()))?;
    }

    if let Some(ref cdir) = csv_dir {
        fs::create_dir_all(cdir).map_err(|e| format!("create {}: {e}", cdir.display()))?;
        let mut w = BufWriter::new(
            File::create(cdir.join("rerun_energies.csv")).map_err(|e| e.to_string())?,
        );
        writeln!(
            w,
            "frame,step,time_ps,topology_version,bond,angle,proper_dih,improper_dih,lj_sr,lj_14,disp_corr,coul_direct,coul_recip,coul_self,coul_excl,coul_14,coul_short_range,slab_3dc,z_walls,posres,total_potential,vir_xx,vir_yy,vir_zz,vir_xy,vir_xz,vir_yz"
        )
        .map_err(|e| e.to_string())?;
        for (idx, (fr, ev)) in frames.iter().zip(&evals).enumerate() {
            let e = &ev.energies;
            let v = &ev.virial;
            writeln!(
                w,
                "{idx},{},{:.6},{},{:.8},{:.8},{:.8},{:.8},{:.8},{:.8},{:.8},{:.8},{:.8},{:.8},{:.8},{:.8},{:.8},{:.8},{:.8},{:.8},{:.8},{:.8},{:.8},{:.8},{:.8},{:.8},{:.8}",
                fr.step,
                fr.time_ps,
                fr.topology_version,
                e.bond,
                e.angle,
                e.proper_dih,
                e.improper_dih,
                e.lj_sr,
                e.lj_14,
                e.disp_corr,
                e.coul_direct,
                e.coul_recip,
                e.coul_self,
                e.coul_excl,
                e.coul_14,
                e.coul_direct + e.coul_self + e.coul_excl,
                e.slab_3dc,
                e.z_walls,
                e.posres,
                e.total_potential(),
                v[0][0],
                v[1][1],
                v[2][2],
                v[0][1],
                v[0][2],
                v[1][2]
            )
            .map_err(|e| e.to_string())?;
        }
        w.flush().map_err(|e| e.to_string())?;
    }

    let n_f = evals.len() as f64;
    let mean_pot = evals
        .iter()
        .map(|ev| ev.energies.total_potential())
        .sum::<f64>()
        / n_f;
    let mut out = json!({
        "device": device,
        "gpu_mode": if device == "cuda" { if gpu_fast { "fast-mixed" } else { "deterministic-f64" } } else { "cpu-f64" },
        "frames_evaluated": frames.len(),
        "atoms": n_expected,
        "mean_total_potential_kj_mol": mean_pot,
        "thermo_out": thermo_out.as_ref().map(|p| p.display().to_string()),
        "csv_dir": csv_dir.as_ref().map(|p| p.display().to_string()),
        "frames": frame_json,
    });
    if include_thermo && thermo_out.is_none() {
        out["trajectory"] = json!(thermo_records);
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&out).map_err(|e| e.to_string())?
    );
    Ok(())
}
