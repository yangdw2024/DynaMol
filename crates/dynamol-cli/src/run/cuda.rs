#![allow(clippy::too_many_arguments)]
use super::*;

#[cfg(feature = "cuda")]
fn remove_com_velocity(velocities: &mut [dynamol_core::Vec3], masses: &[f64], com_mode: u8) {
    if com_mode == 0 || velocities.is_empty() {
        return;
    }
    let mut px = 0.0f64;
    let mut py = 0.0f64;
    let mut pz = 0.0f64;
    let mut m_tot = 0.0f64;
    for (v, &m) in velocities.iter().zip(masses) {
        px += m * v[0];
        py += m * v[1];
        pz += m * v[2];
        m_tot += m;
    }
    if m_tot <= 0.0 {
        return;
    }
    let vcx = px / m_tot;
    let vcy = py / m_tot;
    let vcz = if com_mode == 1 { pz / m_tot } else { 0.0 };
    for (v, &m) in velocities.iter_mut().zip(masses) {
        if m > 0.0 {
            v[0] -= vcx;
            v[1] -= vcy;
            v[2] -= vcz;
        }
    }
}

pub(super) fn write_final_gro(
    path: &Path,
    model: &dynamol_io::Model,
    dyn_state: Option<&DynamicSystemState>,
    positions: &[[f64; 3]],
    velocities: &[[f64; 3]],
    cell: dynamol_core::Cell,
) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    writeln!(w, "DynaMol stage output").map_err(|e| e.to_string())?;
    writeln!(w, "{:5}", positions.len()).map_err(|e| e.to_string())?;
    if let Some(ds) = dyn_state {
        for (i, (&sid, (p, v))) in ds
            .compact_to_stable
            .iter()
            .zip(positions.iter().zip(velocities.iter()))
            .enumerate()
        {
            let orig = &model.gro.atoms[sid as usize];
            let r5: String = orig.residue_name.chars().take(5).collect();
            let a5: String = orig.atom_name.chars().take(5).collect();
            writeln!(
                w,
                "{:5}{:<5}{:>5}{:5}{:8.3}{:8.3}{:8.3}{:8.4}{:8.4}{:8.4}",
                orig.residue_number % 100_000,
                r5,
                a5,
                (i + 1) % 100_000,
                p[0],
                p[1],
                p[2],
                v[0],
                v[1],
                v[2]
            )
            .map_err(|e| e.to_string())?;
        }
    } else {
        for (i, (orig, (p, v))) in model
            .gro
            .atoms
            .iter()
            .zip(positions.iter().zip(velocities.iter()))
            .enumerate()
        {
            let r5: String = orig.residue_name.chars().take(5).collect();
            let a5: String = orig.atom_name.chars().take(5).collect();
            writeln!(
                w,
                "{:5}{:<5}{:>5}{:5}{:8.3}{:8.3}{:8.3}{:8.4}{:8.4}{:8.4}",
                orig.residue_number % 100_000,
                r5,
                a5,
                (i + 1) % 100_000,
                p[0],
                p[1],
                p[2],
                v[0],
                v[1],
                v[2]
            )
            .map_err(|e| e.to_string())?;
        }
    }
    let d = cell.diagonal;
    let t = cell.tilt;
    if t.iter().all(|&x| x == 0.0) {
        writeln!(w, "{:10.5}{:10.5}{:10.5}", d[0], d[1], d[2]).map_err(|e| e.to_string())?;
    } else {
        writeln!(
            w,
            "{:10.5}{:10.5}{:10.5}{:10.5}{:10.5}{:10.5}{:10.5}{:10.5}{:10.5}",
            d[0], d[1], d[2], 0.0, 0.0, t[0], 0.0, t[1], t[2]
        )
        .map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())
}

fn relative_include_path(from_dir: &Path, to_file: &Path) -> Option<String> {
    let from_abs = fs::canonicalize(from_dir)
        .ok()
        .or_else(|| std::env::current_dir().ok().map(|c| c.join(from_dir)))?;
    let to_abs = fs::canonicalize(to_file).ok()?;
    let from_comps: Vec<_> = from_abs.components().collect();
    let to_comps: Vec<_> = to_abs.components().collect();
    let mut common = 0usize;
    while common < from_comps.len()
        && common < to_comps.len()
        && from_comps[common] == to_comps[common]
    {
        common += 1;
    }
    if common == 0 {
        return None;
    }
    let mut rel = PathBuf::new();
    for c in &from_comps[common..] {
        if matches!(c, std::path::Component::Normal(_)) {
            rel.push("..");
        }
    }
    for c in &to_comps[common..] {
        rel.push(c.as_os_str());
    }
    Some(rel.to_string_lossy().replace('\\', "/"))
}

fn rewrite_include_line(line: &str, orig_dir: &Path, out_dir: &Path) -> String {
    let trimmed = line.trim_start();
    if !trimmed.starts_with("#include") {
        return line.to_string();
    }
    let lead_len = line.len() - trimmed.len();
    let after_kw = &trimmed["#include".len()..];
    let after_ws = after_kw.trim_start();
    let Some(rest) = after_ws.strip_prefix('"') else {
        return line.to_string();
    };
    let Some(end_q) = rest.find('"') else {
        return line.to_string();
    };
    let inc_raw = &rest[..end_q];
    let inc_path = Path::new(inc_raw);
    if inc_path.is_absolute() || inc_raw.contains(':') {
        return line.to_string();
    }
    if out_dir.join(inc_path).exists() {
        return line.to_string();
    }
    let src_inc = orig_dir.join(inc_path);
    if !src_inc.is_file() {
        return line.to_string();
    }
    let Some(rewritten) = relative_include_path(out_dir, &src_inc) else {
        return line.to_string();
    };
    let ws_before_quote = &after_kw[..after_kw.len() - after_ws.len()];
    format!(
        "{}#include{}\"{}\"{}",
        &line[..lead_len],
        ws_before_quote,
        rewritten,
        &rest[end_q + 1..]
    )
}

pub(crate) fn copy_top_with_rewritten_includes(
    src_top: &Path,
    dst_top: &Path,
) -> Result<(), String> {
    let bytes = fs::read(src_top).map_err(|e| format!("read {}: {e}", src_top.display()))?;
    let raw = String::from_utf8_lossy(&bytes);
    let orig_dir = src_top
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let out_dir = dst_top
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let mut out = String::with_capacity(raw.len());
    for line in raw.lines() {
        out.push_str(&rewrite_include_line(line, orig_dir, out_dir));
        out.push('\n');
    }
    fs::write(dst_top, out).map_err(|e| format!("write {}: {e}", dst_top.display()))
}

pub(super) fn write_updated_top(
    orig_top: &Path,
    out_top: &Path,
    model: &dynamol_io::Model,
    seg_counts: &[usize],
) -> Result<(), String> {
    let bytes = fs::read(orig_top).map_err(|e| format!("read {}: {e}", orig_top.display()))?;
    let raw = String::from_utf8_lossy(&bytes);
    let orig_dir = orig_top
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let out_dir = out_top
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let mut out = String::new();
    for line in raw.lines() {
        if line.trim().to_ascii_lowercase().starts_with("[ molecules ]") {
            break;
        }
        out.push_str(&rewrite_include_line(line, orig_dir, out_dir));
        out.push('\n');
    }
    out.push_str("[ molecules ]\n");
    for (idx, block) in model.top.blocks.iter().enumerate() {
        let cnt = seg_counts.get(idx).copied().unwrap_or(block.count);
        if cnt > 0 {
            out.push_str(&format!("{} {cnt}\n", block.name));
        }
    }
    fs::write(out_top, out).map_err(|e| format!("write {}: {e}", out_top.display()))
}

#[cfg(feature = "cuda")]
pub(super) fn sync_gpu_evap_watch(
    eng: &mut ResidentGpuEngine,
    dyn_state: &DynamicSystemState,
    evap_cfg: &EvaporationConfig,
) -> Result<(), String> {
    let mut ranges = Vec::new();
    let mut cursor = 0i32;
    for m in &dyn_state.active_molecules {
        let len = m.stable_atom_ids.len() as i32;
        if evap_cfg.evaporable_templates.contains(&m.template_name) {
            ranges.push((cursor, cursor + len));
        }
        cursor += len;
    }
    eng.set_evap_watch(&ranges, evap_cfg.z_absorb_nm)
}

#[cfg(feature = "cuda")]
pub(super) struct AsyncTrajMsg {
    topology_version: u64,
    step: u64,
    time_ps: f64,
    cell: dynamol_core::Cell,
    positions: Vec<dynamol_core::Vec3>,
}

#[cfg(feature = "cuda")]
pub(super) struct AsyncTrajWriter {
    tx: Option<std::sync::mpsc::SyncSender<AsyncTrajMsg>>,
    rx_free: std::sync::mpsc::Receiver<Vec<dynamol_core::Vec3>>,
    handle: Option<std::thread::JoinHandle<Result<(), String>>>,
}

#[cfg(feature = "cuda")]
impl AsyncTrajWriter {
    fn spawn(path: &Path, compressed: bool) -> Result<Self, String> {
        let base_path = path.to_path_buf();
        let is_xtc = base_path
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("xtc"));
        let mut init_xtc = if is_xtc {
            Some(XtcWriter::create(&base_path)?)
        } else {
            None
        };
        let mut init_dmtj = if !is_xtc {
            Some(if compressed {
                TrajWriter::create_compressed(&base_path)?
            } else {
                TrajWriter::create(&base_path)?
            })
        } else {
            None
        };
        let (tx, rx) = std::sync::mpsc::sync_channel::<AsyncTrajMsg>(3);
        let (tx_free, rx_free) = std::sync::mpsc::sync_channel::<Vec<dynamol_core::Vec3>>(4);
        let handle = std::thread::Builder::new()
            .name("dynamol-traj-io".into())
            .spawn(move || -> Result<(), String> {
                let mut cur_xtc_ver: Option<u64> = None;
                let mut split_mode = false;
                while let Ok(msg) = rx.recv() {
                    let frame = TrajFrame {
                        topology_version: msg.topology_version,
                        step: msg.step,
                        time_ps: msg.time_ps,
                        cell: msg.cell,
                        positions: msg.positions,
                    };
                    if is_xtc {
                        if let Some(prev_ver) = cur_xtc_ver
                            && prev_ver != frame.topology_version
                        {
                            if let Some(mut old_w) = init_xtc.take() {
                                old_w.flush()?;
                            }
                            let stem = base_path
                                .file_stem()
                                .and_then(|s| s.to_str())
                                .unwrap_or("traj");
                            if !split_mode {
                                split_mode = true;
                                let renamed = base_path.with_file_name(format!("{stem}_v{prev_ver}.xtc"));
                                fs::rename(&base_path, &renamed).map_err(|e| {
                                    format!("rename {} -> {}: {e}", base_path.display(), renamed.display())
                                })?;
                            }
                            let new_path = base_path.with_file_name(format!("{stem}_v{}.xtc", frame.topology_version));
                            init_xtc = Some(XtcWriter::create(&new_path)?);
                        }
                        cur_xtc_ver = Some(frame.topology_version);
                        if let Some(ref mut xw) = init_xtc {
                            xw.write_frame(&frame)?;
                        }
                    } else if let Some(ref mut tw) = init_dmtj {
                        tw.write_frame(&frame)?;
                    }
                    let _ = tx_free.try_send(frame.positions);
                }
                if let Some(ref mut xw) = init_xtc {
                    xw.flush()?;
                }
                if let Some(ref mut tw) = init_dmtj {
                    tw.flush()?;
                }
                Ok(())
            })
            .map_err(|e| format!("spawn trajectory writer thread: {e}"))?;
        Ok(Self {
            tx: Some(tx),
            rx_free,
            handle: Some(handle),
        })
    }

    fn acquire_buf(&self, n_atoms: usize) -> Vec<dynamol_core::Vec3> {
        let mut buf = self
            .rx_free
            .try_recv()
            .unwrap_or_else(|_| Vec::with_capacity(n_atoms));
        buf.resize(n_atoms, [0.0; 3]);
        buf
    }

    fn send_frame(
        &mut self,
        topology_version: u64,
        step: u64,
        time_ps: f64,
        cell: dynamol_core::Cell,
        positions: Vec<dynamol_core::Vec3>,
    ) -> Result<(), String> {
        let Some(ref tx) = self.tx else {
            return Err("async trajectory writer already closed".into());
        };
        if tx
            .send(AsyncTrajMsg {
                topology_version,
                step,
                time_ps,
                cell,
                positions,
            })
            .is_err()
        {
            if let Some(h) = self.handle.take() {
                match h.join() {
                    Ok(Err(e)) => return Err(e),
                    Ok(Ok(())) => return Err("trajectory writer thread exited unexpectedly".into()),
                    Err(_) => return Err("trajectory writer thread panicked".into()),
                }
            }
            return Err("trajectory writer channel closed".into());
        }
        Ok(())
    }

    fn finish(mut self) -> Result<(), String> {
        self.tx.take();
        if let Some(h) = self.handle.take() {
            return match h.join() {
                Ok(res) => res,
                Err(_) => Err("trajectory writer thread panicked".into()),
            };
        }
        Ok(())
    }
}

#[cfg(feature = "cuda")]
impl Drop for AsyncTrajWriter {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(super) fn run_md_cuda(
    mut cell: dynamol_core::Cell,
    mut positions: Vec<dynamol_core::Vec3>,
    mut velocities: Vec<dynamol_core::Vec3>,
    topo: &FullTopology,
    cfg: &RunConfig,
    resume_from: Option<&Checkpoint>,
    checkpoint_out: Option<&Path>,
    mut evaporation: Option<(&mut DynamicSystemState, &EvaporationConfig, u64)>,
    fast_mode: bool,
    nstlist: usize,
    nstcouple: usize,
    temp_end_k: Option<f64>,
    minimize_steps: u64,
    minimize_step_nm: f64,
    read_initial_forces: bool,
    traj_sink: Option<(&Path, bool)>,
    collect_frames: bool,
    mut telemetry_writer: Option<&mut crate::ecosystem::TelemetryJsonlWriter>,
) -> Result<(RunSummary, GpuRunStats), String> {
    let effective_fast = fast_mode && topo.alchemical.is_none();
    let fast_mode = effective_fast;
    let mut step_offset = 0u64;
    let mut time_ps = 0.0f64;
    let mut rng = RngState::from_seed(cfg.rng_seed);
    let mut bath_energy_kj = 0.0f64;

    if let Some(cpt) = resume_from {
        if cpt.positions.len() != positions.len() || cpt.velocities.len() != velocities.len() {
            return Err("checkpoint atom count mismatch".into());
        }
        cell = cpt.cell;
        positions = cpt.positions.clone();
        velocities = cpt.velocities.clone();
        rng = cpt.rng;
        step_offset = cpt.step;
        time_ps = cpt.time_ps;
        bath_energy_kj = cpt.bath_energy_kj;
    }

    let com_mode: u8 = if cfg.temp_ref_k.is_some()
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
    let com_dof = match com_mode {
        1 => 3usize,
        2 => 2usize,
        _ => 0usize,
    };
    let mut active_topo = topo.clone();
    if !active_topo.vsites.is_empty() && resume_from.is_none() {
        let vsite_init = VSiteSystem::new(active_topo.vsites.clone(), &active_topo.masses)?;
        vsite_init.construct_positions(cell, &mut positions)?;
    }
    let init_lincs = active_topo.active_constraints(cfg.use_lincs);
    if !init_lincs.is_empty() && resume_from.is_none() {
        let lincs_init = LincsSystem::new(
            init_lincs,
            &active_topo.masses,
            cfg.lincs_order,
            cfg.lincs_iter,
        )?;
        lincs_init.constrain_velocities(cell, &positions, &mut velocities)?;
    }
    if !active_topo.settles.is_empty() && resume_from.is_none() {
        let settle_init = SettleSystem::new(active_topo.settles.clone(), &active_topo.masses)?;
        settle_init.constrain_velocities(cell, &positions, &mut velocities)?;
    }
    if resume_from.is_none() {
        for (v, &m) in velocities.iter_mut().zip(&active_topo.masses) {
            if m <= 0.0 {
                *v = [0.0; 3];
            }
        }
        remove_com_velocity(&mut velocities, &active_topo.masses, com_mode);
    }
    let mut avg_c6 = if cfg.disp_corr == DispCorr::EnerPres {
        active_topo.avg_c6()
    } else {
        0.0
    };
    let mut eng = build_resident_gpu_engine(
        cell,
        &positions,
        &velocities,
        &active_topo,
        cfg,
        fast_mode,
        nstlist,
    )?;
    if let Some((ref dyn_state, evap_cfg, _)) = evaporation {
        sync_gpu_evap_watch(&mut eng, dyn_state, evap_cfg)?;
    }

    let mut peak_vram = 0u64;
    let mut nb_total_rebuilds = 0u64;
    let mut nb_disp_rebuilds = 0u64;
    let mut evap_probes = 0u64;
    let mut evap_d2h_skipped = 0u64;
    if minimize_steps > 0 {
        for _ in 0..minimize_steps {
            let (_em, vm) = eng.eval_and_step(false, cfg.dt_ps, 1.0, 1.0, 1.0)?;
            peak_vram = peak_vram.max(vm);
            if !active_topo.external_forces.is_empty() {
                for hook in &active_topo.external_forces {
                    let subset = hook.0.subset_atoms();
                    let mut sub_f = vec![[0.0; 3]; subset.len()];
                    let mut sub_v = [[0.0; 3]; 3];
                    let pme_pair = if hook.0.pme_enabled() {
                        Some(eng.gather_pme_potential(subset)?)
                    } else {
                        None
                    };
                    if let Some(rc_env) = hook.0.env_cutoff_nm() {
                        let (cur_cell, sub_pos, env_idx, env_pos, env_q) =
                            eng.gather_env_atoms(subset, rc_env)?;
                        let mut env_f = vec![[0.0; 3]; env_idx.len()];
                        let _ = if let Some((ref phi, ref ef)) = pme_pair {
                            hook.0.evaluate_with_env_pme(
                                cur_cell,
                                &sub_pos,
                                &env_idx,
                                &env_pos,
                                &env_q,
                                phi,
                                ef,
                                &mut sub_f,
                                &mut env_f,
                                &mut sub_v,
                            )?
                        } else {
                            hook.0.evaluate_with_env(
                                cur_cell,
                                &sub_pos,
                                &env_idx,
                                &env_pos,
                                &env_q,
                                &mut sub_f,
                                &mut env_f,
                                &mut sub_v,
                            )?
                        };
                        let mut all_idx = Vec::with_capacity(subset.len() + env_idx.len());
                        all_idx.extend_from_slice(subset);
                        all_idx.extend_from_slice(&env_idx);
                        let mut all_f = Vec::with_capacity(sub_f.len() + env_f.len());
                        all_f.extend_from_slice(&sub_f);
                        all_f.extend_from_slice(&env_f);
                        eng.add_subset_forces(&all_idx, &all_f, sub_v)?;
                    } else {
                        let (sub_cell, sub_pos) = eng.gather_subset_pos(subset)?;
                        let _ = if let Some((ref phi, ref ef)) = pme_pair {
                            hook.0.evaluate_with_env_pme(
                                sub_cell,
                                &sub_pos,
                                &[],
                                &[],
                                &[],
                                phi,
                                ef,
                                &mut sub_f,
                                &mut [],
                                &mut sub_v,
                            )?
                        } else {
                            hook.0.evaluate(sub_cell, &sub_pos, &mut sub_f, &mut sub_v)?
                        };
                        eng.add_subset_forces(subset, &sub_f, sub_v)?;
                    }
                    if hook.0.pme_enabled() {
                        let mut ml_q = vec![0.0f64; subset.len()];
                        if hook.0.pme_ml_charges(&mut ml_q) {
                            eng.apply_pme_ml_backreaction(subset, &ml_q)?;
                        }
                    }
                }
                if cfg.spme_zero_net_force {
                    eng.zero_net_force()?;
                }
            }
            eng.minimize_step(minimize_step_nm, minimize_step_nm)?;
        }
        let (p_m, v_m, c_m) = eng.get_state()?;
        positions = p_m;
        velocities = v_m;
        cell = c_m;
    }
    let (e0, vram0) = eng.eval_and_step(false, cfg.dt_ps, 1.0, 1.0, 1.0)?;
    peak_vram = peak_vram.max(vram0);

    let mut initial_forces = if read_initial_forces {
        eng.get_forces()?
    } else {
        Vec::new()
    };

    let vol0 = cell.diagonal[0] * cell.diagonal[1] * cell.diagonal[2];
    let (avg_c6_eff, d_avg_c6_dlam) = if let Some(ref alc) = active_topo.alchemical {
        active_topo.avg_c6_alchemical(alc)
    } else {
        (avg_c6, 0.0)
    };
    let (u_dc0, vir_dc0) = dispersion_correction(
        active_topo.masses.len(),
        vol0,
        avg_c6_eff,
        cfg.lj_cutoff_nm,
        cfg.lj_modifier,
        cfg.disp_corr,
    );
    let du_dc0_dhdl = if d_avg_c6_dlam != 0.0 {
        -dispersion_correction(
            active_topo.masses.len(),
            vol0,
            -d_avg_c6_dlam,
            cfg.lj_cutoff_nm,
            cfg.lj_modifier,
            cfg.disp_corr,
        )
        .0
    } else {
        0.0
    };
    let mut vir0 = e0.virial;
    vir0[0][0] += vir_dc0;
    vir0[1][1] += vir_dc0;
    vir0[2][2] += vir_dc0;
    let mut ext_e0 = 0.0f64;
    if !active_topo.external_forces.is_empty() {
        for hook in &active_topo.external_forces {
            let subset = hook.0.subset_atoms();
            let sub_pos: Vec<[f64; 3]> = subset.iter().map(|&idx| positions[idx]).collect();
            let mut sub_f = vec![[0.0; 3]; subset.len()];
            let mut sub_v = [[0.0; 3]; 3];
            let pme_pair = if hook.0.pme_enabled() {
                Some(eng.gather_pme_potential(subset)?)
            } else {
                None
            };
            if let Some(rc_env) = hook.0.env_cutoff_nm() {
                let (env_idx, env_pos, env_q) = select_env_atoms(
                    cell,
                    &positions,
                    subset,
                    &active_topo.charges,
                    rc_env,
                );
                let mut env_f = vec![[0.0; 3]; env_idx.len()];
                ext_e0 += if let Some((ref phi, ref ef)) = pme_pair {
                    hook.0.evaluate_with_env_pme(
                        cell,
                        &sub_pos,
                        &env_idx,
                        &env_pos,
                        &env_q,
                        phi,
                        ef,
                        &mut sub_f,
                        &mut env_f,
                        &mut sub_v,
                    )?
                } else {
                    hook.0.evaluate_with_env(
                        cell,
                        &sub_pos,
                        &env_idx,
                        &env_pos,
                        &env_q,
                        &mut sub_f,
                        &mut env_f,
                        &mut sub_v,
                    )?
                };
                if read_initial_forces {
                    for (&gidx, ef) in env_idx.iter().zip(&env_f) {
                        if let Some(dst) = initial_forces.get_mut(gidx) {
                            for a in 0..3 {
                                dst[a] += ef[a];
                            }
                        }
                    }
                }
            } else {
                ext_e0 += if let Some((ref phi, ref ef)) = pme_pair {
                    hook.0.evaluate_with_env_pme(
                        cell,
                        &sub_pos,
                        &[],
                        &[],
                        &[],
                        phi,
                        ef,
                        &mut sub_f,
                        &mut [],
                        &mut sub_v,
                    )?
                } else {
                    hook.0.evaluate(cell, &sub_pos, &mut sub_f, &mut sub_v)?
                };
            }
            for a in 0..3 {
                for b in 0..3 {
                    vir0[a][b] += sub_v[a][b];
                }
            }
            if read_initial_forces {
                for (&gidx, sf) in subset.iter().zip(&sub_f) {
                    if let Some(dst) = initial_forces.get_mut(gidx) {
                        for a in 0..3 {
                            dst[a] += sf[a];
                        }
                    }
                }
            }
            if hook.0.pme_enabled()
                && let Some(spme_params) = cfg.spme
            {
                let mut ml_q = vec![0.0f64; subset.len()];
                if hook.0.pme_ml_charges(&mut ml_q) {
                    let mut ewald_cell = cell;
                    ewald_cell.diagonal[2] *= cfg.ewald_zfac;
                    let (back_f, back_vir) = dynamol_cpu::spme::evaluate_spme_ml_backreaction(
                        ewald_cell,
                        &positions,
                        &active_topo.charges,
                        subset,
                        &ml_q,
                        spme_params,
                    )?;
                    if read_initial_forces {
                        for (dst, src) in initial_forces.iter_mut().zip(&back_f) {
                            for a in 0..3 {
                                dst[a] += src[a];
                            }
                        }
                    }
                    for a in 0..3 {
                        for b in 0..3 {
                            vir0[a][b] += back_vir[a][b];
                        }
                    }
                }
            }
        }
    }

    let initial_eval = EvalResult {
        energies: EnergyBreakdown {
            bond: e0.bond,
            angle: e0.angle,
            proper_dih: e0.dihedral,
            improper_dih: 0.0,
            lj_sr: e0.lj_sr,
            lj_14: e0.lj_14,
            disp_corr: u_dc0,
            coul_direct: e0.coul_sr,
            coul_recip: e0.coul_recip,
            coul_self: e0.coul_self,
            coul_excl: e0.coul_excl_14,
            coul_14: 0.0,
            slab_3dc: e0.slab_3dc,
            z_walls: e0.z_walls,
            posres: e0.posres,
            umbrella: e0.umbrella,
            metad: e0.metad,
            external: ext_e0,
            dhdl_vdw: e0.dhdl_vdw + du_dc0_dhdl,
            dhdl_coul: e0.dhdl_coul,
        },
        forces: initial_forces,
        virial: vir0,
    };

    let mut ke0_diag = [0.0f64; 3];
    for (v, &m) in velocities.iter().zip(&active_topo.masses) {
        ke0_diag[0] += 0.5 * m * v[0] * v[0];
        ke0_diag[1] += 0.5 * m * v[1] * v[1];
        ke0_diag[2] += 0.5 * m * v[2] * v[2];
    }
    let ke0: f64 = ke0_diag[0] + ke0_diag[1] + ke0_diag[2];
    let massive_atoms = active_topo.masses.iter().filter(|&&m| m > 0.0).count();
    let mut dof = (3 * massive_atoms)
        .saturating_sub(
            active_topo.active_constraints(cfg.use_lincs).len()
                + 3 * active_topo.settles.len()
                + com_dof,
        )
        .max(1);

    let mut trajectory = Vec::new();
    let mut sampled_frames = Vec::new();
    let mut evaporation_events = Vec::new();
    let mut cur_topo_version = evaporation
        .as_ref()
        .map_or(0, |(ds, _, _)| ds.topology_version);

    let push_record = |traj: &mut Vec<StepRecord>,
                       step: u64,
                       t_ps: f64,
                       pe: f64,
                       ke: f64,
                       ke_d: [f64; 3],
                       vir: [[f64; 3]; 3],
                       cur_dof: usize,
                       c: dynamol_core::Cell,
                       dhdl_v: f64,
                       dhdl_c: f64| {
        let temp_k = 2.0 * ke / (cur_dof as f64 * KB);
        let vol = c.diagonal[0] * c.diagonal[1] * c.diagonal[2];
        let p_xx = (2.0 / vol) * (ke_d[0] - vir[0][0]) * KJ_MOL_NM3_TO_BAR;
        let p_yy = (2.0 / vol) * (ke_d[1] - vir[1][1]) * KJ_MOL_NM3_TO_BAR;
        let p_zz = (2.0 / vol) * (ke_d[2] - vir[2][2]) * KJ_MOL_NM3_TO_BAR;
        let p_bar = (p_xx + p_yy + p_zz) / 3.0;
        traj.push(StepRecord {
            step,
            time_ps: t_ps,
            potential_kj: pe,
            kinetic_kj: ke,
            total_kj: pe + ke,
            temperature_k: temp_k,
            pressure_bar: p_bar,
            pressure_diag_bar: [p_xx, p_yy, p_zz],
            box_diag: c.diagonal,
            dhdl_vdw: dhdl_v,
            dhdl_coul: dhdl_c,
        });
    };

    let mut active_total_mass_amu: f64 = active_topo
        .masses
        .iter()
        .copied()
        .filter(|m| *m > 0.0)
        .sum();
    let t_cuda_wall = Instant::now();
    push_record(
        &mut trajectory,
        step_offset,
        time_ps,
        e0.total_potential() + u_dc0 + ext_e0,
        ke0,
        ke0_diag,
        vir0,
        dof,
        cell,
        e0.dhdl_vdw + du_dc0_dhdl,
        e0.dhdl_coul,
    );
    if let Some(tw) = telemetry_writer.as_deref_mut()
        && let Some(rec0) = trajectory.last()
    {
        tw.emit(crate::ecosystem::TelemetryFrame {
            stage_override: None,
            step: rec0.step,
            time_ps: rec0.time_ps,
            pot_kj: rec0.potential_kj,
            kin_kj: Some(rec0.kinetic_kj),
            tot_kj: Some(rec0.total_kj),
            temp_k: Some(rec0.temperature_k),
            pressure_bar: Some(rec0.pressure_bar),
            box_diag_nm: rec0.box_diag,
            total_mass_amu: active_total_mass_amu,
            atoms: positions.len(),
            ns_per_day: None,
            vram_mib: Some((peak_vram as f64) / (1024.0 * 1024.0)),
            evap_count: evaporation.as_ref().map(|_| 0u64),
            fmax_kj_mol_nm: None,
            finished: cfg.steps == 0,
            converged: if cfg.steps == 0 && minimize_steps > 0 { Some(true) } else { None },
        })?;
    }
    if collect_frames {
        sampled_frames.push(dynamol_cpu::engine::SampledFrame {
            topology_version: cur_topo_version,
            step: step_offset,
            time_ps,
            cell,
            positions: positions.clone(),
        });
    }
    let mut async_writer = match traj_sink {
        Some((p, comp)) => {
            eng.prepare_async_traj()?;
            Some(AsyncTrajWriter::spawn(p, comp)?)
        }
        None => None,
    };
    if let Some(ref mut aw) = async_writer {
        let mut buf0 = aw.acquire_buf(positions.len());
        buf0.copy_from_slice(&positions);
        aw.send_frame(cur_topo_version, step_offset, time_ps, cell, buf0)?;
    }
    let mut next_io_slot = 0usize;
    let mut pending_io: Option<(usize, u64, f64, u64, usize)> = None;

    let burst_stride = if fast_mode && active_topo.external_forces.is_empty() {
        nstcouple.max(1) as u64
    } else {
        1
    };
    let mut s = 1u64;
    let mut loop_err: Option<String> = None;
    while s <= cfg.steps {
        // Compute safe burst chunk length (never crossing stride, evap_every, or cfg.steps)
        let mut chunk = burst_stride.min(cfg.steps - s + 1);
        if cfg.stride > 0 {
            let rem = cfg.stride - ((s - 1) % cfg.stride);
            chunk = chunk.min(rem);
        }
        if let Some((_, _, evap_every)) = evaporation
            && evap_every > 0
        {
            let rem = evap_every - ((s - 1) % evap_every);
            chunk = chunk.min(rem);
        }
        if let Some(ref metad) = active_topo.metad
            && metad.pace > 0
        {
            let abs_prev = step_offset + s - 1;
            let rem = metad.pace - (abs_prev % metad.pace);
            chunk = chunk.min(rem);
        }
        if let Some(ref metad2d) = active_topo.metad2d
            && metad2d.pace > 0
        {
            let abs_prev = step_offset + s - 1;
            let rem = metad2d.pace - (abs_prev % metad2d.pace);
            chunk = chunk.min(rem);
        }
        let s_end = s + chunk - 1;
        let dt_eff = cfg.dt_ps * (chunk as f64);

        // Linear temperature annealing support: interpolate T_ref(s_end) when --temp-end is set
        let cur_temp_ref = cfg.temp_ref_k.map(|t0| {
            if let Some(t1) = temp_end_k {
                let frac = (s_end as f64) / (cfg.steps.max(1) as f64);
                t0 + (t1 - t0) * frac
            } else {
                t0
            }
        });

        let mut ext_energy_step = 0.0f64;
        let (es, vram_s) = if !active_topo.external_forces.is_empty() {
            // GPU-Hybrid ML/MM path:
            // 1. Evaluate classical forces on GPU (f64) without integrating
            let (mut es_cl, vram_cl) = match eng.eval_and_step(false, cfg.dt_ps, 1.0, 1.0, 1.0) {
                Ok(v) => v,
                Err(e) => {
                    loop_err = Some(e);
                    break;
                }
            };
            // 2. Gather subset (and GPU-native screened MM env) coordinates D2H, evaluate external ML/MM hook(s), add forces H2D
            let mut ext_err: Option<String> = None;
            for hook in &active_topo.external_forces {
                let subset = hook.0.subset_atoms();
                let mut sub_f = vec![[0.0; 3]; subset.len()];
                let mut sub_v = [[0.0; 3]; 3];
                let pme_pair = if hook.0.pme_enabled() {
                    match eng.gather_pme_potential(subset) {
                        Ok(v) => Some(v),
                        Err(e) => {
                            ext_err = Some(e);
                            break;
                        }
                    }
                } else {
                    None
                };
                if let Some(rc_env) = hook.0.env_cutoff_nm() {
                    match eng.gather_env_atoms(subset, rc_env) {
                        Ok((cur_cell, sub_pos, env_idx, env_pos, env_q)) => {
                            let mut env_f = vec![[0.0; 3]; env_idx.len()];
                            let res = if let Some((ref phi, ref ef)) = pme_pair {
                                hook.0.evaluate_with_env_pme(
                                    cur_cell,
                                    &sub_pos,
                                    &env_idx,
                                    &env_pos,
                                    &env_q,
                                    phi,
                                    ef,
                                    &mut sub_f,
                                    &mut env_f,
                                    &mut sub_v,
                                )
                            } else {
                                hook.0.evaluate_with_env(
                                    cur_cell,
                                    &sub_pos,
                                    &env_idx,
                                    &env_pos,
                                    &env_q,
                                    &mut sub_f,
                                    &mut env_f,
                                    &mut sub_v,
                                )
                            };
                            match res {
                                Ok(e_ext) => {
                                    ext_energy_step += e_ext;
                                    let mut all_idx = Vec::with_capacity(subset.len() + env_idx.len());
                                    all_idx.extend_from_slice(subset);
                                    all_idx.extend_from_slice(&env_idx);
                                    let mut all_f = Vec::with_capacity(sub_f.len() + env_f.len());
                                    all_f.extend_from_slice(&sub_f);
                                    all_f.extend_from_slice(&env_f);
                                    if let Err(e) = eng.add_subset_forces(&all_idx, &all_f, sub_v) {
                                        ext_err = Some(e);
                                        break;
                                    }
                                }
                                Err(e) => {
                                    ext_err = Some(e);
                                    break;
                                }
                            }
                        }
                        Err(e) => {
                            ext_err = Some(e);
                            break;
                        }
                    }
                } else {
                    match eng.gather_subset_pos(subset) {
                        Ok((sub_cell, sub_pos)) => {
                            let res = if let Some((ref phi, ref ef)) = pme_pair {
                                hook.0.evaluate_with_env_pme(
                                    sub_cell,
                                    &sub_pos,
                                    &[],
                                    &[],
                                    &[],
                                    phi,
                                    ef,
                                    &mut sub_f,
                                    &mut [],
                                    &mut sub_v,
                                )
                            } else {
                                hook.0.evaluate(sub_cell, &sub_pos, &mut sub_f, &mut sub_v)
                            };
                            match res {
                                Ok(e_ext) => {
                                    ext_energy_step += e_ext;
                                    if let Err(e) = eng.add_subset_forces(subset, &sub_f, sub_v) {
                                        ext_err = Some(e);
                                        break;
                                    }
                                }
                                Err(e) => {
                                    ext_err = Some(e);
                                    break;
                                }
                            }
                        }
                        Err(e) => {
                            ext_err = Some(e);
                            break;
                        }
                    }
                }
                if hook.0.pme_enabled() {
                    let mut ml_q = vec![0.0f64; subset.len()];
                    if hook.0.pme_ml_charges(&mut ml_q)
                        && let Err(e) = eng.apply_pme_ml_backreaction(subset, &ml_q)
                    {
                        ext_err = Some(e);
                        break;
                    }
                }
            }
            if let Some(e) = ext_err {
                loop_err = Some(e);
                break;
            }
            if cfg.spme_zero_net_force
                && let Err(e) = eng.zero_net_force()
            {
                loop_err = Some(e);
                break;
            }
            // 3. Execute GPU f64 leapfrog + LINCS/SETTLE integration with combined forces
            match eng.integrate_f64(cfg.dt_ps, 1.0, 1.0, 1.0) {
                Ok((ke_int, vir_int, ke6_int)) => {
                    es_cl.kinetic_kj = ke_int;
                    es_cl.virial = vir_int;
                    es_cl.ke_diag = [ke6_int[0], ke6_int[1], ke6_int[2]];
                    es_cl.ke_offdiag = [ke6_int[3], ke6_int[4], ke6_int[5]];
                    (es_cl, vram_cl)
                }
                Err(e) => {
                    loop_err = Some(e);
                    break;
                }
            }
        } else {
            let step_res = if chunk > 1 {
                eng.run_burst(chunk as usize, cfg.dt_ps, 1.0, 1.0, 1.0)
            } else {
                eng.eval_and_step(true, cfg.dt_ps, 1.0, 1.0, 1.0)
            };
            match step_res {
                Ok(v) => v,
                Err(e) => {
                    loop_err = Some(e);
                    break;
                }
            }
        };
        peak_vram = peak_vram.max(vram_s);
        let vol_prev = cell.diagonal[0] * cell.diagonal[1] * cell.diagonal[2];
        let (avg_c6_s, d_avg_c6_s) = if let Some(ref alc) = active_topo.alchemical {
            active_topo.avg_c6_alchemical(alc)
        } else {
            (avg_c6, 0.0)
        };
        let (u_dc_s, vir_dc_s) = dispersion_correction(
            active_topo.masses.len(),
            vol_prev,
            avg_c6_s,
            cfg.lj_cutoff_nm,
            cfg.lj_modifier,
            cfg.disp_corr,
        );
        let du_dc_s_dhdl = if d_avg_c6_s != 0.0 {
            -dispersion_correction(
                active_topo.masses.len(),
                vol_prev,
                -d_avg_c6_s,
                cfg.lj_cutoff_nm,
                cfg.lj_modifier,
                cfg.disp_corr,
            )
            .0
        } else {
            0.0
        };
        let mut cur_virial = es.virial;
        cur_virial[0][0] += vir_dc_s;
        cur_virial[1][1] += vir_dc_s;
        cur_virial[2][2] += vir_dc_s;

        // Instantaneous V-rescale factor from end-of-step kinetic energy & deterministic RNG
        let v_scale = if let Some(t_ref) = cur_temp_ref {
            if es.kinetic_kj > 0.0 {
                let nf = dof as f64;
                let k_bar = 0.5 * nf * KB * t_ref;
                let c = (-dt_eff / cfg.tau_t_ps).exp();
                let r = rng.normal();
                let sum_sq = if dof > 1 {
                    2.0 * rng.gamma(0.5 * (nf - 1.0))
                } else {
                    0.0
                };
                let k_new = (es.kinetic_kj
                    + (1.0 - c) * ((k_bar / nf) * (r * r + sum_sq) - es.kinetic_kj)
                    + 2.0 * r * (c * (1.0 - c) * k_bar * es.kinetic_kj / nf).sqrt())
                .max(1e-30);
                bath_energy_kj += es.kinetic_kj - k_new;
                (k_new / es.kinetic_kj).sqrt()
            } else {
                1.0
            }
        } else {
            1.0
        };
        let v2 = v_scale * v_scale;
        let ke_scaled = es.kinetic_kj * v2;
        let ke_diag_scaled = [
            es.ke_diag[0] * v2,
            es.ke_diag[1] * v2,
            es.ke_diag[2] * v2,
        ];
        let ke_off_scaled = [
            es.ke_offdiag[0] * v2,
            es.ke_offdiag[1] * v2,
            es.ke_offdiag[2] * v2,
        ];

        // Instantaneous full-virial 3x3 C-rescale matrix (isotropic / semiisotropic / anisotropic)
        let baro_mat = if let Some(p_ref) = cfg.pressure_bar {
            let t_ref = cur_temp_ref.unwrap_or(0.0);
            let pref = (2.0 / vol_prev) * KJ_MOL_NM3_TO_BAR;
            let p_tensor = [
                [
                    pref * (ke_diag_scaled[0] - cur_virial[0][0]),
                    pref * (ke_off_scaled[0] - cur_virial[0][1]),
                    pref * (ke_off_scaled[1] - cur_virial[0][2]),
                ],
                [
                    pref * (ke_off_scaled[0] - cur_virial[1][0]),
                    pref * (ke_diag_scaled[1] - cur_virial[1][1]),
                    pref * (ke_off_scaled[2] - cur_virial[1][2]),
                ],
                [
                    pref * (ke_off_scaled[1] - cur_virial[2][0]),
                    pref * (ke_off_scaled[2] - cur_virial[2][1]),
                    pref * (ke_diag_scaled[2] - cur_virial[2][2]),
                ],
            ];
            let br = CRescale {
                mode: cfg.barostat_mode,
                p_ref_bar: p_ref,
                tau_p_ps: cfg.tau_p_ps,
                compressibility_bar_inv: cfg.compressibility_bar_inv,
                temp_ref_k: t_ref,
            };
            br.compute_matrix(cell, p_tensor, dt_eff, &mut rng)
        } else {
            [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
        };
        let has_aniso = baro_mat[3] != 0.0
            || baro_mat[4] != 0.0
            || baro_mat[5] != 0.0
            || (baro_mat[0] - baro_mat[1]).abs() > 0.0;
        let has_box_scale = has_aniso
            || (baro_mat[0] - 1.0).abs() > 0.0
            || (baro_mat[2] - 1.0).abs() > 0.0;

        if has_aniso {
            eng.apply_thermo_baro_aniso(v_scale, baro_mat, cfg.barostat_scale_vel)?;
        } else if (v_scale - 1.0).abs() > 0.0 || has_box_scale {
            eng.apply_thermo_baro(v_scale, baro_mat[0], baro_mat[2], cfg.barostat_scale_vel)?;
        }

        // Exact O(1) post-barostat kinetic energy tensor K' = W K W^T (W = M^-T lower-triangular)
        let (ke_logged, ke_diag_logged) = if cfg.barostat_scale_vel && has_box_scale {
            let [w00, w11, w22, w01, w02, w12] = CRescale::invert_upper_triangular(baro_mat);
            let k = [
                [ke_diag_scaled[0], ke_off_scaled[0], ke_off_scaled[1]],
                [ke_off_scaled[0], ke_diag_scaled[1], ke_off_scaled[2]],
                [ke_off_scaled[1], ke_off_scaled[2], ke_diag_scaled[2]],
            ];
            let w = [[w00, 0.0, 0.0], [w01, w11, 0.0], [w02, w12, w22]];
            let mut wk = [[0.0f64; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    wk[i][j] = w[i][0] * k[0][j] + w[i][1] * k[1][j] + w[i][2] * k[2][j];
                }
            }
            let d0 = wk[0][0] * w[0][0];
            let d1 = wk[1][0] * w[1][0] + wk[1][1] * w[1][1];
            let d2 = wk[2][0] * w[2][0] + wk[2][1] * w[2][1] + wk[2][2] * w[2][2];
            (d0 + d1 + d2, [d0, d1, d2])
        } else {
            (ke_scaled, ke_diag_scaled)
        };

        time_ps += dt_eff;
        let abs_step = step_offset + s_end;
        if has_box_scale {
            CRescale::apply_matrix_to_cell(&mut cell, baro_mat);
        }
        let should_log = cfg.stride > 0 && (s_end.is_multiple_of(cfg.stride) || s_end == cfg.steps);
        if should_log {
            push_record(
                &mut trajectory,
                abs_step,
                time_ps,
                es.total_potential() + u_dc_s + ext_energy_step,
                ke_logged,
                ke_diag_logged,
                cur_virial,
                dof,
                cell,
                es.dhdl_vdw + du_dc_s_dhdl,
                es.dhdl_coul,
            );
            if let Some(tw) = telemetry_writer.as_deref_mut()
                && let Some(rec) = trajectory.last()
            {
                let elapsed_ms = t_cuda_wall.elapsed().as_secs_f64() * 1000.0;
                let live_ns_day = if elapsed_ms > 0.0 && s_end > 0 {
                    ((s_end as f64) * cfg.dt_ps / 1000.0) * (86_400_000.0 / elapsed_ms)
                } else {
                    0.0
                };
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
                    total_mass_amu: active_total_mass_amu,
                    atoms: active_topo.masses.len(),
                    ns_per_day: Some(live_ns_day),
                    vram_mib: Some((peak_vram as f64) / (1024.0 * 1024.0)),
                    evap_count: evaporation.as_ref().map(|_| evaporation_events.len() as u64),
                    fmax_kj_mol_nm: None,
                    finished: s_end == cfg.steps,
                    converged: None,
                })?;
            }
            if collect_frames {
                let (fr_pos, _, fr_cell) = eng.get_state()?;
                sampled_frames.push(dynamol_cpu::engine::SampledFrame {
                    topology_version: cur_topo_version,
                    step: abs_step,
                    time_ps,
                    cell: fr_cell,
                    positions: fr_pos,
                });
            }
        }

        // Live mid-loop GPU M4 solvent evaporation with lightweight GPU absorption-zone probe
        if let Some((ref mut dyn_state, evap_cfg, evap_every)) = evaporation
            && evap_every > 0
            && s_end.is_multiple_of(evap_every)
        {
            evap_probes += 1;
            if eng.probe_evap()? {
                if let Some((slot, p_step, p_time, p_ver, p_nat)) = pending_io.take()
                    && let Some(ref mut aw) = async_writer
                {
                    let mut buf = aw.acquire_buf(p_nat);
                    let p_cell = eng.collect_async_pos_copy(slot, &mut buf)?;
                    aw.send_frame(p_ver, p_step, p_time, p_cell, buf)?;
                }
                let (cur_pos, cur_vel, cur_cell) = eng.get_state()?;
                cell = cur_cell;
                dyn_state.positions.clone_from(&cur_pos);
                dyn_state.velocities.clone_from(&cur_vel);
                let prev_stable = dyn_state.compact_to_stable.clone();
                if let Some(ev) = dyn_state.try_evaporate_step(abs_step, time_ps, evap_cfg)? {
                    let surviving: HashSet<u64> =
                        dyn_state.compact_to_stable.iter().copied().collect();
                    let kept_old: Vec<usize> = prev_stable
                        .iter()
                        .enumerate()
                        .filter(|&(_, sid)| surviving.contains(sid))
                        .map(|(idx, _)| idx)
                        .collect();
                    active_topo = active_topo.rebuild_from_kept_indices(&kept_old);
                    active_total_mass_amu = active_topo
                        .masses
                        .iter()
                        .copied()
                        .filter(|m| *m > 0.0)
                        .sum();
                    if cfg.disp_corr == DispCorr::EnerPres {
                        avg_c6 = active_topo.avg_c6();
                    }
                    positions = dyn_state.positions.clone();
                    velocities = dyn_state.velocities.clone();
                    let massive_now = active_topo.masses.iter().filter(|&&m| m > 0.0).count();
                    dof = (3 * massive_now)
                        .saturating_sub(
                            active_topo.active_constraints(cfg.use_lincs).len()
                                + 3 * active_topo.settles.len()
                                + com_dof,
                        )
                        .max(1);
                    cur_topo_version = ev.to_version;
                    evaporation_events.push(ev);
                    let (nt, nd) = eng.nb_stats();
                    nb_total_rebuilds += nt;
                    nb_disp_rebuilds += nd;
                    // Hot-rebuild GPU resident engine on surviving topology
                    drop(eng);
                    eng = build_resident_gpu_engine(
                        cell,
                        &positions,
                        &velocities,
                        &active_topo,
                        cfg,
                        fast_mode,
                        nstlist,
                    )?;
                    if async_writer.is_some() {
                        eng.prepare_async_traj()?;
                    }
                    sync_gpu_evap_watch(&mut eng, dyn_state, evap_cfg)?;
                }
            } else {
                evap_d2h_skipped += 1;
            }
        }

        if should_log && async_writer.is_some() && s_end < cfg.steps {
            if let Some((slot, p_step, p_time, p_ver, p_nat)) = pending_io.take()
                && let Some(ref mut aw) = async_writer
            {
                let mut buf = aw.acquire_buf(p_nat);
                let p_cell = eng.collect_async_pos_copy(slot, &mut buf)?;
                aw.send_frame(p_ver, p_step, p_time, p_cell, buf)?;
            }
            let slot = next_io_slot & 1;
            next_io_slot += 1;
            eng.queue_async_pos_copy(slot)?;
            pending_io = Some((slot, abs_step, time_ps, cur_topo_version, active_topo.masses.len()));
        }
        if let Some(ref mut metad) = active_topo.metad
            && metad.pace > 0
            && (step_offset + s_end).is_multiple_of(metad.pace)
        {
            let cv_val = eng.last_metad_cv()?;
            let period = metad.period(cell);
            metad.deposit_hill(cv_val, period);
            let mut flat = Vec::with_capacity(metad.hills.len() * 3);
            for h in &metad.hills {
                flat.push(h.center);
                flat.push(h.height);
                flat.push(h.sigma);
            }
            eng.set_metad_hills(&flat)?;
        }
        if let Some(ref mut metad2d) = active_topo.metad2d
            && metad2d.pace > 0
            && (step_offset + s_end).is_multiple_of(metad2d.pace)
        {
            let cv2 = eng.last_metad2d_cv()?;
            let periods = metad2d.periods(cell);
            metad2d.deposit_hill(cv2, periods);
            let mut flat = Vec::with_capacity(metad2d.hills.len() * 5);
            for h in &metad2d.hills {
                flat.push(h.center[0]);
                flat.push(h.center[1]);
                flat.push(h.height);
                flat.push(h.sigma[0]);
                flat.push(h.sigma[1]);
            }
            eng.set_metad2d_hills(&flat)?;
        }

        s = s_end + 1;
    }

    if let Some((slot, p_step, p_time, p_ver, p_nat)) = pending_io.take()
        && let Some(ref mut aw) = async_writer
    {
        let mut buf = aw.acquire_buf(p_nat);
        let p_cell = eng.collect_async_pos_copy(slot, &mut buf)?;
        aw.send_frame(p_ver, p_step, p_time, p_cell, buf)?;
    }

    if let Some(err) = loop_err {
        if let Some(aw) = async_writer.take() {
            let _ = aw.finish();
        }
        return Err(err);
    }

    let (final_positions, final_velocities, final_cell) = eng.get_state()?;
    let final_step = step_offset + cfg.steps;
    if cfg.steps > 0
        && let Some(ref mut aw) = async_writer
    {
        let mut buf = aw.acquire_buf(final_positions.len());
        buf.copy_from_slice(&final_positions);
        aw.send_frame(cur_topo_version, final_step, time_ps, final_cell, buf)?;
    }
    if let Some(aw) = async_writer.take() {
        aw.finish()?;
    }
    if let Some(path) = checkpoint_out {
        let (schema_version, topology_version, segment_counts, surviving_mol_ids) =
            if let Some((ds, _, _)) = evaporation.as_ref() {
                (
                    2,
                    ds.topology_version,
                    ds.segment_counts.clone(),
                    ds.active_molecules.iter().map(|m| m.mol_id).collect(),
                )
            } else {
                (1, 0, Vec::new(), Vec::new())
            };
        let cpt = Checkpoint {
            schema_version,
            step: final_step,
            time_ps,
            cell: final_cell,
            positions: final_positions.clone(),
            velocities: final_velocities.clone(),
            rng,
            bath_energy_kj,
            topology_version,
            segment_counts,
            surviving_mol_ids,
        };
        cpt.save_atomic(path)?;
    }

    let final_segment_counts = evaporation
        .as_ref()
        .map(|(ds, _, _)| ds.segment_counts.clone())
        .unwrap_or_default();

    let (nt_fin, nd_fin) = eng.nb_stats();
    nb_total_rebuilds += nt_fin;
    nb_disp_rebuilds += nd_fin;

    Ok((
        RunSummary {
            final_step,
            final_time_ps: time_ps,
            final_topology_version: cur_topo_version,
            final_cell,
            final_positions,
            final_velocities,
            final_rng: rng,
            bath_energy_kj,
            initial_eval,
            trajectory,
            sampled_frames,
            evaporation_events,
            final_segment_counts,
            final_metad_hills: active_topo
                .metad
                .as_ref()
                .map(|m| m.hills.clone())
                .unwrap_or_default(),
            final_metad2d_hills: active_topo
                .metad2d
                .as_ref()
                .map(|m| m.hills.clone())
                .unwrap_or_default(),
        },
        GpuRunStats {
            peak_vram_bytes: peak_vram,
            nb_total_rebuilds,
            nb_disp_rebuilds,
            evap_probes,
            evap_d2h_skipped,
        },
    ))
}

pub(super) fn summary_atom_count(s: &dynamol_cpu::engine::RunSummary, fallback: usize) -> usize {
    if !s.final_positions.is_empty() {
        s.final_positions.len()
    } else {
        fallback
    }
}

pub(super) fn max_force_norm_massive(forces: &[dynamol_core::Vec3], masses: &[f64]) -> f64 {
    let mut fmax = 0.0_f64;
    for (f, &m) in forces.iter().zip(masses) {
        if m > 0.0 {
            let fnrm = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();
            if fnrm > fmax {
                fmax = fnrm;
            }
        }
    }
    fmax
}

pub(super) fn cpu_steepest_descent_minimize(
    cell: dynamol_core::Cell,
    positions: &mut [dynamol_core::Vec3],
    topo: &FullTopology,
    cfg: &RunConfig,
    max_steps: u64,
    init_step_nm: f64,
) -> Result<(f64, f64), String> {
    let vsite_opt = if topo.vsites.is_empty() {
        None
    } else {
        Some(VSiteSystem::new(topo.vsites.clone(), &topo.masses)?)
    };
    if let Some(ref vs) = vsite_opt {
        vs.construct_positions(cell, positions)?;
    }
    let active_c = topo.active_constraints(cfg.use_lincs);
    let lincs_opt = if active_c.is_empty() {
        None
    } else {
        Some(LincsSystem::new(
            active_c,
            &topo.masses,
            cfg.lincs_order,
            cfg.lincs_iter,
        )?)
    };
    let settle_opt = if topo.settles.is_empty() {
        None
    } else {
        Some(SettleSystem::new(topo.settles.clone(), &topo.masses)?)
    };

    let mut cur = dynamol_cpu::engine::evaluate_full(cell, positions, topo, cfg)?;
    let mut cur_pe = cur.energies.total_potential();
    let mut fmax = max_force_norm_massive(&cur.forces, &topo.masses);
    let mut step_nm = init_step_nm.clamp(1e-5, 0.05);
    let mut trial = positions.to_vec();
    let dt_proj = cfg.dt_ps.max(0.001);

    for _ in 0..max_steps {
        if !fmax.is_finite() {
            return Err("non-finite force encountered during CPU steepest-descent minimization".into());
        }
        if fmax < 1e-4 || step_nm < 1e-8 {
            break;
        }
        trial.copy_from_slice(positions);
        let inv_fmax = 1.0 / fmax;
        for ((tp, f), &m) in trial.iter_mut().zip(&cur.forces).zip(&topo.masses) {
            if m > 0.0 {
                tp[0] += step_nm * f[0] * inv_fmax;
                tp[1] += step_nm * f[1] * inv_fmax;
                tp[2] += step_nm * f[2] * inv_fmax;
            }
        }
        if let Some(ref lincs) = lincs_opt {
            let _ = lincs.constrain_positions(cell, positions, &mut trial, dt_proj)?;
        }
        if let Some(ref settle) = settle_opt {
            let _ = settle.constrain_positions(cell, positions, &mut trial, dt_proj)?;
        }
        if let Some(ref vs) = vsite_opt {
            vs.construct_positions(cell, &mut trial)?;
        }
        let cand = dynamol_cpu::engine::evaluate_full(cell, &trial, topo, cfg)?;
        let cand_pe = cand.energies.total_potential();
        if cand_pe.is_finite() && cand_pe < cur_pe {
            positions.copy_from_slice(&trial);
            cur = cand;
            cur_pe = cand_pe;
            fmax = max_force_norm_massive(&cur.forces, &topo.masses);
            step_nm = (step_nm * 1.2).min(0.05);
        } else {
            step_nm *= 0.5;
        }
    }
    Ok((cur_pe, fmax))
}

