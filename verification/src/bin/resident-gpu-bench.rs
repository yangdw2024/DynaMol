//! Round 2 Production Verification & Steady-State GPU Benchmark:
//! 1. 239-atom real charged OPV NFA film (1 L8B + 1 DIO + 4 CF):
//!    - GPU f64 vs GROMACS 2026.3 double (639.69239597 kJ/mol)
//!    - GPU Mixed Fast (FP32 Verlet + CUFFT_C2C) vs GPU f64 per-atom Force RMSD & energy
//!    - Hardware 0.05 nm Z-wall safety guard abort test
//! 2. 158,023-atom real OPV film (PM6-5/L8B/DIO/CF) continuous steady-state GPU-resident throughput:
//!    - Mixed Fast mode (FP32 Verlet list nstlist=20 + CUFFT_C2C 128^3 + GPU LINCS H-bonds + V-rescale)

#[cfg(feature = "cuda")]
fn run_all(mini_dir: &std::path::Path, full_dir: &std::path::Path) -> Result<(), String> {
    use dynamol_cpu::spme::SpmeParams;
    use dynamol_cuda::m3::{AngleGpu, BondGpu, DihedralGpu};
    use dynamol_cuda::resident::{LincsGpu, Pair14Gpu, ResidentGpuEngine};
    use std::collections::BTreeMap;
    use std::time::Instant;

    let build_engine = |gro: &std::path::Path,
                        top: &std::path::Path,
                        rc: f64,
                        grid: [usize; 3],
                        clamp_z: bool,
                        fast_mode: bool,
                        nstlist: usize,
                        override_z0: Option<f64>|
     -> Result<(ResidentGpuEngine, usize, usize), String> {
        let model = dynamol_io::load(gro, top)?;
        let n = model.gro.atoms.len();
        let cell = model.gro.cell;
        let lz = cell.diagonal[2];
        let mut positions: Vec<[f64; 3]> = model.gro.atoms.iter().map(|a| a.position).collect();
        if clamp_z {
            for r in &mut positions {
                r[2] = r[2].rem_euclid(lz).clamp(0.10, lz - 0.10);
            }
        }
        if let Some(z0) = override_z0 {
            positions[0][2] = z0;
        }
        let velocities = vec![[0.0; 3]; n];

        let mut type_idx = BTreeMap::<String, i32>::new();
        let mut type_sig = Vec::new();
        let mut type_eps = Vec::new();
        for (name, at) in &model.top.atom_types {
            type_idx.insert(name.clone(), type_sig.len() as i32);
            type_sig.push(at.sigma);
            type_eps.push(at.epsilon);
        }
        let wall_at = model
            .top
            .atom_types
            .get("WALL")
            .map(|a| (a.sigma, a.epsilon))
            .unwrap_or((0.34, 0.5));

        let mut masses = Vec::with_capacity(n);
        let mut charges = Vec::with_capacity(n);
        let mut atypes = Vec::with_capacity(n);
        let mut wsig = Vec::with_capacity(n);
        let mut weps = Vec::with_capacity(n);
        let mut excl_lists = vec![Vec::<i32>::new(); n];
        let mut bonds = Vec::new();
        let mut angles = Vec::new();
        let mut dihedrals = Vec::new();
        let mut pairs_14 = Vec::new();
        let mut lincs = Vec::new();
        let fudge_qq = model.top.defaults.fudge_qq;

        let mut offset = 0usize;
        for block in &model.top.blocks {
            let tmpl = &model.top.templates[&block.name];
            let norm = &model.normalized[&block.name];
            let n_m = tmpl.atoms.len();
            for _ in 0..block.count {
                for a in &tmpl.atoms {
                    let tid = type_idx[&a.atom_type];
                    atypes.push(tid);
                    masses.push(a.mass);
                    charges.push(a.charge);
                    let s = type_sig[tid as usize];
                    let e = type_eps[tid as usize];
                    wsig.push(0.5 * (s + wall_at.0));
                    weps.push((e * wall_at.1).sqrt());
                }
                for (li, el) in norm.exclusions.iter().enumerate() {
                    let gi = (offset + li) as i32;
                    for &lj in el {
                        let gj = (offset + lj) as i32;
                        if gi != gj {
                            excl_lists[gi as usize].push(gj);
                            excl_lists[gj as usize].push(gi);
                        }
                    }
                }
                for p in &norm.pairs {
                    let gi = (offset + p.atoms[0]) as i32;
                    let gj = (offset + p.atoms[1]) as i32;
                    let (a, b) = if gi < gj { (gi, gj) } else { (gj, gi) };
                    pairs_14.push(Pair14Gpu {
                        i: a,
                        j: b,
                        sigma: p.sigma_nm,
                        epsilon: p.epsilon_kj_mol,
                        fudge_qq,
                        c6: p.c6_kj_mol_nm6,
                        c12: p.c12_kj_mol_nm12,
                    });
                    excl_lists[a as usize].push(b);
                    excl_lists[b as usize].push(a);
                }
                for term in &tmpl.terms {
                    match (term.kind.as_str(), term.function) {
                        ("bonds", Some(1)) if term.atoms.len() == 2 && term.params.len() >= 2 => {
                            let i = (offset + term.atoms[0] - 1) as i32;
                            let j = (offset + term.atoms[1] - 1) as i32;
                            bonds.push(BondGpu {
                                i,
                                j,
                                r0: term.params[0],
                                k: term.params[1],
                            });
                            if tmpl.atoms[term.atoms[0] - 1].mass < 1.5
                                || tmpl.atoms[term.atoms[1] - 1].mass < 1.5
                            {
                                lincs.push(LincsGpu {
                                    i,
                                    j,
                                    length: term.params[0],
                                });
                            }
                        }
                        ("angles", Some(1)) if term.atoms.len() == 3 && term.params.len() >= 2 => {
                            angles.push(AngleGpu {
                                i: (offset + term.atoms[0] - 1) as i32,
                                j: (offset + term.atoms[1] - 1) as i32,
                                k: (offset + term.atoms[2] - 1) as i32,
                                theta0: term.params[0].to_radians(),
                                k_theta: term.params[1],
                            });
                        }
                        ("dihedrals", Some(4 | 9)) if term.atoms.len() == 4 && term.params.len() >= 3 => {
                            dihedrals.push(DihedralGpu {
                                i: (offset + term.atoms[0] - 1) as i32,
                                j: (offset + term.atoms[1] - 1) as i32,
                                k: (offset + term.atoms[2] - 1) as i32,
                                l: (offset + term.atoms[3] - 1) as i32,
                                phi0: term.params[0].to_radians(),
                                k_phi: term.params[1],
                                mult: term.params[2].round() as i32,
                            });
                        }
                        _ => {}
                    }
                }
                offset += n_m;
            }
        }
        let mut excl_off = Vec::with_capacity(n + 1);
        let mut excl_idx = Vec::new();
        excl_off.push(0i32);
        for row in &mut excl_lists {
            row.sort_unstable();
            row.dedup();
            excl_idx.extend_from_slice(row);
            excl_off.push(excl_idx.len() as i32);
        }

        let spme_p = SpmeParams {
            cutoff: rc,
            ewald_rtol: 1e-5,
            grid,
            order: 4,
            shift: true,
        };
        let beta = spme_p.beta()?;
        let n_lincs = lincs.len();
        let eng = ResidentGpuEngine::new(
            &positions,
            &velocities,
            &masses,
            &charges,
            &atypes,
            &type_sig,
            &type_eps,
            &wsig,
            &weps,
            &excl_off,
            &excl_idx,
            &bonds,
            &angles,
            &[],
            &dihedrals,
            &[],
            &[],
            &pairs_14,
            &lincs,
            &[],
            &[],
            cell,
            rc,
            beta,
            grid,
            3.0,
            true,
            true,
            10.0,
            0.2,
            fast_mode,
            nstlist,
            0,
            true,
            true,
            2,
            0.0,
        )?;
        Ok((eng, n, n_lincs))
    };

    // 1. 239-atom real charged OPV NFA mini-film (f64 vs gmx_d AND mixed fast vs f64)
    println!("=== PART A: 239-ATOM OPV NFA FILM (GPU f64 & MIXED vs GROMACS 2026.3 DOUBLE) ===");
    let (mut mini_f64, mini_n, mini_lincs) = build_engine(
        &mini_dir.join("frame.gro"),
        &mini_dir.join("system.top"),
        1.2,
        [32, 32, 64],
        false,
        false,
        1,
        None,
    )?;
    let (e_f64, _) = mini_f64.eval_and_step(false, 0.002, 1.0, 1.0, 1.0)?;
    let f_f64 = mini_f64.get_forces()?;
    let gmx_pot = 639.692395973685;
    let diff_f64 = (e_f64.total_potential() - gmx_pot).abs();
    println!(
        "Atoms={mini_n} (LINCS H-bonds={mini_lincs}) | GPU f64 U={:.10} vs GMX={:.10} | abs_diff={diff_f64:.3e}",
        e_f64.total_potential(),
        gmx_pot
    );
    if diff_f64 > 1e-5 {
        return Err(format!("239-atom GPU f64 vs GMX mismatch: {diff_f64}"));
    }

    let (mut mini_fast, _, _) = build_engine(
        &mini_dir.join("frame.gro"),
        &mini_dir.join("system.top"),
        1.2,
        [32, 32, 64],
        false,
        true,
        20,
        None,
    )?;
    let (e_fast, _) = mini_fast.eval_and_step(false, 0.002, 1.0, 1.0, 1.0)?;
    let f_fast = mini_fast.get_forces()?;
    let mut sq_sum = 0.0;
    let mut max_abs = 0.0f64;
    for (a, b) in f_f64.iter().zip(&f_fast) {
        for k in 0..3 {
            let d = (a[k] - b[k]).abs();
            sq_sum += d * d;
            max_abs = max_abs.max(d);
        }
    }
    let f_rmsd = (sq_sum / ((mini_n * 3) as f64)).sqrt();
    let e_rel = (e_fast.total_potential() - e_f64.total_potential()).abs()
        / e_f64.total_potential().abs().max(1.0);
    println!(
        "GPU Mixed Fast vs GPU f64: rel_U={e_rel:.3e}, Force RMSD={f_rmsd:.3e} kJ/(mol*nm), max_abs={max_abs:.3e}"
    );
    if e_rel > 1e-4 || f_rmsd > 1e-2 {
        return Err(format!("GPU mixed accuracy out of bounds: rel_U={e_rel}, rmsd={f_rmsd}"));
    }

    // Hardware 0.05 nm Z-wall safety guard test
    let (mut bad_eng, _, _) = build_engine(
        &mini_dir.join("frame.gro"),
        &mini_dir.join("system.top"),
        1.2,
        [32, 32, 64],
        false,
        true,
        20,
        Some(0.03),
    )?;
    if bad_eng.eval_and_step(false, 0.002, 1.0, 1.0, 1.0).is_ok() {
        return Err("0.05 nm Z-wall hardware guard failed to trigger!".into());
    }
    println!("Hardware 0.05 nm Z-wall safety guard: TRIGGERED & ABORTED CLEANLY");
    drop(mini_f64);
    drop(mini_fast);
    drop(bad_eng);

    // 2. 158,023-atom real OPV film steady-state Mixed Fast GPU-resident benchmark
    println!("=== PART B: 158,023-ATOM OPV FILM STEADY-STATE MIXED FAST GPU BENCHMARK ===");
    let (mut full_eng, full_n, full_lincs) = build_engine(
        &full_dir.join("evap_100.gro"),
        &full_dir.join("evap_100.top"),
        1.2,
        [128, 128, 128],
        true,
        true,
        20,
        None,
    )?;
    // Warmup 10 steps (with GPU LINCS + Leap-frog)
    for _ in 0..10 {
        let (e, _) = full_eng.eval_and_step(true, 0.001, 0.995, 1.0, 1.0)?;
        if !e.total_potential().is_finite() {
            return Err("non-finite energy during 158k mixed warmup".into());
        }
    }
    // Measure 60 continuous steady-state steps (covers 3 full Verlet rebuild cycles at nstlist=20!)
    let n_meas = 60usize;
    let mut peak_vram = 0u64;
    let t0 = Instant::now();
    let mut last_e = 0.0;
    for _ in 0..n_meas {
        let (e, vram) = full_eng.eval_and_step(true, 0.001, 0.995, 1.0, 1.0)?;
        last_e = e.total_potential();
        if !last_e.is_finite() {
            return Err("non-finite energy during 158k mixed steady-state".into());
        }
        peak_vram = peak_vram.max(vram);
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
    let ms_per_step = elapsed_ms / (n_meas as f64);
    let ns_per_day_2fs = (86400.0e3 / ms_per_step) * 2.0e-6;
    let peak_vram_mib = (peak_vram as f64) / (1024.0 * 1024.0);
    println!(
        "Atoms={full_n} (LINCS H-bonds={full_lincs}) | {n_meas} synced fast steps in {elapsed_ms:.1} ms => {ms_per_step:.2} ms/step ({ns_per_day_2fs:.2} ns/day @ 2 fs)"
    );
    // Also measure 60 steady-state steps in GROMACS-style nstcouple=10 pipelined bursts (6 x 10 steps)
    let t_b0 = Instant::now();
    for _ in 0..6 {
        let (e, vram) = full_eng.run_burst(10, 0.001, 0.995, 1.0, 1.0)?;
        last_e = e.total_potential();
        if !last_e.is_finite() {
            return Err("non-finite energy during 158k burst steady-state".into());
        }
        peak_vram = peak_vram.max(vram);
    }
    let burst_ms = t_b0.elapsed().as_secs_f64() * 1e3;
    let burst_ms_per_step = burst_ms / 60.0;
    let burst_ns_per_day = (86400.0e3 / burst_ms_per_step) * 2.0e-6;
    println!(
        "Atoms={full_n} | 60 burst (nstcouple=10) fast steps in {burst_ms:.1} ms => {burst_ms_per_step:.2} ms/step ({burst_ns_per_day:.2} ns/day @ 2 fs)"
    );
    println!(
        "Peak Board VRAM = {peak_vram_mib:.1} MiB / 8151 MiB | Speedup vs f64 (637.27 ms/step) = {:.1}x | Final U_pot = {last_e:.4e} kJ/mol",
        637.27 / burst_ms_per_step
    );
    println!("ROUND2_PRODUCTION_GPU_BENCH_PASS");
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 2 {
        eprintln!("usage: resident-gpu-bench <mini-239-dir> <full-158k-dir>");
        std::process::exit(2);
    }
    #[cfg(feature = "cuda")]
    {
        if let Err(e) = run_all(std::path::Path::new(&args[0]), std::path::Path::new(&args[1])) {
            eprintln!("ERROR: {e}");
            std::process::exit(1);
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        eprintln!("resident-gpu-bench requires --features cuda");
        std::process::exit(1);
    }
}
