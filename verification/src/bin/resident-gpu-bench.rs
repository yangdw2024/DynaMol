//! Round 2 verification & steady-state GPU benchmark:
//! 1. Verifies ResidentGpuEngine on the 46-atom real charged OPV mini-film against GROMACS 2026.3 double
//! 2. Benchmarks continuous GPU-resident full-force-field steps on the 158,023-atom OPV film (RTX 5060 Ti)

#[cfg(feature = "cuda")]
fn run_all(mini_dir: &std::path::Path, full_dir: &std::path::Path) -> Result<(), String> {
    use dynamol_cpu::spme::SpmeParams;
    use dynamol_cuda::m3::{AngleGpu, BondGpu, DihedralGpu};
    use dynamol_cuda::resident::{Pair14Gpu, ResidentGpuEngine};
    use std::collections::BTreeMap;
    use std::time::Instant;

    let build_engine = |gro: &std::path::Path,
                        top: &std::path::Path,
                        rc: f64,
                        grid: [usize; 3],
                        clamp_z: bool|
     -> Result<(ResidentGpuEngine, usize), String> {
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
                    });
                    excl_lists[a as usize].push(b);
                    excl_lists[b as usize].push(a);
                }
                for term in &tmpl.terms {
                    match (term.kind.as_str(), term.function) {
                        ("bonds", Some(1)) if term.atoms.len() == 2 && term.params.len() >= 2 => {
                            bonds.push(BondGpu {
                                i: (offset + term.atoms[0] - 1) as i32,
                                j: (offset + term.atoms[1] - 1) as i32,
                                r0: term.params[0],
                                k: term.params[1],
                            });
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
            &dihedrals,
            &pairs_14,
            cell,
            rc,
            beta,
            grid,
            3.0,
            true,
            true,
            10.0,
            0.2,
        )?;
        Ok((eng, n))
    };

    // 1. 46-atom real charged OPV mini-film vs GROMACS 2026.3 double (205.58390410 kJ/mol)
    let (mut mini_eng, mini_n) = build_engine(
        &mini_dir.join("frame.gro"),
        &mini_dir.join("system.top"),
        1.2,
        [32, 32, 64],
        false,
    )?;
    let (e_mini, _) = mini_eng.eval_and_step(false, 0.002, 1.0)?;
    let gmx_pot = 205.583904099667;
    let diff_pot = (e_mini.total_potential() - gmx_pot).abs();
    println!(
        "=== PART A: 46-ATOM OPV MINI-FILM (GPU-RESIDENT vs GROMACS 2026.3 DOUBLE) ==="
    );
    println!(
        "Atoms={mini_n} | Bond={:.6} Angle={:.6} Dih={:.6} LJ(SR)+Wall={:.6} LJ-14={:.6} Coul_Tot={:.6}",
        e_mini.bond,
        e_mini.angle,
        e_mini.dihedral,
        e_mini.lj_sr + e_mini.z_walls,
        e_mini.lj_14,
        e_mini.coul_sr + e_mini.coul_excl_14 + e_mini.coul_recip + e_mini.coul_self + e_mini.slab_3dc
    );
    println!(
        "GPU Total_Potential={:.10} vs GMX={:.10} | abs_diff={diff_pot:.3e} kJ/mol",
        e_mini.total_potential(),
        gmx_pot
    );
    if diff_pot > 1e-5 {
        return Err(format!("46-atom GPU vs GMX mismatch: {diff_pot}"));
    }
    drop(mini_eng);

    // 2. 158,023-atom real OPV film steady-state GPU-resident benchmark
    println!("=== PART B: 158,023-ATOM OPV FILM STEADY-STATE GPU-RESIDENT BENCHMARK ===");
    let (mut full_eng, full_n) = build_engine(
        &full_dir.join("evap_100.gro"),
        &full_dir.join("evap_100.top"),
        1.2,
        [128, 128, 128],
        true,
    )?;
    // Warmup 5 steps
    for _ in 0..5 {
        let (e, _) = full_eng.eval_and_step(true, 0.0005, 0.99)?;
        if !e.total_potential().is_finite() {
            return Err("non-finite energy during 158k warmup".into());
        }
    }
    // Measure 25 continuous steady-state GPU-resident steps
    let n_meas = 25usize;
    let mut peak_vram = 0u64;
    let t0 = Instant::now();
    let mut last_e = 0.0;
    for _ in 0..n_meas {
        let (e, vram) = full_eng.eval_and_step(true, 0.0005, 0.99)?;
        last_e = e.total_potential();
        if !last_e.is_finite() {
            return Err("non-finite energy during 158k steady-state run".into());
        }
        peak_vram = peak_vram.max(vram);
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
    let ms_per_step = elapsed_ms / (n_meas as f64);
    // At standard 2 fs timestep (with H-bond LINCS): ns/day = (86400e3 ms/day / ms_per_step) * 2e-6 ns/step
    let ns_per_day_2fs = (86400.0e3 / ms_per_step) * 2.0e-6;
    let peak_vram_mib = (peak_vram as f64) / (1024.0 * 1024.0);
    println!(
        "Atoms={full_n} | {n_meas} resident steps in {elapsed_ms:.1} ms => {ms_per_step:.2} ms/step ({ns_per_day_2fs:.2} ns/day @ 2 fs)"
    );
    println!(
        "Peak Board VRAM = {peak_vram_mib:.1} MiB / 8151 MiB | Final U_pot = {last_e:.4e} kJ/mol"
    );
    println!("ROUND2_RESIDENT_GPU_BENCH_PASS");
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 2 {
        eprintln!("usage: resident-gpu-bench <mini-dir> <full-158k-dir>");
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
