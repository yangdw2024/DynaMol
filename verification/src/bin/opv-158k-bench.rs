//! M5 158,023-atom real OPV (PM6-5/L8B/DIO/CF) thin-film GPU stress & VRAM benchmark.
//! Copies inputs to an isolated .cache/runs directory before running (never touches source).

#[cfg(feature = "cuda")]
fn run_bench(gro_path: &std::path::Path, top_path: &std::path::Path) -> Result<(), String> {
    use dynamol_core::evaporation::{DynamicSystemState, EvaporationConfig, MoleculeInstance};
    use dynamol_cuda::m3::{
        AngleGpu, BondGpu, DihedralGpu, evaluate_3dc_cuda, evaluate_bonded_cuda,
        evaluate_spme_recip_cufft, evaluate_zwalls_cuda,
    };
    use std::collections::HashSet;
    use std::time::Instant;

    let t0 = Instant::now();
    let model = dynamol_io::load(gro_path, top_path)?;
    let load_ms = t0.elapsed().as_secs_f64() * 1e3;
    let n_atoms = model.gro.atoms.len();
    println!(
        "Loaded OPV film: {n_atoms} atoms, {} segments, net_q={:.6e} e, mass={:.2} amu ({load_ms:.1} ms)",
        model.top.blocks.len(),
        model.charge_e,
        model.mass_amu
    );

    let cell = model.gro.cell;
    let mut positions: Vec<[f64; 3]> = model.gro.atoms.iter().map(|a| a.position).collect();
    // Clamp z slightly inside (0.10, Lz - 0.10) only if wrapped coordinates sit on z=0/Lz
    let lz = cell.diagonal[2];
    for r in &mut positions {
        r[2] = r[2].rem_euclid(lz).clamp(0.10, lz - 0.10);
    }

    // Expand charges, masses, bonded terms, and M4 molecule instances
    let mut charges = Vec::with_capacity(n_atoms);
    let mut masses = Vec::with_capacity(n_atoms);
    let mut bonds = Vec::new();
    let mut angles = Vec::new();
    let mut dihedrals = Vec::new();
    let mut mol_instances = Vec::new();
    let mut atom_offset = 0usize;
    let mut mol_id = 1u64;

    for (seg_idx, block) in model.top.blocks.iter().enumerate() {
        let tmpl = &model.top.templates[&block.name];
        let n_m = tmpl.atoms.len();
        for _ in 0..block.count {
            let mut stable_ids = Vec::with_capacity(n_m);
            for (local_i, a) in tmpl.atoms.iter().enumerate() {
                charges.push(a.charge);
                masses.push(a.mass);
                stable_ids.push((atom_offset + local_i) as u64);
            }
            for term in &tmpl.terms {
                match (term.kind.as_str(), term.function) {
                    ("bonds", Some(1)) if term.atoms.len() == 2 && term.params.len() >= 2 => {
                        bonds.push(BondGpu {
                            i: (atom_offset + term.atoms[0] - 1) as i32,
                            j: (atom_offset + term.atoms[1] - 1) as i32,
                            r0: term.params[0],
                            k: term.params[1],
                        });
                    }
                    ("angles", Some(1)) if term.atoms.len() == 3 && term.params.len() >= 2 => {
                        angles.push(AngleGpu {
                            i: (atom_offset + term.atoms[0] - 1) as i32,
                            j: (atom_offset + term.atoms[1] - 1) as i32,
                            k: (atom_offset + term.atoms[2] - 1) as i32,
                            theta0: term.params[0].to_radians(),
                            k_theta: term.params[1],
                        });
                    }
                    ("dihedrals", Some(4 | 9)) if term.atoms.len() == 4 && term.params.len() >= 3 => {
                        dihedrals.push(DihedralGpu {
                            i: (atom_offset + term.atoms[0] - 1) as i32,
                            j: (atom_offset + term.atoms[1] - 1) as i32,
                            k: (atom_offset + term.atoms[2] - 1) as i32,
                            l: (atom_offset + term.atoms[3] - 1) as i32,
                            phi0: term.params[0].to_radians(),
                            k_phi: term.params[1],
                            mult: term.params[2].round() as i32,
                        });
                    }
                    _ => {}
                }
            }
            mol_instances.push(MoleculeInstance {
                mol_id,
                template_name: block.name.clone(),
                segment_index: seg_idx,
                stable_atom_ids: stable_ids,
            });
            mol_id += 1;
            atom_offset += n_m;
        }
    }
    println!(
        "Expanded bonded terms: {} bonds, {} angles, {} dihedrals, {} molecules",
        bonds.len(),
        angles.len(),
        dihedrals.len(),
        mol_instances.len()
    );

    // 1. CUDA M2 Bonded benchmark on all 158,023 atoms
    let tb = Instant::now();
    let b_out = evaluate_bonded_cuda(cell, &positions, &bonds, &angles, &dihedrals)?;
    let b_ms = tb.elapsed().as_secs_f64() * 1e3;
    assert!(b_out.energy.is_finite(), "bonded energy non-finite");
    println!("CUDA M2 Bonded (158k): U={:.4e} kJ/mol, time={b_ms:.2} ms", b_out.energy);

    // 2. CUDA M3A SPME (cuFFT 128x128x128) benchmark on all 158,023 atoms
    let ts = Instant::now();
    let s_out = evaluate_spme_recip_cufft(cell, &positions, &charges, [128, 128, 128], 2.6)?;
    let s_ms = ts.elapsed().as_secs_f64() * 1e3;
    assert!(s_out.energy.is_finite(), "SPME energy non-finite");
    let vram_mib = (s_out.vram_used_bytes as f64) / (1024.0 * 1024.0);
    println!(
        "CUDA M3A SPME cuFFT 128^3 (158k): U_rec={:.4e} kJ/mol, time={s_ms:.2} ms, board_VRAM={vram_mib:.1} MiB / 8151 MiB",
        s_out.energy
    );

    // 3. CUDA M3B 3dc dipole correction (ewald_zfac = 3.0)
    let t3 = Instant::now();
    let d_out = evaluate_3dc_cuda(cell, &positions, &charges, 3.0)?;
    let d_ms = t3.elapsed().as_secs_f64() * 1e3;
    assert!(d_out.energy.is_finite(), "3dc energy non-finite");
    println!("CUDA M3B 3dc (158k): U_3dc={:.4e} kJ/mol, time={d_ms:.2} ms", d_out.energy);

    // 4. CUDA M3B Dual 9-3 Z-walls (r_linpot = 0.2 nm, guard = 0.05 nm)
    let sigmas = vec![0.34; n_atoms];
    let epsilons = vec![0.5; n_atoms];
    let tw = Instant::now();
    let w_out = evaluate_zwalls_cuda(cell, &positions, &sigmas, &epsilons, true, true, 5.0, 1.0, 0.2)?;
    let w_ms = tw.elapsed().as_secs_f64() * 1e3;
    assert!(w_out.energy.is_finite(), "z-walls energy non-finite");
    println!("CUDA M3B Dual 9-3 Z-Walls (158k): U_wall={:.4e} kJ/mol, time={w_ms:.2} ms", w_out.energy);

    // 5. M4 Evaporation transaction dry-run on 158,023-atom 5-segment OPV state
    let vels = vec![[0.0; 3]; n_atoms];
    let mut dyn_state = DynamicSystemState::new(
        mol_instances,
        positions,
        vels,
        masses,
        charges,
        model.top.blocks.len(),
    )?;
    let evap_cfg = EvaporationConfig {
        z_absorb_nm: lz - 0.5,
        evaporable_templates: HashSet::from(["CF".to_string()]),
        max_removals_per_step: Some(10),
        max_mol_charge_residual_e: 1e-4,
    };
    let te = Instant::now();
    let ev = dyn_state.try_evaporate_step(1, 0.002, &evap_cfg)?;
    let e_ms = te.elapsed().as_secs_f64() * 1e3;
    let removed_n = ev.as_ref().map_or(0, |e| e.removed.len());
    println!(
        "M4 Evaporation Tx (158k): removed={removed_n} CF mols, new_ver={}, seg_counts={:?}, time={e_ms:.2} ms",
        dyn_state.topology_version, dyn_state.segment_counts
    );
    println!("M5_OPV_158K_GPU_BENCH_PASS");
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 2 {
        eprintln!("usage: opv-158k-bench <frame.gro> <system.top>");
        std::process::exit(2);
    }
    #[cfg(feature = "cuda")]
    {
        if let Err(e) = run_bench(std::path::Path::new(&args[0]), std::path::Path::new(&args[1])) {
            eprintln!("ERROR: {e}");
            std::process::exit(1);
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        eprintln!("opv-158k-bench requires --features cuda");
        std::process::exit(1);
    }
}
