//! Safe Rust FFI wrappers for CUDA M2 bonded, M3A SPME (cuFFT), and M3B 2D film (3dc + Z-walls).

use dynamol_core::{Cell, Vec3};

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BondGpu {
    pub i: i32,
    pub j: i32,
    pub r0: f64,
    pub k: f64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct AngleGpu {
    pub i: i32,
    pub j: i32,
    pub k: i32,
    pub theta0: f64,
    pub k_theta: f64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DihedralGpu {
    pub i: i32,
    pub j: i32,
    pub k: i32,
    pub l: i32,
    pub phi0: f64,
    pub k_phi: f64,
    pub mult: i32,
}

#[derive(Debug, Clone)]
pub struct CudaEvalOutput {
    pub energy: f64,
    pub forces: Vec<Vec3>,
    pub virial: [[f64; 3]; 3],
    pub vram_used_bytes: u64,
}

unsafe extern "C" {
    fn dynamol_cuda_bonded_f64(
        h_pos: *const f64,
        n_atoms: i32,
        cell_params: *const f64,
        h_bonds: *const BondGpu,
        n_bonds: i32,
        h_angles: *const AngleGpu,
        n_angles: i32,
        h_dihs: *const DihedralGpu,
        n_dihs: i32,
        h_forces: *mut f64,
        h_energy: *mut f64,
        h_virial: *mut f64,
        h_err_flag: *mut u32,
    ) -> i32;

    fn dynamol_cuda_3dc_f64(
        h_pos: *const f64,
        h_q: *const f64,
        n_atoms: i32,
        cell_params: *const f64,
        ewald_zfac: f64,
        h_forces: *mut f64,
        h_energy: *mut f64,
        h_virial: *mut f64,
        h_err_flag: *mut u32,
    ) -> i32;

    fn dynamol_cuda_zwalls_f64(
        h_pos: *const f64,
        h_sig: *const f64,
        h_eps: *const f64,
        n_atoms: i32,
        lz: f64,
        enable_bot: i32,
        enable_top: i32,
        rho: f64,
        cutoff: f64,
        r_linpot: f64,
        h_forces: *mut f64,
        h_energy: *mut f64,
        h_vir_zz: *mut f64,
        h_err_flag: *mut u32,
    ) -> i32;

    fn dynamol_cuda_spme_recip_cufft(
        h_pos: *const f64,
        h_q: *const f64,
        n_atoms: i32,
        cell_params: *const f64,
        nx: i32,
        ny: i32,
        nz: i32,
        beta: f64,
        h_forces: *mut f64,
        h_energy_rec: *mut f64,
        h_virial: *mut f64,
        h_vram_used_bytes: *mut u64,
    ) -> i32;
}

fn flatten_pos(positions: &[Vec3]) -> Vec<f64> {
    let mut flat = Vec::with_capacity(positions.len() * 3);
    for p in positions {
        flat.extend_from_slice(p);
    }
    flat
}

fn unflatten_vec3(flat: &[f64]) -> Vec<Vec3> {
    flat.as_chunks::<3>().0.to_vec()
}

fn cell_arr(cell: Cell) -> [f64; 6] {
    [
        cell.diagonal[0],
        cell.diagonal[1],
        cell.diagonal[2],
        cell.tilt[0],
        cell.tilt[1],
        cell.tilt[2],
    ]
}

fn unflatten_virial(v: [f64; 9]) -> [[f64; 3]; 3] {
    [[v[0], v[1], v[2]], [v[3], v[4], v[5]], [v[6], v[7], v[8]]]
}

/// Evaluate M2 bonded interactions (bonds/1, angles/1, dihedrals/4 & 9) on GPU.
pub fn evaluate_bonded_cuda(
    cell: Cell,
    positions: &[Vec3],
    bonds: &[BondGpu],
    angles: &[AngleGpu],
    dihedrals: &[DihedralGpu],
) -> Result<CudaEvalOutput, String> {
    let pos_flat = flatten_pos(positions);
    let c = cell_arr(cell);
    let mut f_flat = vec![0.0; positions.len() * 3];
    let mut energy = 0.0;
    let mut vir = [0.0; 9];
    let mut err_flag = 0u32;
    let st = unsafe {
        dynamol_cuda_bonded_f64(
            pos_flat.as_ptr(),
            positions.len() as i32,
            c.as_ptr(),
            if bonds.is_empty() { std::ptr::null() } else { bonds.as_ptr() },
            bonds.len() as i32,
            if angles.is_empty() { std::ptr::null() } else { angles.as_ptr() },
            angles.len() as i32,
            if dihedrals.is_empty() { std::ptr::null() } else { dihedrals.as_ptr() },
            dihedrals.len() as i32,
            f_flat.as_mut_ptr(),
            &mut energy,
            vir.as_mut_ptr(),
            &mut err_flag,
        )
    };
    if st != 0 {
        return Err(format!("CUDA bonded kernel failed with status {st}"));
    }
    if err_flag != 0 {
        return Err(format!("CUDA bonded geometry guard triggered (flags={err_flag})"));
    }
    Ok(CudaEvalOutput {
        energy,
        forces: unflatten_vec3(&f_flat),
        virial: unflatten_virial(vir),
        vram_used_bytes: 0,
    })
}

/// Evaluate M3B `3dc` Yeh-Berkowitz dipole correction on GPU.
pub fn evaluate_3dc_cuda(
    cell: Cell,
    positions: &[Vec3],
    charges: &[f64],
    ewald_zfac: f64,
) -> Result<CudaEvalOutput, String> {
    if positions.len() != charges.len() {
        return Err("CUDA 3dc: positions/charges length mismatch".into());
    }
    let pos_flat = flatten_pos(positions);
    let c = cell_arr(cell);
    let mut f_flat = vec![0.0; positions.len() * 3];
    let mut energy = 0.0;
    let mut vir = [0.0; 9];
    let mut err_flag = 0u32;
    let st = unsafe {
        dynamol_cuda_3dc_f64(
            pos_flat.as_ptr(),
            charges.as_ptr(),
            positions.len() as i32,
            c.as_ptr(),
            ewald_zfac,
            f_flat.as_mut_ptr(),
            &mut energy,
            vir.as_mut_ptr(),
            &mut err_flag,
        )
    };
    if st != 0 {
        return Err(format!("CUDA 3dc failed with status {st}"));
    }
    if err_flag != 0 {
        return Err("CUDA 3dc slab boundary guard triggered (atom crossed z=0 or z=Lz)".into());
    }
    Ok(CudaEvalOutput {
        energy,
        forces: unflatten_vec3(&f_flat),
        virial: unflatten_virial(vir),
        vram_used_bytes: 0,
    })
}

/// Evaluate M3B dual 9-3 Z-walls on GPU with 0.05 nm hard safety guard.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_zwalls_cuda(
    cell: Cell,
    positions: &[Vec3],
    sigmas: &[f64],
    epsilons: &[f64],
    enable_bottom: bool,
    enable_top: bool,
    density_nm3: f64,
    cutoff_nm: f64,
    r_linpot_nm: f64,
) -> Result<CudaEvalOutput, String> {
    if positions.len() != sigmas.len() || positions.len() != epsilons.len() {
        return Err("CUDA z-walls: array length mismatch".into());
    }
    let pos_flat = flatten_pos(positions);
    let mut f_flat = vec![0.0; positions.len() * 3];
    let mut energy = 0.0;
    let mut vir_zz = 0.0;
    let mut err_flag = 0u32;
    let st = unsafe {
        dynamol_cuda_zwalls_f64(
            pos_flat.as_ptr(),
            sigmas.as_ptr(),
            epsilons.as_ptr(),
            positions.len() as i32,
            cell.diagonal[2],
            i32::from(enable_bottom),
            i32::from(enable_top),
            density_nm3,
            cutoff_nm,
            r_linpot_nm,
            f_flat.as_mut_ptr(),
            &mut energy,
            &mut vir_zz,
            &mut err_flag,
        )
    };
    if st != 0 {
        return Err(format!("CUDA z-walls failed with status {st}"));
    }
    if err_flag != 0 {
        return Err("CUDA z-wall safety abort: atom distance < 0.05 nm".into());
    }
    let mut virial = [[0.0; 3]; 3];
    virial[2][2] = vir_zz;
    Ok(CudaEvalOutput {
        energy,
        forces: unflatten_vec3(&f_flat),
        virial,
        vram_used_bytes: 0,
    })
}

/// Evaluate M3A SPME reciprocal space using NVIDIA cuFFT (`CUFFT_Z2Z`) on GPU.
pub fn evaluate_spme_recip_cufft(
    cell: Cell,
    positions: &[Vec3],
    charges: &[f64],
    grid: [usize; 3],
    beta: f64,
) -> Result<CudaEvalOutput, String> {
    if positions.len() != charges.len() {
        return Err("CUDA SPME: positions/charges length mismatch".into());
    }
    let pos_flat = flatten_pos(positions);
    let c = cell_arr(cell);
    let mut f_flat = vec![0.0; positions.len() * 3];
    let mut energy = 0.0;
    let mut vir = [0.0; 9];
    let mut vram_used_bytes = 0u64;
    let st = unsafe {
        dynamol_cuda_spme_recip_cufft(
            pos_flat.as_ptr(),
            charges.as_ptr(),
            positions.len() as i32,
            c.as_ptr(),
            grid[0] as i32,
            grid[1] as i32,
            grid[2] as i32,
            beta,
            f_flat.as_mut_ptr(),
            &mut energy,
            vir.as_mut_ptr(),
            &mut vram_used_bytes,
        )
    };
    if st != 0 {
        return Err(format!("CUDA SPME cuFFT failed with status {st}"));
    }
    Ok(CudaEvalOutput {
        energy,
        forces: unflatten_vec3(&f_flat),
        virial: unflatten_virial(vir),
        vram_used_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamol_cpu::film::{WallAtomParams, ZWallConfig, evaluate_3dc, evaluate_z_walls_93};
    use dynamol_cpu::spme::{SpmeParams, evaluate_spme};
    use std::collections::{HashMap, HashSet};

    #[test]
    fn cuda_3dc_and_zwalls_match_cpu_f64_to_machine_precision() {
        let cell = Cell {
            diagonal: [4.0, 4.5, 6.0],
            tilt: [0.0; 3],
        };
        let pos = vec![
            [1.0, 1.0, 0.35],
            [2.0, 2.5, 2.40],
            [3.0, 1.5, 5.65],
            [1.5, 3.0, 0.15],
        ];
        let q = vec![0.6, -0.4, 0.3, -0.5];

        // 1. 3dc GPU vs CPU
        let cpu_3dc = evaluate_3dc(cell, &pos, &q, 3.0).unwrap();
        let gpu_3dc = evaluate_3dc_cuda(cell, &pos, &q, 3.0).unwrap();
        assert!((cpu_3dc.energy - gpu_3dc.energy).abs() < 1e-12);
        for i in 0..pos.len() {
            for a in 0..3 {
                assert!((cpu_3dc.forces[i][a] - gpu_3dc.forces[i][a]).abs() < 1e-12);
            }
        }

        // 2. Z-walls GPU vs CPU + safety guard
        let params = vec![WallAtomParams { sigma: 0.34, epsilon: 0.5 }; 4];
        let cfg = ZWallConfig {
            enable_bottom: true,
            enable_top: true,
            density_nm3: 5.0,
            cutoff_nm: 1.0,
            r_linpot_nm: 0.2,
        };
        let cpu_w = evaluate_z_walls_93(cell, &pos, &params, cfg).unwrap();
        let gpu_w = evaluate_zwalls_cuda(
            cell,
            &pos,
            &[0.34; 4],
            &[0.5; 4],
            true,
            true,
            5.0,
            1.0,
            0.2,
        )
        .unwrap();
        assert!((cpu_w.energy - gpu_w.energy).abs() < 1e-12);
        assert!((cpu_w.virial[2][2] - gpu_w.virial[2][2]).abs() < 1e-12);
        for i in 0..pos.len() {
            assert!((cpu_w.forces[i][2] - gpu_w.forces[i][2]).abs() < 1e-12);
        }
        // Hard guard at d < 0.05 nm
        let bad = vec![[1.0, 1.0, 0.04], [2.0, 2.0, 2.0], [2.0, 2.0, 3.0], [2.0, 2.0, 4.0]];
        assert!(evaluate_zwalls_cuda(cell, &bad, &[0.34; 4], &[0.5; 4], true, true, 5.0, 1.0, 0.2).is_err());
    }

    #[test]
    fn cuda_spme_cufft_matches_cpu_f64_spme_on_triclinic_cell() {
        let tri = Cell {
            diagonal: [4.0, 3.8, 4.2],
            tilt: [0.9, -0.7, 0.8],
        };
        let pos = vec![
            [0.4, 0.5, 0.6],
            [1.0, 0.7, 0.7],
            [1.5, 1.3, 0.9],
            [2.2, 1.6, 1.2],
        ];
        let q = vec![0.7, -0.7, 0.4, -0.4];
        let params = SpmeParams {
            cutoff: 1.5,
            ewald_rtol: 1e-7,
            grid: [32, 32, 32],
            order: 4,
            shift: false,
        };
        let cpu = evaluate_spme(tri, &pos, &q, &HashSet::new(), &HashMap::new(), params).unwrap();
        let beta = params.beta().unwrap();
        let gpu_rec = evaluate_spme_recip_cufft(tri, &pos, &q, [32, 32, 32], beta).unwrap();
        assert!(
            (cpu.energy_recip - gpu_rec.energy).abs() < 1e-10,
            "SPME recip energy: cpu={} gpu={}",
            cpu.energy_recip,
            gpu_rec.energy
        );
    }

    #[test]
    fn cuda_bonded_conserves_net_force_and_matches_fd() {
        let cell = Cell {
            diagonal: [5.0, 5.0, 5.0],
            tilt: [0.0; 3],
        };
        let pos = vec![
            [0.4, 0.5, 0.6],
            [0.55, 0.52, 0.61],
            [0.65, 0.65, 0.63],
            [0.78, 0.66, 0.72],
        ];
        let bonds = vec![BondGpu { i: 0, j: 1, r0: 0.15, k: 250000.0 }];
        let angles = vec![AngleGpu { i: 0, j: 1, k: 2, theta0: 1.9, k_theta: 400.0 }];
        let dihs = vec![DihedralGpu { i: 0, j: 1, k: 2, l: 3, phi0: 0.5, k_phi: 12.0, mult: 3 }];
        let out = evaluate_bonded_cuda(cell, &pos, &bonds, &angles, &dihs).unwrap();
        for a in 0..3 {
            let sum: f64 = out.forces.iter().map(|f| f[a]).sum();
            assert!(sum.abs() < 1e-10, "bonded net force axis {a} = {sum}");
        }
        let h = 1e-6;
        for i in 0..pos.len() {
            for a in 0..3 {
                let mut pp = pos.clone();
                let mut pm = pos.clone();
                pp[i][a] += h;
                pm[i][a] -= h;
                let fd = -(evaluate_bonded_cuda(cell, &pp, &bonds, &angles, &dihs).unwrap().energy
                    - evaluate_bonded_cuda(cell, &pm, &bonds, &angles, &dihs).unwrap().energy)
                    / (2.0 * h);
                let rel = (out.forces[i][a] - fd).abs() / fd.abs().max(1.0);
                assert!(rel < 1e-6, "CUDA bonded FD atom {i} axis {a}: rel={rel}");
            }
        }
    }
}
