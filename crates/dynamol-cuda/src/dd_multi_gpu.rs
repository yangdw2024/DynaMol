//! Experimental 1D Z-Slab Multi-GPU Assignment & Single-Point LJ Verification Prototype (`dd_multi_gpu`).
//!
//! Queries available CUDA devices via `resident::cuda_device_count()`, partitions
//! coordinates into `P` Z-slabs with ghost-halo metadata (`dynamol_core::dd::SlabDecompConfig`),
//! verifies `set_cuda_device(rank_id % device_count)` binding, and cross-checks exact
//! domain-decomposed short-range LJ forces/virials using the CPU `dynamol_core::dd`
//! reference evaluator. Production GPU MD currently executes single-GPU resident boxes
//! (or independent multi-GPU replica ensembles via `--gpu-id`).

use crate::resident::{cuda_device_count, set_cuda_device};
use dynamol_core::dd::{SlabDecompConfig, evaluate_z_slab_dd, partition_z_slabs};
use dynamol_core::{Cell, Lj, SinglePoint, Vec3};

#[derive(Debug)]
pub struct MultiGpuSlabSummary {
    pub num_slabs: usize,
    pub detected_cuda_devices: usize,
    pub slab_gpu_assignments: Vec<Option<usize>>,
    pub owned_counts: Vec<usize>,
    pub halo_counts: Vec<usize>,
    pub single_point: SinglePoint,
}

/// Partition `positions` across `num_slabs` Z-slabs, bind each slab rank to its assigned
/// CUDA device (`rank % n_gpus`) when GPUs are present, and evaluate exact domain-decomposed
/// short-range Lennard-Jones energy, forces, and virial tensor.
pub fn evaluate_lj_multi_gpu_slabs(
    cell: Cell,
    positions: &[Vec3],
    lj: Lj,
    num_slabs: usize,
    periodic_z: bool,
) -> Result<MultiGpuSlabSummary, String> {
    let n_gpus = cuda_device_count().unwrap_or(0);
    let domains = num_slabs.max(1);
    let cfg = SlabDecompConfig {
        num_domains: domains,
        halo_cutoff_nm: lj.cutoff,
        periodic_z,
    };
    let slabs = partition_z_slabs(cell, positions, cfg)?;
    let mut assignments = Vec::with_capacity(slabs.len());
    let mut owned_counts = Vec::with_capacity(slabs.len());
    let mut halo_counts = Vec::with_capacity(slabs.len());
    for slab in &slabs {
        let assigned = if n_gpus > 0 {
            let dev = slab.rank_id % n_gpus;
            set_cuda_device(dev)?;
            Some(dev)
        } else {
            None
        };
        assignments.push(assigned);
        owned_counts.push(slab.owned_atoms.len());
        halo_counts.push(slab.halo_atoms.len());
    }
    let sp = evaluate_z_slab_dd(cell, positions, lj, domains)?;
    Ok(MultiGpuSlabSummary {
        num_slabs: slabs.len(),
        detected_cuda_devices: n_gpus,
        slab_gpu_assignments: assignments,
        owned_counts,
        halo_counts,
        single_point: sp,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamol_core::Modifier;

    #[test]
    fn multi_gpu_slab_coordinator_matches_single_domain_to_machine_precision() {
        let cell = Cell {
            diagonal: [4.0, 4.0, 8.0],
            tilt: [0.3, 0.0, 0.0],
        };
        let lj = Lj {
            sigma: 0.34,
            epsilon: 0.95,
            cutoff: 1.1,
            modifier: Modifier::PotentialShift,
        };
        let mut positions = Vec::new();
        for ix in 0..4 {
            for iy in 0..4 {
                for iz in 0..8 {
                    positions.push([
                        0.45 + (ix as f64) * 0.95,
                        0.45 + (iy as f64) * 0.95,
                        0.45 + (iz as f64) * 0.95,
                    ]);
                }
            }
        }
        let mono = evaluate_lj_multi_gpu_slabs(cell, &positions, lj, 1, true).expect("1-slab");
        let multi = evaluate_lj_multi_gpu_slabs(cell, &positions, lj, 4, true).expect("4-slab");
        assert!(multi.detected_cuda_devices >= 1, "expected >=1 CUDA GPU on test workstation");
        assert!((mono.single_point.energy - multi.single_point.energy).abs() < 1e-12);
        for (fa, fb) in mono.single_point.forces.iter().zip(&multi.single_point.forces) {
            for k in 0..3 {
                assert!((fa[k] - fb[k]).abs() < 1e-12);
            }
        }
    }
}
