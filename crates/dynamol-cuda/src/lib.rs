//! CUDA Lennard-Jones single points and fixed-cell dynamics for the M1 worktree.
mod buffered;
mod clusters;
pub mod m3;
pub mod nve;
pub mod dd_multi_gpu;
pub mod resident;
mod softcore;
pub use softcore::evaluate_softcore;

use clusters::{Clusters, Neighbor};
use dynamol_core::{Cell, Lj, Modifier, SinglePoint, Vec3, validate};
use std::ffi::{CStr, c_char};

#[repr(C)]
#[derive(Default)]
struct TiledError {
    flags: u32,
    reason: u32,
    i: i32,
    j: i32,
}

impl TiledError {
    fn check(&self) -> Result<(), String> {
        if self.flags == 0 {
            return Ok(());
        }
        let label = match self.reason {
            1 => "ERR_OVERLAP",
            4 => "ERR_FORCE_OVERFLOW pair guard",
            8 => "ERR_FORCE_OVERFLOW int64 accumulation",
            16 => "ERR_NONFINITE_STATE",
            32 => "ERR_IMAGE_RANGE",
            _ => "ERR_NONFINITE",
        };
        Err(format!(
            "{label} flags={} atoms={},{}",
            self.flags, self.i, self.j
        ))
    }
}

unsafe extern "C" {
    fn dynamol_cuda_point_f64(
        coordinates: *const f64,
        count: i32,
        parameters: *const f64,
        results: *mut f64,
        flags: *mut u32,
        pair: *mut i32,
    ) -> i32;
    fn dynamol_cuda_tiled_point(
        coordinates: *const f64,
        ids: *const i32,
        ranges: *const [u32; 2],
        clusters: u32,
        neighbors: *const Neighbor,
        neighbor_count: u32,
        shifts: *const f64,
        parameters: *const f64,
        interaction: u32,
        results: *mut f64,
        error: *mut TiledError,
    ) -> i32;
    fn cudaGetErrorString(status: i32) -> *const c_char;
}

fn parameters(cell: Cell, lj: Lj) -> Result<[f64; 13], String> {
    let [ax, by, cz] = cell.diagonal;
    let [bx, cx, cy] = cell.tilt;
    let mut start = lj.cutoff;
    let (mut a, mut b, mut shift) = (0.0, 0.0, 0.0);
    if !matches!(lj.modifier, Modifier::Plain) {
        let q = (lj.sigma / lj.cutoff).powi(6);
        shift = 4.0 * lj.epsilon * q * (q - 1.0);
        if let Modifier::ForceSwitch { start: r1 } = lj.modifier {
            start = r1;
            let width = lj.cutoff - start;
            for (power, energy) in [
                (12.0, 4.0 * lj.epsilon * q * q),
                (6.0, -4.0 * lj.epsilon * q),
            ] {
                let force = power * energy / lj.cutoff;
                let derivative = -(power + 1.0) * force / lj.cutoff;
                a += (width * derivative - 3.0 * force) / width.powi(2);
                b += (2.0 * force - width * derivative) / width.powi(3);
            }
            shift -= a * width.powi(3) / 3.0 + b * width.powi(4) / 4.0;
        }
    }
    let values = [
        ax, by, cz, bx, cx, cy, lj.sigma, lj.epsilon, lj.cutoff, start, a, b, shift,
    ];
    if !values.iter().all(|v| v.is_finite())
        || !lj.cutoff.powi(2).is_finite()
        || !lj.sigma.powi(2).is_finite()
    {
        return Err("unrepresentable CUDA potential parameters".into());
    }
    Ok(values)
}

pub fn evaluate_f64(cell: Cell, positions: &[Vec3], lj: Lj) -> Result<SinglePoint, String> {
    let cell = validate(cell, positions, lj)?;
    if positions.len() > 4096 {
        return Err("CUDA direct-sum diagnostic supports at most 4096 atoms".into());
    }
    let count = i32::try_from(positions.len()).map_err(|_| "CUDA atom count exceeds i32")?;
    let potential = parameters(cell, lj)?;
    let mut rows = vec![[0.0; 13]; positions.len()];
    let mut flags = 0_u32;
    let mut pair = [-1_i32; 2];
    // Every input/output buffer remains alive until the synchronous FFI returns.
    let status = unsafe {
        dynamol_cuda_point_f64(
            positions.as_ptr().cast(),
            count,
            potential.as_ptr(),
            rows.as_mut_ptr().cast(),
            &mut flags,
            pair.as_mut_ptr(),
        )
    };
    check_runtime(status)?;
    if flags != 0 {
        let label = if flags & 4 != 0 {
            "ERR_FORCE_OVERFLOW"
        } else if flags & 1 != 0 {
            "ERR_OVERLAP"
        } else {
            "ERR_NONFINITE"
        };
        return Err(format!(
            "{label} flags={flags} atoms={},{}",
            pair[0], pair[1]
        ));
    }
    assemble(positions.len(), rows.iter().enumerate())
}

fn check_runtime(status: i32) -> Result<(), String> {
    if status == 0 {
        return Ok(());
    }
    let message = unsafe { CStr::from_ptr(cudaGetErrorString(status)) }.to_string_lossy();
    Err(format!("CUDA runtime {status}: {message}"))
}

fn assemble<'a>(
    count: usize,
    rows: impl Iterator<Item = (usize, &'a [f64; 13])>,
) -> Result<SinglePoint, String> {
    let mut output = SinglePoint::zeros(count);
    let mut correction = 0.0;
    for (i, row) in rows {
        let next = output.energy + row[0];
        correction += if output.energy.abs() >= row[0].abs() {
            (output.energy - next) + row[0]
        } else {
            (row[0] - next) + output.energy
        };
        output.energy = next;
        output.forces[i].copy_from_slice(&row[1..4]);
        for a in 0..3 {
            for b in 0..3 {
                output.virial[a][b] += row[4 + 3 * a + b];
            }
        }
    }
    output.energy += correction;
    output.checked()
}

pub fn evaluate_tiled_f64(cell: Cell, positions: &[Vec3], lj: Lj) -> Result<SinglePoint, String> {
    evaluate_tiled(cell, positions, lj, false)
}

pub fn evaluate_tiled_mixed(cell: Cell, positions: &[Vec3], lj: Lj) -> Result<SinglePoint, String> {
    evaluate_tiled(cell, positions, lj, true)
}

fn evaluate_tiled(
    cell: Cell,
    positions: &[Vec3],
    lj: Lj,
    mixed: bool,
) -> Result<SinglePoint, String> {
    let cell = validate(cell, positions, lj)?;
    let potential = tiled_parameters(cell, lj, mixed)?;
    let interaction = if mixed {
        TiledInteraction::Mixed
    } else {
        TiledInteraction::Standard
    };
    evaluate_tiled_parameters(cell, positions, lj.cutoff, &potential, interaction)
}

#[repr(u32)]
enum TiledInteraction {
    Standard = 0,
    Mixed = 1,
    SoftCore = 2,
}

fn evaluate_tiled_parameters(
    cell: Cell,
    positions: &[Vec3],
    cutoff: f64,
    potential: &[f64],
    interaction: TiledInteraction,
) -> Result<SinglePoint, String> {
    let layout = Clusters::build(cell, positions, cutoff)?;
    let mut rows = vec![[0.0; 13]; layout.ids.len()];
    let mut error = TiledError::default();
    // The layout owns every input pointer and this call synchronizes before returning.
    let status = unsafe {
        dynamol_cuda_tiled_point(
            layout.positions.as_ptr().cast(),
            layout.ids.as_ptr(),
            layout.ranges.as_ptr(),
            layout.ranges.len() as u32,
            layout.neighbors.as_ptr(),
            layout.neighbors.len() as u32,
            layout.shifts.as_ptr().cast(),
            potential.as_ptr(),
            interaction as u32,
            rows.as_mut_ptr().cast(),
            &mut error,
        )
    };
    check_runtime(status)?;
    error.check()?;
    assemble(
        positions.len(),
        rows.iter()
            .zip(layout.ids)
            .filter(|(_, id)| *id >= 0)
            .map(|(row, id)| (id as usize, row)),
    )
}

fn tiled_parameters(cell: Cell, lj: Lj, mixed: bool) -> Result<[f64; 13], String> {
    let potential = parameters(cell, lj)?;
    let cutoff2 = lj.cutoff * lj.cutoff;
    let sigma2 = lj.sigma * lj.sigma;
    if cutoff2 == 0.0 || sigma2 == 0.0 {
        return Err("unrepresentable CUDA squared cutoff or sigma".into());
    }
    if mixed
        && [
            sigma2,
            4.0 * lj.epsilon,
            cutoff2,
            potential[9],
            potential[10],
            potential[11],
            potential[12],
        ]
        .iter()
        .any(|&value| !(value as f32).is_finite() || (value != 0.0 && value as f32 == 0.0))
    {
        return Err("unrepresentable f32 CUDA potential parameters".into());
    }
    Ok(potential)
}
