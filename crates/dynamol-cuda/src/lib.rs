//! Isolated f64 CUDA single-point diagnostic for small systems.
//!
//! This direct-sum kernel establishes the device boundary and safety behavior.
//! The production M1 mixed-precision and clustered kernels have separate gates.
use dynamol_core::{Cell, Lj, Modifier, SinglePoint, Vec3, validate};
use std::ffi::{CStr, c_char};

unsafe extern "C" {
    fn dynamol_cuda_point_f64(
        coordinates: *const f64,
        count: i32,
        parameters: *const f64,
        results: *mut f64,
        flags: *mut u32,
        pair: *mut i32,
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
    if status != 0 {
        let message = unsafe { CStr::from_ptr(cudaGetErrorString(status)) }.to_string_lossy();
        return Err(format!("CUDA runtime {status}: {message}"));
    }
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
    let mut output = SinglePoint::zeros(positions.len());
    let mut correction = 0.0;
    for (i, row) in rows.iter().enumerate() {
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
