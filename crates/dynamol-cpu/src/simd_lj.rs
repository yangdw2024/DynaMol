#![allow(clippy::needless_range_loop)]
//! Multi-core (`rayon`) and `x86_64` AVX2 (`__m256d` 4-wide `f64x4`) vectorized
//! nonbonded Lennard-Jones 12-6 kernel with IEEE-754 unfused arithmetic parity.
//!
//! Uses unfused `_mm256_mul_pd` / `_mm256_add_pd` / `_mm256_sub_pd` / `_mm256_div_pd`
//! (matching `--fmad=false` in `dynamol-cuda` and `FAILURE_LEDGER.md` `[FL-003]`) so
//! `S2_TRICLINIC_256` force parity against `dynamol-oracle` remains `< 1e-14 kJ/(mol*nm)`.

use crate::{Grid, Potential, image};
#[cfg(target_arch = "x86_64")]
use crate::LjKernel;
use dynamol_core::{Cell, Lj, SinglePoint, Vec3, validate};
use rayon::prelude::*;

/// Returns `true` when 512-bit `f64x8` AVX-512F hardware acceleration is active at runtime.
#[inline]
pub fn avx512f_active() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx512f")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_8pairs_avx512f(
    dx: &[f64; 8],
    dy: &[f64; 8],
    dz: &[f64; 8],
    c6: &[f64; 8],
    c12: &[f64; 8],
    shift: &[f64; 8],
    start: &[f64; 8],
    sw_a: &[f64; 8],
    sw_b: &[f64; 8],
    u_out: &mut [f64; 8],
    fx_out: &mut [f64; 8],
    fy_out: &mut [f64; 8],
    fz_out: &mut [f64; 8],
) {
    use std::arch::x86_64::*;
    unsafe {
        let vdx = _mm512_loadu_pd(dx.as_ptr());
        let vdy = _mm512_loadu_pd(dy.as_ptr());
        let vdz = _mm512_loadu_pd(dz.as_ptr());
        let r2 = _mm512_add_pd(
            _mm512_add_pd(_mm512_mul_pd(vdx, vdx), _mm512_mul_pd(vdy, vdy)),
            _mm512_mul_pd(vdz, vdz),
        );
        let one = _mm512_set1_pd(1.0);
        let inv_r2 = _mm512_div_pd(one, r2);
        let inv_r4 = _mm512_mul_pd(inv_r2, inv_r2);
        let inv_r6 = _mm512_mul_pd(inv_r4, inv_r2);
        let vc6 = _mm512_loadu_pd(c6.as_ptr());
        let vc12 = _mm512_loadu_pd(c12.as_ptr());
        let vshift = _mm512_loadu_pd(shift.as_ptr());
        let u_base = _mm512_mul_pd(_mm512_sub_pd(_mm512_mul_pd(vc12, inv_r6), vc6), inv_r6);
        let twelve = _mm512_set1_pd(12.0);
        let six = _mm512_set1_pd(6.0);
        let f_num = _mm512_sub_pd(
            _mm512_mul_pd(_mm512_mul_pd(twelve, vc12), inv_r6),
            _mm512_mul_pd(six, vc6),
        );
        let f_base = _mm512_mul_pd(_mm512_mul_pd(f_num, inv_r6), inv_r2);
        let r = _mm512_sqrt_pd(r2);
        let vstart = _mm512_loadu_pd(start.as_ptr());
        let zero = _mm512_set1_pd(0.0);
        let x = _mm512_max_pd(_mm512_sub_pd(r, vstart), zero);
        let x2 = _mm512_mul_pd(x, x);
        let x3 = _mm512_mul_pd(x2, x);
        let va = _mm512_loadu_pd(sw_a.as_ptr());
        let vb = _mm512_loadu_pd(sw_b.as_ptr());
        let three = _mm512_set1_pd(3.0);
        let four = _mm512_set1_pd(4.0);
        let sw_u_inner = _mm512_add_pd(
            _mm512_div_pd(va, three),
            _mm512_div_pd(_mm512_mul_pd(x, vb), four),
        );
        let sw_u = _mm512_mul_pd(x3, sw_u_inner);
        let u = _mm512_sub_pd(_mm512_sub_pd(u_base, vshift), sw_u);
        let sw_f = _mm512_div_pd(
            _mm512_mul_pd(x2, _mm512_add_pd(va, _mm512_mul_pd(x, vb))),
            r,
        );
        let factor = _mm512_add_pd(f_base, sw_f);
        _mm512_storeu_pd(u_out.as_mut_ptr(), u);
        _mm512_storeu_pd(fx_out.as_mut_ptr(), _mm512_mul_pd(factor, vdx));
        _mm512_storeu_pd(fy_out.as_mut_ptr(), _mm512_mul_pd(factor, vdy));
        _mm512_storeu_pd(fz_out.as_mut_ptr(), _mm512_mul_pd(factor, vdz));
    }
}

/// Returns `true` when 256-bit `f64x4` AVX2 hardware acceleration is active at runtime.
#[inline]
pub fn avx2_active() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_4pairs_avx2(
    dx: &[f64; 4],
    dy: &[f64; 4],
    dz: &[f64; 4],
    c6: &[f64; 4],
    c12: &[f64; 4],
    shift: &[f64; 4],
    start: &[f64; 4],
    sw_a: &[f64; 4],
    sw_b: &[f64; 4],
    u_out: &mut [f64; 4],
    fx_out: &mut [f64; 4],
    fy_out: &mut [f64; 4],
    fz_out: &mut [f64; 4],
) {
    use std::arch::x86_64::*;
    unsafe {
        let vdx = _mm256_loadu_pd(dx.as_ptr());
        let vdy = _mm256_loadu_pd(dy.as_ptr());
        let vdz = _mm256_loadu_pd(dz.as_ptr());

        let r2 = _mm256_add_pd(
            _mm256_add_pd(_mm256_mul_pd(vdx, vdx), _mm256_mul_pd(vdy, vdy)),
            _mm256_mul_pd(vdz, vdz),
        );
        let one = _mm256_set1_pd(1.0);
        let inv_r2 = _mm256_div_pd(one, r2);
        let inv_r4 = _mm256_mul_pd(inv_r2, inv_r2);
        let inv_r6 = _mm256_mul_pd(inv_r4, inv_r2);

        let vc6 = _mm256_loadu_pd(c6.as_ptr());
        let vc12 = _mm256_loadu_pd(c12.as_ptr());
        let vshift = _mm256_loadu_pd(shift.as_ptr());

        // u_base = (c12 * inv_r6 - c6) * inv_r6
        let u_base = _mm256_mul_pd(_mm256_sub_pd(_mm256_mul_pd(vc12, inv_r6), vc6), inv_r6);
        // f_base = (12.0 * c12 * inv_r6 - 6.0 * c6) * inv_r6 * inv_r2
        let twelve = _mm256_set1_pd(12.0);
        let six = _mm256_set1_pd(6.0);
        let f_num = _mm256_sub_pd(
            _mm256_mul_pd(_mm256_mul_pd(twelve, vc12), inv_r6),
            _mm256_mul_pd(six, vc6),
        );
        let f_base = _mm256_mul_pd(_mm256_mul_pd(f_num, inv_r6), inv_r2);

        let r = _mm256_sqrt_pd(r2);
        let vstart = _mm256_loadu_pd(start.as_ptr());
        let zero = _mm256_set1_pd(0.0);
        let x = _mm256_max_pd(_mm256_sub_pd(r, vstart), zero);
        let x2 = _mm256_mul_pd(x, x);
        let x3 = _mm256_mul_pd(x2, x);

        let va = _mm256_loadu_pd(sw_a.as_ptr());
        let vb = _mm256_loadu_pd(sw_b.as_ptr());
        let three = _mm256_set1_pd(3.0);
        let four = _mm256_set1_pd(4.0);

        // sw_u = x^3 * (a / 3.0 + x * b / 4.0)
        let sw_u_inner = _mm256_add_pd(
            _mm256_div_pd(va, three),
            _mm256_div_pd(_mm256_mul_pd(x, vb), four),
        );
        let sw_u = _mm256_mul_pd(x3, sw_u_inner);
        let u = _mm256_sub_pd(_mm256_sub_pd(u_base, vshift), sw_u);

        // factor = f_base + x^2 * (a + x * b) / r
        let sw_f = _mm256_div_pd(
            _mm256_mul_pd(x2, _mm256_add_pd(va, _mm256_mul_pd(x, vb))),
            r,
        );
        let factor = _mm256_add_pd(f_base, sw_f);

        _mm256_storeu_pd(u_out.as_mut_ptr(), u);
        _mm256_storeu_pd(fx_out.as_mut_ptr(), _mm256_mul_pd(factor, vdx));
        _mm256_storeu_pd(fy_out.as_mut_ptr(), _mm256_mul_pd(factor, vdy));
        _mm256_storeu_pd(fz_out.as_mut_ptr(), _mm256_mul_pd(factor, vdz));
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn potential_c6_c12(p: &Potential) -> (f64, f64) {
    match p.kernel {
        LjKernel::C6C12 { c6, c12 } => (c6, c12),
        LjKernel::SigmaEps { sig2, eps } => {
            let sig6 = sig2 * sig2 * sig2;
            let c6 = 4.0 * eps * sig6;
            (c6, c6 * sig6)
        }
    }
}

pub(crate) struct RowContribution {
    pub energy: f64,
    pub fi: Vec3,
    pub j_forces: Vec<(usize, Vec3)>,
    pub virial: [[f64; 3]; 3],
}

/// Evaluate a row `i`'s short-range pairs `(i, j)` (`j > i`) using 4-wide AVX2 batches
/// on `x86_64` (for `C6C12` potentials) or exact scalar evaluation.
pub(crate) fn eval_row_pairs<'a>(
    i: usize,
    ri: Vec3,
    cell: Cell,
    positions: &[Vec3],
    rc2: f64,
    candidates: &[usize],
    mut lookup_pot: impl FnMut(usize) -> Option<&'a Potential>,
) -> Result<RowContribution, String> {
    let mut energy = 0.0f64;
    let mut energy_corr = 0.0f64;
    let mut fi = [0.0f64; 3];
    let mut j_forces = Vec::with_capacity(candidates.len());
    let mut virial = [[0.0f64; 3]; 3];

    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512f") {
        let mut b_j = [0usize; 8];
        let mut b_dx = [0.0f64; 8];
        let mut b_dy = [0.0f64; 8];
        let mut b_dz = [0.0f64; 8];
        let mut b_c6 = [0.0f64; 8];
        let mut b_c12 = [0.0f64; 8];
        let mut b_shift = [0.0f64; 8];
        let mut b_start = [0.0f64; 8];
        let mut b_a = [0.0f64; 8];
        let mut b_b = [0.0f64; 8];
        let mut lane = 0usize;
        for &j in candidates {
            let Some(p) = lookup_pot(j) else { continue; };
            let d = image(cell, [ri[0] - positions[j][0], ri[1] - positions[j][1], ri[2] - positions[j][2]]);
            let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            if r2 >= rc2 { continue; }
            if r2 == 0.0 { return Err(format!("overlapping atoms {i} and {j}")); }
            if matches!(p.kernel, LjKernel::SigmaEps { .. }) {
                let (u, factor) = p.value(r2);
                let next = energy + u;
                energy_corr += if energy.abs() >= u.abs() { (energy - next) + u } else { (u - next) + energy };
                energy = next;
                let f = [factor * d[0], factor * d[1], factor * d[2]];
                for k in 0..3 {
                    fi[k] += f[k];
                    for r in 0..3 { virial[r][k] -= 0.5 * d[r] * f[k]; }
                }
                j_forces.push((j, f));
                continue;
            }
            let (c6, c12) = potential_c6_c12(p);
            b_j[lane] = j; b_dx[lane] = d[0]; b_dy[lane] = d[1]; b_dz[lane] = d[2];
            b_c6[lane] = c6; b_c12[lane] = c12; b_shift[lane] = p.shift;
            b_start[lane] = p.start; b_a[lane] = p.a; b_b[lane] = p.b;
            lane += 1;
            if lane == 8 {
                let (mut u_out, mut fx_out, mut fy_out, mut fz_out) = ([0.0; 8], [0.0; 8], [0.0; 8], [0.0; 8]);
                unsafe {
                    eval_8pairs_avx512f(&b_dx, &b_dy, &b_dz, &b_c6, &b_c12, &b_shift, &b_start, &b_a, &b_b, &mut u_out, &mut fx_out, &mut fy_out, &mut fz_out);
                }
                for m in 0..8 {
                    let u = u_out[m];
                    let next = energy + u;
                    energy_corr += if energy.abs() >= u.abs() { (energy - next) + u } else { (u - next) + energy };
                    energy = next;
                    let f = [fx_out[m], fy_out[m], fz_out[m]];
                    let dm = [b_dx[m], b_dy[m], b_dz[m]];
                    for k in 0..3 {
                        fi[k] += f[k];
                        for r in 0..3 { virial[r][k] -= 0.5 * dm[r] * f[k]; }
                    }
                    j_forces.push((b_j[m], f));
                }
                lane = 0;
            }
        }
        if lane > 0 {
            for m in lane..8 {
                b_dx[m] = 1.0; b_dy[m] = 0.0; b_dz[m] = 0.0; b_c6[m] = 0.0; b_c12[m] = 0.0;
                b_shift[m] = 0.0; b_start[m] = 10.0; b_a[m] = 0.0; b_b[m] = 0.0;
            }
            let (mut u_out, mut fx_out, mut fy_out, mut fz_out) = ([0.0; 8], [0.0; 8], [0.0; 8], [0.0; 8]);
            unsafe {
                eval_8pairs_avx512f(&b_dx, &b_dy, &b_dz, &b_c6, &b_c12, &b_shift, &b_start, &b_a, &b_b, &mut u_out, &mut fx_out, &mut fy_out, &mut fz_out);
            }
            for m in 0..lane {
                let u = u_out[m];
                let next = energy + u;
                energy_corr += if energy.abs() >= u.abs() { (energy - next) + u } else { (u - next) + energy };
                energy = next;
                let f = [fx_out[m], fy_out[m], fz_out[m]];
                let dm = [b_dx[m], b_dy[m], b_dz[m]];
                for k in 0..3 {
                    fi[k] += f[k];
                    for r in 0..3 { virial[r][k] -= 0.5 * dm[r] * f[k]; }
                }
                j_forces.push((b_j[m], f));
            }
        }
        return Ok(RowContribution { energy: energy + energy_corr, fi, j_forces, virial });
    }

    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        let mut b_j = [0usize; 4];
        let mut b_dx = [0.0f64; 4];
        let mut b_dy = [0.0f64; 4];
        let mut b_dz = [0.0f64; 4];
        let mut b_c6 = [0.0f64; 4];
        let mut b_c12 = [0.0f64; 4];
        let mut b_shift = [0.0f64; 4];
        let mut b_start = [0.0f64; 4];
        let mut b_a = [0.0f64; 4];
        let mut b_b = [0.0f64; 4];
        let mut lane = 0usize;

        for &j in candidates {
            let Some(p) = lookup_pot(j) else {
                continue;
            };
            let d = image(cell, [ri[0] - positions[j][0], ri[1] - positions[j][1], ri[2] - positions[j][2]]);
            let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            if r2 >= rc2 {
                continue;
            }
            if r2 == 0.0 {
                return Err(format!("overlapping atoms {i} and {j}"));
            }
            // For SigmaEps potentials preserve exact `(sig2 / r2).powi(3)` rounding path (`[FL-003]`);
            // batch C6C12 potentials 4-wide in YMM registers.
            if matches!(p.kernel, LjKernel::SigmaEps { .. }) {
                let (u, factor) = p.value(r2);
                let next = energy + u;
                energy_corr += if energy.abs() >= u.abs() {
                    (energy - next) + u
                } else {
                    (u - next) + energy
                };
                energy = next;
                let f = [factor * d[0], factor * d[1], factor * d[2]];
                for k in 0..3 {
                    fi[k] += f[k];
                    for r in 0..3 {
                        virial[r][k] -= 0.5 * d[r] * f[k];
                    }
                }
                j_forces.push((j, f));
                continue;
            }

            let (c6, c12) = potential_c6_c12(p);
            b_j[lane] = j;
            b_dx[lane] = d[0];
            b_dy[lane] = d[1];
            b_dz[lane] = d[2];
            b_c6[lane] = c6;
            b_c12[lane] = c12;
            b_shift[lane] = p.shift;
            b_start[lane] = p.start;
            b_a[lane] = p.a;
            b_b[lane] = p.b;
            lane += 1;

            if lane == 4 {
                let mut u_out = [0.0; 4];
                let mut fx_out = [0.0; 4];
                let mut fy_out = [0.0; 4];
                let mut fz_out = [0.0; 4];
                // SAFETY: guarded by `is_x86_feature_detected!("avx2")` above.
                unsafe {
                    eval_4pairs_avx2(
                        &b_dx, &b_dy, &b_dz, &b_c6, &b_c12, &b_shift, &b_start, &b_a, &b_b,
                        &mut u_out, &mut fx_out, &mut fy_out, &mut fz_out,
                    );
                }
                for m in 0..4 {
                    let u = u_out[m];
                    let next = energy + u;
                    energy_corr += if energy.abs() >= u.abs() {
                        (energy - next) + u
                    } else {
                        (u - next) + energy
                    };
                    energy = next;
                    let f = [fx_out[m], fy_out[m], fz_out[m]];
                    let dm = [b_dx[m], b_dy[m], b_dz[m]];
                    for k in 0..3 {
                        fi[k] += f[k];
                        for r in 0..3 {
                            virial[r][k] -= 0.5 * dm[r] * f[k];
                        }
                    }
                    j_forces.push((b_j[m], f));
                }
                lane = 0;
            }
        }

        if lane > 0 {
            // Pad unused lanes with safe dummy r=1.0 values and ignore their outputs.
            for m in lane..4 {
                b_dx[m] = 1.0;
                b_dy[m] = 0.0;
                b_dz[m] = 0.0;
                b_c6[m] = 0.0;
                b_c12[m] = 0.0;
                b_shift[m] = 0.0;
                b_start[m] = 10.0;
                b_a[m] = 0.0;
                b_b[m] = 0.0;
            }
            let mut u_out = [0.0; 4];
            let mut fx_out = [0.0; 4];
            let mut fy_out = [0.0; 4];
            let mut fz_out = [0.0; 4];
            // SAFETY: guarded by `is_x86_feature_detected!("avx2")` above.
            unsafe {
                eval_4pairs_avx2(
                    &b_dx, &b_dy, &b_dz, &b_c6, &b_c12, &b_shift, &b_start, &b_a, &b_b,
                    &mut u_out, &mut fx_out, &mut fy_out, &mut fz_out,
                );
            }
            for m in 0..lane {
                let u = u_out[m];
                let next = energy + u;
                energy_corr += if energy.abs() >= u.abs() {
                    (energy - next) + u
                } else {
                    (u - next) + energy
                };
                energy = next;
                let f = [fx_out[m], fy_out[m], fz_out[m]];
                let dm = [b_dx[m], b_dy[m], b_dz[m]];
                for k in 0..3 {
                    fi[k] += f[k];
                    for r in 0..3 {
                        virial[r][k] -= 0.5 * dm[r] * f[k];
                    }
                }
                j_forces.push((b_j[m], f));
            }
        }

        return Ok(RowContribution {
            energy: energy + energy_corr,
            fi,
            j_forces,
            virial,
        });
    }

    for &j in candidates {
        let Some(p) = lookup_pot(j) else {
            continue;
        };
        let d = image(cell, [ri[0] - positions[j][0], ri[1] - positions[j][1], ri[2] - positions[j][2]]);
        let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        if r2 >= rc2 {
            continue;
        }
        if r2 == 0.0 {
            return Err(format!("overlapping atoms {i} and {j}"));
        }
        let (u, factor) = p.value(r2);
        let next = energy + u;
        energy_corr += if energy.abs() >= u.abs() {
            (energy - next) + u
        } else {
            (u - next) + energy
        };
        energy = next;
        let f = [factor * d[0], factor * d[1], factor * d[2]];
        for k in 0..3 {
            fi[k] += f[k];
            for r in 0..3 {
                virial[r][k] -= 0.5 * d[r] * f[k];
            }
        }
        j_forces.push((j, f));
    }

    Ok(RowContribution {
        energy: energy + energy_corr,
        fi,
        j_forces,
        virial,
    })
}

/// Multi-core `rayon` single-point evaluation with deterministic row-ordered reduction.
pub fn evaluate_parallel(cell: Cell, positions: &[Vec3], lj: Lj) -> Result<SinglePoint, String> {
    let cell = validate(cell, positions, lj)?;
    let grid = Grid::new(cell, positions, lj.cutoff);
    let potential = Potential::new(lj);
    let rc2 = lj.cutoff * lj.cutoff;

    let rows: Result<Vec<RowContribution>, String> = (0..positions.len())
        .into_par_iter()
        .map(|i| {
            let mut candidates = Vec::new();
            grid.neighbors(i, &mut candidates);
            eval_row_pairs(i, positions[i], cell, positions, rc2, &candidates, |_| {
                Some(&potential)
            })
        })
        .collect();
    let rows = rows?;

    let mut out = SinglePoint::zeros(positions.len());
    let mut e_corr = 0.0f64;
    for (i, row) in rows.into_iter().enumerate() {
        let next = out.energy + row.energy;
        e_corr += if out.energy.abs() >= row.energy.abs() {
            (out.energy - next) + row.energy
        } else {
            (row.energy - next) + out.energy
        };
        out.energy = next;
        let _ = &row.fi;
        for k in 0..3 {
            for r in 0..3 {
                out.virial[r][k] += row.virial[r][k];
            }
        }
        for (j, fj) in row.j_forces {
            for k in 0..3 {
                out.forces[i][k] += fj[k];
                out.forces[j][k] -= fj[k];
            }
        }
    }
    out.energy += e_corr;
    out.checked()
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamol_core::{
        Modifier,
        nonbonded::{AtomType, Input},
    };

    #[test]
    fn parallel_and_avx2_c6c12_match_scalar_to_machine_precision() {
        let cell = Cell {
            diagonal: [3.4, 3.1, 3.6],
            tilt: [0.55, -0.30, 0.42],
        };
        let mut pos = Vec::new();
        let mut atypes = Vec::new();
        for iz in 0..5 {
            for iy in 0..5 {
                for ix in 0..5 {
                    pos.push([
                        0.2 + 0.62 * (ix as f64) + 0.02 * (iy as f64),
                        0.2 + 0.58 * (iy as f64) - 0.01 * (iz as f64),
                        0.2 + 0.65 * (iz as f64) + 0.03 * (ix as f64),
                    ]);
                    atypes.push((ix + iy + iz) % 2);
                }
            }
        }
        let lj = Lj {
            sigma: 0.34,
            epsilon: 0.85,
            cutoff: 1.10,
            modifier: Modifier::ForceSwitch { start: 0.85 },
        };
        let seq = crate::evaluate_scalar(cell, &pos, lj).unwrap();
        let par = evaluate_parallel(cell, &pos, lj).unwrap();
        assert!((seq.energy - par.energy).abs() < 1e-12);
        for (fa, fb) in seq.forces.iter().zip(&par.forces) {
            for k in 0..3 {
                assert!((fa[k] - fb[k]).abs() < 1e-12);
            }
        }

        // Also test C6C12 table path (exercises 4-wide AVX2 kernel on x86_64)
        let types = [
            AtomType { sigma: 0.34, epsilon: 0.85 },
            AtomType { sigma: 0.30, epsilon: 0.55 },
        ];
        let excl: Vec<Vec<usize>> = (0..pos.len()).map(|i| vec![i]).collect();
        let inp = Input {
            positions: &pos,
            types: &types,
            atom_types: &atypes,
            exclusions: &excl,
            pairs: &[],
            cutoff: 1.10,
            modifier: Modifier::ForceSwitch { start: 0.85 },
        };
        let comb_out = crate::molecular::evaluate_with_comb_rule(cell, &inp, 2).unwrap();
        let mut c6c12_mat = Vec::new();
        for a in &types {
            for b in &types {
                let s = 0.5 * (a.sigma + b.sigma);
                let e = (a.epsilon * b.epsilon).sqrt();
                let s6 = s.powi(6);
                c6c12_mat.push([4.0 * e * s6, 4.0 * e * s6 * s6]);
            }
        }
        let simd_out = crate::molecular::evaluate_with_pair_matrix(cell, &inp, &c6c12_mat, &[]).unwrap();
        assert!(
            (comb_out.regular.energy - simd_out.regular.energy).abs() < 1e-11,
            "E diff: {:e}",
            (comb_out.regular.energy - simd_out.regular.energy).abs()
        );
        for (fa, fb) in comb_out.regular.forces.iter().zip(&simd_out.regular.forces) {
            for k in 0..3 {
                assert!((fa[k] - fb[k]).abs() < 1e-11, "F diff: {:e}", (fa[k] - fb[k]).abs());
            }
        }
    }
}
