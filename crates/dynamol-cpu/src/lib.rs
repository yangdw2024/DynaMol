//! f64 single-point engine with periodic fractional-space cell lists.
pub mod alchemical;
pub mod bonded;
pub mod engine;
pub mod ensemble;
pub mod film;
pub mod lincs;
pub mod metad;
pub mod molecular;
pub mod nve;
pub mod settle;
pub mod simd_lj;
pub mod spme;
pub mod vsite;
use dynamol_core::{Cell, Lj, Modifier, SinglePoint, Vec3, validate};
use std::collections::HashMap;

struct Grid {
    count: [i64; 3],
    keys: Vec<[i64; 3]>,
    bins: HashMap<[i64; 3], Vec<usize>>,
}

impl Grid {
    fn new(cell: Cell, positions: &[Vec3], cutoff: f64) -> Self {
        // For any in-cutoff Cartesian displacement, fractional component k
        // is bounded by rc * norm(row k of H^-1). One bin halo suffices.
        let inverse_columns: [Vec3; 3] = std::array::from_fn(|k| {
            let mut e = [0.0; 3];
            e[k] = 1.0;
            cell.fractional(e)
        });
        let count = std::array::from_fn(|k| {
            let norm = inverse_columns
                .iter()
                .map(|v| v[k] * v[k])
                .sum::<f64>()
                .sqrt();
            (1.0 / (norm * cutoff))
                .floor()
                .clamp(1.0, positions.len() as f64) as i64
        });
        let mut bins = HashMap::<_, Vec<_>>::new();
        let mut keys = Vec::with_capacity(positions.len());
        for (i, r) in positions.iter().enumerate() {
            let s = cell.fractional(*r);
            let key = std::array::from_fn(|k| {
                (((s[k] - s[k].floor()) * count[k] as f64) as i64).min(count[k] - 1)
            });
            bins.entry(key).or_default().push(i);
            keys.push(key);
        }
        Self { count, keys, bins }
    }

    fn neighbors(&self, i: usize, candidates: &mut Vec<usize>) {
        // On one- and two-bin axes, periodic images share neighbor bins.
        // Enumerate the distinct indices on each axis before taking their product.
        let axes = std::array::from_fn::<_, 3, _>(|k| {
            let current = self.keys[i][k];
            let count = self.count[k];
            let next = if current == count - 1 { 0 } else { current + 1 };
            let previous = if current == 0 { count - 1 } else { current - 1 };
            [current, next, previous]
        });
        let lengths = self.count.map(|n| n.min(3) as usize);
        candidates.clear();
        for &x in &axes[0][..lengths[0]] {
            for &y in &axes[1][..lengths[1]] {
                for &z in &axes[2][..lengths[2]] {
                    if let Some(atoms) = self.bins.get(&[x, y, z]) {
                        candidates.extend(atoms.iter().copied().filter(|&j| j > i));
                    }
                }
            }
        }
        candidates.sort_unstable();
    }
}

fn image(cell: Cell, d: Vec3) -> Vec3 {
    let center = cell.fractional(d).map(f64::round);
    let base = cell.cartesian(center);
    let initial: Vec3 = std::array::from_fn(|k| d[k] - base[k]);
    if cell.tilt == [0.0; 3] {
        return initial;
    }
    let mut best = initial;
    let mut best_sq = best.iter().map(|x| x * x).sum::<f64>();
    for x in -1..=1 {
        for y in -1..=1 {
            for z in -1..=1 {
                let shift = cell.cartesian([x as f64, y as f64, z as f64]);
                let v: Vec3 = std::array::from_fn(|k| initial[k] - shift[k]);
                let sq = v.iter().map(|a| a * a).sum();
                if sq < best_sq {
                    best_sq = sq;
                    best = v;
                }
            }
        }
    }
    best
}

// Combined polynomial correction for the two signed LJ powers.
// Stores the radial-force coefficients and the constant energy shift.
#[derive(Clone, Copy)]
pub(crate) enum LjKernel {
    SigmaEps { sig2: f64, eps: f64 },
    C6C12 { c6: f64, c12: f64 },
}

pub(crate) struct Potential {
    pub(crate) lj: Lj,
    pub(crate) kernel: LjKernel,
    pub(crate) start: f64,
    pub(crate) a: f64,
    pub(crate) b: f64,
    pub(crate) shift: f64,
}

impl Potential {
    pub(crate) fn new(lj: Lj) -> Self {
        let rc = lj.cutoff;
        let mut p = Self {
            lj,
            kernel: LjKernel::SigmaEps {
                sig2: lj.sigma * lj.sigma,
                eps: lj.epsilon,
            },
            start: rc,
            a: 0.0,
            b: 0.0,
            shift: 0.0,
        };
        if matches!(lj.modifier, Modifier::Plain) {
            return p;
        }
        let ratio6 = (lj.sigma / rc).powi(6);
        p.shift = 4.0 * lj.epsilon * ratio6 * (ratio6 - 1.0);
        if let Modifier::ForceSwitch { start } = lj.modifier {
            p.start = start;
            let w = rc - start;
            for (n, u) in [
                (12.0, 4.0 * lj.epsilon * ratio6 * ratio6),
                (6.0, -4.0 * lj.epsilon * ratio6),
            ] {
                // Enforce F(rc)=0 and F'(rc)=0 for the signed power.
                let f = n * u / rc;
                let slope = -(n + 1.0) * f / rc;
                p.a += (w * slope - 3.0 * f) / (w * w);
                p.b += (2.0 * f - w * slope) / w.powi(3);
            }
            p.shift -= p.a * w.powi(3) / 3.0 + p.b * w.powi(4) / 4.0;
        }
        p
    }

    pub(crate) fn from_c6_c12(c6: f64, c12: f64, cutoff: f64, modifier: Modifier) -> Self {
        let rc = cutoff;
        let lj = Lj {
            sigma: 0.0,
            epsilon: 0.0,
            cutoff,
            modifier,
        };
        let mut p = Self {
            lj,
            kernel: LjKernel::C6C12 { c6, c12 },
            start: rc,
            a: 0.0,
            b: 0.0,
            shift: 0.0,
        };
        if matches!(modifier, Modifier::Plain) {
            return p;
        }
        let rc6 = rc.powi(6);
        let u12 = c12 / (rc6 * rc6);
        let u6 = -c6 / rc6;
        p.shift = u12 + u6;
        if let Modifier::ForceSwitch { start } = modifier {
            p.start = start;
            let w = rc - start;
            for (n, u) in [(12.0, u12), (6.0, u6)] {
                let f = n * u / rc;
                let slope = -(n + 1.0) * f / rc;
                p.a += (w * slope - 3.0 * f) / (w * w);
                p.b += (2.0 * f - w * slope) / w.powi(3);
            }
            p.shift -= p.a * w.powi(3) / 3.0 + p.b * w.powi(4) / 4.0;
        }
        p
    }

    pub(crate) fn value(&self, r2: f64) -> (f64, f64) {
        let r = r2.sqrt();
        let x = (r - self.start).max(0.0);
        let (u_base, f_base) = match self.kernel {
            LjKernel::SigmaEps { sig2, eps } => {
                let q = (sig2 / r2).powi(3);
                let u6 = 4.0 * eps * q;
                (u6 * (q - 1.0), 6.0 * u6 * (2.0 * q - 1.0) / r2)
            }
            LjKernel::C6C12 { c6, c12 } => {
                let inv_r2 = 1.0 / r2;
                let inv_r6 = inv_r2 * inv_r2 * inv_r2;
                (
                    (c12 * inv_r6 - c6) * inv_r6,
                    (12.0 * c12 * inv_r6 - 6.0 * c6) * inv_r6 * inv_r2,
                )
            }
        };
        let u = u_base - self.shift - x.powi(3) * (self.a / 3.0 + x * self.b / 4.0);
        let factor = f_base + x * x * (self.a + x * self.b) / r;
        (u, factor)
    }
}

pub fn evaluate(cell: Cell, positions: &[Vec3], lj: Lj) -> Result<SinglePoint, String> {
    if positions.len() >= 128 && rayon::current_num_threads() > 1 {
        return simd_lj::evaluate_parallel(cell, positions, lj);
    }
    evaluate_scalar(cell, positions, lj)
}

pub fn evaluate_scalar(cell: Cell, positions: &[Vec3], lj: Lj) -> Result<SinglePoint, String> {
    let cell = validate(cell, positions, lj)?;
    let grid = Grid::new(cell, positions, lj.cutoff);
    let potential = Potential::new(lj);
    let mut out = SinglePoint::zeros(positions.len());
    // Neumaier summation retains low terms when attractive and repulsive energies cancel.
    let mut energy_correction = 0.0;
    let mut candidates = Vec::new();
    for (i, ri) in positions.iter().enumerate() {
        grid.neighbors(i, &mut candidates);
        for &j in &candidates {
            let d = image(cell, std::array::from_fn(|k| ri[k] - positions[j][k]));
            let r2: f64 = d.iter().map(|x| x * x).sum();
            if r2 >= lj.cutoff * lj.cutoff {
                continue;
            }
            if r2 == 0.0 {
                return Err(format!("overlapping atoms {i} and {j}"));
            }
            let (u, factor) = potential.value(r2);
            let next = out.energy + u;
            energy_correction += if out.energy.abs() >= u.abs() {
                (out.energy - next) + u
            } else {
                (u - next) + out.energy
            };
            out.energy = next;
            let force = d.map(|x| factor * x);
            for (k, &f) in force.iter().enumerate() {
                out.forces[i][k] += f;
                out.forces[j][k] -= f;
                for (row, &offset) in out.virial.iter_mut().zip(&d) {
                    row[k] -= 0.5 * offset * f;
                }
            }
        }
    }
    out.energy += energy_correction;
    out.checked()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_neighbors_match_cyclic_distance_with_sorted_unique_atom_indices() {
        for count in [[1, 1, 1], [1, 2, 3], [4, 1, 2], [2, 3, 5], [4, 4, 4]] {
            let mut keys = Vec::new();
            for z in 0..count[2] {
                for y in 0..count[1] {
                    for x in 0..count[0] {
                        keys.push([x, y, z]);
                    }
                }
            }
            // Different atom indices can occupy the same bin.
            keys.extend_from_within(..);
            let mut bins = HashMap::<_, Vec<_>>::new();
            for (i, &key) in keys.iter().enumerate() {
                bins.entry(key).or_default().push(i);
            }
            let grid = Grid { count, keys, bins };
            let mut actual = Vec::new();
            for (i, a) in grid.keys.iter().enumerate() {
                let expected: Vec<_> = (i + 1..grid.keys.len())
                    .filter(|&j| {
                        (0..3).all(|k| {
                            let d = (a[k] - grid.keys[j][k]).abs();
                            d.min(count[k] - d) <= 1
                        })
                    })
                    .collect();
                grid.neighbors(i, &mut actual);
                assert_eq!(actual, expected, "bin counts {count:?}, atom {i}");
            }
        }
    }
}
