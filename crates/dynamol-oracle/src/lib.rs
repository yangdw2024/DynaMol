//! Independent direct sum. No bins, neighbor lists or production cutoff tables.
pub mod molecular;
use dynamol_core::{Cell, Lj, Modifier, SinglePoint, Vec3, validate};

/// Outside the cutoff no image contributes. Since 2 rc < each diagonal,
/// at most one z plane, then one y row, then one x site can contribute.
/// Back substitution finds that candidate even for very skewed cells.
fn candidate(cell: Cell, mut d: Vec3) -> Vec3 {
    for k in (0..3).rev() {
        let n = (d[k] / cell.diagonal[k]).round();
        let mut image = [0.0; 3];
        image[k] = n;
        let shift = cell.cartesian(image);
        for a in 0..=k {
            d[a] -= shift[a];
        }
    }
    d
}

/// Inverse-power energy and the added radial force from switching.
/// The unmodified LJ force is evaluated directly from r squared below.
fn power_term(p: i32, r: f64, rc: f64, modifier: Modifier) -> (f64, f64) {
    let n = f64::from(p);
    let base = r.powi(-p);
    match modifier {
        Modifier::Plain => (base, 0.0),
        Modifier::PotentialShift => (base - rc.powi(-p), 0.0),
        Modifier::ForceSwitch { start } => {
            let width = rc - start;
            let a = -n * ((n + 4.0) * rc - (n + 1.0) * start) / (rc.powi(p + 2) * width.powi(2));
            let b = n * ((n + 3.0) * rc - (n + 1.0) * start) / (rc.powi(p + 2) * width.powi(3));
            let c = rc.powi(-p) - a * width.powi(3) / 3.0 - b * width.powi(4) / 4.0;
            let x = (r - start).max(0.0);
            (
                base - c - a * x.powi(3) / 3.0 - b * x.powi(4) / 4.0,
                a * x * x + b * x.powi(3),
            )
        }
    }
}

pub fn evaluate(cell: Cell, positions: &[Vec3], lj: Lj) -> Result<SinglePoint, String> {
    let cell = validate(cell, positions, lj)?;
    let mut out = SinglePoint::zeros(positions.len());
    let c6 = 4.0 * lj.epsilon * lj.sigma.powi(6);
    let c12 = 4.0 * lj.epsilon * lj.sigma.powi(12);
    for (i, ri) in positions.iter().enumerate() {
        for (j, rj) in positions.iter().enumerate().skip(i + 1) {
            let d = candidate(cell, std::array::from_fn(|k| ri[k] - rj[k]));
            let r2 = d.iter().map(|v| v * v).sum::<f64>();
            let r = r2.sqrt();
            if r >= lj.cutoff {
                continue;
            }
            if r == 0.0 {
                return Err(format!("overlapping atoms {i} and {j}"));
            }
            let (u6, f6) = power_term(6, r, lj.cutoff, lj.modifier);
            let (u12, f12) = power_term(12, r, lj.cutoff, lj.modifier);
            out.energy += c12 * u12 - c6 * u6;
            // q = (sigma/r)^6. Avoid raising a rounded sqrt(r2) to high powers.
            let q = (lj.sigma * lj.sigma / r2).powi(3);
            let attraction = 4.0 * lj.epsilon * q;
            let factor = 6.0 * attraction * (2.0 * q - 1.0) / r2 + (c12 * f12 - c6 * f6) / r;
            for k in 0..3 {
                let force = factor * d[k];
                out.forces[i][k] += force;
                out.forces[j][k] -= force;
                for (l, x) in d.iter().enumerate() {
                    out.virial[l][k] -= 0.5 * x * force;
                }
            }
        }
    }
    out.checked()
}
