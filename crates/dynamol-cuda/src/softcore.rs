use crate::{TiledInteraction, evaluate_tiled_f64, evaluate_tiled_parameters};
use dynamol_core::{Cell, Lj, Modifier, SinglePoint, Vec3, validate};

/// Evaluate the softened Lennard-Jones potential with the input cutoff modifier.
pub fn evaluate_softcore(
    cell: Cell,
    positions: &[Vec3],
    lj: Lj,
    alpha: f64,
    lambda: f64,
) -> Result<SinglePoint, String> {
    if !(0.0..=1.0).contains(&alpha) || !(0.0..=1.0).contains(&lambda) {
        return Err("soft-core alpha and lambda must belong to [0, 1]".into());
    }
    let cell = validate(cell, positions, lj)?;
    if lambda == 0.0 || lj.epsilon == 0.0 {
        return Ok(SinglePoint::zeros(positions.len()));
    }
    let scaled = Lj {
        epsilon: lambda * lj.epsilon,
        ..lj
    };
    let offset = alpha * (1.0 - lambda);
    if offset == 0.0 {
        return evaluate_tiled_f64(cell, positions, scaled);
    }
    let potential = softcore_parameters(cell, scaled, offset)?;
    evaluate_tiled_parameters(
        cell,
        positions,
        lj.cutoff,
        &potential,
        TiledInteraction::SoftCore,
    )
}

fn softcore_parameters(cell: Cell, scaled: Lj, offset: f64) -> Result<[f64; 14], String> {
    let [ax, by, cz] = cell.diagonal;
    let [bx, cx, cy] = cell.tilt;
    let rc = scaled.cutoff;
    let mut start = rc;
    let (mut a, mut b, mut shift) = (0.0, 0.0, 0.0);
    if !matches!(scaled.modifier, Modifier::Plain) {
        let s = (rc / scaled.sigma).powi(6);
        let inv = 1.0 / (offset + s);
        let scale = 4.0 * scaled.epsilon;
        shift = scale * inv * (inv - 1.0);
        if let Modifier::ForceSwitch { start: r1 } = scaled.modifier {
            start = r1;
            // Let g(D) = (2-D)/D^3 and F(r) = 6*C*s*g(D)/r.
            let g = inv * inv * (2.0 * inv - 1.0);
            let dg = 2.0 * inv.powi(3) * (1.0 - 3.0 * inv);
            let f = 6.0 * scale * s * g / rc;
            let slope = 6.0 * scale * s * (5.0 * g + 6.0 * s * dg) / rc.powi(2);
            // The radial correction A*x^2+B*x^3 sets F and F' to zero at rc.
            let width = rc - start;
            a = (width * slope - 3.0 * f) / width.powi(2);
            b = (2.0 * f - width * slope) / width.powi(3);
            shift -= a * width.powi(3) / 3.0 + b * width.powi(4) / 4.0;
        }
    }
    let values = [
        ax,
        by,
        cz,
        bx,
        cx,
        cy,
        scaled.sigma,
        scaled.epsilon,
        rc,
        start,
        a,
        b,
        shift,
        offset,
    ];
    if !values.iter().all(|v| v.is_finite())
        || !(0.0 < rc.powi(2) && rc.powi(2).is_finite())
        || !(0.0 < scaled.sigma.powi(2) && scaled.sigma.powi(2).is_finite())
    {
        return Err("unrepresentable CUDA soft-core parameters".into());
    }
    Ok(values)
}
