#![allow(clippy::needless_range_loop)]
//! `[ virtual_sites2 | virtual_sites3 | virtual_sites4 ]` position reconstruction, chain-rule force
//! redistribution, and symmetric virial transfer in pure `f64` with full triclinic MIC.

use dynamol_core::{Cell, Vec3};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VSiteKind {
    /// `[ virtual_sites2 ] funct = 1` (2): `r_v = r_i + a * r_ij`
    TwoLinear { i: usize, j: usize, a: f64 },
    /// `[ virtual_sites2 ] funct = 2` (2fd): `r_v = r_i + d * unit(r_ij)`
    TwoFixedDist { i: usize, j: usize, d: f64 },
    /// `[ virtual_sites3 ] funct = 1` (3): `r_v = r_i + a * r_ij + b * r_ik`
    ThreeLinear { i: usize, j: usize, k: usize, a: f64, b: f64 },
    /// `[ virtual_sites3 ] funct = 2` (3fd): `r_v = r_i + d * unit((1 - a) * r_ij + a * r_ik)`
    ThreeFixedDist { i: usize, j: usize, k: usize, a: f64, d: f64 },
    /// `[ virtual_sites3 ] funct = 4` (3out): `r_v = r_i + a * r_ij + b * r_ik + c * (r_ij x r_ik)`
    ThreeOutOfPlane { i: usize, j: usize, k: usize, a: f64, b: f64, c: f64 },
    /// `[ virtual_sites4 ] funct = 2` (4fdn): `r_v = r_i + c * unit((a * r_ik - r_ij) x (b * r_il - r_ij))`
    FourFixedDistNormal {
        i: usize,
        j: usize,
        k: usize,
        l: usize,
        a: f64,
        b: f64,
        c: f64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VirtualSite {
    pub vsite: usize,
    pub kind: VSiteKind,
}

impl VirtualSite {
    pub fn constructing_atoms(&self) -> [Option<usize>; 4] {
        match self.kind {
            VSiteKind::TwoLinear { i, j, .. } | VSiteKind::TwoFixedDist { i, j, .. } => {
                [Some(i), Some(j), None, None]
            }
            VSiteKind::ThreeLinear { i, j, k, .. }
            | VSiteKind::ThreeFixedDist { i, j, k, .. }
            | VSiteKind::ThreeOutOfPlane { i, j, k, .. } => [Some(i), Some(j), Some(k), None],
            VSiteKind::FourFixedDistNormal { i, j, k, l, .. } => {
                [Some(i), Some(j), Some(k), Some(l)]
            }
        }
    }

    pub fn remap(&self, old_to_new: &[Option<usize>]) -> Option<Self> {
        let nv = old_to_new.get(self.vsite).copied().flatten()?;
        let kind = match self.kind {
            VSiteKind::TwoLinear { i, j, a } => VSiteKind::TwoLinear {
                i: old_to_new.get(i).copied().flatten()?,
                j: old_to_new.get(j).copied().flatten()?,
                a,
            },
            VSiteKind::TwoFixedDist { i, j, d } => VSiteKind::TwoFixedDist {
                i: old_to_new.get(i).copied().flatten()?,
                j: old_to_new.get(j).copied().flatten()?,
                d,
            },
            VSiteKind::ThreeLinear { i, j, k, a, b } => VSiteKind::ThreeLinear {
                i: old_to_new.get(i).copied().flatten()?,
                j: old_to_new.get(j).copied().flatten()?,
                k: old_to_new.get(k).copied().flatten()?,
                a,
                b,
            },
            VSiteKind::ThreeFixedDist { i, j, k, a, d } => VSiteKind::ThreeFixedDist {
                i: old_to_new.get(i).copied().flatten()?,
                j: old_to_new.get(j).copied().flatten()?,
                k: old_to_new.get(k).copied().flatten()?,
                a,
                d,
            },
            VSiteKind::ThreeOutOfPlane { i, j, k, a, b, c } => VSiteKind::ThreeOutOfPlane {
                i: old_to_new.get(i).copied().flatten()?,
                j: old_to_new.get(j).copied().flatten()?,
                k: old_to_new.get(k).copied().flatten()?,
                a,
                b,
                c,
            },
            VSiteKind::FourFixedDistNormal { i, j, k, l, a, b, c } => {
                VSiteKind::FourFixedDistNormal {
                    i: old_to_new.get(i).copied().flatten()?,
                    j: old_to_new.get(j).copied().flatten()?,
                    k: old_to_new.get(k).copied().flatten()?,
                    l: old_to_new.get(l).copied().flatten()?,
                    a,
                    b,
                    c,
                }
            }
        };
        Some(Self { vsite: nv, kind })
    }
}

#[derive(Debug, Clone, Default)]
pub struct VSiteSystem {
    pub sites: Vec<VirtualSite>,
}

impl VSiteSystem {
    pub fn new(sites: Vec<VirtualSite>, masses: &[f64]) -> Result<Self, String> {
        let n = masses.len();
        let mut is_target = vec![false; n];
        for (idx, s) in sites.iter().enumerate() {
            if s.vsite >= n {
                return Err(format!("virtual_sites entry {idx} target {} out of bounds", s.vsite));
            }
            let mut active = [s.vsite; 5];
            for (active_len, c) in (1usize..).zip(s.constructing_atoms().into_iter().flatten()) {
                if c >= n {
                    return Err(format!("virtual_sites entry {idx} atom {c} out of bounds"));
                }
                if active[..active_len].contains(&c) {
                    return Err(format!("virtual_sites entry {idx} has duplicate atom indices"));
                }
                active[active_len] = c;
            }
            if is_target[s.vsite] {
                return Err(format!(
                    "virtual_sites entry {idx} targets atom {} more than once",
                    s.vsite
                ));
            }
            if masses[s.vsite] != 0.0 {
                return Err(format!(
                    "virtual_sites entry {idx} target atom {} must have zero mass (got {})",
                    s.vsite, masses[s.vsite]
                ));
            }
            is_target[s.vsite] = true;
            match s.kind {
                VSiteKind::TwoLinear { a, .. } => {
                    if !a.is_finite() {
                        return Err(format!("virtual_sites2/1 entry {idx} non-finite params"));
                    }
                }
                VSiteKind::TwoFixedDist { d, .. } => {
                    if !d.is_finite() || d == 0.0 {
                        return Err(format!("virtual_sites2/2 entry {idx} invalid params"));
                    }
                }
                VSiteKind::ThreeLinear { a, b, .. } => {
                    if !a.is_finite() || !b.is_finite() {
                        return Err(format!("virtual_sites3/1 entry {idx} non-finite params"));
                    }
                }
                VSiteKind::ThreeFixedDist { a, d, .. } => {
                    if !a.is_finite() || !d.is_finite() || d <= 0.0 {
                        return Err(format!("virtual_sites3/2 entry {idx} invalid params"));
                    }
                }
                VSiteKind::ThreeOutOfPlane { a, b, c, .. } => {
                    if !a.is_finite() || !b.is_finite() || !c.is_finite() {
                        return Err(format!("virtual_sites3/4 entry {idx} non-finite params"));
                    }
                }
                VSiteKind::FourFixedDistNormal { a, b, c, .. } => {
                    if !a.is_finite() || !b.is_finite() || !c.is_finite() {
                        return Err(format!("virtual_sites4/2 entry {idx} non-finite params"));
                    }
                }
            }
        }
        for (idx, s) in sites.iter().enumerate() {
            for c in s.constructing_atoms().into_iter().flatten() {
                if is_target[c] {
                    return Err(format!(
                        "virtual_sites entry {idx} constructing atom cannot itself be a virtual site"
                    ));
                }
                if !masses[c].is_finite() || masses[c] <= 0.0 {
                    return Err(format!(
                        "virtual_sites entry {idx} constructing atom {c} must have positive mass"
                    ));
                }
            }
        }
        Ok(Self { sites })
    }

    pub fn is_empty(&self) -> bool {
        self.sites.is_empty()
    }

    /// Reconstruct all virtual site positions `pos[vsite]` from constructing atoms.
    pub fn construct_positions(&self, cell: Cell, pos: &mut [Vec3]) -> Result<(), String> {
        for (idx, s) in self.sites.iter().enumerate() {
            match s.kind {
                VSiteKind::TwoLinear { i, j, a } => {
                    let ri = pos[i];
                    let rij = mic_vec(cell, pos[j], ri);
                    pos[s.vsite] = [ri[0] + a * rij[0], ri[1] + a * rij[1], ri[2] + a * rij[2]];
                }
                VSiteKind::TwoFixedDist { i, j, d } => {
                    let ri = pos[i];
                    let rij = mic_vec(cell, pos[j], ri);
                    let norm_u = (rij[0] * rij[0] + rij[1] * rij[1] + rij[2] * rij[2]).sqrt();
                    if !(norm_u > 1e-12 && norm_u.is_finite()) {
                        return Err(format!(
                            "virtual_sites2/2 entry {idx} degenerate constructing geometry"
                        ));
                    }
                    let sc = d / norm_u;
                    pos[s.vsite] = [ri[0] + sc * rij[0], ri[1] + sc * rij[1], ri[2] + sc * rij[2]];
                }
                VSiteKind::ThreeLinear { i, j, k, a, b } => {
                    let ri = pos[i];
                    let rij = mic_vec(cell, pos[j], ri);
                    let rik = mic_vec(cell, pos[k], ri);
                    pos[s.vsite] = [
                        ri[0] + a * rij[0] + b * rik[0],
                        ri[1] + a * rij[1] + b * rik[1],
                        ri[2] + a * rij[2] + b * rik[2],
                    ];
                }
                VSiteKind::ThreeFixedDist { i, j, k, a, d } => {
                    let ri = pos[i];
                    let rij = mic_vec(cell, pos[j], ri);
                    let rik = mic_vec(cell, pos[k], ri);
                    let u = [
                        (1.0 - a) * rij[0] + a * rik[0],
                        (1.0 - a) * rij[1] + a * rik[1],
                        (1.0 - a) * rij[2] + a * rik[2],
                    ];
                    let norm_u = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
                    if !(norm_u > 1e-12 && norm_u.is_finite()) {
                        return Err(format!(
                            "virtual_sites3/2 entry {idx} degenerate constructing geometry"
                        ));
                    }
                    let sc = d / norm_u;
                    pos[s.vsite] = [ri[0] + sc * u[0], ri[1] + sc * u[1], ri[2] + sc * u[2]];
                }
                VSiteKind::ThreeOutOfPlane { i, j, k, a, b, c } => {
                    let ri = pos[i];
                    let rij = mic_vec(cell, pos[j], ri);
                    let rik = mic_vec(cell, pos[k], ri);
                    let w = cross(rij, rik);
                    pos[s.vsite] = [
                        ri[0] + a * rij[0] + b * rik[0] + c * w[0],
                        ri[1] + a * rij[1] + b * rik[1] + c * w[1],
                        ri[2] + a * rij[2] + b * rik[2] + c * w[2],
                    ];
                }
                VSiteKind::FourFixedDistNormal { i, j, k, l, a, b, c } => {
                    let ri = pos[i];
                    let rij = mic_vec(cell, pos[j], ri);
                    let rik = mic_vec(cell, pos[k], ri);
                    let ril = mic_vec(cell, pos[l], ri);
                    let rja = [a * rik[0] - rij[0], a * rik[1] - rij[1], a * rik[2] - rij[2]];
                    let rjb = [b * ril[0] - rij[0], b * ril[1] - rij[1], b * ril[2] - rij[2]];
                    let w = cross(rja, rjb);
                    let norm_w = (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt();
                    if !(norm_w > 1e-12 && norm_w.is_finite()) {
                        return Err(format!(
                            "virtual_sites4/2 entry {idx} degenerate constructing geometry"
                        ));
                    }
                    let sc = c / norm_w;
                    pos[s.vsite] = [ri[0] + sc * w[0], ri[1] + sc * w[1], ri[2] + sc * w[2]];
                }
            }
        }
        Ok(())
    }

    /// Redistribute forces from virtual sites onto constructing atoms via the exact
    /// chain-rule Jacobian, zero `forces[vsite]`, and apply exact symmetric virial transfer.
    pub fn redistribute_forces(
        &self,
        cell: Cell,
        pos: &[Vec3],
        forces: &mut [Vec3],
        virial: &mut [[f64; 3]; 3],
    ) -> Result<(), String> {
        let add_virial_transfer = |vir: &mut [[f64; 3]; 3], dv: Vec3, fv: Vec3, terms: &[(Vec3, Vec3)]| {
            for alpha in 0..3 {
                for beta in 0..3 {
                    let mut t_ab = -dv[alpha] * fv[beta];
                    let mut t_ba = -dv[beta] * fv[alpha];
                    for &(r_vec, df_vec) in terms {
                        t_ab += r_vec[alpha] * df_vec[beta];
                        t_ba += r_vec[beta] * df_vec[alpha];
                    }
                    vir[alpha][beta] -= 0.25 * (t_ab + t_ba);
                }
            }
        };

        for (idx, s) in self.sites.iter().enumerate() {
            let fv = forces[s.vsite];
            forces[s.vsite] = [0.0, 0.0, 0.0];
            match s.kind {
                VSiteKind::TwoLinear { i, j, a } => {
                    let dfj = [a * fv[0], a * fv[1], a * fv[2]];
                    let dfi = [fv[0] - dfj[0], fv[1] - dfj[1], fv[2] - dfj[2]];
                    for axis in 0..3 {
                        forces[i][axis] += dfi[axis];
                        forces[j][axis] += dfj[axis];
                    }
                }
                VSiteKind::TwoFixedDist { i, j, d } => {
                    let ri = pos[i];
                    let rij = mic_vec(cell, pos[j], ri);
                    let norm_u = (rij[0] * rij[0] + rij[1] * rij[1] + rij[2] * rij[2]).sqrt();
                    if !(norm_u > 1e-12 && norm_u.is_finite()) {
                        return Err(format!(
                            "virtual_sites2/2 entry {idx} degenerate constructing geometry"
                        ));
                    }
                    let inv_l = 1.0 / norm_u;
                    let uhat = [rij[0] * inv_l, rij[1] * inv_l, rij[2] * inv_l];
                    let udf = uhat[0] * fv[0] + uhat[1] * fv[1] + uhat[2] * fv[2];
                    let sc = d * inv_l;
                    let dfj = [
                        sc * (fv[0] - udf * uhat[0]),
                        sc * (fv[1] - udf * uhat[1]),
                        sc * (fv[2] - udf * uhat[2]),
                    ];
                    let dfi = [fv[0] - dfj[0], fv[1] - dfj[1], fv[2] - dfj[2]];
                    for axis in 0..3 {
                        forces[i][axis] += dfi[axis];
                        forces[j][axis] += dfj[axis];
                    }
                    let dv = [d * uhat[0], d * uhat[1], d * uhat[2]];
                    add_virial_transfer(virial, dv, fv, &[(rij, dfj)]);
                }
                VSiteKind::ThreeLinear { i, j, k, a, b } => {
                    let dfj = [a * fv[0], a * fv[1], a * fv[2]];
                    let dfk = [b * fv[0], b * fv[1], b * fv[2]];
                    let dfi = [
                        fv[0] - dfj[0] - dfk[0],
                        fv[1] - dfj[1] - dfk[1],
                        fv[2] - dfj[2] - dfk[2],
                    ];
                    for axis in 0..3 {
                        forces[i][axis] += dfi[axis];
                        forces[j][axis] += dfj[axis];
                        forces[k][axis] += dfk[axis];
                    }
                }
                VSiteKind::ThreeFixedDist { i, j, k, a, d } => {
                    let ri = pos[i];
                    let rij = mic_vec(cell, pos[j], ri);
                    let rik = mic_vec(cell, pos[k], ri);
                    let u = [
                        (1.0 - a) * rij[0] + a * rik[0],
                        (1.0 - a) * rij[1] + a * rik[1],
                        (1.0 - a) * rij[2] + a * rik[2],
                    ];
                    let norm_u = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
                    if !(norm_u > 1e-12 && norm_u.is_finite()) {
                        return Err(format!(
                            "virtual_sites3/2 entry {idx} degenerate constructing geometry"
                        ));
                    }
                    let inv_l = 1.0 / norm_u;
                    let uhat = [u[0] * inv_l, u[1] * inv_l, u[2] * inv_l];
                    let udf = uhat[0] * fv[0] + uhat[1] * fv[1] + uhat[2] * fv[2];
                    let sc = d * inv_l;
                    let fu = [
                        sc * (fv[0] - udf * uhat[0]),
                        sc * (fv[1] - udf * uhat[1]),
                        sc * (fv[2] - udf * uhat[2]),
                    ];
                    let dfj = [(1.0 - a) * fu[0], (1.0 - a) * fu[1], (1.0 - a) * fu[2]];
                    let dfk = [a * fu[0], a * fu[1], a * fu[2]];
                    let dfi = [
                        fv[0] - dfj[0] - dfk[0],
                        fv[1] - dfj[1] - dfk[1],
                        fv[2] - dfj[2] - dfk[2],
                    ];
                    for axis in 0..3 {
                        forces[i][axis] += dfi[axis];
                        forces[j][axis] += dfj[axis];
                        forces[k][axis] += dfk[axis];
                    }
                    let dv = [d * uhat[0], d * uhat[1], d * uhat[2]];
                    add_virial_transfer(virial, dv, fv, &[(rij, dfj), (rik, dfk)]);
                }
                VSiteKind::ThreeOutOfPlane { i, j, k, a, b, c } => {
                    let ri = pos[i];
                    let rij = mic_vec(cell, pos[j], ri);
                    let rik = mic_vec(cell, pos[k], ri);
                    let w = cross(rij, rik);
                    let dv = [
                        a * rij[0] + b * rik[0] + c * w[0],
                        a * rij[1] + b * rik[1] + c * w[1],
                        a * rij[2] + b * rik[2] + c * w[2],
                    ];
                    let rik_x_f = cross(rik, fv);
                    let rij_x_f = cross(rij, fv);
                    let dfj = [
                        a * fv[0] + c * rik_x_f[0],
                        a * fv[1] + c * rik_x_f[1],
                        a * fv[2] + c * rik_x_f[2],
                    ];
                    let dfk = [
                        b * fv[0] - c * rij_x_f[0],
                        b * fv[1] - c * rij_x_f[1],
                        b * fv[2] - c * rij_x_f[2],
                    ];
                    let dfi = [
                        fv[0] - dfj[0] - dfk[0],
                        fv[1] - dfj[1] - dfk[1],
                        fv[2] - dfj[2] - dfk[2],
                    ];
                    for axis in 0..3 {
                        forces[i][axis] += dfi[axis];
                        forces[j][axis] += dfj[axis];
                        forces[k][axis] += dfk[axis];
                    }
                    add_virial_transfer(virial, dv, fv, &[(rij, dfj), (rik, dfk)]);
                }
                VSiteKind::FourFixedDistNormal { i, j, k, l, a, b, c } => {
                    let ri = pos[i];
                    let rij = mic_vec(cell, pos[j], ri);
                    let rik = mic_vec(cell, pos[k], ri);
                    let ril = mic_vec(cell, pos[l], ri);
                    let rja = [a * rik[0] - rij[0], a * rik[1] - rij[1], a * rik[2] - rij[2]];
                    let rjb = [b * ril[0] - rij[0], b * ril[1] - rij[1], b * ril[2] - rij[2]];
                    let w = cross(rja, rjb);
                    let norm_w = (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt();
                    if !(norm_w > 1e-12 && norm_w.is_finite()) {
                        return Err(format!(
                            "virtual_sites4/2 entry {idx} degenerate constructing geometry"
                        ));
                    }
                    let inv_l = 1.0 / norm_w;
                    let what = [w[0] * inv_l, w[1] * inv_l, w[2] * inv_l];
                    let wdf = what[0] * fv[0] + what[1] * fv[1] + what[2] * fv[2];
                    let sc = c * inv_l;
                    let g = [
                        sc * (fv[0] - wdf * what[0]),
                        sc * (fv[1] - wdf * what[1]),
                        sc * (fv[2] - wdf * what[2]),
                    ];
                    let fja = cross(rjb, g);
                    let fjb = cross(g, rja);
                    let dfj = [-(fja[0] + fjb[0]), -(fja[1] + fjb[1]), -(fja[2] + fjb[2])];
                    let dfk = [a * fja[0], a * fja[1], a * fja[2]];
                    let dfl = [b * fjb[0], b * fjb[1], b * fjb[2]];
                    let dfi = [
                        fv[0] - dfj[0] - dfk[0] - dfl[0],
                        fv[1] - dfj[1] - dfk[1] - dfl[1],
                        fv[2] - dfj[2] - dfk[2] - dfl[2],
                    ];
                    for axis in 0..3 {
                        forces[i][axis] += dfi[axis];
                        forces[j][axis] += dfj[axis];
                        forces[k][axis] += dfk[axis];
                        forces[l][axis] += dfl[axis];
                    }
                    let dv = [c * what[0], c * what[1], c * what[2]];
                    add_virial_transfer(virial, dv, fv, &[(rij, dfj), (rik, dfk), (ril, dfl)]);
                }
            }
        }
        Ok(())
    }
}

#[inline]
fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub fn mic_vec(cell: Cell, ri: Vec3, rj: Vec3) -> Vec3 {
    let d: Vec3 = std::array::from_fn(|k| ri[k] - rj[k]);
    let center = cell.fractional(d).map(f64::round);
    let base = cell.cartesian(center);
    let initial: Vec3 = std::array::from_fn(|k| d[k] - base[k]);
    if cell.tilt == [0.0; 3] {
        return initial;
    }
    let mut best = initial;
    let mut best_sq: f64 = best.iter().map(|x| x * x).sum();
    for x in -1..=1 {
        for y in -1..=1 {
            for z in -1..=1 {
                let shift = cell.cartesian([x as f64, y as f64, z as f64]);
                let v: Vec3 = std::array::from_fn(|k| initial[k] - shift[k]);
                let sq: f64 = v.iter().map(|a| a * a).sum();
                if sq < best_sq {
                    best_sq = sq;
                    best = v;
                }
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_energy_and_raw_forces(
        cell: Cell,
        pos: &[Vec3],
        vsite_idx: usize,
        probe_idx: usize,
    ) -> (f64, Vec<Vec3>, [[f64; 3]; 3]) {
        // Anisotropic harmonic + Coulomb-like potential between vsite and probe across triclinic MIC
        let d = mic_vec(cell, pos[vsite_idx], pos[probe_idx]);
        let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        let r = r2.sqrt();
        let u = 120.0 / r + 5.0 * (d[0] * d[0] + 0.7 * d[1] * d[1] + 1.3 * d[2] * d[2]);
        let f_v = [
            120.0 * d[0] / (r * r2) - 10.0 * d[0],
            120.0 * d[1] / (r * r2) - 7.0 * d[1],
            120.0 * d[2] / (r * r2) - 13.0 * d[2],
        ];
        let mut forces = vec![[0.0; 3]; pos.len()];
        let mut vir = [[0.0; 3]; 3];
        for a in 0..3 {
            forces[vsite_idx][a] = f_v[a];
            forces[probe_idx][a] = -f_v[a];
            for b in 0..3 {
                vir[a][b] -= 0.5 * d[a] * f_v[b];
            }
        }
        (u, forces, vir)
    }

    #[test]
    fn virtual_sites3_forces_and_virial_match_finite_differences_in_triclinic_cell() {
        let cell = Cell {
            diagonal: [3.2, 3.0, 3.4],
            tilt: [0.35, -0.25, 0.3],
        };
        let masses = [16.0, 1.0, 1.0, 0.0, 12.0];
        let base_real = [
            [0.4, 0.5, 0.6],
            [0.4 + 0.095, 0.5 + 0.02, 0.6 - 0.01],
            [0.4 - 0.03, 0.5 + 0.09, 0.6 + 0.04],
            [0.0, 0.0, 0.0],
            [1.1, 0.9, 1.2],
        ];

        for kind in [
            VSiteKind::ThreeLinear { i: 0, j: 1, k: 2, a: 0.13, b: 0.17 },
            VSiteKind::ThreeFixedDist { i: 0, j: 1, k: 2, a: 0.45, d: 0.08 },
            VSiteKind::ThreeOutOfPlane {
                i: 0,
                j: 1,
                k: 2,
                a: 0.12,
                b: 0.15,
                c: 0.65,
            },
        ] {
            let sys = VSiteSystem::new(vec![VirtualSite { vsite: 3, kind }], &masses).unwrap();
            let mut pos = base_real.to_vec();
            sys.construct_positions(cell, &mut pos).unwrap();
            let (_, mut forces, mut vir) = test_energy_and_raw_forces(cell, &pos, 3, 4);
            sys.redistribute_forces(cell, &pos, &mut forces, &mut vir)
                .unwrap();
            assert_eq!(forces[3], [0.0, 0.0, 0.0]);
            // Newton 3rd law: sum of all forces == 0
            for a in 0..3 {
                let s: f64 = forces.iter().map(|f| f[a]).sum();
                assert!(s.abs() < 1e-12, "force sum != 0 for {kind:?}");
            }

            // Finite-difference check on real atoms i=0, j=1, k=2 and probe=4
            let h = 1e-6;
            for atom in [0usize, 1, 2, 4] {
                for axis in 0..3 {
                    let mut p_p = base_real.to_vec();
                    let mut p_m = base_real.to_vec();
                    p_p[atom][axis] += h;
                    p_m[atom][axis] -= h;
                    sys.construct_positions(cell, &mut p_p).unwrap();
                    sys.construct_positions(cell, &mut p_m).unwrap();
                    let (u_p, _, _) = test_energy_and_raw_forces(cell, &p_p, 3, 4);
                    let (u_m, _, _) = test_energy_and_raw_forces(cell, &p_m, 3, 4);
                    let f_fd = -(u_p - u_m) / (2.0 * h);
                    assert!(
                        (forces[atom][axis] - f_fd).abs() < 1e-6,
                        "force FD mismatch for {kind:?} atom={atom} axis={axis}: ana={} fd={f_fd}",
                        forces[atom][axis]
                    );
                }
            }

            // Affine box strain virial check: Xi_ab = 0.5 * dU/deps_ab
            let eps = 1e-6;
            for a in 0..3 {
                for b in a..3 {
                    let strain_eval = |sgn: f64| -> f64 {
                        let mut p_s = base_real.to_vec();
                        let mut e_mat = [[0.0; 3]; 3];
                        if a == b {
                            e_mat[a][a] = sgn * eps;
                        } else {
                            e_mat[a][b] = 0.5 * sgn * eps;
                            e_mat[b][a] = 0.5 * sgn * eps;
                        }
                        for idx in [0usize, 1, 2, 4] {
                            let v = p_s[idx];
                            for r in 0..3 {
                                p_s[idx][r] = v[r] + (0..3).map(|k| e_mat[r][k] * v[k]).sum::<f64>();
                            }
                        }
                        let s01 = mic_vec(cell, base_real[1], base_real[0]);
                        let s02 = mic_vec(cell, base_real[2], base_real[0]);
                        let mut rij = [0.0; 3];
                        let mut rik = [0.0; 3];
                        for r in 0..3 {
                            rij[r] = s01[r] + (0..3).map(|k| e_mat[r][k] * s01[k]).sum::<f64>();
                            rik[r] = s02[r] + (0..3).map(|k| e_mat[r][k] * s02[k]).sum::<f64>();
                        }
                        let dv = match kind {
                            VSiteKind::ThreeLinear { a, b, .. } => [
                                a * rij[0] + b * rik[0],
                                a * rij[1] + b * rik[1],
                                a * rij[2] + b * rik[2],
                            ],
                            VSiteKind::ThreeFixedDist { a, d, .. } => {
                                let u = [
                                    (1.0 - a) * rij[0] + a * rik[0],
                                    (1.0 - a) * rij[1] + a * rik[1],
                                    (1.0 - a) * rij[2] + a * rik[2],
                                ];
                                let l = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
                                [d * u[0] / l, d * u[1] / l, d * u[2] / l]
                            }
                            VSiteKind::ThreeOutOfPlane { a, b, c, .. } => {
                                let w = cross(rij, rik);
                                [
                                    a * rij[0] + b * rik[0] + c * w[0],
                                    a * rij[1] + b * rik[1] + c * w[1],
                                    a * rij[2] + b * rik[2] + c * w[2],
                                ]
                            }
                            _ => unreachable!(),
                        };
                        let rv = [p_s[0][0] + dv[0], p_s[0][1] + dv[1], p_s[0][2] + dv[2]];
                        let dp = [rv[0] - p_s[4][0], rv[1] - p_s[4][1], rv[2] - p_s[4][2]];
                        let r2 = dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2];
                        120.0 / r2.sqrt() + 5.0 * (dp[0] * dp[0] + 0.7 * dp[1] * dp[1] + 1.3 * dp[2] * dp[2])
                    };
                    let vir_fd = (strain_eval(1.0) - strain_eval(-1.0)) / (4.0 * eps);
                    let vir_ana = 0.5 * (vir[a][b] + vir[b][a]);
                    assert!(
                        (vir_ana - vir_fd).abs() < 1e-5,
                        "virial FD mismatch for {kind:?} ({a},{b}): ana={vir_ana} fd={vir_fd}"
                    );
                }
            }
        }
    }

    #[test]
    fn virtual_sites2_and_virtual_sites4_match_finite_differences_in_triclinic_cell() {
        let cell = Cell {
            diagonal: [3.2, 3.0, 3.4],
            tilt: [0.35, -0.25, 0.3],
        };
        let masses = [12.0, 14.0, 16.0, 15.0, 0.0, 20.0];
        let base_real = [
            [0.4, 0.5, 0.6],
            [0.52, 0.53, 0.58],
            [0.35, 0.63, 0.62],
            [0.38, 0.47, 0.74],
            [0.0, 0.0, 0.0],
            [1.05, 0.88, 1.12],
        ];
        for kind in [
            VSiteKind::TwoLinear { i: 0, j: 1, a: 1.25 },
            VSiteKind::TwoFixedDist { i: 0, j: 1, d: 0.21 },
            VSiteKind::TwoFixedDist { i: 0, j: 1, d: -0.06 },
            VSiteKind::FourFixedDistNormal { i: 0, j: 1, k: 2, l: 3, a: 0.2, b: 0.3, c: 0.15 },
            VSiteKind::FourFixedDistNormal { i: 0, j: 1, k: 2, l: 3, a: 0.4, b: 0.7, c: -0.11 },
        ] {
            let sys = VSiteSystem::new(vec![VirtualSite { vsite: 4, kind }], &masses).unwrap();
            let mut pos = base_real.to_vec();
            sys.construct_positions(cell, &mut pos).unwrap();
            let (_, mut forces, mut vir) = test_energy_and_raw_forces(cell, &pos, 4, 5);
            sys.redistribute_forces(cell, &pos, &mut forces, &mut vir).unwrap();
            assert_eq!(forces[4], [0.0, 0.0, 0.0]);
            for a in 0..3 {
                let s: f64 = forces.iter().map(|f| f[a]).sum();
                assert!(s.abs() < 1e-12, "force sum != 0 for {kind:?}");
            }
            let h = 1e-6;
            for atom in [0usize, 1, 2, 3, 5] {
                for axis in 0..3 {
                    let mut p_p = base_real.to_vec();
                    let mut p_m = base_real.to_vec();
                    p_p[atom][axis] += h;
                    p_m[atom][axis] -= h;
                    sys.construct_positions(cell, &mut p_p).unwrap();
                    sys.construct_positions(cell, &mut p_m).unwrap();
                    let (u_p, _, _) = test_energy_and_raw_forces(cell, &p_p, 4, 5);
                    let (u_m, _, _) = test_energy_and_raw_forces(cell, &p_m, 4, 5);
                    let f_fd = -(u_p - u_m) / (2.0 * h);
                    assert!(
                        (forces[atom][axis] - f_fd).abs() < 1e-6,
                        "force FD mismatch for {kind:?} atom={atom} axis={axis}: ana={} fd={f_fd}",
                        forces[atom][axis]
                    );
                }
            }
            let eps = 1e-6;
            for a in 0..3 {
                for b in a..3 {
                    let strain_eval = |sgn: f64| -> f64 {
                        let mut p_s = base_real.to_vec();
                        let mut e_mat = [[0.0; 3]; 3];
                        if a == b {
                            e_mat[a][a] = sgn * eps;
                        } else {
                            e_mat[a][b] = 0.5 * sgn * eps;
                            e_mat[b][a] = 0.5 * sgn * eps;
                        }
                        for idx in [0usize, 1, 2, 3, 5] {
                            let v = p_s[idx];
                            for r in 0..3 {
                                p_s[idx][r] = v[r] + (0..3).map(|k| e_mat[r][k] * v[k]).sum::<f64>();
                            }
                        }
                        let strain_rel = |to: usize, from: usize| -> Vec3 {
                            let s0 = mic_vec(cell, base_real[to], base_real[from]);
                            std::array::from_fn(|r| s0[r] + (0..3).map(|k| e_mat[r][k] * s0[k]).sum::<f64>())
                        };
                        let rij = strain_rel(1, 0);
                        let rik = strain_rel(2, 0);
                        let ril = strain_rel(3, 0);
                        let dv = match kind {
                            VSiteKind::TwoLinear { a, .. } => [a * rij[0], a * rij[1], a * rij[2]],
                            VSiteKind::TwoFixedDist { d, .. } => {
                                let l = (rij[0] * rij[0] + rij[1] * rij[1] + rij[2] * rij[2]).sqrt();
                                [d * rij[0] / l, d * rij[1] / l, d * rij[2] / l]
                            }
                            VSiteKind::FourFixedDistNormal { a, b, c, .. } => {
                                let rja = [a * rik[0] - rij[0], a * rik[1] - rij[1], a * rik[2] - rij[2]];
                                let rjb = [b * ril[0] - rij[0], b * ril[1] - rij[1], b * ril[2] - rij[2]];
                                let w = cross(rja, rjb);
                                let l = (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt();
                                [c * w[0] / l, c * w[1] / l, c * w[2] / l]
                            }
                            _ => unreachable!(),
                        };
                        let rv = [p_s[0][0] + dv[0], p_s[0][1] + dv[1], p_s[0][2] + dv[2]];
                        let dp = [rv[0] - p_s[5][0], rv[1] - p_s[5][1], rv[2] - p_s[5][2]];
                        let r2 = dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2];
                        120.0 / r2.sqrt() + 5.0 * (dp[0] * dp[0] + 0.7 * dp[1] * dp[1] + 1.3 * dp[2] * dp[2])
                    };
                    let vir_fd = (strain_eval(1.0) - strain_eval(-1.0)) / (4.0 * eps);
                    let vir_ana = 0.5 * (vir[a][b] + vir[b][a]);
                    assert!(
                        (vir_ana - vir_fd).abs() < 1e-5,
                        "virial FD mismatch for {kind:?} ({a},{b}): ana={vir_ana} fd={vir_fd}"
                    );
                }
            }
        }
    }
}
