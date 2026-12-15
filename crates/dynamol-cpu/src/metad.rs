//! Multi-CV Well-Tempered Metadynamics (WT-MetaD) on CPU (f64) with exact analytical forces
//! and affine-strain virial tensor.
//!
//! Supported Collective Variables (CVs):
//! - `ComZ`: Center-of-mass z-coordinate of group A (or relative z_A - z_B with optional Lz periodicity)
//! - `ComDist`: 3D minimum-image center-of-mass distance d_AB = ||MIC(R_A - R_B)||
//! - `Angle`: 3-atom bond angle theta in [0, pi] (radians)
//! - `Dihedral`: 4-atom proper torsion angle phi in (-pi, pi] (radians, 2*pi periodic)

use crate::bonded::{dihedral_geom, dihedral_link_grads};
use crate::ensemble::KB;
use crate::vsite::mic_vec;
use dynamol_core::{Cell, Vec3};

#[derive(Debug, Clone, PartialEq)]
pub enum CollectiveVariable {
    ComZ {
        group_a: Vec<usize>,
        weights_a: Vec<f64>,
        group_b: Vec<usize>,
        weights_b: Vec<f64>,
        periodic: bool,
    },
    ComDist {
        group_a: Vec<usize>,
        weights_a: Vec<f64>,
        group_b: Vec<usize>,
        weights_b: Vec<f64>,
    },
    Angle {
        atoms: [usize; 3],
    },
    Dihedral {
        atoms: [usize; 4],
    },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GaussianHill {
    pub center: f64,
    pub height: f64,
    pub sigma: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GaussianHill2D {
    pub center: [f64; 2],
    pub height: f64,
    pub sigma: [f64; 2],
}

fn validate_cv(cv: &CollectiveVariable) -> Result<(), String> {
    match cv {
        CollectiveVariable::ComZ {
            group_a,
            weights_a,
            group_b,
            weights_b,
            ..
        }
        | CollectiveVariable::ComDist {
            group_a,
            weights_a,
            group_b,
            weights_b,
        } => {
            if group_a.is_empty() || group_a.len() != weights_a.len() {
                return Err("MetaD COM group_a empty or weight mismatch".into());
            }
            let sa: f64 = weights_a.iter().sum();
            if !sa.is_finite() || (sa - 1.0).abs() > 1e-6 {
                return Err(format!("MetaD group_a weights must sum to 1.0 (got {sa})"));
            }
            if !group_b.is_empty() {
                if group_b.len() != weights_b.len() {
                    return Err("MetaD COM group_b weight mismatch".into());
                }
                let sb: f64 = weights_b.iter().sum();
                if !sb.is_finite() || (sb - 1.0).abs() > 1e-6 {
                    return Err(format!("MetaD group_b weights must sum to 1.0 (got {sb})"));
                }
            }
        }
        _ => {}
    }
    Ok(())
}

pub fn cv_period(cv: &CollectiveVariable, cell: Cell) -> Option<f64> {
    match cv {
        CollectiveVariable::ComZ { periodic, .. } => {
            if *periodic && cell.diagonal[2] > 0.0 {
                Some(cell.diagonal[2])
            } else {
                None
            }
        }
        CollectiveVariable::ComDist { .. } | CollectiveVariable::Angle { .. } => None,
        CollectiveVariable::Dihedral { .. } => Some(std::f64::consts::TAU),
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Metadynamics2DState {
    pub cvs: [CollectiveVariable; 2],
    pub hill_height_kj_mol: f64,
    pub hill_width: [f64; 2],
    pub bias_factor: f64,
    pub temperature_k: f64,
    pub pace: u64,
    pub hills: Vec<GaussianHill2D>,
}

impl Metadynamics2DState {
    pub fn new(
        cvs: [CollectiveVariable; 2],
        hill_height_kj_mol: f64,
        hill_width: [f64; 2],
        bias_factor: f64,
        temperature_k: f64,
        pace: u64,
    ) -> Result<Self, String> {
        if !(hill_height_kj_mol.is_finite() && hill_height_kj_mol >= 0.0) {
            return Err("2D metadynamics hill_height must be finite and >= 0".into());
        }
        for (d, &w) in hill_width.iter().enumerate() {
            if !(w.is_finite() && w > 0.0) {
                return Err(format!("2D metadynamics hill_width[{d}] must be finite and > 0"));
            }
        }
        if !(temperature_k.is_finite() && temperature_k > 0.0) {
            return Err("2D metadynamics temperature_k must be finite and > 0".into());
        }
        if bias_factor.is_nan() || bias_factor <= 1.0 {
            return Err(format!(
                "2D metadynamics bias_factor must be > 1.0 or +inf (got {bias_factor})"
            ));
        }
        validate_cv(&cvs[0])?;
        validate_cv(&cvs[1])?;
        Ok(Self {
            cvs,
            hill_height_kj_mol,
            hill_width,
            bias_factor,
            temperature_k,
            pace,
            hills: Vec::new(),
        })
    }

    pub fn periods(&self, cell: Cell) -> [Option<f64>; 2] {
        [cv_period(&self.cvs[0], cell), cv_period(&self.cvs[1], cell)]
    }

    /// Evaluate 2D bias potential V(s0, s1) and gradient [dV/ds0, dV/ds1].
    pub fn bias_and_deriv(&self, s: [f64; 2], periods: [Option<f64>; 2]) -> (f64, [f64; 2]) {
        let mut v = 0.0f64;
        let mut dv = [0.0f64; 2];
        for h in &self.hills {
            let mut ds0 = s[0] - h.center[0];
            if let Some(p) = periods[0] {
                ds0 -= p * (ds0 / p).round();
            }
            let mut ds1 = s[1] - h.center[1];
            if let Some(p) = periods[1] {
                ds1 -= p * (ds1 / p).round();
            }
            let inv_s0_2 = 1.0 / (h.sigma[0] * h.sigma[0]);
            let inv_s1_2 = 1.0 / (h.sigma[1] * h.sigma[1]);
            let arg = -0.5 * (ds0 * ds0 * inv_s0_2 + ds1 * ds1 * inv_s1_2);
            if arg > -50.0 {
                let g = h.height * arg.exp();
                v += g;
                dv[0] += -ds0 * inv_s0_2 * g;
                dv[1] += -ds1 * inv_s1_2 * g;
            }
        }
        (v, dv)
    }

    /// Deposit a new 2D Well-Tempered Gaussian hill at `s = [s0, s1]`.
    pub fn deposit_hill(&mut self, s: [f64; 2], periods: [Option<f64>; 2]) -> GaussianHill2D {
        let (v_cur, _) = self.bias_and_deriv(s, periods);
        let w = if self.bias_factor.is_finite() && self.bias_factor > 1.0 {
            let delta_t = (self.bias_factor - 1.0) * self.temperature_k;
            self.hill_height_kj_mol * (-v_cur / (KB * delta_t)).exp()
        } else {
            self.hill_height_kj_mol
        };
        let hill = GaussianHill2D {
            center: s,
            height: w,
            sigma: self.hill_width,
        };
        self.hills.push(hill);
        hill
    }

    /// Reconstruct 2D free energy surface F(s0, s1) = -(gamma/(gamma-1)) * V(s0, s1), shifted so min = 0.
    pub fn reconstruct_fes_2d(
        &self,
        grid0: &[f64],
        grid1: &[f64],
        periods: [Option<f64>; 2],
    ) -> Vec<Vec<f64>> {
        let scale = if self.bias_factor.is_finite() && self.bias_factor > 1.0 {
            -self.bias_factor / (self.bias_factor - 1.0)
        } else {
            -1.0
        };
        let mut fes = vec![vec![0.0; grid1.len()]; grid0.len()];
        let mut min_f = f64::INFINITY;
        for (i, &s0) in grid0.iter().enumerate() {
            for (j, &s1) in grid1.iter().enumerate() {
                let val = scale * self.bias_and_deriv([s0, s1], periods).0;
                fes[i][j] = val;
                if val < min_f {
                    min_f = val;
                }
            }
        }
        if min_f.is_finite() {
            for row in &mut fes {
                for f in row {
                    *f -= min_f;
                }
            }
        }
        fes
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct MetadynamicsState {
    pub cv: CollectiveVariable,
    pub hill_height_kj_mol: f64,
    pub hill_width: f64,
    pub bias_factor: f64,
    pub temperature_k: f64,
    pub pace: u64,
    pub hills: Vec<GaussianHill>,
}

impl MetadynamicsState {
    pub fn new(
        cv: CollectiveVariable,
        hill_height_kj_mol: f64,
        hill_width: f64,
        bias_factor: f64,
        temperature_k: f64,
        pace: u64,
    ) -> Result<Self, String> {
        if !(hill_height_kj_mol.is_finite() && hill_height_kj_mol >= 0.0) {
            return Err("metadynamics hill_height must be finite and >= 0".into());
        }
        if !(hill_width.is_finite() && hill_width > 0.0) {
            return Err("metadynamics hill_width must be finite and > 0".into());
        }
        if !(temperature_k.is_finite() && temperature_k > 0.0) {
            return Err("metadynamics temperature_k must be finite and > 0".into());
        }
        if bias_factor.is_nan() || bias_factor <= 1.0 {
            return Err(format!(
                "metadynamics bias_factor must be > 1.0 or +inf (got {bias_factor})"
            ));
        }
        match &cv {
            CollectiveVariable::ComZ {
                group_a,
                weights_a,
                group_b,
                weights_b,
                ..
            }
            | CollectiveVariable::ComDist {
                group_a,
                weights_a,
                group_b,
                weights_b,
            } => {
                if group_a.is_empty() || group_a.len() != weights_a.len() {
                    return Err("MetaD COM group_a empty or weight mismatch".into());
                }
                let sa: f64 = weights_a.iter().sum();
                if (sa - 1.0).abs() > 1e-6 {
                    return Err(format!("MetaD group_a weights must sum to 1.0 (got {sa})"));
                }
                if !group_b.is_empty() {
                    if group_b.len() != weights_b.len() {
                        return Err("MetaD COM group_b weight mismatch".into());
                    }
                    let sb: f64 = weights_b.iter().sum();
                    if (sb - 1.0).abs() > 1e-6 {
                        return Err(format!("MetaD group_b weights must sum to 1.0 (got {sb})"));
                    }
                }
            }
            _ => {}
        }
        Ok(Self {
            cv,
            hill_height_kj_mol,
            hill_width,
            bias_factor,
            temperature_k,
            pace,
            hills: Vec::new(),
        })
    }

    pub fn period(&self, cell: Cell) -> Option<f64> {
        match &self.cv {
            CollectiveVariable::ComZ { periodic, .. } => {
                if *periodic && cell.diagonal[2] > 0.0 {
                    Some(cell.diagonal[2])
                } else {
                    None
                }
            }
            CollectiveVariable::ComDist { .. } | CollectiveVariable::Angle { .. } => None,
            CollectiveVariable::Dihedral { .. } => Some(std::f64::consts::TAU),
        }
    }

    /// Evaluate bias potential V(s) and derivative dV/ds at CV value `s`.
    pub fn bias_and_deriv(&self, s: f64, period: Option<f64>) -> (f64, f64) {
        let mut v = 0.0f64;
        let mut dv_ds = 0.0f64;
        for h in &self.hills {
            let mut ds = s - h.center;
            if let Some(p) = period {
                ds -= p * (ds / p).round();
            }
            let inv_s2 = 1.0 / (h.sigma * h.sigma);
            let arg = -0.5 * ds * ds * inv_s2;
            if arg > -50.0 {
                let g = h.height * arg.exp();
                v += g;
                dv_ds += -ds * inv_s2 * g;
            }
        }
        (v, dv_ds)
    }

    /// Deposit a new Well-Tempered Gaussian hill at the current CV value `s`.
    pub fn deposit_hill(&mut self, s: f64, period: Option<f64>) -> GaussianHill {
        let (v_cur, _) = self.bias_and_deriv(s, period);
        let w = if self.bias_factor.is_finite() && self.bias_factor > 1.0 {
            let delta_t = (self.bias_factor - 1.0) * self.temperature_k;
            self.hill_height_kj_mol * (-v_cur / (KB * delta_t)).exp()
        } else {
            self.hill_height_kj_mol
        };
        let hill = GaussianHill {
            center: s,
            height: w,
            sigma: self.hill_width,
        };
        self.hills.push(hill);
        hill
    }

    /// Reconstruct free energy profile F(s) = -(gamma/(gamma-1)) * V(s) (shifted so min = 0).
    pub fn reconstruct_fes(&self, grid: &[f64], period: Option<f64>) -> Vec<f64> {
        let scale = if self.bias_factor.is_finite() && self.bias_factor > 1.0 {
            -self.bias_factor / (self.bias_factor - 1.0)
        } else {
            -1.0
        };
        let mut fes: Vec<f64> = grid
            .iter()
            .map(|&s| scale * self.bias_and_deriv(s, period).0)
            .collect();
        let min_f = fes.iter().copied().fold(f64::INFINITY, f64::min);
        if min_f.is_finite() {
            for f in &mut fes {
                *f -= min_f;
            }
        }
        fes
    }
}

#[inline]
fn dot3(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Evaluate CV value, apply analytical WT-MetaD bias forces and affine-strain virial.
/// Returns `(bias_energy_kj_mol, cv_value)`.
pub fn evaluate_metadynamics(
    cell: Cell,
    positions: &[Vec3],
    state: &MetadynamicsState,
    forces: &mut [Vec3],
    virial: &mut [[f64; 3]; 3],
) -> Result<(f64, f64), String> {
    let n = positions.len();
    let period = state.period(cell);

    match &state.cv {
        CollectiveVariable::ComZ {
            group_a,
            weights_a,
            group_b,
            weights_b,
            periodic,
        } => {
            if group_a.is_empty() || group_a.len() != weights_a.len() {
                return Err("MetaD ComZ group_a empty or weight mismatch".into());
            }
            if group_b.len() != weights_b.len() {
                return Err("MetaD ComZ group_b weight mismatch".into());
            }
            for &idx in group_a.iter().chain(group_b.iter()) {
                if idx >= n {
                    return Err(format!("MetaD ComZ atom {idx} out of bounds ({n})"));
                }
            }
            let r0_a = positions[group_a[0]];
            let z_a: f64 = r0_a[2]
                + group_a
                    .iter()
                    .zip(weights_a)
                    .map(|(&idx, &w)| mic_vec(cell, positions[idx], r0_a)[2] * w)
                    .sum::<f64>();
            let s_raw = if group_b.is_empty() {
                z_a
            } else {
                let r0_b = positions[group_b[0]];
                let z_b: f64 = r0_b[2]
                    + group_b
                        .iter()
                        .zip(weights_b)
                        .map(|(&idx, &w)| mic_vec(cell, positions[idx], r0_b)[2] * w)
                        .sum::<f64>();
                let mut dz = z_a - z_b;
                if *periodic && cell.diagonal[2] > 0.0 {
                    dz -= cell.diagonal[2] * (dz / cell.diagonal[2]).round();
                }
                dz
            };
            let (u, dv_ds) = state.bias_and_deriv(s_raw, period);
            let f_tot = -dv_ds;
            for (&idx, &w) in group_a.iter().zip(weights_a) {
                forces[idx][2] += f_tot * w;
            }
            if !group_b.is_empty() {
                for (&idx, &w) in group_b.iter().zip(weights_b) {
                    forces[idx][2] -= f_tot * w;
                }
            }
            virial[2][2] += -0.5 * s_raw * f_tot;
            Ok((u, s_raw))
        }
        CollectiveVariable::ComDist {
            group_a,
            weights_a,
            group_b,
            weights_b,
        } => {
            if group_a.is_empty()
                || group_b.is_empty()
                || group_a.len() != weights_a.len()
                || group_b.len() != weights_b.len()
            {
                return Err("MetaD ComDist requires non-empty group_a and group_b".into());
            }
            for &idx in group_a.iter().chain(group_b.iter()) {
                if idx >= n {
                    return Err(format!("MetaD ComDist atom {idx} out of bounds ({n})"));
                }
            }
            let r0_a = positions[group_a[0]];
            let mut com_a = r0_a;
            for (&idx, &w) in group_a.iter().zip(weights_a) {
                let d = mic_vec(cell, positions[idx], r0_a);
                for a in 0..3 {
                    com_a[a] += d[a] * w;
                }
            }
            let r0_b = positions[group_b[0]];
            let mut com_b = r0_b;
            for (&idx, &w) in group_b.iter().zip(weights_b) {
                let d = mic_vec(cell, positions[idx], r0_b);
                for a in 0..3 {
                    com_b[a] += d[a] * w;
                }
            }
            let d = mic_vec(cell, com_a, com_b);
            let r2 = dot3(d, d);
            let r = r2.sqrt();
            if !(r.is_finite() && r > 1e-12) {
                return Err("MetaD ComDist singular zero distance between group_a and group_b".into());
            }
            let (u, dv_ds) = state.bias_and_deriv(r, None);
            let scale = dv_ds / r;
            let g = [d[0] * scale, d[1] * scale, d[2] * scale];
            for (&idx, &w) in group_a.iter().zip(weights_a) {
                for a in 0..3 {
                    forces[idx][a] -= w * g[a];
                }
            }
            for (&idx, &w) in group_b.iter().zip(weights_b) {
                for a in 0..3 {
                    forces[idx][a] += w * g[a];
                }
            }
            for a in 0..3 {
                for b in 0..3 {
                    virial[a][b] += 0.5 * d[a] * g[b];
                }
            }
            Ok((u, r))
        }
        CollectiveVariable::Angle { atoms } => {
            for &idx in atoms {
                if idx >= n {
                    return Err(format!("MetaD Angle atom {idx} out of bounds ({n})"));
                }
            }
            let l0 = mic_vec(cell, positions[atoms[1]], positions[atoms[0]]);
            let l1 = mic_vec(cell, positions[atoms[2]], positions[atoms[1]]);
            let u_vec = [-l0[0], -l0[1], -l0[2]];
            let v_vec = l1;
            let u2 = dot3(u_vec, u_vec);
            let v2 = dot3(v_vec, v_vec);
            let normal = cross3(u_vec, v_vec);
            let s_norm = dot3(normal, normal).sqrt();
            if !(s_norm.is_finite() && s_norm > 1e-14) {
                return Err("MetaD Angle collinear geometry".into());
            }
            let c = dot3(u_vec, v_vec);
            let theta = s_norm.atan2(c);
            let (u, dv_dtheta) = state.bias_and_deriv(theta, None);
            let g_fac = dv_dtheta / s_norm;
            let du = [
                (u_vec[0] * (c / u2) - v_vec[0]) * g_fac,
                (u_vec[1] * (c / u2) - v_vec[1]) * g_fac,
                (u_vec[2] * (c / u2) - v_vec[2]) * g_fac,
            ];
            let dv = [
                (v_vec[0] * (c / v2) - u_vec[0]) * g_fac,
                (v_vec[1] * (c / v2) - u_vec[1]) * g_fac,
                (v_vec[2] * (c / v2) - u_vec[2]) * g_fac,
            ];
            let g0 = [-du[0], -du[1], -du[2]];
            let g1 = dv;
            let links = [l0, l1];
            let grads = [g0, g1];
            for (k, (link, grad)) in links.iter().zip(grads.iter()).enumerate() {
                let i = atoms[k];
                let j = atoms[k + 1];
                for a in 0..3 {
                    forces[i][a] += grad[a];
                    forces[j][a] -= grad[a];
                    for b in 0..3 {
                        virial[b][a] += 0.5 * link[b] * grad[a];
                    }
                }
            }
            Ok((u, theta))
        }
        CollectiveVariable::Dihedral { atoms } => {
            for &idx in atoms {
                if idx >= n {
                    return Err(format!("MetaD Dihedral atom {idx} out of bounds ({n})"));
                }
            }
            let l0 = mic_vec(cell, positions[atoms[1]], positions[atoms[0]]);
            let l1 = mic_vec(cell, positions[atoms[2]], positions[atoms[1]]);
            let l2 = mic_vec(cell, positions[atoms[3]], positions[atoms[2]]);
            let geom = dihedral_geom(l0, l1, l2)?;
            let phi = geom.phi;
            let (u, dv_dphi) = state.bias_and_deriv(phi, Some(std::f64::consts::TAU));
            let grads = dihedral_link_grads(&geom, dv_dphi);
            let links = [l0, l1, l2];
            for (k, (link, grad)) in links.iter().zip(grads.iter()).enumerate() {
                let i = atoms[k];
                let j = atoms[k + 1];
                for a in 0..3 {
                    forces[i][a] += grad[a];
                    forces[j][a] -= grad[a];
                    for b in 0..3 {
                        virial[b][a] += 0.5 * link[b] * grad[a];
                    }
                }
            }
            Ok((u, phi))
        }
    }
}

/// Apply chain-rule force & virial for a single CV given `dv_ds`, returning the CV value.
fn eval_cv_and_apply_dv(
    cell: Cell,
    positions: &[Vec3],
    cv: &CollectiveVariable,
    dv_ds_opt: Option<f64>,
    forces: &mut [Vec3],
    virial: &mut [[f64; 3]; 3],
) -> Result<f64, String> {
    let n = positions.len();
    match cv {
        CollectiveVariable::ComZ {
            group_a,
            weights_a,
            group_b,
            weights_b,
            periodic,
        } => {
            if group_a.is_empty() || group_a.len() != weights_a.len() {
                return Err("MetaD ComZ group_a empty or weight mismatch".into());
            }
            if group_b.len() != weights_b.len() {
                return Err("MetaD ComZ group_b weight mismatch".into());
            }
            for &idx in group_a.iter().chain(group_b.iter()) {
                if idx >= n {
                    return Err(format!("MetaD ComZ atom {idx} out of bounds ({n})"));
                }
            }
            let r0_a = positions[group_a[0]];
            let z_a: f64 = r0_a[2]
                + group_a
                    .iter()
                    .zip(weights_a)
                    .map(|(&idx, &w)| mic_vec(cell, positions[idx], r0_a)[2] * w)
                    .sum::<f64>();
            let s_raw = if group_b.is_empty() {
                z_a
            } else {
                let r0_b = positions[group_b[0]];
                let z_b: f64 = r0_b[2]
                    + group_b
                        .iter()
                        .zip(weights_b)
                        .map(|(&idx, &w)| mic_vec(cell, positions[idx], r0_b)[2] * w)
                        .sum::<f64>();
                let mut dz = z_a - z_b;
                if *periodic && cell.diagonal[2] > 0.0 {
                    dz -= cell.diagonal[2] * (dz / cell.diagonal[2]).round();
                }
                dz
            };
            if let Some(dv_ds) = dv_ds_opt {
                let f_tot = -dv_ds;
                for (&idx, &w) in group_a.iter().zip(weights_a) {
                    forces[idx][2] += f_tot * w;
                }
                if !group_b.is_empty() {
                    for (&idx, &w) in group_b.iter().zip(weights_b) {
                        forces[idx][2] -= f_tot * w;
                    }
                }
                virial[2][2] += -0.5 * s_raw * f_tot;
            }
            Ok(s_raw)
        }
        CollectiveVariable::ComDist {
            group_a,
            weights_a,
            group_b,
            weights_b,
        } => {
            if group_a.is_empty()
                || group_b.is_empty()
                || group_a.len() != weights_a.len()
                || group_b.len() != weights_b.len()
            {
                return Err("MetaD ComDist requires non-empty group_a and group_b".into());
            }
            for &idx in group_a.iter().chain(group_b.iter()) {
                if idx >= n {
                    return Err(format!("MetaD ComDist atom {idx} out of bounds ({n})"));
                }
            }
            let r0_a = positions[group_a[0]];
            let mut com_a = r0_a;
            for (&idx, &w) in group_a.iter().zip(weights_a) {
                let d = mic_vec(cell, positions[idx], r0_a);
                for a in 0..3 {
                    com_a[a] += d[a] * w;
                }
            }
            let r0_b = positions[group_b[0]];
            let mut com_b = r0_b;
            for (&idx, &w) in group_b.iter().zip(weights_b) {
                let d = mic_vec(cell, positions[idx], r0_b);
                for a in 0..3 {
                    com_b[a] += d[a] * w;
                }
            }
            let d = mic_vec(cell, com_a, com_b);
            let r = dot3(d, d).sqrt();
            if !(r.is_finite() && r > 1e-12) {
                return Err("MetaD ComDist singular zero distance between group_a and group_b".into());
            }
            if let Some(dv_ds) = dv_ds_opt {
                let scale = dv_ds / r;
                let g = [d[0] * scale, d[1] * scale, d[2] * scale];
                for (&idx, &w) in group_a.iter().zip(weights_a) {
                    for a in 0..3 {
                        forces[idx][a] -= w * g[a];
                    }
                }
                for (&idx, &w) in group_b.iter().zip(weights_b) {
                    for a in 0..3 {
                        forces[idx][a] += w * g[a];
                    }
                }
                for a in 0..3 {
                    for b in 0..3 {
                        virial[a][b] += 0.5 * d[a] * g[b];
                    }
                }
            }
            Ok(r)
        }
        CollectiveVariable::Angle { atoms } => {
            for &idx in atoms {
                if idx >= n {
                    return Err(format!("MetaD Angle atom {idx} out of bounds ({n})"));
                }
            }
            let l0 = mic_vec(cell, positions[atoms[1]], positions[atoms[0]]);
            let l1 = mic_vec(cell, positions[atoms[2]], positions[atoms[1]]);
            let u_vec = [-l0[0], -l0[1], -l0[2]];
            let v_vec = l1;
            let u2 = dot3(u_vec, u_vec);
            let v2 = dot3(v_vec, v_vec);
            let normal = cross3(u_vec, v_vec);
            let s_norm = dot3(normal, normal).sqrt();
            if !(s_norm.is_finite() && s_norm > 1e-14) {
                return Err("MetaD Angle collinear geometry".into());
            }
            let c = dot3(u_vec, v_vec);
            let theta = s_norm.atan2(c);
            if let Some(dv_dtheta) = dv_ds_opt {
                let g_fac = dv_dtheta / s_norm;
                let du = [
                    (u_vec[0] * (c / u2) - v_vec[0]) * g_fac,
                    (u_vec[1] * (c / u2) - v_vec[1]) * g_fac,
                    (u_vec[2] * (c / u2) - v_vec[2]) * g_fac,
                ];
                let dv = [
                    (v_vec[0] * (c / v2) - u_vec[0]) * g_fac,
                    (v_vec[1] * (c / v2) - u_vec[1]) * g_fac,
                    (v_vec[2] * (c / v2) - u_vec[2]) * g_fac,
                ];
                let grads = [[-du[0], -du[1], -du[2]], dv];
                let links = [l0, l1];
                for (k, (link, grad)) in links.iter().zip(grads.iter()).enumerate() {
                    let i = atoms[k];
                    let j = atoms[k + 1];
                    for a in 0..3 {
                        forces[i][a] += grad[a];
                        forces[j][a] -= grad[a];
                        for b in 0..3 {
                            virial[b][a] += 0.5 * link[b] * grad[a];
                        }
                    }
                }
            }
            Ok(theta)
        }
        CollectiveVariable::Dihedral { atoms } => {
            for &idx in atoms {
                if idx >= n {
                    return Err(format!("MetaD Dihedral atom {idx} out of bounds ({n})"));
                }
            }
            let l0 = mic_vec(cell, positions[atoms[1]], positions[atoms[0]]);
            let l1 = mic_vec(cell, positions[atoms[2]], positions[atoms[1]]);
            let l2 = mic_vec(cell, positions[atoms[3]], positions[atoms[2]]);
            let geom = dihedral_geom(l0, l1, l2)?;
            if let Some(dv_dphi) = dv_ds_opt {
                let grads = dihedral_link_grads(&geom, dv_dphi);
                let links = [l0, l1, l2];
                for (k, (link, grad)) in links.iter().zip(grads.iter()).enumerate() {
                    let i = atoms[k];
                    let j = atoms[k + 1];
                    for a in 0..3 {
                        forces[i][a] += grad[a];
                        forces[j][a] -= grad[a];
                        for b in 0..3 {
                            virial[b][a] += 0.5 * link[b] * grad[a];
                        }
                    }
                }
            }
            Ok(geom.phi)
        }
    }
}

/// Evaluate 2D WT-MetaD bias energy, analytical forces, and affine-strain virial.
/// Returns `(bias_energy_kj_mol, [cv0, cv1])`.
pub fn evaluate_metadynamics_2d(
    cell: Cell,
    positions: &[Vec3],
    state: &Metadynamics2DState,
    forces: &mut [Vec3],
    virial: &mut [[f64; 3]; 3],
) -> Result<(f64, [f64; 2]), String> {
    let s0 = eval_cv_and_apply_dv(cell, positions, &state.cvs[0], None, forces, virial)?;
    let s1 = eval_cv_and_apply_dv(cell, positions, &state.cvs[1], None, forces, virial)?;
    let periods = state.periods(cell);
    let (u, dv) = state.bias_and_deriv([s0, s1], periods);
    if !state.hills.is_empty() {
        eval_cv_and_apply_dv(cell, positions, &state.cvs[0], Some(dv[0]), forces, virial)?;
        eval_cv_and_apply_dv(cell, positions, &state.cvs[1], Some(dv[1]), forces, virial)?;
    }
    Ok((u, [s0, s1]))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn triclinic_cell() -> Cell {
        Cell {
            diagonal: [4.2, 4.0, 4.5],
            tilt: [0.35, -0.25, 0.3],
        }
    }

    fn verify_fd(cell: Cell, positions: &[Vec3], state: &MetadynamicsState) {
        let n = positions.len();
        let mut forces = vec![[0.0; 3]; n];
        let mut virial = [[0.0; 3]; 3];
        let (u0, _) = evaluate_metadynamics(cell, positions, state, &mut forces, &mut virial)
            .expect("metad eval");
        assert!(u0.is_finite());

        // 1. Force finite difference
        let h = 1e-6;
        let mut max_f_err = 0.0f64;
        for i in 0..n {
            for a in 0..3 {
                let mut pp = positions.to_vec();
                let mut pm = positions.to_vec();
                pp[i][a] += h;
                pm[i][a] -= h;
                let mut f_tmp = vec![[0.0; 3]; n];
                let mut v_tmp = [[0.0; 3]; 3];
                let (up, _) = evaluate_metadynamics(cell, &pp, state, &mut f_tmp, &mut v_tmp).unwrap();
                let (um, _) = evaluate_metadynamics(cell, &pm, state, &mut f_tmp, &mut v_tmp).unwrap();
                let f_fd = -(up - um) / (2.0 * h);
                max_f_err = max_f_err.max((forces[i][a] - f_fd).abs());
            }
        }
        assert!(max_f_err < 1e-7, "MetaD force FD max_err={max_f_err:.3e}");

        // 2. Affine box strain virial finite difference:
        // H' = (I + eps) H, r' = (I + eps) r => dU/deps_ab = 2 * virial_ab (symmetric)
        let eps = 1e-6;
        let mut max_v_err = 0.0f64;
        for a in 0..3 {
            for b in a..3 {
                let apply_strain = |sign: f64| {
                    let e = sign * eps;
                    let mut m = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
                    if a == b {
                        m[a][a] += e;
                    } else {
                        m[a][b] += 0.5 * e;
                        m[b][a] += 0.5 * e;
                    }
                    let mul = |v: Vec3| -> Vec3 {
                        [
                            m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
                            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
                            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
                        ]
                    };
                    // Apply strain to upper-triangular cell vectors
                    let v1 = mul([cell.diagonal[0], 0.0, 0.0]);
                    let v2 = mul([cell.tilt[0], cell.diagonal[1], 0.0]);
                    let v3 = mul([cell.tilt[1], cell.tilt[2], cell.diagonal[2]]);
                    // Keep upper-triangular when possible (exact for a<=b since m is symmetric,
                    // use QR rotation to restore upper-triangular basis without changing internal geometry!)
                    let e1_norm = dot3(v1, v1).sqrt();
                    let q1 = [v1[0] / e1_norm, v1[1] / e1_norm, v1[2] / e1_norm];
                    let r12 = dot3(q1, v2);
                    let u2 = [v2[0] - r12 * q1[0], v2[1] - r12 * q1[1], v2[2] - r12 * q1[2]];
                    let e2_norm = dot3(u2, u2).sqrt();
                    let q2 = [u2[0] / e2_norm, u2[1] / e2_norm, u2[2] / e2_norm];
                    let q3 = cross3(q1, q2);
                    let r13 = dot3(q1, v3);
                    let r23 = dot3(q2, v3);
                    let r33 = dot3(q3, v3);
                    let new_cell = Cell {
                        diagonal: [e1_norm, e2_norm, r33],
                        tilt: [r12, r13, r23],
                    };
                    let new_pos: Vec<Vec3> = positions
                        .iter()
                        .map(|&p| {
                            let mp = mul(p);
                            [dot3(q1, mp), dot3(q2, mp), dot3(q3, mp)]
                        })
                        .collect();
                    (new_cell, new_pos)
                };
                // Skip off-diagonal for ComZ since ComZ is not rotationally invariant (z-axis fixed)
                if matches!(state.cv, CollectiveVariable::ComZ { .. }) && a != b {
                    continue;
                }
                let (cp, pp) = apply_strain(1.0);
                let (cm, pm) = apply_strain(-1.0);
                let mut f_tmp = vec![[0.0; 3]; n];
                let mut v_tmp = [[0.0; 3]; 3];
                let (up, _) = evaluate_metadynamics(cp, &pp, state, &mut f_tmp, &mut v_tmp).unwrap();
                let (um, _) = evaluate_metadynamics(cm, &pm, state, &mut f_tmp, &mut v_tmp).unwrap();
                let du_deps = (up - um) / (2.0 * eps);
                let v_ana = if a == b {
                    2.0 * virial[a][a]
                } else {
                    virial[a][b] + virial[b][a]
                };
                max_v_err = max_v_err.max((v_ana - du_deps).abs());
            }
        }
        assert!(max_v_err < 1e-6, "MetaD virial FD max_err={max_v_err:.3e}");
    }

    #[test]
    fn metad_all_cvs_match_force_and_virial_finite_differences() {
        let cell = triclinic_cell();
        let pos = vec![
            [0.4, 0.5, 0.6],
            [0.65, 0.52, 0.72],
            [0.82, 0.78, 0.68],
            [1.05, 0.72, 0.91],
            [2.1, 1.8, 2.3],
            [2.3, 1.95, 2.15],
        ];
        let hills_dist = vec![
            GaussianHill { center: 1.8, height: 1.5, sigma: 0.25 },
            GaussianHill { center: 2.3, height: 0.9, sigma: 0.30 },
        ];
        let mut st_dist = MetadynamicsState::new(
            CollectiveVariable::ComDist {
                group_a: vec![0, 1],
                weights_a: vec![0.4, 0.6],
                group_b: vec![4, 5],
                weights_b: vec![0.5, 0.5],
            },
            1.2,
            0.25,
            8.0,
            300.0,
            100,
        )
        .unwrap();
        st_dist.hills = hills_dist;
        verify_fd(cell, &pos, &st_dist);

        let mut st_z = MetadynamicsState::new(
            CollectiveVariable::ComZ {
                group_a: vec![0, 1],
                weights_a: vec![0.3, 0.7],
                group_b: vec![4, 5],
                weights_b: vec![0.5, 0.5],
                periodic: true,
            },
            1.2,
            0.3,
            8.0,
            300.0,
            100,
        )
        .unwrap();
        st_z.hills = vec![
            GaussianHill { center: -1.4, height: 1.2, sigma: 0.3 },
            GaussianHill { center: -1.7, height: 0.8, sigma: 0.25 },
        ];
        verify_fd(cell, &pos, &st_z);

        let mut st_ang = MetadynamicsState::new(
            CollectiveVariable::Angle { atoms: [0, 1, 2] },
            1.0,
            0.2,
            6.0,
            300.0,
            100,
        )
        .unwrap();
        st_ang.hills = vec![
            GaussianHill { center: 1.8, height: 1.1, sigma: 0.2 },
            GaussianHill { center: 2.2, height: 0.7, sigma: 0.25 },
        ];
        verify_fd(cell, &pos, &st_ang);

        let mut st_dih = MetadynamicsState::new(
            CollectiveVariable::Dihedral { atoms: [0, 1, 2, 3] },
            1.0,
            0.35,
            6.0,
            300.0,
            100,
        )
        .unwrap();
        st_dih.hills = vec![
            GaussianHill { center: 0.5, height: 1.2, sigma: 0.35 },
            GaussianHill { center: -2.9, height: 0.9, sigma: 0.35 },
        ];
        verify_fd(cell, &pos, &st_dih);
    }

    #[test]
    fn wt_metad_reconstructs_double_well_free_energy() {
        // 1D overdamped Langevin test on symmetric double-well V(x) = H * (x^2 - 1)^2, H = 10 kJ/mol
        let temp = 300.0;
        let kbt = KB * temp;
        let h_barrier = 10.0;
        let mut state = MetadynamicsState::new(
            CollectiveVariable::ComZ {
                group_a: vec![0],
                weights_a: vec![1.0],
                group_b: vec![],
                weights_b: vec![],
                periodic: false,
            },
            0.4,   // W0 = 0.4 kJ/mol
            0.12,  // sigma = 0.12
            8.0,   // gamma = 8
            temp,
            25,    // pace
        )
        .unwrap();

        let mut rng_s = 0x51a7_9e37_u64;
        let mut randn = || {
            let mut next = || {
                rng_s = rng_s.wrapping_add(0x9e3779b97f4a7c15);
                let mut z = rng_s;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
                z ^ (z >> 31)
            };
            let u1 = ((next() >> 11) as f64 + 0.5) / ((1u64 << 53) as f64);
            let u2 = ((next() >> 11) as f64 + 0.5) / ((1u64 << 53) as f64);
            (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
        };

        let dt = 0.002;
        let noise_amp = (2.0 * kbt * dt).sqrt();
        let mut x = -1.0f64;
        for step in 1..=60_000u64 {
            let dv_true = 4.0 * h_barrier * x * (x * x - 1.0);
            let (_, dv_bias) = state.bias_and_deriv(x, None);
            x += -(dv_true + dv_bias) * dt + noise_amp * randn();
            if step % state.pace == 0 {
                state.deposit_hill(x, None);
            }
        }

        let grid: Vec<f64> = (-26..=26).map(|i| i as f64 * 0.05).collect();
        let fes = state.reconstruct_fes(&grid, None);
        let exact: Vec<f64> = grid.iter().map(|&g| h_barrier * (g * g - 1.0).powi(2)).collect();
        let diffs: Vec<f64> = fes.iter().zip(&exact).map(|(&a, &b)| a - b).collect();
        let shift = diffs.iter().sum::<f64>() / (diffs.len() as f64);
        let rmse = (diffs.iter().map(|&d| (d - shift).powi(2)).sum::<f64>() / (diffs.len() as f64))
            .sqrt();
        assert!(
            rmse < 0.8,
            "WT-MetaD double-well FES RMSE={rmse:.3} kJ/mol exceeds 0.8 kJ/mol"
        );
    }

    #[test]
    fn metad_2d_matches_force_and_virial_finite_differences_and_reconstructs_2d_fes() {
        let cell = triclinic_cell();
        let pos = vec![
            [0.6, 0.5, 0.8],
            [1.4, 0.8, 1.2],
            [1.9, 1.5, 1.0],
            [2.5, 1.2, 1.8],
            [3.1, 2.3, 2.6],
            [3.6, 2.7, 3.1],
        ];
        let mut st = Metadynamics2DState::new(
            [
                CollectiveVariable::ComDist {
                    group_a: vec![0, 1],
                    weights_a: vec![0.4, 0.6],
                    group_b: vec![4, 5],
                    weights_b: vec![0.5, 0.5],
                },
                CollectiveVariable::Dihedral { atoms: [0, 1, 2, 3] },
            ],
            1.5,
            [0.18, 0.35],
            8.0,
            300.0,
            10,
        )
        .unwrap();
        let mut f0 = vec![[0.0; 3]; pos.len()];
        let mut v0 = [[0.0; 3]; 3];
        let (_, s_cur) = evaluate_metadynamics_2d(cell, &pos, &st, &mut f0, &mut v0).unwrap();
        let periods = st.periods(cell);
        st.deposit_hill([s_cur[0] - 0.12, s_cur[1] + 0.25], periods);
        st.deposit_hill([s_cur[0] + 0.08, s_cur[1] - 0.18], periods);

        let mut forces = vec![[0.0; 3]; pos.len()];
        let mut virial = [[0.0; 3]; 3];
        let (u0, _) = evaluate_metadynamics_2d(cell, &pos, &st, &mut forces, &mut virial).unwrap();
        assert!(u0.is_finite());

        // Force FD
        let h = 1e-6;
        let mut max_f_err = 0.0f64;
        for i in 0..pos.len() {
            for a in 0..3 {
                let mut pp = pos.clone();
                let mut pm = pos.clone();
                pp[i][a] += h;
                pm[i][a] -= h;
                let mut ft = vec![[0.0; 3]; pos.len()];
                let mut vt = [[0.0; 3]; 3];
                let (up, _) = evaluate_metadynamics_2d(cell, &pp, &st, &mut ft, &mut vt).unwrap();
                let (um, _) = evaluate_metadynamics_2d(cell, &pm, &st, &mut ft, &mut vt).unwrap();
                let f_fd = -(up - um) / (2.0 * h);
                max_f_err = max_f_err.max((forces[i][a] - f_fd).abs());
            }
        }
        assert!(max_f_err < 1e-7, "2D MetaD force FD max_err={max_f_err:.3e}");

        // 2D WT-MetaD affine box strain virial finite difference (< 1e-6)
        let eps = 1e-6;
        let mut max_v_err = 0.0f64;
        for a in 0..3 {
            for b in a..3 {
                let apply_strain = |sign: f64| {
                    let e = sign * eps;
                    let mut m = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
                    if a == b {
                        m[a][a] += e;
                    } else {
                        m[a][b] += 0.5 * e;
                        m[b][a] += 0.5 * e;
                    }
                    let mul = |v: Vec3| -> Vec3 {
                        [
                            m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
                            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
                            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
                        ]
                    };
                    let v1 = mul([cell.diagonal[0], 0.0, 0.0]);
                    let v2 = mul([cell.tilt[0], cell.diagonal[1], 0.0]);
                    let v3 = mul([cell.tilt[1], cell.tilt[2], cell.diagonal[2]]);
                    let e1_norm = dot3(v1, v1).sqrt();
                    let q1 = [v1[0] / e1_norm, v1[1] / e1_norm, v1[2] / e1_norm];
                    let r12 = dot3(q1, v2);
                    let u2 = [v2[0] - r12 * q1[0], v2[1] - r12 * q1[1], v2[2] - r12 * q1[2]];
                    let e2_norm = dot3(u2, u2).sqrt();
                    let q2 = [u2[0] / e2_norm, u2[1] / e2_norm, u2[2] / e2_norm];
                    let q3 = cross3(q1, q2);
                    let r13 = dot3(q1, v3);
                    let r23 = dot3(q2, v3);
                    let r33 = dot3(q3, v3);
                    let new_cell = Cell {
                        diagonal: [e1_norm, e2_norm, r33],
                        tilt: [r12, r13, r23],
                    };
                    let new_pos: Vec<Vec3> = pos
                        .iter()
                        .map(|&p| {
                            let mp = mul(p);
                            [dot3(q1, mp), dot3(q2, mp), dot3(q3, mp)]
                        })
                        .collect();
                    (new_cell, new_pos)
                };
                let (cp, pp) = apply_strain(1.0);
                let (cm, pm) = apply_strain(-1.0);
                let mut ft = vec![[0.0; 3]; pos.len()];
                let mut vt = [[0.0; 3]; 3];
                let (up, _) = evaluate_metadynamics_2d(cp, &pp, &st, &mut ft, &mut vt).unwrap();
                let (um, _) = evaluate_metadynamics_2d(cm, &pm, &st, &mut ft, &mut vt).unwrap();
                let du_deps = (up - um) / (2.0 * eps);
                let v_ana = if a == b {
                    2.0 * virial[a][a]
                } else {
                    virial[a][b] + virial[b][a]
                };
                max_v_err = max_v_err.max((v_ana - du_deps).abs());
            }
        }
        assert!(max_v_err < 1e-6, "2D MetaD virial FD max_err={max_v_err:.3e}");

        // Parameter validation guard: bias_factor <= 1.0 or NaN must be rejected
        for bad_gamma in [f64::NAN, f64::NEG_INFINITY, -2.0, 0.0, 0.5, 1.0] {
            assert!(
                MetadynamicsState::new(
                    CollectiveVariable::Angle { atoms: [0, 1, 2] },
                    1.0,
                    0.2,
                    bad_gamma,
                    300.0,
                    10
                )
                .is_err(),
                "1D MetaD should reject bias_factor={bad_gamma}"
            );
            assert!(
                Metadynamics2DState::new(
                    [
                        CollectiveVariable::Angle { atoms: [0, 1, 2] },
                        CollectiveVariable::Dihedral { atoms: [0, 1, 2, 3] },
                    ],
                    1.0,
                    [0.2, 0.3],
                    bad_gamma,
                    300.0,
                    10
                )
                .is_err(),
                "2D MetaD should reject bias_factor={bad_gamma}"
            );
        }
        assert!(
            Metadynamics2DState::new(
                [
                    CollectiveVariable::Angle { atoms: [0, 1, 2] },
                    CollectiveVariable::Dihedral { atoms: [0, 1, 2, 3] },
                ],
                1.0,
                [0.2, 0.3],
                f64::INFINITY,
                300.0,
                10
            )
            .is_ok(),
            "2D MetaD should accept +inf bias_factor for standard MetaD"
        );

        // 2D Langevin double-well FES reconstruction: U(x,y) = 4*(x^2 - 1)^2 + 3*(y^2 - 1)^2
        let temp_k = 300.0;
        let kbt = KB * temp_k;
        let mut st2 = Metadynamics2DState::new(
            [
                CollectiveVariable::ComZ {
                    group_a: vec![0],
                    weights_a: vec![1.0],
                    group_b: vec![],
                    weights_b: vec![],
                    periodic: false,
                },
                CollectiveVariable::ComZ {
                    group_a: vec![1],
                    weights_a: vec![1.0],
                    group_b: vec![],
                    weights_b: vec![],
                    periodic: false,
                },
            ],
            0.35,
            [0.22, 0.22],
            5.0,
            temp_k,
            25,
        )
        .unwrap();
        let mut rng_s = 0xCAFE_BABE_1234_5678u64;
        let mut randn = || -> f64 {
            let mut next = || {
                rng_s = rng_s.wrapping_add(0x9e3779b97f4a7c15);
                let mut z = rng_s;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
                z ^ (z >> 31)
            };
            let u1 = ((next() >> 11) as f64 + 0.5) / ((1u64 << 53) as f64);
            let u2 = ((next() >> 11) as f64 + 0.5) / ((1u64 << 53) as f64);
            (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
        };
        let dt = 0.002;
        let noise_amp = (2.0 * kbt * dt).sqrt();
        let mut x = -1.0f64;
        let mut y = -1.0f64;
        for step in 1..=80_000u64 {
            let dvx = 16.0 * x * (x * x - 1.0);
            let dvy = 12.0 * y * (y * y - 1.0);
            let (_, dv_b) = st2.bias_and_deriv([x, y], [None, None]);
            x += -(dvx + dv_b[0]) * dt + noise_amp * randn();
            y += -(dvy + dv_b[1]) * dt + noise_amp * randn();
            if step % st2.pace == 0 {
                st2.deposit_hill([x, y], [None, None]);
            }
        }
        let grid: Vec<f64> = (-12..=12).map(|i| i as f64 * 0.1).collect();
        let fes = st2.reconstruct_fes_2d(&grid, &grid, [None, None]);
        let mut diffs = Vec::new();
        for (i, &gx) in grid.iter().enumerate() {
            for (j, &gy) in grid.iter().enumerate() {
                let exact = 4.0 * (gx * gx - 1.0).powi(2) + 3.0 * (gy * gy - 1.0).powi(2);
                if exact <= 8.0 {
                    diffs.push(fes[i][j] - exact);
                }
            }
        }
        let mean_d = diffs.iter().sum::<f64>() / (diffs.len() as f64);
        let rmse = (diffs.iter().map(|&d| (d - mean_d).powi(2)).sum::<f64>() / (diffs.len() as f64))
            .sqrt();
        assert!(
            rmse < 1.5,
            "2D WT-MetaD double-well FES RMSE={rmse:.3} kJ/mol exceeds 1.5 kJ/mol"
        );
    }
}
