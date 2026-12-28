#![allow(clippy::needless_range_loop)]
//! Frontier Molecular Orbital (HOMO / LUMO) Heteroatom Hückel + Slater–Koster
//! $2p_\pi / 2p_\sigma$ Intermolecular Electronic Coupling Projector.
//!
//! Resolves the top-journal theoretical failure mode of center-of-mass exponential
//! decay (`J ~ V0 * exp(-beta * d)`) by explicitly constructing the conjugated
//! backbone $\pi$-orbital eigenstates (`HOMO` for Donor holes, `LUMO` for Acceptor
//! electrons) with exact nodal phase signs $c_\mu$ and local atomic $2p_z$ lobe axes
//! $\hat{\mathbf{n}}_\mu$, reproducing nodal phase cancellation and sign inversions
//! under lateral $\pi$-stacking slip (`~0.07-0.14 nm`).

use crate::topology::{MolSpan, mic_cell};
use dynamol_core::Cell;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize, Default)]
pub enum CouplingModel {
    /// Phase-aware conjugated Hückel FMO (`HOMO`/`LUMO`) + all-atom Slater–Koster $2p_\pi/2p_\sigma$ overlap.
    #[default]
    FmoSlaterKoster,
    /// Legacy center-of-mass / closest-contact isotropic exponential decay.
    EmpiricalExponential,
}

impl CouplingModel {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::FmoSlaterKoster => "fmo_slater_koster",
            Self::EmpiricalExponential => "empirical_exponential",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FrontierOrbitalKind {
    Homo,
    Lumo,
}

/// Per-molecule conjugated frontier-orbital $2p_z$ representation in simulation frame.
#[derive(Clone, Debug)]
pub struct FmoMolecule {
    /// Unwrapped Cartesian coordinates (anchored around the molecule'swrapped COM) of active $\pi$-atoms.
    pub atom_pos: Vec<[f64; 3]>,
    /// Local unit $2p_z$ orbital axis $\hat{\mathbf{n}}_\mu$ for each $\pi$-atom.
    pub atom_normals: Vec<[f64; 3]>,
    /// Unit-normalized ($\sum_\mu c_\mu^2 = 1$) frontier-orbital (`HOMO` or `LUMO`) coefficients $c_\mu$.
    pub fmo_coeffs: Vec<f64>,
    /// Monomer eclipsed self-overlap normalization at R0 = 0.350 nm so cofacial dimers yield 1.0 * V0.
    pub self_eclipsed_norm: f64,
}

#[inline]
fn infer_atomic_number_from_mass(mass: f64) -> u8 {
    if mass < 2.5 {
        1
    } else if (10.5..13.2).contains(&mass) {
        6
    } else if (13.2..15.2).contains(&mass) {
        7
    } else if (15.2..17.5).contains(&mass) {
        8
    } else if (17.5..21.0).contains(&mass) {
        9
    } else if (26.0..29.5).contains(&mass) {
        14
    } else if (29.5..31.5).contains(&mass) {
        15
    } else if (31.5..34.2).contains(&mass) {
        16
    } else if (34.2..38.0).contains(&mass) {
        17
    } else if (75.0..82.0).contains(&mass) {
        34
    } else {
        6
    }
}

/// Streitwieser heteroatom Hückel Coulomb shift $h_Z$ (where $H_{\mu\mu} = -h_Z |\beta_0|$)
/// and $\pi$-electron count contributed to the conjugated system.
#[inline]
fn huckel_atom_params(z: u8, degree: usize) -> (f64, usize) {
    match z {
        6 => (0.0, 1),
        7 => {
            if degree <= 2 {
                (0.55, 1) // pyridine / imine / benzothiadiazole sp2 N
            } else {
                (1.35, 2) // pyrrole / carbazole / amine N
            }
        }
        8 => {
            if degree <= 1 {
                (1.05, 1) // carbonyl =O
            } else {
                (2.00, 2) // furan / ether O
            }
        }
        16 => (1.15, 2), // thiophene S (2-pi-e donor; Streitwieser h_S > 1.0 preserves true a2 HOMO ordering)
        34 => (1.05, 2), // selenophene Se (2-pi-e donor)
        9 => (1.80, 2),  // aromatic C-F substituent
        17 => (1.20, 2), // aromatic C-Cl substituent
        _ => (0.0, 1),
    }
}

#[inline]
fn huckel_bond_eta(za: u8, zb: u8) -> f64 {
    match (za.min(zb), za.max(zb)) {
        (6, 6) => 1.00,
        (6, 7) => 0.95,
        (6, 8) => 0.85,
        (6, 16) => 0.72,
        (6, 34) => 0.65,
        (7, 16) => 0.78, // BTP / BT N-S ring bond
        (6, 9) | (6, 17) => 0.55,
        _ => 0.80,
    }
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm3(v: [f64; 3]) -> Option<[f64; 3]> {
    let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    (n > 1e-10).then(|| [v[0] / n, v[1] / n, v[2] / n])
}

/// Real symmetric Householder + implicit QL eigensolver returning `(eigenvalues_asc, eigenvectors_by_col)`.
pub fn solve_huckel_symmetric_eigen(mut a: Vec<Vec<f64>>) -> (Vec<f64>, Vec<Vec<f64>>) {
    let n = a.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    if n == 1 {
        return (vec![a[0][0]], vec![vec![1.0]]);
    }
    let mut d = vec![0.0f64; n];
    let mut e = vec![0.0f64; n];
    for i in (1..n).rev() {
        let l = i - 1;
        let mut h = 0.0f64;
        let mut scale = 0.0f64;
        if l > 0 {
            for k in 0..=l {
                scale += a[i][k].abs();
            }
            if scale == 0.0 {
                e[i] = a[i][l];
            } else {
                for k in 0..=l {
                    a[i][k] /= scale;
                    h += a[i][k] * a[i][k];
                }
                let f = a[i][l];
                let g = if f >= 0.0 { -h.sqrt() } else { h.sqrt() };
                e[i] = scale * g;
                h -= f * g;
                a[i][l] = f - g;
                let mut f_acc = 0.0f64;
                for j in 0..=l {
                    a[j][i] = a[i][j] / h;
                    let mut g_val = 0.0f64;
                    for k in 0..=j {
                        g_val += a[j][k] * a[i][k];
                    }
                    for k in (j + 1)..=l {
                        g_val += a[k][j] * a[i][k];
                    }
                    e[j] = g_val / h;
                    f_acc += e[j] * a[i][j];
                }
                let hh = f_acc / (h + h);
                for j in 0..=l {
                    let f_j = a[i][j];
                    let g_j = e[j] - hh * f_j;
                    e[j] = g_j;
                    for k in 0..=j {
                        a[j][k] -= f_j * e[k] + g_j * a[i][k];
                    }
                }
            }
        } else {
            e[i] = a[i][l];
        }
        d[i] = h;
    }
    d[0] = 0.0;
    e[0] = 0.0;
    for i in 0..n {
        if d[i] != 0.0 {
            for j in 0..i {
                let mut g = 0.0f64;
                for k in 0..i {
                    g += a[i][k] * a[k][j];
                }
                for k in 0..i {
                    a[k][j] -= g * a[k][i];
                }
            }
        }
        d[i] = a[i][i];
        a[i][i] = 1.0;
        for j in 0..i {
            a[j][i] = 0.0;
            a[i][j] = 0.0;
        }
    }
    for i in 1..n {
        e[i - 1] = e[i];
    }
    e[n - 1] = 0.0;

    // Implicit QL
    for l in 0..n {
        let mut iter = 0usize;
        loop {
            let mut m = l;
            while m + 1 < n {
                let dd = d[m].abs() + d[m + 1].abs();
                if e[m].abs() <= 1e-14 * dd.max(1e-30) {
                    break;
                }
                m += 1;
            }
            if m == l {
                break;
            }
            iter += 1;
            if iter > 80 {
                break;
            }
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let mut r = g.hypot(1.0);
            let denom = g + if g >= 0.0 { r } else { -r };
            g = d[m] - d[l] + e[l] / denom;
            let mut s = 1.0f64;
            let mut c = 1.0f64;
            let mut p = 0.0f64;
            for i in (l..m).rev() {
                let f = s * e[i];
                let b = c * e[i];
                r = f.hypot(g);
                e[i + 1] = r;
                if r == 0.0 {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                for row in &mut a {
                    let fz = row[i + 1];
                    row[i + 1] = s * row[i] + c * fz;
                    row[i] = c * row[i] - s * fz;
                }
            }
            if r == 0.0 && m > l {
                continue;
            }
            d[l] -= p;
            e[l] = g;
            e[m] = 0.0;
        }
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| d[i].total_cmp(&d[j]));
    let evals: Vec<f64> = order.iter().map(|&col| d[col]).collect();
    let evecs: Vec<Vec<f64>> = order
        .iter()
        .map(|&col| {
            let mut v: Vec<f64> = (0..n).map(|row| a[row][col]).collect();
            // Deterministic phase gauge: largest-magnitude entry is positive.
            let mut best_k = 0usize;
            for k in 1..n {
                if v[k].abs() > v[best_k].abs() {
                    best_k = k;
                }
            }
            if v[best_k] < 0.0 {
                for x in &mut v {
                    *x = -*x;
                }
            }
            v
        })
        .collect();
    (evals, evecs)
}

/// Construct the active conjugated frontier molecular orbital (`HOMO` or `LUMO`)
/// for molecule span `sp` at the current MD frame geometry.
pub fn build_fmo_molecule(
    positions: &[[f64; 3]],
    sp: &MolSpan,
    cell: Cell,
    global_normal: [f64; 3],
    com_wrapped: [f64; 3],
    kind: FrontierOrbitalKind,
) -> FmoMolecule {
    let offsets = &sp.heavy_offsets;
    if offsets.is_empty() {
        return FmoMolecule {
            atom_pos: vec![com_wrapped],
            atom_normals: vec![global_normal],
            fmo_coeffs: vec![1.0],
            self_eclipsed_norm: 1.0,
        };
    }

    // Unwrap heavy atoms relative to `com_wrapped` so intramolecular geometry is continuous.
    let nh = offsets.len();
    let mut heavy_pos = Vec::with_capacity(nh);
    let mut heavy_z = Vec::with_capacity(nh);
    for &off in offsets {
        let p = positions[sp.start + off];
        let d = mic_cell(cell, [p[0] - com_wrapped[0], p[1] - com_wrapped[1], p[2] - com_wrapped[2]]);
        heavy_pos.push([com_wrapped[0] + d[0], com_wrapped[1] + d[1], com_wrapped[2] + d[2]]);
        let m = sp.masses.get(off).copied().unwrap_or(12.011);
        heavy_z.push(infer_atomic_number_from_mass(m));
    }

    if nh == 1 {
        return FmoMolecule {
            atom_pos: heavy_pos,
            atom_normals: vec![global_normal],
            fmo_coeffs: vec![1.0],
            self_eclipsed_norm: 1.0,
        };
    }

    // Build covalent heavy-atom adjacency (`0.08 nm < r <= 0.192 nm`, covering C=C, C-N, and thiophene C-S).
    let mut cov_adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); nh];
    for a in 0..nh {
        for b in (a + 1)..nh {
            let dx = heavy_pos[b][0] - heavy_pos[a][0];
            let dy = heavy_pos[b][1] - heavy_pos[a][1];
            let dz = heavy_pos[b][2] - heavy_pos[a][2];
            let r = (dx * dx + dy * dy + dz * dz).sqrt();
            if r > 0.08 && r <= 0.192 {
                cov_adj[a].push((b, r));
                cov_adj[b].push((a, r));
            }
        }
    }

    // Count explicitly bonded hydrogens (`mass < 2.5 amu`, `0.075 < r <= 0.132 nm`) on each heavy atom
    // so full-atom aliphatic alkyl side chains (`-CH3`, `-CH2-`, branched `sp3` `-CH-`) are excluded from
    // the conjugated pi-system while preserving united-atom / hydrogen-free conjugated-core fragments.
    let mut h_pos: Vec<[f64; 3]> = Vec::new();
    for off in 0..sp.len {
        let m = sp.masses.get(off).copied().unwrap_or(12.011);
        if m < 2.5 {
            let p = positions[sp.start + off];
            let d = mic_cell(cell, [p[0] - com_wrapped[0], p[1] - com_wrapped[1], p[2] - com_wrapped[2]]);
            h_pos.push([com_wrapped[0] + d[0], com_wrapped[1] + d[1], com_wrapped[2] + d[2]]);
        }
    }
    let mut h_deg = vec![0usize; nh];
    if !h_pos.is_empty() {
        for a in 0..nh {
            let pa = heavy_pos[a];
            for &ph in &h_pos {
                let dx = ph[0] - pa[0];
                let dy = ph[1] - pa[1];
                let dz = ph[2] - pa[2];
                let r2 = dx * dx + dy * dy + dz * dz;
                if r2 > 0.075 * 0.075 && r2 <= 0.132 * 0.132 {
                    h_deg[a] += 1;
                }
            }
        }
    }

    // Filter candidate sp2/aromatic backbone sites:
    // - exclude obvious sp3 quaternary carbons (`heavy_deg >= 4`)
    // - when explicit hydrogens are present, exclude sp3 saturated carbons (`total_deg >= 4` or `C` with `>= 2 H`)
    let is_cand: Vec<bool> = (0..nh)
        .map(|a| {
            let hd = cov_adj[a].len();
            if hd == 0 || hd > 3 {
                return false;
            }
            if !h_pos.is_empty() {
                let tot_deg = hd + h_deg[a];
                if matches!(heavy_z[a], 6..=8) && tot_deg >= 4 {
                    return false;
                }
            }
            true
        })
        .collect();

    // Extract largest connected conjugated component (capped cleanly at 96 conjugated core atoms for fast O(N^3) QL).
    let mut visited = vec![false; nh];
    let mut best_comp: Vec<usize> = Vec::new();
    let mut q = VecDeque::new();
    for s in 0..nh {
        if !is_cand[s] || visited[s] {
            continue;
        }
        visited[s] = true;
        q.push_back(s);
        let mut comp = Vec::new();
        while let Some(u) = q.pop_front() {
            comp.push(u);
            if comp.len() >= 96 {
                q.clear();
                break;
            }
            for &(v, _) in &cov_adj[u] {
                if is_cand[v] && !visited[v] {
                    visited[v] = true;
                    q.push_back(v);
                }
            }
        }
        if comp.len() > best_comp.len() {
            best_comp = comp;
        }
    }
    if best_comp.is_empty() {
        best_comp = (0..nh.min(32)).collect();
    }

    let m_pi = best_comp.len();
    let mut local_of = vec![None; nh];
    for (li, &gi) in best_comp.iter().enumerate() {
        local_of[gi] = Some(li);
    }

    // Assemble Hückel pi-Hamiltonian (in units of |beta_0|, so bonding beta < 0 -> lowest eigenvalue = most bonding MO).
    let mut h_mat = vec![vec![0.0f64; m_pi]; m_pi];
    let mut n_pi_electrons = 0usize;
    for (li, &gi) in best_comp.iter().enumerate() {
        let deg_pi = cov_adj[gi]
            .iter()
            .filter(|&&(nb, _)| local_of[nb].is_some())
            .count();
        let (h_z, n_el) = huckel_atom_params(heavy_z[gi], deg_pi);
        h_mat[li][li] = -h_z;
        n_pi_electrons += n_el;
        for &(nb, r_nm) in &cov_adj[gi] {
            if let Some(lj) = local_of[nb]
                && li < lj
            {
                let eta = huckel_bond_eta(heavy_z[gi], heavy_z[nb]);
                let beta_ij = -eta * (-(r_nm - 0.140) / 0.045).exp();
                h_mat[li][lj] = beta_ij;
                h_mat[lj][li] = beta_ij;
            }
        }
    }

    let (_evals, evecs) = solve_huckel_symmetric_eigen(h_mat);
    let homo_idx = ((n_pi_electrons / 2).saturating_sub(1)).min(m_pi - 1);
    let lumo_idx = (homo_idx + 1).min(m_pi - 1);
    let orb_idx = match kind {
        FrontierOrbitalKind::Homo => homo_idx,
        FrontierOrbitalKind::Lumo => lumo_idx,
    };
    let fmo_coeffs = evecs[orb_idx].clone();

    // Compute local atomic 2p_z unit normals aligned consistently with `global_normal`
    // so orbital phase signs `c_mu` live in a coherent molecular frame.
    let mut atom_pos = Vec::with_capacity(m_pi);
    let mut atom_normals = Vec::with_capacity(m_pi);
    for &gi in &best_comp {
        let p0 = heavy_pos[gi];
        atom_pos.push(p0);
        let nbs = &cov_adj[gi];
        let mut n_loc = None;
        if nbs.len() >= 2 {
            let p1 = heavy_pos[nbs[0].0];
            let p2 = heavy_pos[nbs[1].0];
            let v1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            let v2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
            n_loc = norm3(cross3(v1, v2));
        } else if nbs.len() == 1 {
            let nb = nbs[0].0;
            if cov_adj[nb].len() >= 2 {
                let p_nb = heavy_pos[nb];
                let mut others = cov_adj[nb].iter().map(|&(k, _)| k);
                if let (Some(a), Some(b)) = (others.next(), others.next()) {
                    let v1 = [heavy_pos[a][0] - p_nb[0], heavy_pos[a][1] - p_nb[1], heavy_pos[a][2] - p_nb[2]];
                    let v2 = [heavy_pos[b][0] - p_nb[0], heavy_pos[b][1] - p_nb[1], heavy_pos[b][2] - p_nb[2]];
                    n_loc = norm3(cross3(v1, v2));
                }
            }
        }
        let mut nv = n_loc.unwrap_or(global_normal);
        let dot_g = nv[0] * global_normal[0] + nv[1] * global_normal[1] + nv[2] * global_normal[2];
        if dot_g < 0.0 {
            nv = [-nv[0], -nv[1], -nv[2]];
        }
        atom_normals.push(nv);
    }

    let mut mol = FmoMolecule {
        atom_pos,
        atom_normals,
        fmo_coeffs,
        self_eclipsed_norm: 1.0,
    };
    let mut shifted = mol.clone();
    for (p_sh, nv) in shifted.atom_pos.iter_mut().zip(&mol.atom_normals) {
        p_sh[0] += 0.350 * nv[0];
        p_sh[1] += 0.350 * nv[1];
        p_sh[2] += 0.350 * nv[2];
    }
    let ref_cell = Cell {
        diagonal: [20.0, 20.0, 20.0],
        tilt: [0.0; 3],
    };
    let raw_self = eval_fmo_slater_koster_raw(ref_cell, &mol, &shifted).abs();
    if raw_self > 1e-4 {
        mol.self_eclipsed_norm = raw_self;
    }
    mol
}

/// Dimensionless Slater–Koster $2p_\pi / 2p_\sigma$ frontier-orbital overlap factor
/// between molecule `mol_i` and `mol_j` under periodic cell `cell`.
///
/// Calibrated so an eclipsed cofacial $\pi$-dimer at $d_0 = 0.35\ \text{nm}$ evaluates
/// to $\approx 1.0$ (multiplying by `sym_v0` yields eV electronic coupling $J_{ij}$),
/// while lateral $\pi$-slip across orbital nodes yields destructive cancellation and sign inversion.
pub fn eval_fmo_slater_koster_unit_overlap(
    cell: Cell,
    mol_i: &FmoMolecule,
    mol_j: &FmoMolecule,
) -> f64 {
    let denom = (mol_i.self_eclipsed_norm * mol_j.self_eclipsed_norm).sqrt().max(1e-4);
    eval_fmo_slater_koster_raw(cell, mol_i, mol_j) / denom
}

fn eval_fmo_slater_koster_raw(
    cell: Cell,
    mol_i: &FmoMolecule,
    mol_j: &FmoMolecule,
) -> f64 {
    const R0_PI_NM: f64 = 0.350;
    const BETA_SK_NM_INV: f64 = 16.5; // 1.65 A^-1 carbon/heteroatom 2p_z Slater decay
    const V_SIGMA_WEIGHT: f64 = 1.00;
    const V_PI_WEIGHT: f64 = 0.28;
    const PAIR_CUT_SQ_NM2: f64 = 0.72 * 0.72;

    let mut j_sum = 0.0f64;
    for (mu, (&pi, &ci)) in mol_i.atom_pos.iter().zip(&mol_i.fmo_coeffs).enumerate() {
        if ci.abs() < 1e-6 {
            continue;
        }
        let ni = mol_i.atom_normals[mu];
        for (nu, (&pj, &cj)) in mol_j.atom_pos.iter().zip(&mol_j.fmo_coeffs).enumerate() {
            if cj.abs() < 1e-6 {
                continue;
            }
            let dr = mic_cell(cell, [pj[0] - pi[0], pj[1] - pi[1], pj[2] - pi[2]]);
            let r2 = dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2];
            if r2 > PAIR_CUT_SQ_NM2 || r2 < 1e-8 {
                continue;
            }
            let r = r2.sqrt();
            let inv_r = 1.0 / r;
            let rhat = [dr[0] * inv_r, dr[1] * inv_r, dr[2] * inv_r];
            let nj = mol_j.atom_normals[nu];

            let cos_ti = ni[0] * rhat[0] + ni[1] * rhat[1] + ni[2] * rhat[2];
            let cos_tj = nj[0] * rhat[0] + nj[1] * rhat[1] + nj[2] * rhat[2];
            let n_dot = ni[0] * nj[0] + ni[1] * nj[1] + ni[2] * nj[2];

            // Slater-Koster 2p_z-2p_z angular decomposition:
            // Head-on pi-stacking (dr || n_i || n_j -> cos_ti = cos_tj = 1, n_dot = 1) -> angular = +V_SIGMA_WEIGHT = +1.0
            let ang_sigma = cos_ti * cos_tj;
            let ang_pi = n_dot - ang_sigma;
            let angular = V_SIGMA_WEIGHT * ang_sigma - V_PI_WEIGHT * ang_pi;

            let radial = (-BETA_SK_NM_INV * (r - R0_PI_NM)).exp();
            j_sum += ci * cj * radial * angular;
        }
    }
    j_sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fmo_slater_koster_captures_nodal_phase_cancellation_under_lateral_pi_slip() {
        // Cofacial conjugated ethene/butadiene-like pi dimer at dz = 0.35 nm:
        // LUMO has nodal sign alternation (+1/sqrt(2), -1/sqrt(2)).
        // Sliding the upper molecule laterally along the C=C bond by dx = 0 -> 0.14 nm
        // MUST invert the sign of J_ij and pass through a nodal zero!
        let cell = Cell {
            diagonal: [4.0, 4.0, 4.0],
            tilt: [0.0; 3],
        };
        let sp = MolSpan {
            template: "ACC".into(),
            start: 0,
            len: 2,
            masses: vec![12.011, 12.011],
            total_mass: 24.022,
            heavy_offsets: vec![0, 1],
        };
        let pos_bottom = vec![[1.93, 2.0, 1.80], [2.07, 2.0, 1.80]];
        let mol_bot = build_fmo_molecule(
            &pos_bottom,
            &sp,
            cell,
            [0.0, 0.0, 1.0],
            [2.0, 2.0, 1.80],
            FrontierOrbitalKind::Lumo,
        );
        // Verify LUMO coefficients have opposite nodal signs (+c, -c)
        assert!(
            mol_bot.fmo_coeffs[0] * mol_bot.fmo_coeffs[1] < -0.45,
            "LUMO must be antibonding with nodal sign flip: {:?}",
            mol_bot.fmo_coeffs
        );

        let eval_at_slip = |dx: f64| -> f64 {
            let pos_top = vec![[1.93 + dx, 2.0, 2.15], [2.07 + dx, 2.0, 2.15]];
            let mol_top = build_fmo_molecule(
                &pos_top,
                &sp,
                cell,
                [0.0, 0.0, 1.0],
                [2.0 + dx, 2.0, 2.15],
                FrontierOrbitalKind::Lumo,
            );
            0.05 * eval_fmo_slater_koster_unit_overlap(cell, &mol_bot, &mol_top)
        };

        let j_eclipsed = eval_at_slip(0.0);
        let j_slipped = eval_at_slip(0.14);
        assert!(j_eclipsed > 0.03, "eclipsed J should be ~40-50 meV, got {j_eclipsed}");
        assert!(
            j_slipped < -0.0015,
            "half-bond lateral slip across LUMO node must invert J sign, got {j_slipped}"
        );
        // Intermediate slip must cross near zero (nodal cancellation)
        let mut min_abs_j = f64::INFINITY;
        for step in 0..=40 {
            let dx = 0.14 * (step as f64) / 40.0;
            min_abs_j = min_abs_j.min(eval_at_slip(dx).abs());
        }
        assert!(min_abs_j < 0.003, "nodal zero crossing expected, min |J| = {min_abs_j}");
    }

    #[test]
    fn fmo_excludes_explicit_aliphatic_alkyl_side_chains_from_pi_backbone() {
        // Ethene pi-core (C0=C1) with an attached explicit ethyl side chain (-CH2-CH3 + 5 H atoms).
        // Only the 2 sp2 carbons (C0, C1) must enter the Hückel pi-Hamiltonian.
        let cell = Cell {
            diagonal: [5.0, 5.0, 5.0],
            tilt: [0.0; 3],
        };
        // 1-butene (`CH2=CH-CH2-CH3`): terminal `=CH2` (sp2, 2H, tot_deg=3) and `=CH-` (sp2, 1H, tot_deg=3)
        // MUST stay in the pi-backbone, while aliphatic `-CH2-` (tot_deg=4) and `-CH3` (tot_deg=4) MUST be excluded.
        let pos = vec![
            [2.00, 2.00, 2.00],  // 0: C0 (=CH-, sp2: C1 + C2 + 1H = 3)
            [2.134, 2.00, 2.00], // 1: C1 (=CH2, sp2: C0 + 2H = 3)
            [1.92, 2.13, 2.00],  // 2: C2 (-CH2-, sp3: C0 + C3 + 2H = 4)
            [1.92, 2.28, 2.00],  // 3: C3 (-CH3, sp3: C2 + 3H = 4)
            [2.00, 1.90, 2.00],  // 4: H on C0
            [2.20, 2.08, 2.00],  // 5: H1 on C1
            [2.20, 1.92, 2.00],  // 6: H2 on C1
            [1.83, 2.13, 2.06],  // 7: H1 on C2
            [1.83, 2.13, 1.94],  // 8: H2 on C2
            [1.92, 2.34, 2.08],  // 9: H1 on C3
            [1.92, 2.34, 1.92],  // 10: H2 on C3
            [2.01, 2.32, 2.00],  // 11: H3 on C3
        ];
        let sp = MolSpan {
            template: "ALKYL_PI".into(),
            start: 0,
            len: pos.len(),
            masses: vec![
                12.011, 12.011, 12.011, 12.011,
                1.008, 1.008, 1.008, 1.008, 1.008, 1.008, 1.008, 1.008,
            ],
            total_mass: 56.108,
            heavy_offsets: vec![0, 1, 2, 3],
        };
        let mol = build_fmo_molecule(
            &pos,
            &sp,
            cell,
            [0.0, 0.0, 1.0],
            [2.0, 2.1, 2.0],
            FrontierOrbitalKind::Lumo,
        );
        assert_eq!(
            mol.atom_pos.len(),
            2,
            "aliphatic -CH2-CH3 carbons must be excluded from conjugated pi-backbone, got {} atoms",
            mol.atom_pos.len()
        );
    }
}
