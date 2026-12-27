//! Portable molecular span, frame topology, and triclinic geometry primitives
//! shared across OPV morphology, Thole polarization, and charge/exciton transport.

use dynamol_core::Cell;

#[derive(Clone, Debug)]
pub struct MolSpan {
    pub template: String,
    pub start: usize,
    pub len: usize,
    pub masses: Vec<f64>,
    pub total_mass: f64,
    pub heavy_offsets: Vec<usize>,
}

#[derive(Clone, Debug)]
pub struct TransportTopology {
    pub atom_mol_id: Vec<usize>,
    pub atom_is_heavy: Vec<bool>,
    pub atom_charges: Vec<f64>,
    pub mol_spans: Vec<MolSpan>,
    pub tmpl_names: Vec<String>,
    pub atom_tmpl_id: Vec<usize>,
    pub mol_tmpl_id: Vec<usize>,
    pub n_tmpls: usize,
}

/// Exact minimum-image displacement vector for arbitrary orthogonal or triclinic cells.
#[inline]
pub fn mic_cell(cell: Cell, d: [f64; 3]) -> [f64; 3] {
    let [ax, by, cz] = cell.diagonal;
    let [bx, cx, cy] = cell.tilt;
    let nz = (d[2] / cz).round();
    let mut tx = d[0] - cx * nz;
    let mut ty = d[1] - cy * nz;
    let tz = d[2] - cz * nz;
    let ny = (ty / by).round();
    tx -= bx * ny;
    ty -= by * ny;
    let nx = (tx / ax).round();
    tx -= ax * nx;
    let mut best = [tx, ty, tz];
    if bx.abs() > 1e-12 || cx.abs() > 1e-12 || cy.abs() > 1e-12 {
        let min_l = ax.min(by).min(cz);
        let mut best_sq = tx * tx + ty * ty + tz * tz;
        if best_sq >= 0.25 * min_l * min_l {
            for ix in -1..=1 {
                for iy in -1..=1 {
                    for iz in -1..=1 {
                        let vx = tx - (ax * (ix as f64) + bx * (iy as f64) + cx * (iz as f64));
                        let vy = ty - (by * (iy as f64) + cy * (iz as f64));
                        let vz = tz - cz * (iz as f64);
                        let sq = vx * vx + vy * vy + vz * vz;
                        if sq < best_sq {
                            best_sq = sq;
                            best = [vx, vy, vz];
                        }
                    }
                }
            }
        }
    }
    best
}

/// Exact 3x3 symmetric Jacobi eigensolver returning the eigenvector of the smallest eigenvalue
/// (the plane normal vector of a planar/conjugated molecular fragment).
pub fn smallest_eigenvector_3x3(mut a: [[f64; 3]; 3]) -> [f64; 3] {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..32 {
        let mut p = 0usize;
        let mut q = 1usize;
        let mut max_off = a[0][1].abs();
        if a[0][2].abs() > max_off {
            max_off = a[0][2].abs();
            p = 0;
            q = 2;
        }
        if a[1][2].abs() > max_off {
            max_off = a[1][2].abs();
            p = 1;
            q = 2;
        }
        if max_off < 1e-14 {
            break;
        }
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for r in 0..3 {
            if r != p && r != q {
                let arp = a[r][p];
                let arq = a[r][q];
                a[r][p] = c * arp - s * arq;
                a[p][r] = a[r][p];
                a[r][q] = s * arp + c * arq;
                a[q][r] = a[r][q];
            }
            let vrp = v[r][p];
            let vrq = v[r][q];
            v[r][p] = c * vrp - s * vrq;
            v[r][q] = s * vrp + c * vrq;
        }
    }
    let mut best = 0usize;
    if a[1][1] < a[best][best] {
        best = 1;
    }
    if a[2][2] < a[best][best] {
        best = 2;
    }
    let vec = [v[0][best], v[1][best], v[2][best]];
    let nrm = (vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2]).sqrt();
    if nrm > 1e-12 {
        [vec[0] / nrm, vec[1] / nrm, vec[2] / nrm]
    } else {
        [0.0, 0.0, 1.0]
    }
}

/// Exact 3x3 symmetric Jacobi eigensolver returning the eigenvector of the largest eigenvalue
/// (long conjugated backbone transition-dipole axis).
pub fn largest_eigenvector_3x3(mut a: [[f64; 3]; 3]) -> [f64; 3] {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..32 {
        let mut p = 0usize;
        let mut q = 1usize;
        let mut max_off = a[0][1].abs();
        if a[0][2].abs() > max_off {
            max_off = a[0][2].abs();
            p = 0;
            q = 2;
        }
        if a[1][2].abs() > max_off {
            max_off = a[1][2].abs();
            p = 1;
            q = 2;
        }
        if max_off < 1e-14 {
            break;
        }
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for r in 0..3 {
            if r != p && r != q {
                let arp = a[r][p];
                let arq = a[r][q];
                a[r][p] = c * arp - s * arq;
                a[p][r] = a[r][p];
                a[r][q] = s * arp + c * arq;
                a[q][r] = a[r][q];
            }
            let vrp = v[r][p];
            let vrq = v[r][q];
            v[r][p] = c * vrp - s * vrq;
            v[r][q] = s * vrp + c * vrq;
        }
    }
    let mut best = 0usize;
    if a[1][1] > a[best][best] {
        best = 1;
    }
    if a[2][2] > a[best][best] {
        best = 2;
    }
    let vec = [v[0][best], v[1][best], v[2][best]];
    let nrm = (vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2]).sqrt();
    if nrm > 1e-12 {
        [vec[0] / nrm, vec[1] / nrm, vec[2] / nrm]
    } else {
        [1.0, 0.0, 0.0]
    }
}
