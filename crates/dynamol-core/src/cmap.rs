//! CHARMM CMAP bicubic spline grid precomputation and evaluation.
//! Uses GROMACS-aligned periodic C2 cubic spline derivatives in normalized cell
//! coordinates (t, u in [0, 1)) and Numerical Recipes `bcucof` 16-coefficient
//! bicubic polynomials per cell.

use std::f64::consts::PI;

/// Precomputed bicubic spline table for one `[ cmaptypes ]` entry.
#[derive(Clone, Debug)]
pub struct CmapGrid {
    pub n_phi: usize,
    pub n_psi: usize,
    /// Flattened `[cell_idx][i*4 + j]` for `cell_idx = p * n_psi + q`,
    /// where `U(t, u) = sum_{i=0..4} sum_{j=0..4} c[i*4+j] * t^i * u^j`.
    pub coeffs: Vec<[f64; 16]>,
}

/// Solve cyclic tridiagonal system `M_{i-1} + 4 M_i + M_{i+1} = 6 * (y_{i+1} - 2 y_i + y_{i-1})`
/// for `i = 0..n` (mod `n`), and return periodic cubic spline first derivatives `dy_i` (h = 1).
fn periodic_cubic_derivs(y: &[f64]) -> Vec<f64> {
    let n = y.len();
    if n < 3 {
        return vec![0.0; n];
    }
    // Sherman-Morrison decomposition on A * m = rhs where A has 4 on diag, 1 on sub/super,
    // and 1 at (0, n-1) and (n-1, 0).
    let mut rhs = vec![0.0; n];
    for i in 0..n {
        let im = (i + n - 1) % n;
        let ip = (i + 1) % n;
        rhs[i] = 6.0 * (y[ip] - 2.0 * y[i] + y[im]);
    }
    // Choose gamma = -4.0 so b_0 = 4 - gamma = 8, b_{n-1} = 4 - 1/gamma = 4.25
    let gamma = -4.0f64;
    let mut diag = vec![4.0f64; n];
    diag[0] -= gamma;
    diag[n - 1] -= 1.0 / gamma;

    let mut u = vec![0.0f64; n];
    u[0] = gamma;
    u[n - 1] = 1.0;

    let solve_tridiag = |b: &[f64], d: &[f64]| -> Vec<f64> {
        let mut c_prime = vec![0.0; n];
        let mut x = vec![0.0; n];
        c_prime[0] = 1.0 / b[0];
        x[0] = d[0] / b[0];
        for i in 1..n {
            let m = b[i] - c_prime[i - 1];
            c_prime[i] = if i + 1 < n { 1.0 / m } else { 0.0 };
            x[i] = (d[i] - x[i - 1]) / m;
        }
        for i in (0..(n - 1)).rev() {
            x[i] -= c_prime[i] * x[i + 1];
        }
        x
    };

    let y_sol = solve_tridiag(&diag, &rhs);
    let z_sol = solve_tridiag(&diag, &u);
    let v_dot_y = y_sol[0] + (1.0 / gamma) * y_sol[n - 1];
    let v_dot_z = z_sol[0] + (1.0 / gamma) * z_sol[n - 1];
    let fac = v_dot_y / (1.0 + v_dot_z);

    let mut m = vec![0.0; n];
    for i in 0..n {
        m[i] = y_sol[i] - fac * z_sol[i];
    }

    let mut dy = vec![0.0; n];
    for i in 0..n {
        let ip = (i + 1) % n;
        dy[i] = (y[ip] - y[i]) - (2.0 * m[i] + m[ip]) / 6.0;
    }
    dy
}

#[rustfmt::skip]
const BCUCOF_WT: [[f64; 16]; 16] = [
    [ 1., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
    [ 0., 0., 0., 0., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 0., 0.],
    [-3., 0., 0., 3., 0., 0., 0., 0.,-2., 0., 0.,-1., 0., 0., 0., 0.],
    [ 2., 0., 0.,-2., 0., 0., 0., 0., 1., 0., 0., 1., 0., 0., 0., 0.],
    [ 0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
    [ 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 1., 0., 0., 0.],
    [ 0., 0., 0., 0.,-3., 0., 0., 3., 0., 0., 0., 0.,-2., 0., 0.,-1.],
    [ 0., 0., 0., 0., 2., 0., 0.,-2., 0., 0., 0., 0., 1., 0., 0., 1.],
    [-3., 3., 0., 0.,-2.,-1., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
    [ 0., 0., 0., 0., 0., 0., 0., 0.,-3., 3., 0., 0.,-2.,-1., 0., 0.],
    [ 9.,-9., 9.,-9., 6., 3.,-3.,-6., 6.,-6.,-3., 3., 4., 2., 1., 2.],
    [-6., 6.,-6., 6.,-4.,-2., 2., 4.,-3., 3., 3.,-3.,-2.,-1.,-1.,-2.],
    [ 2.,-2., 0., 0., 1., 1., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
    [ 0., 0., 0., 0., 0., 0., 0., 0., 2.,-2., 0., 0., 1., 1., 0., 0.],
    [-6., 6.,-6., 6.,-3.,-3., 3., 3.,-4., 4., 2.,-2.,-2.,-2.,-1.,-1.],
    [ 4.,-4., 4.,-4., 2., 2.,-2.,-2., 2.,-2.,-2., 2., 1., 1., 1., 1.],
];

impl CmapGrid {
    pub fn from_raw(n_phi: usize, n_psi: usize, grid: &[f64]) -> Result<Self, String> {
        if n_phi < 4 || n_psi < 4 || grid.len() != n_phi * n_psi {
            return Err("invalid CMAP grid dimensions".into());
        }
        let n = n_phi * n_psi;
        let mut d_phi = vec![0.0; n];
        let mut d_psi = vec![0.0; n];
        let mut d_phi_psi = vec![0.0; n];

        // 1. dU/du along psi for each phi row
        for p in 0..n_phi {
            let row = &grid[p * n_psi..(p + 1) * n_psi];
            let dy = periodic_cubic_derivs(row);
            d_psi[p * n_psi..(p + 1) * n_psi].copy_from_slice(&dy);
        }
        // 2. dU/dt along phi for each psi col
        let mut col = vec![0.0; n_phi];
        for q in 0..n_psi {
            for p in 0..n_phi {
                col[p] = grid[p * n_psi + q];
            }
            let dy = periodic_cubic_derivs(&col);
            for p in 0..n_phi {
                d_phi[p * n_psi + q] = dy[p];
            }
        }
        // 3. d2U/(dt du) along psi of d_phi
        for p in 0..n_phi {
            let row = &d_phi[p * n_psi..(p + 1) * n_psi];
            let dy = periodic_cubic_derivs(row);
            d_phi_psi[p * n_psi..(p + 1) * n_psi].copy_from_slice(&dy);
        }

        // 4. Precompute 16 bicubic coefficients per cell (with corners: (0,0), (1,0), (1,1), (0,1))
        let mut coeffs = Vec::with_capacity(n);
        for p in 0..n_phi {
            let p1 = (p + 1) % n_phi;
            for q in 0..n_psi {
                let q1 = (q + 1) % n_psi;
                let idx00 = p * n_psi + q;
                let idx10 = p1 * n_psi + q;
                let idx11 = p1 * n_psi + q1;
                let idx01 = p * n_psi + q1;
                let x = [
                    grid[idx00],
                    grid[idx10],
                    grid[idx11],
                    grid[idx01],
                    d_phi[idx00],
                    d_phi[idx10],
                    d_phi[idx11],
                    d_phi[idx01],
                    d_psi[idx00],
                    d_psi[idx10],
                    d_psi[idx11],
                    d_psi[idx01],
                    d_phi_psi[idx00],
                    d_phi_psi[idx10],
                    d_phi_psi[idx11],
                    d_phi_psi[idx01],
                ];
                let mut c = [0.0f64; 16];
                for i in 0..16 {
                    let mut s = 0.0;
                    for k in 0..16 {
                        s += BCUCOF_WT[i][k] * x[k];
                    }
                    c[i] = s;
                }
                coeffs.push(c);
            }
        }

        Ok(Self {
            n_phi,
            n_psi,
            coeffs,
        })
    }

    /// Evaluate CMAP energy (kJ/mol) and derivatives `(dU/dphi, dU/dpsi)` (kJ/(mol*rad))
    /// for dihedral angles `phi_rad, psi_rad` in `[-pi, pi]`.
    #[inline]
    pub fn eval(&self, phi_rad: f64, psi_rad: f64) -> (f64, f64, f64) {
        let two_pi = 2.0 * PI;
        let inv_dphi = (self.n_phi as f64) / two_pi;
        let inv_dpsi = (self.n_psi as f64) / two_pi;

        let fp = (phi_rad + PI).rem_euclid(two_pi) * inv_dphi;
        let fq = (psi_rad + PI).rem_euclid(two_pi) * inv_dpsi;

        let ip = (fp.floor() as usize).min(self.n_phi - 1);
        let iq = (fq.floor() as usize).min(self.n_psi - 1);
        let t = fp - (ip as f64);
        let u = fq - (iq as f64);

        let c = &self.coeffs[ip * self.n_psi + iq];
        let mut e = 0.0;
        let mut dt = 0.0;
        let mut du = 0.0;
        for i in (0..4).rev() {
            let row = i * 4;
            let p_u = ((c[row + 3] * u + c[row + 2]) * u + c[row + 1]) * u + c[row];
            let dp_u = (3.0 * c[row + 3] * u + 2.0 * c[row + 2]) * u + c[row + 1];
            e = e * t + p_u;
            du = du * t + dp_u;
            if i > 0 {
                dt = dt * t + (i as f64) * p_u;
            }
        }
        (e, dt * inv_dphi, du * inv_dpsi)
    }
}
