use dynamol_core::Cell;
use dynamol_transport::{MolSpan, mic_cell, smallest_eigenvector_3x3};

/// Standard Bondi van der Waals radius (nm) inferred from atomic mass (amu),
/// falling back to `0.5 * 2^(1/6) * sigma` for non-standard masses.
pub(crate) fn bondi_radius_nm(mass: f64, sigma_nm: f64) -> f64 {
    if mass <= 0.0 {
        if sigma_nm > 0.0 {
            0.5 * 1.122462048309373 * sigma_nm
        } else {
            0.0 // Massless virtual site without LJ radius
        }
    } else if mass < 2.0 {
        0.120 // H
    } else if (11.5..13.0).contains(&mass) {
        0.170 // C
    } else if (13.5..15.0).contains(&mass) {
        0.155 // N
    } else if (15.0..17.0).contains(&mass) {
        0.152 // O
    } else if (18.0..20.0).contains(&mass) {
        0.147 // F
    } else if (30.0..33.5).contains(&mass) {
        0.180 // P/S
    } else if (34.5..36.5).contains(&mass) {
        0.175 // Cl
    } else if (78.0..81.5).contains(&mass) {
        0.185 // Br
    } else if (125.0..129.0).contains(&mass) {
        0.198 // I
    } else if sigma_nm > 0.0 {
        0.5 * 1.122462048309373 * sigma_nm
    } else {
        0.170
    }
}

/// Perpendicular heights `(h_x, h_y, h_z)` between opposite faces of an upper-triangular cell `H`.
pub(crate) fn cell_perp_heights(cell: Cell) -> [f64; 3] {
    let [ax, by, cz] = cell.diagonal;
    let [bx, cx, cy] = cell.tilt;
    let h00 = 1.0 / ax;
    let h11 = 1.0 / by;
    let h01 = -bx / (ax * by);
    let h12 = -cy / (by * cz);
    let h02 = (bx * cy - by * cx) / (ax * by * cz);
    [
        1.0 / (h00 * h00 + h01 * h01 + h02 * h02).sqrt(),
        1.0 / (h11 * h11 + h12 * h12).sqrt(),
        cz,
    ]
}



/// Fast O(N * (R/h)^3) 3D periodic grid rasterization for Free Volume Fraction (FVR)
/// supporting arbitrary orthogonal and triclinic boxes via equal-volume fractional voxels.
pub(crate) fn compute_fvr_frame(
    positions: &[[f64; 3]],
    radii_nm: &[f64],
    cell: Cell,
    spacing_nm: f64,
    probe_nm: f64,
) -> (f64, f64, f64) {
    let [lx, ly, lz] = cell.diagonal;
    let vol = lx * ly * lz;
    if positions.is_empty() || vol <= 0.0 || spacing_nm <= 0.0 {
        return (vol, vol, 1.0);
    }
    let [hx_box, hy_box, hz_box] = cell_perp_heights(cell);
    let nx = ((hx_box / spacing_nm).round() as usize).clamp(8, 256);
    let ny = ((hy_box / spacing_nm).round() as usize).clamp(8, 256);
    let nz = ((hz_box / spacing_nm).round() as usize).clamp(8, 256);
    let hx = hx_box / (nx as f64);
    let hy = hy_box / (ny as f64);
    let hz = hz_box / (nz as f64);
    let is_ortho = cell.tilt.iter().all(|&t| t.abs() <= 1e-12);
    let total_voxels = nx * ny * nz;
    let mut occ = vec![0u8; total_voxels];

    for (p, &r_vdw) in positions.iter().zip(radii_nm.iter()) {
        let r = r_vdw + probe_nm;
        let r2 = r * r;
        let s = cell.fractional(*p);
        let sx = s[0] - s[0].floor();
        let sy = s[1] - s[1].floor();
        let sz = s[2] - s[2].floor();
        let ix0 = (sx * (nx as f64)).floor() as isize;
        let iy0 = (sy * (ny as f64)).floor() as isize;
        let iz0 = (sz * (nz as f64)).floor() as isize;
        let rx = (r / hx).ceil() as isize;
        let ry = (r / hy).ceil() as isize;
        let rz = (r / hz).ceil() as isize;
        let nxi = nx as isize;
        let nyi = ny as isize;
        let nzi = nz as isize;

        if is_ortho {
            let px = sx * lx;
            let py = sy * ly;
            let pz = sz * lz;
            for dx_i in -rx..=rx {
                let gx = (ix0 + dx_i).rem_euclid(nxi) as usize;
                let mut dx = ((gx as f64 + 0.5) * hx) - px;
                dx -= lx * (dx / lx).round();
                let dx2 = dx * dx;
                if dx2 > r2 {
                    continue;
                }
                let xbase = gx * ny;
                for dy_i in -ry..=ry {
                    let gy = (iy0 + dy_i).rem_euclid(nyi) as usize;
                    let mut dy = ((gy as f64 + 0.5) * hy) - py;
                    dy -= ly * (dy / ly).round();
                    let dxy2 = dx2 + dy * dy;
                    if dxy2 > r2 {
                        continue;
                    }
                    let row = (xbase + gy) * nz;
                    for dz_i in -rz..=rz {
                        let gz = (iz0 + dz_i).rem_euclid(nzi) as usize;
                        let mut dz = ((gz as f64 + 0.5) * hz) - pz;
                        dz -= lz * (dz / lz).round();
                        if dxy2 + dz * dz <= r2 {
                            occ[row + gz] = 1;
                        }
                    }
                }
            }
        } else {
            let inv_nx = 1.0 / (nx as f64);
            let inv_ny = 1.0 / (ny as f64);
            let inv_nz = 1.0 / (nz as f64);
            for dx_i in -rx..=rx {
                let gx = (ix0 + dx_i).rem_euclid(nxi) as usize;
                let fsx = (gx as f64 + 0.5) * inv_nx;
                let xbase = gx * ny;
                for dy_i in -ry..=ry {
                    let gy = (iy0 + dy_i).rem_euclid(nyi) as usize;
                    let fsy = (gy as f64 + 0.5) * inv_ny;
                    let row = (xbase + gy) * nz;
                    for dz_i in -rz..=rz {
                        let gz = (iz0 + dz_i).rem_euclid(nzi) as usize;
                        let fsz = (gz as f64 + 0.5) * inv_nz;
                        let vpos = cell.cartesian([fsx, fsy, fsz]);
                        let d = mic_cell(cell, [vpos[0] - p[0], vpos[1] - p[1], vpos[2] - p[2]]);
                        if d[0] * d[0] + d[1] * d[1] + d[2] * d[2] <= r2 {
                            occ[row + gz] = 1;
                        }
                    }
                }
            }
        }
    }

    let occupied_cnt: usize = occ.iter().map(|&v| v as usize).sum();
    let fvr = 1.0 - (occupied_cnt as f64) / (total_voxels as f64);
    (vol, vol * fvr, fvr)
}



pub(crate) fn mol_plane_normal_cos_theta(positions: &[[f64; 3]], span: &MolSpan, cell: Cell) -> f64 {
    let ref_p = positions[span.start + span.heavy_offsets[0]];
    let mut unwrapped = Vec::with_capacity(span.heavy_offsets.len());
    let mut com = [0.0; 3];
    for &off in &span.heavy_offsets {
        let p = positions[span.start + off];
        let d = mic_cell(cell, [p[0] - ref_p[0], p[1] - ref_p[1], p[2] - ref_p[2]]);
        let u = [ref_p[0] + d[0], ref_p[1] + d[1], ref_p[2] + d[2]];
        com[0] += u[0];
        com[1] += u[1];
        com[2] += u[2];
        unwrapped.push(u);
    }
    let inv_m = 1.0 / (unwrapped.len() as f64);
    for c in &mut com {
        *c *= inv_m;
    }
    let mut cov = [[0.0; 3]; 3];
    for u in &unwrapped {
        let d = [u[0] - com[0], u[1] - com[1], u[2] - com[2]];
        for a in 0..3 {
            for b in 0..3 {
                cov[a][b] += d[a] * d[b] * inv_m;
            }
        }
    }
    let normal = smallest_eigenvector_3x3(cov);
    normal[2].abs().clamp(0.0, 1.0)
}

pub(crate) fn mol_com_mic(positions: &[[f64; 3]], span: &MolSpan, cell: Cell) -> [f64; 3] {
    let ref_p = positions[span.start];
    let mut com = [0.0; 3];
    for off in 0..span.len {
        let p = positions[span.start + off];
        let m = span.masses[off];
        let d = mic_cell(cell, [p[0] - ref_p[0], p[1] - ref_p[1], p[2] - ref_p[2]]);
        com[0] += m * (ref_p[0] + d[0]);
        com[1] += m * (ref_p[1] + d[1]);
        com[2] += m * (ref_p[2] + d[2]);
    }
    let inv_m = 1.0 / span.total_mass.max(1e-30);
    [com[0] * inv_m, com[1] * inv_m, com[2] * inv_m]
}

pub(crate) fn ordered_pair_key(a: &str, b: &str) -> String {
    if a <= b {
        format!("{a}--{b}")
    } else {
        format!("{b}--{a}")
    }
}

/// Ordinary least squares slope of y(x) over the given slice.
pub(crate) fn linear_slope(xs: &[f64], ys: &[f64]) -> f64 {
    let n = xs.len();
    if n < 2 {
        return 0.0;
    }
    let nf = n as f64;
    let mx = xs.iter().sum::<f64>() / nf;
    let my = ys.iter().sum::<f64>() / nf;
    let mut num = 0.0;
    let mut den = 0.0;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let dx = x - mx;
        num += dx * (y - my);
        den += dx * dx;
    }
    if den > 1e-30 { num / den } else { 0.0 }
}

