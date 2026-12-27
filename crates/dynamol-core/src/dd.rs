#![allow(clippy::needless_range_loop)]
//! 1D Z-Slab Spatial Domain Decomposition & Ghost-Halo Exchange Engine.
//!
//! Enables multi-GPU and distributed multi-node spatial partitioning of large
//! XY-periodic thin-film and bulk molecular dynamics boxes (`5M-20M+` atoms)
//! along the Z axis while preserving exact minimum-image pairwise forces and
//! virial tensors across domain boundaries (`PHYSICS_SPEC.md` §2 & §4).

use crate::{Cell, Lj, Modifier, SinglePoint, Vec3, validate};

/// Metadata for a single Z-slab spatial subdomain owned by rank `rank_id`.
#[derive(Clone, Debug)]
pub struct SlabDomain {
    pub rank_id: usize,
    pub z_min_frac: f64,
    pub z_max_frac: f64,
    /// Global atom indices owned by this domain (`z_frac in [z_min_frac, z_max_frac)`).
    pub owned_atoms: Vec<usize>,
    /// Owned Cartesian coordinates (wrapped in Z slab frame).
    pub owned_positions: Vec<Vec3>,
    /// Ghost halo atoms imported from neighboring `rank - 1` and `rank + 1` slabs.
    pub halo_atoms: Vec<HaloAtom>,
}

/// Ghost particle imported across a Z-slab boundary within `r_halo = cutoff + skin`.
#[derive(Clone, Copy, Debug)]
pub struct HaloAtom {
    pub global_index: usize,
    pub source_rank: usize,
    /// Periodic Z-image shifted position in the receiving domain's coordinate frame.
    pub shifted_pos: Vec3,
}

/// Configuration for 1D Z-slab spatial domain decomposition.
#[derive(Clone, Copy, Debug)]
pub struct SlabDecompConfig {
    pub num_domains: usize,
    pub halo_cutoff_nm: f64,
    /// Whether Z boundaries wrap periodically (`false` when `--3dc` or `--z-walls` is active).
    pub periodic_z: bool,
}

/// Partition `positions` into `cfg.num_domains` contiguous Z-slabs and populate ghost halos.
pub fn partition_z_slabs(
    cell: Cell,
    positions: &[Vec3],
    cfg: SlabDecompConfig,
) -> Result<Vec<SlabDomain>, String> {
    let cell = cell.reduced()?;
    if cfg.num_domains == 0 {
        return Err("SlabDecompConfig::num_domains must be >= 1".into());
    }
    if !(cfg.halo_cutoff_nm.is_finite() && cfg.halo_cutoff_nm > 0.0) {
        return Err("SlabDecompConfig::halo_cutoff_nm must be finite and positive".into());
    }
    let lz = cell.diagonal[2];
    let slab_thickness_nm = lz / (cfg.num_domains as f64);
    if cfg.num_domains > 1 && slab_thickness_nm < cfg.halo_cutoff_nm {
        return Err(format!(
            "Z-slab thickness ({slab_thickness_nm:.4} nm) < halo_cutoff_nm ({:.4} nm); reduce num_domains={}",
            cfg.halo_cutoff_nm, cfg.num_domains
        ));
    }

    let p = cfg.num_domains;
    let halo_frac = (cfg.halo_cutoff_nm / lz).min(0.5);
    let mut domains: Vec<SlabDomain> = (0..p)
        .map(|r| SlabDomain {
            rank_id: r,
            z_min_frac: (r as f64) / (p as f64),
            z_max_frac: ((r + 1) as f64) / (p as f64),
            owned_atoms: Vec::new(),
            owned_positions: Vec::new(),
            halo_atoms: Vec::new(),
        })
        .collect();

    let mut atom_ranks = vec![0usize; positions.len()];
    let mut wrapped_pos = vec![[0.0; 3]; positions.len()];
    let mut wrapped_sz = vec![0.0f64; positions.len()];

    for (i, &pos) in positions.iter().enumerate() {
        let s = cell.fractional(pos);
        let sx = s[0].rem_euclid(1.0);
        let sy = s[1].rem_euclid(1.0);
        let sz = if cfg.periodic_z {
            s[2].rem_euclid(1.0)
        } else {
            s[2].clamp(0.0, 1.0 - f64::EPSILON)
        };
        let rank = ((sz * (p as f64)).floor() as usize).min(p - 1);
        let w = cell.cartesian([sx, sy, sz]);
        atom_ranks[i] = rank;
        wrapped_pos[i] = w;
        wrapped_sz[i] = sz;
        domains[rank].owned_atoms.push(i);
        domains[rank].owned_positions.push(w);
    }

    if p == 1 {
        return Ok(domains);
    }

    // Populate ghost halos from adjacent Z slabs (half-shell / full-shell halo exchange).
    for (i, &src_rank) in atom_ranks.iter().enumerate() {
        let sz = wrapped_sz[i];
        let base_s = cell.fractional(wrapped_pos[i]);
        for dst_rank in 0..p {
            if dst_rank == src_rank {
                continue;
            }
            let z_lo = domains[dst_rank].z_min_frac;
            let z_hi = domains[dst_rank].z_max_frac;
            // Check signed fractional Z shift `nz in {-1, 0, +1}` bringing `sz + nz` within `halo_frac` of `[z_lo, z_hi)`.
            let shifts: &[i32] = if cfg.periodic_z { &[-1, 0, 1] } else { &[0] };
            for &nz in shifts {
                let sz_img = sz + (nz as f64);
                let dist_frac = if sz_img < z_lo {
                    z_lo - sz_img
                } else if sz_img > z_hi {
                    sz_img - z_hi
                } else {
                    0.0
                };
                if dist_frac <= halo_frac {
                    let shifted_pos = cell.cartesian([base_s[0], base_s[1], sz_img]);
                    domains[dst_rank].halo_atoms.push(HaloAtom {
                        global_index: i,
                        source_rank: src_rank,
                        shifted_pos,
                    });
                    break;
                }
            }
        }
    }

    Ok(domains)
}

#[inline]
fn xy_mic_displacement(cell: Cell, d: Vec3, periodic_z: bool) -> Vec3 {
    let mut s = cell.fractional(d);
    s[0] = s[0].round();
    s[1] = s[1].round();
    s[2] = if periodic_z { s[2].round() } else { 0.0 };
    let base = cell.cartesian(s);
    let initial: Vec3 = [d[0] - base[0], d[1] - base[1], d[2] - base[2]];
    if cell.tilt == [0.0; 3] {
        return initial;
    }
    let z_range = if periodic_z { -1..=1 } else { 0..=0 };
    let mut best = initial;
    let mut best_sq = best[0] * best[0] + best[1] * best[1] + best[2] * best[2];
    for ix in -1..=1 {
        for iy in -1..=1 {
            for iz in z_range.clone() {
                let shift = cell.cartesian([ix as f64, iy as f64, iz as f64]);
                let v = [
                    initial[0] - shift[0],
                    initial[1] - shift[1],
                    initial[2] - shift[2],
                ];
                let sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
                if sq < best_sq {
                    best_sq = sq;
                    best = v;
                }
            }
        }
    }
    best
}

#[inline]
fn lj_pair_eval(lj: Lj, r2: f64) -> (f64, f64) {
    let rc = lj.cutoff;
    let sig2 = lj.sigma * lj.sigma;
    let q = (sig2 / r2).powi(3);
    let u6 = 4.0 * lj.epsilon * q;
    let u_base = u6 * (q - 1.0);
    let f_base = 6.0 * u6 * (2.0 * q - 1.0) / r2;
    match lj.modifier {
        Modifier::Plain => (u_base, f_base),
        Modifier::PotentialShift => {
            let ratio6 = (lj.sigma / rc).powi(6);
            let shift = 4.0 * lj.epsilon * ratio6 * (ratio6 - 1.0);
            (u_base - shift, f_base)
        }
        Modifier::ForceSwitch { start } => {
            let ratio6 = (lj.sigma / rc).powi(6);
            let mut shift = 4.0 * lj.epsilon * ratio6 * (ratio6 - 1.0);
            let w = rc - start;
            let mut a = 0.0;
            let mut b = 0.0;
            for (n, u) in [
                (12.0, 4.0 * lj.epsilon * ratio6 * ratio6),
                (6.0, -4.0 * lj.epsilon * ratio6),
            ] {
                let f = n * u / rc;
                let slope = -(n + 1.0) * f / rc;
                a += (w * slope - 3.0 * f) / (w * w);
                b += (2.0 * f - w * slope) / w.powi(3);
            }
            shift -= a * w.powi(3) / 3.0 + b * w.powi(4) / 4.0;
            let r = r2.sqrt();
            let x = (r - start).max(0.0);
            let u = u_base - shift - x.powi(3) * (a / 3.0 + x * b / 4.0);
            let factor = f_base + x * x * (a + x * b) / r;
            (u, factor)
        }
    }
}

/// Evaluate single-point LJ energy, per-atom forces, and pairwise virial across
/// `num_domains` Z-slabs with ghost-halo exchange and reduce to global atom order.
pub fn evaluate_z_slab_dd(
    cell: Cell,
    positions: &[Vec3],
    lj: Lj,
    num_domains: usize,
) -> Result<SinglePoint, String> {
    let cell = validate(cell, positions, lj)?;
    let domains = partition_z_slabs(
        cell,
        positions,
        SlabDecompConfig {
            num_domains,
            halo_cutoff_nm: lj.cutoff,
            periodic_z: true,
        },
    )?;

    let n = positions.len();
    let rc2 = lj.cutoff * lj.cutoff;
    let mut out = SinglePoint::zeros(n);

    for dom in &domains {
        // 1. Owned-owned pairs (full Newton's 3rd law accumulation inside domain).
        for a in 0..dom.owned_atoms.len() {
            let gi = dom.owned_atoms[a];
            let pi = dom.owned_positions[a];
            for b in (a + 1)..dom.owned_atoms.len() {
                let gj = dom.owned_atoms[b];
                let pj = dom.owned_positions[b];
                let d = xy_mic_displacement(
                    cell,
                    [pi[0] - pj[0], pi[1] - pj[1], pi[2] - pj[2]],
                    true,
                );
                let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                if r2 >= rc2 {
                    continue;
                }
                if r2 == 0.0 {
                    return Err(format!("overlapping atoms {gi} and {gj}"));
                }
                let (u, factor) = lj_pair_eval(lj, r2);
                out.energy += u;
                for axis in 0..3 {
                    let f = factor * d[axis];
                    out.forces[gi][axis] += f;
                    out.forces[gj][axis] -= f;
                    for row in 0..3 {
                        out.virial[row][axis] -= 0.5 * d[row] * f;
                    }
                }
            }

            // 2. Owned-halo pairs (tie-break `gi < gj` avoids cross-domain double counting
            //    while sending equal-and-opposite force back to halo owner `gj`).
            for h in &dom.halo_atoms {
                let gj = h.global_index;
                if gi >= gj {
                    continue;
                }
                let pj = h.shifted_pos;
                let d = xy_mic_displacement(
                    cell,
                    [pi[0] - pj[0], pi[1] - pj[1], pi[2] - pj[2]],
                    false,
                );
                let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                if r2 >= rc2 {
                    continue;
                }
                if r2 == 0.0 {
                    return Err(format!("overlapping halo atoms {gi} and {gj}"));
                }
                let (u, factor) = lj_pair_eval(lj, r2);
                out.energy += u;
                for axis in 0..3 {
                    let f = factor * d[axis];
                    out.forces[gi][axis] += f;
                    out.forces[gj][axis] -= f;
                    for row in 0..3 {
                        out.virial[row][axis] -= 0.5 * d[row] * f;
                    }
                }
            }
        }
    }

    out.checked()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn z_slab_domain_decomposition_matches_monolithic_across_triclinic_ranks() {
        let cell = Cell {
            diagonal: [3.2, 3.0, 4.8],
            tilt: [0.65, -0.35, 0.40],
        };
        let mut positions = Vec::new();
        for iz in 0..6 {
            for iy in 0..4 {
                for ix in 0..4 {
                    positions.push([
                        0.25 + 0.72 * (ix as f64) + 0.03 * (iz as f64),
                        0.20 + 0.68 * (iy as f64) - 0.02 * (ix as f64),
                        0.15 + 0.75 * (iz as f64) + 0.04 * (iy as f64),
                    ]);
                }
            }
        }
        let lj = Lj {
            sigma: 0.34,
            epsilon: 0.95,
            cutoff: 1.05,
            modifier: Modifier::ForceSwitch { start: 0.85 },
        };
        let ref_sp = evaluate_z_slab_dd(cell, &positions, lj, 1).unwrap();
        for ranks in [2usize, 3, 4] {
            let dd_sp = evaluate_z_slab_dd(cell, &positions, lj, ranks).unwrap();
            let de = (dd_sp.energy - ref_sp.energy).abs();
            assert!(de < 1e-12, "ranks={ranks} energy diff={de:e}");
            for i in 0..positions.len() {
                for a in 0..3 {
                    let df = (dd_sp.forces[i][a] - ref_sp.forces[i][a]).abs();
                    assert!(df < 1e-12, "ranks={ranks} atom={i} axis={a} force diff={df:e}");
                }
            }
            for r in 0..3 {
                for c in 0..3 {
                    let dv = (dd_sp.virial[r][c] - ref_sp.virial[r][c]).abs();
                    assert!(dv < 1e-12, "ranks={ranks} virial[{r}][{c}] diff={dv:e}");
                }
            }
        }
    }
}
