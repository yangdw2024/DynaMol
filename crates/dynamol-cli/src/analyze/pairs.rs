use super::fvr::cell_perp_heights;
use super::topology::FrameTopology;
use super::K_FELEC;
use dynamol_core::Cell;
use dynamol_cpu::spme::erfc_f64;
use dynamol_transport::mic_cell;
use rayon::prelude::*;

#[derive(Clone, Copy)]
pub(crate) struct PairEvalParams {
    pub(crate) pair_cutoff: f64,
    pub(crate) ie_cutoff: f64,
    pub(crate) rdf_rmax: f64,
    pub(crate) dr: f64,
    pub(crate) rdf_bins: usize,
    pub(crate) ie_beta: f64,
    pub(crate) ie_coul_shift: f64,
    pub(crate) ie_inv_rc6: f64,
}

#[derive(Clone, Copy)]
pub(crate) struct PackedAtom {
    pub(crate) pos: [f64; 3],
    pub(crate) q: f64,
    pub(crate) orig: usize,
    pub(crate) mol_id: usize,
    pub(crate) tmpl_id: usize,
    pub(crate) type_id: usize,
    pub(crate) is_heavy: bool,
    pub(crate) is_sel: bool,
}

pub(crate) struct FramePairAccum {
    pub(crate) n_tmpls: usize,
    pub(crate) rdf_bins: usize,
    pub(crate) close_contacts_04nm: u64,
    pub(crate) rdf_counts: Vec<f64>,
    pub(crate) sel_rdf_all: Vec<f64>,
    pub(crate) inter_contacts: Vec<u64>,
    pub(crate) ie_lj: Vec<f64>,
    pub(crate) ie_coul: Vec<f64>,
    pub(crate) sel_rdf_pairs: Vec<f64>,
    pub(crate) atom_hetero_hit: Vec<bool>,
    pub(crate) mol_hetero_hit: Vec<bool>,
}

impl FramePairAccum {
    pub(crate) fn new(n_atoms: usize, n_mols: usize, n_tmpls: usize, rdf_bins: usize) -> Self {
        let np = n_tmpls * n_tmpls;
        Self {
            n_tmpls,
            rdf_bins,
            close_contacts_04nm: 0,
            rdf_counts: vec![0.0f64; rdf_bins],
            sel_rdf_all: vec![0.0f64; rdf_bins],
            inter_contacts: vec![0u64; np],
            ie_lj: vec![0.0f64; np],
            ie_coul: vec![0.0f64; np],
            sel_rdf_pairs: vec![0.0f64; np * rdf_bins],
            atom_hetero_hit: vec![false; n_atoms],
            mol_hetero_hit: vec![false; n_mols],
        }
    }

    pub(crate) fn merge(&mut self, other: &Self) {
        self.close_contacts_04nm += other.close_contacts_04nm;
        for (dst, src) in self.rdf_counts.iter_mut().zip(&other.rdf_counts) {
            *dst += *src;
        }
        for (dst, src) in self.sel_rdf_all.iter_mut().zip(&other.sel_rdf_all) {
            *dst += *src;
        }
        for (dst, src) in self.inter_contacts.iter_mut().zip(&other.inter_contacts) {
            *dst += *src;
        }
        for (dst, src) in self.ie_lj.iter_mut().zip(&other.ie_lj) {
            *dst += *src;
        }
        for (dst, src) in self.ie_coul.iter_mut().zip(&other.ie_coul) {
            *dst += *src;
        }
        for (dst, src) in self.sel_rdf_pairs.iter_mut().zip(&other.sel_rdf_pairs) {
            *dst += *src;
        }
        for (dst, src) in self.atom_hetero_hit.iter_mut().zip(&other.atom_hetero_hit) {
            *dst |= *src;
        }
        for (dst, src) in self.mol_hetero_hit.iter_mut().zip(&other.mol_hetero_hit) {
            *dst |= *src;
        }
    }
}

#[inline(always)]
pub(crate) fn record_pair(
    a: &PackedAtom,
    b: &PackedAtom,
    r2: f64,
    ft_opt: Option<&FrameTopology>,
    params: &PairEvalParams,
    acc: &mut FramePairAccum,
) {
    let r = r2.sqrt();
    if r < 0.40 {
        acc.close_contacts_04nm += 1;
        if ft_opt.is_some() && a.tmpl_id != b.tmpl_id {
            let p_idx = a.tmpl_id.min(b.tmpl_id) * acc.n_tmpls + a.tmpl_id.max(b.tmpl_id);
            acc.inter_contacts[p_idx] += 1;
            if a.is_heavy && b.is_heavy {
                acc.atom_hetero_hit[a.orig] = true;
                acc.atom_hetero_hit[b.orig] = true;
                acc.mol_hetero_hit[a.mol_id] = true;
                acc.mol_hetero_hit[b.mol_id] = true;
            }
        }
    }
    if let Some(ft) = ft_opt
        && r < params.ie_cutoff
        && r > 1e-6
        && a.mol_id != b.mol_id
    {
        let p_idx = a.tmpl_id.min(b.tmpl_id) * acc.n_tmpls + a.tmpl_id.max(b.tmpl_id);
        let t_idx = a.type_id * ft.n_types + b.type_id;
        let c6 = ft.pair_c6[t_idx];
        let c12 = ft.pair_c12[t_idx];
        let e_lj = if c6 != 0.0 || c12 != 0.0 {
            let inv_r2 = 1.0 / r2;
            let inv_r6 = inv_r2 * inv_r2 * inv_r2;
            (c12 * inv_r6 - c6) * inv_r6 - (c12 * params.ie_inv_rc6 - c6) * params.ie_inv_rc6
        } else {
            0.0
        };
        let qq = K_FELEC * a.q * b.q;
        let e_coul = if qq != 0.0 {
            qq * (erfc_f64(params.ie_beta * r) / r - params.ie_coul_shift)
        } else {
            0.0
        };
        acc.ie_lj[p_idx] += e_lj;
        acc.ie_coul[p_idx] += e_coul;
    }
    if r < params.rdf_rmax {
        let bin = ((r / params.dr).floor() as usize).min(params.rdf_bins - 1);
        acc.rdf_counts[bin] += 2.0;
        if ft_opt.is_some() && a.is_sel && b.is_sel && a.mol_id != b.mol_id {
            acc.sel_rdf_all[bin] += 2.0;
            let p_idx = a.tmpl_id.min(b.tmpl_id) * acc.n_tmpls + a.tmpl_id.max(b.tmpl_id);
            let w = if a.tmpl_id == b.tmpl_id { 2.0 } else { 1.0 };
            acc.sel_rdf_pairs[p_idx * acc.rdf_bins + bin] += w;
        }
    }
}

/// Evaluates all unordered atom pairs `(a < b)` within `params.pair_cutoff` using a contiguous
/// packed fractional-space cell grid with an orthogonal fast path.
pub(crate) fn compute_frame_pairs(
    positions: &[[f64; 3]],
    cell: Cell,
    ft_opt: Option<&FrameTopology>,
    params: &PairEvalParams,
    parallel_slabs: bool,
) -> FramePairAccum {
    let n = positions.len();
    let (n_mols, n_tmpls) = ft_opt.map_or((0, 0), |ft| (ft.mol_spans.len(), ft.n_tmpls));
    let mut acc = FramePairAccum::new(n, n_mols, n_tmpls, params.rdf_bins);
    if n < 2 {
        return acc;
    }

    let make_packed = |idx: usize| -> PackedAtom {
        if let Some(ft) = ft_opt {
            PackedAtom {
                pos: positions[idx],
                q: ft.atom_charges[idx],
                orig: idx,
                mol_id: ft.atom_mol_id[idx],
                tmpl_id: ft.atom_tmpl_id[idx],
                type_id: ft.atom_type_id[idx],
                is_heavy: ft.atom_is_heavy[idx],
                is_sel: ft.atom_is_selected[idx],
            }
        } else {
            PackedAtom {
                pos: positions[idx],
                q: 0.0,
                orig: idx,
                mol_id: 0,
                tmpl_id: 0,
                type_id: 0,
                is_heavy: false,
                is_sel: false,
            }
        }
    };

    let [hx, hy, hz] = cell_perp_heights(cell);
    let rmax = params.pair_cutoff;
    let rmax2 = rmax * rmax;
    let cx = (hx / rmax).floor() as usize;
    let cy = (hy / rmax).floor() as usize;
    let cz = (hz / rmax).floor() as usize;
    let is_ortho = cell.tilt.iter().all(|&t| t.abs() <= 1e-12);
    let [lx, ly, lz] = cell.diagonal;
    let inv_lx = 1.0 / lx;
    let inv_ly = 1.0 / ly;
    let inv_lz = 1.0 / lz;

    if n <= 400 || cx < 3 || cy < 3 || cz < 3 {
        let packed: Vec<PackedAtom> = (0..n).map(make_packed).collect();
        for i in 0..n {
            let a = &packed[i];
            for b in &packed[(i + 1)..] {
                let r2 = if is_ortho {
                    let mut dx = a.pos[0] - b.pos[0];
                    let mut dy = a.pos[1] - b.pos[1];
                    let mut dz = a.pos[2] - b.pos[2];
                    dx -= lx * (dx * inv_lx).round();
                    dy -= ly * (dy * inv_ly).round();
                    dz -= lz * (dz * inv_lz).round();
                    dx * dx + dy * dy + dz * dz
                } else {
                    let d = mic_cell(
                        cell,
                        [
                            a.pos[0] - b.pos[0],
                            a.pos[1] - b.pos[1],
                            a.pos[2] - b.pos[2],
                        ],
                    );
                    d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
                };
                if r2 < rmax2 {
                    record_pair(a, b, r2, ft_opt, params, &mut acc);
                }
            }
        }
        return acc;
    }

    let n_cells = cx * cy * cz;
    let cxf = cx as f64;
    let cyf = cy as f64;
    let czf = cz as f64;
    let mut atom_cell = vec![0usize; n];
    let mut cell_counts = vec![0usize; n_cells];
    for (idx, p) in positions.iter().enumerate() {
        let (ix, iy, iz) = if is_ortho {
            let fx = p[0] * inv_lx;
            let fy = p[1] * inv_ly;
            let fz = p[2] * inv_lz;
            (
                (((fx - fx.floor()) * cxf).floor() as usize).min(cx - 1),
                (((fy - fy.floor()) * cyf).floor() as usize).min(cy - 1),
                (((fz - fz.floor()) * czf).floor() as usize).min(cz - 1),
            )
        } else {
            let s = cell.fractional(*p);
            (
                (((s[0] - s[0].floor()) * cxf).floor() as usize).min(cx - 1),
                (((s[1] - s[1].floor()) * cyf).floor() as usize).min(cy - 1),
                (((s[2] - s[2].floor()) * czf).floor() as usize).min(cz - 1),
            )
        };
        let cid = (ix * cy + iy) * cz + iz;
        atom_cell[idx] = cid;
        cell_counts[cid] += 1;
    }

    let mut cell_off = vec![0usize; n_cells + 1];
    for c in 0..n_cells {
        cell_off[c + 1] = cell_off[c] + cell_counts[c];
    }
    let mut write_pos = cell_off[..n_cells].to_vec();
    let dummy = PackedAtom {
        pos: [0.0; 3],
        q: 0.0,
        orig: 0,
        mol_id: 0,
        tmpl_id: 0,
        type_id: 0,
        is_heavy: false,
        is_sel: false,
    };
    let mut packed = vec![dummy; n];
    for (idx, &cid) in atom_cell.iter().enumerate() {
        let wp = write_pos[cid];
        write_pos[cid] = wp + 1;
        packed[wp] = make_packed(idx);
    }

    let eval_slab = |ix: usize, local: &mut FramePairAccum| {
        let nx_arr = [
            if ix == 0 { cx - 1 } else { ix - 1 },
            ix,
            if ix + 1 == cx { 0 } else { ix + 1 },
        ];
        for iy in 0..cy {
            let ny_arr = [
                if iy == 0 { cy - 1 } else { iy - 1 },
                iy,
                if iy + 1 == cy { 0 } else { iy + 1 },
            ];
            for iz in 0..cz {
                let cid = (ix * cy + iy) * cz + iz;
                let s_a = cell_off[cid];
                let e_a = cell_off[cid + 1];
                if s_a == e_a {
                    continue;
                }
                let list_a = &packed[s_a..e_a];
                let nz_arr = [
                    if iz == 0 { cz - 1 } else { iz - 1 },
                    iz,
                    if iz + 1 == cz { 0 } else { iz + 1 },
                ];
                for &nx in &nx_arr {
                    for &ny in &ny_arr {
                        for &nz in &nz_arr {
                            let ncid = (nx * cy + ny) * cz + nz;
                            if ncid < cid {
                                continue;
                            }
                            let s_b = cell_off[ncid];
                            let e_b = cell_off[ncid + 1];
                            if s_b == e_b {
                                continue;
                            }
                            if ncid == cid {
                                for i in 0..list_a.len() {
                                    let a = &list_a[i];
                                    let ap = a.pos;
                                    for b in &list_a[(i + 1)..] {
                                        let bp = b.pos;
                                        let r2 = if is_ortho {
                                            let mut dx = ap[0] - bp[0];
                                            let mut dy = ap[1] - bp[1];
                                            let mut dz = ap[2] - bp[2];
                                            dx -= lx * (dx * inv_lx).round();
                                            dy -= ly * (dy * inv_ly).round();
                                            dz -= lz * (dz * inv_lz).round();
                                            dx * dx + dy * dy + dz * dz
                                        } else {
                                            let d = mic_cell(
                                                cell,
                                                [ap[0] - bp[0], ap[1] - bp[1], ap[2] - bp[2]],
                                            );
                                            d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
                                        };
                                        if r2 < rmax2 {
                                            record_pair(a, b, r2, ft_opt, params, local);
                                        }
                                    }
                                }
                            } else {
                                let list_b = &packed[s_b..e_b];
                                for a in list_a {
                                    let ap = a.pos;
                                    for b in list_b {
                                        let bp = b.pos;
                                        let r2 = if is_ortho {
                                            let mut dx = ap[0] - bp[0];
                                            let mut dy = ap[1] - bp[1];
                                            let mut dz = ap[2] - bp[2];
                                            dx -= lx * (dx * inv_lx).round();
                                            dy -= ly * (dy * inv_ly).round();
                                            dz -= lz * (dz * inv_lz).round();
                                            dx * dx + dy * dy + dz * dz
                                        } else {
                                            let d = mic_cell(
                                                cell,
                                                [ap[0] - bp[0], ap[1] - bp[1], ap[2] - bp[2]],
                                            );
                                            d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
                                        };
                                        if r2 < rmax2 {
                                            record_pair(a, b, r2, ft_opt, params, local);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    };

    if parallel_slabs {
        let slab_accs: Vec<FramePairAccum> = (0..cx)
            .into_par_iter()
            .map(|ix| {
                let mut local = FramePairAccum::new(n, n_mols, n_tmpls, params.rdf_bins);
                eval_slab(ix, &mut local);
                local
            })
            .collect();
        for sa in &slab_accs {
            acc.merge(sa);
        }
    } else {
        for ix in 0..cx {
            eval_slab(ix, &mut acc);
        }
    }
    acc
}
