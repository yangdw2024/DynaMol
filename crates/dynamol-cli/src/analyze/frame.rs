//! Per-frame trajectory analysis kernel for `dynamol analyze`.

use super::fvr::{compute_fvr_frame, mol_com_mic, mol_plane_normal_cos_theta};
use super::pairs::{FramePairAccum, PairEvalParams, compute_frame_pairs};
use super::topology::FrameTopology;
use dynamol_io::traj::TrajFrame;
use dynamol_transport::{
    ExternalCouplingTable, FrameMorphologyOut, MorphologyConfig, compute_frame_morphology,
};
use std::collections::BTreeMap;

pub(crate) struct PerFrameOut {
    pub(crate) frame_z_prof: Vec<f64>,
    pub(crate) z_by_tmpl: Vec<Vec<f64>>,
    pub(crate) z_stats_by_tmpl: Vec<(f64, f64, u64, [u64; 3])>,
    pub(crate) num_density: Option<f64>,
    pub(crate) mass_density: Option<f64>,
    pub(crate) fvr_tup: Option<(u64, f64, f64, f64, f64)>,
    pub(crate) frame_orient: Vec<(u64, u64, u64, f64, u64)>,
    pub(crate) pair_acc: FramePairAccum,
    pub(crate) raw_coms: Option<Vec<[f64; 3]>>,
    pub(crate) morph: Option<FrameMorphologyOut>,
}

pub(crate) struct FrameEvalContext<'a> {
    pub(crate) z_bins: usize,
    pub(crate) eval_params: &'a PairEvalParams,
    pub(crate) parallel_slabs: bool,
    pub(crate) fvr_spacing: f64,
    pub(crate) fvr_probe_nm: f64,
    pub(crate) version_mol_ids: &'a BTreeMap<u64, Vec<u64>>,
    pub(crate) morph_cfg: &'a MorphologyConfig,
    pub(crate) ext_coupling: Option<&'a ExternalCouplingTable>,
}

pub(crate) fn process_frame(
    f: &TrajFrame,
    ft_cache: &BTreeMap<(u64, usize), Option<FrameTopology>>,
    msd_first_ver: Option<u64>,
    fidx: usize,
    ctx: &FrameEvalContext<'_>,
) -> PerFrameOut {
    let z_bins = ctx.z_bins;
    let [lx, ly, lz] = f.cell.diagonal;
    let vol = lx * ly * lz;
    let n = f.positions.len();
    let slab_vol = lx * ly * (lz / (z_bins as f64));
    let ft_opt: Option<&FrameTopology> = ft_cache
        .get(&(f.topology_version, n))
        .and_then(|v| v.as_ref());

    let mut frame_z_prof = vec![0.0f64; z_bins];
    let n_tmpls = ft_opt.map_or(0, |ft| ft.n_tmpls);
    let mut z_tmpl = vec![vec![0.0f64; z_bins]; n_tmpls];
    let mut z_stats = vec![(0.0, 0.0, 0u64, [0u64; 3]); n_tmpls];

    for (idx, p) in f.positions.iter().enumerate() {
        let z_wrap = p[2].rem_euclid(lz);
        let zb = ((z_wrap / lz) * (z_bins as f64))
            .floor()
            .clamp(0.0, (z_bins - 1) as f64) as usize;
        frame_z_prof[zb] += 1.0 / slab_vol;
        if let Some(ft) = ft_opt {
            let tid = ft.atom_tmpl_id[idx];
            z_tmpl[tid][zb] += 1.0 / slab_vol;
            let st = &mut z_stats[tid];
            st.0 += z_wrap;
            st.1 += z_wrap * z_wrap;
            st.2 += 1;
            let region = if z_wrap < lz / 3.0 {
                0
            } else if z_wrap < 2.0 * lz / 3.0 {
                1
            } else {
                2
            };
            st.3[region] += 1;
        }
    }

    let num_density = (vol > 0.0).then_some((n as f64) / vol);
    let mass_density = if vol > 0.0 {
        ft_opt.map(|ft| {
            let tot_mass_amu: f64 = ft.mol_spans.iter().map(|sp| sp.total_mass).sum();
            (tot_mass_amu / vol) * 1.660_539_066_60e-3
        })
    } else {
        None
    };

    let pair_acc = compute_frame_pairs(
        &f.positions,
        f.cell,
        ft_opt,
        ctx.eval_params,
        ctx.parallel_slabs,
    );

    let mut frame_orient = vec![(0u64, 0u64, 0u64, 0.0f64, 0u64); n_tmpls];
    let mut fvr_tup = None;
    let mut raw_coms = None;
    if let Some(ft) = ft_opt {
        let (bvol, fvol, fvr_val) = compute_fvr_frame(
            &f.positions,
            &ft.atom_vdw_radii,
            f.cell,
            ctx.fvr_spacing,
            ctx.fvr_probe_nm,
        );
        fvr_tup = Some((f.step, f.time_ps, bvol, fvol, fvr_val));

        for &midx in &ft.orient_spans {
            let sp = &ft.mol_spans[midx];
            let cos_t = mol_plane_normal_cos_theta(&f.positions, sp, f.cell);
            let angle_deg = cos_t.acos().to_degrees();
            let fo = &mut frame_orient[ft.mol_tmpl_id[midx]];
            if angle_deg <= 30.0 {
                fo.0 += 1;
            } else if angle_deg < 60.0 {
                fo.1 += 1;
            } else {
                fo.2 += 1;
            }
            fo.3 += cos_t * cos_t;
            fo.4 += 1;
        }

        let has_mids = ctx
            .version_mol_ids
            .get(&f.topology_version)
            .is_some_and(|ids| ids.len() == ft.mol_spans.len())
            || msd_first_ver == Some(f.topology_version);
        if has_mids {
            raw_coms = Some(
                ft.mol_spans
                    .iter()
                    .map(|sp| mol_com_mic(&f.positions, sp, f.cell))
                    .collect(),
            );
        }
    }

    let morph = if ctx.morph_cfg.enabled {
        ft_opt.map(|ft| {
            let tt = ft.to_transport_topology();
            compute_frame_morphology(
                &f.positions,
                f.cell,
                &tt,
                ctx.morph_cfg,
                ctx.ext_coupling,
                f.step,
                f.time_ps,
                fidx,
            )
        })
    } else {
        None
    };

    PerFrameOut {
        frame_z_prof,
        z_by_tmpl: z_tmpl,
        z_stats_by_tmpl: z_stats,
        num_density,
        mass_density,
        fvr_tup,
        frame_orient,
        pair_acc,
        raw_coms,
        morph,
    }
}
